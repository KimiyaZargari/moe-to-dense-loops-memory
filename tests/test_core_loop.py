"""core_loop (plain middle-block repetition, no new parameters) on a tiny random Granite (CPU).
Run:  .venv/bin/python tests/test_core_loop.py   (pytest-compatible too)

 * T=1 reproduces the student bit-for-bit (fp32 and bf16, eval and train mode)
 * no new parameters: the state_dict keys are exactly the stock model's
 * layers [a,b] are called T times, all others once
 * semantics: logits == a plain deeper stock Granite whose layers are [0..a-1] + [a..b]*T + [b+1..L-1] with copied
   weights (i.e. pure repetition: no gates, no re-injection; every pass has its own K/V)
 * generate() with and without the KV cache gives the same tokens/logits
 * every parameter gets a non-zero gradient; save/load round trip + verify_looped
"""
import copy, os, tempfile
import torch
from transformers import AutoModelForCausalLM, GraniteConfig, GraniteForCausalLM

import loops  # noqa: F401
from loops import LoopConfig, counters
from loops.convert import convert
from loops.modeling import LoopedGraniteForCausalLM
from loops.verify import verify_looped

L, A, B = 6, 2, 4


def tiny(n_layers=L, seed=0):
    torch.manual_seed(seed)
    cfg = GraniteConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=n_layers,
                        num_attention_heads=4, num_key_value_heads=2, attention_dropout=0.0,
                        residual_multiplier=0.22, embedding_multiplier=12.0, logits_scaling=6.0,
                        attention_multiplier=1 / 16, max_position_embeddings=256, tie_word_embeddings=True)
    return GraniteForCausalLM(cfg).eval()


def core(base, T, a=A, b=B):
    return convert(base, LoopConfig(mechanism="core_loop", T=T, core_start=a, core_end=b)).eval()


def test_t1_identity():
    ids = torch.randint(0, 128, (2, 16))
    for dtype in (torch.float32, torch.bfloat16):
        base = tiny().to(dtype)
        ref = base(input_ids=ids).logits
        lm = core(base, 1)
        assert torch.equal(ref, lm(input_ids=ids).logits), dtype
        lm.train()
        assert torch.equal(ref, lm(input_ids=ids).logits), ("train", dtype)


def test_t1_identity_keeps_fp32_rope_buffers():
    """A stock model loaded with from_pretrained(dtype=bf16) keeps inv_freq in fp32; convert() must not round it to bf16."""
    ids = torch.randint(0, 128, (2, 16))
    base = tiny().to(torch.bfloat16)
    fp32_inv = tiny().model.rotary_emb.inv_freq.clone()          # the buffer as from_pretrained would keep it
    base.model.rotary_emb.inv_freq = fp32_inv
    base.model.rotary_emb.original_inv_freq = fp32_inv
    lm = core(base, 1)
    assert lm.model.rotary_emb.inv_freq.dtype == torch.float32
    assert torch.equal(base(input_ids=ids).logits, lm(input_ids=ids).logits)
    assert torch.equal(base(input_ids=ids).logits, core(base, 1).eval()(input_ids=ids).logits)


def test_no_new_params_and_call_counts():
    base = tiny()
    lm = core(base, 3)
    assert set(lm.state_dict()) == set(base.state_dict()), set(lm.state_dict()) ^ set(base.state_dict())
    assert not lm.loop_parameters()
    calls = [0] * L
    hooks = [lm.model.layers[i].register_forward_hook(lambda m, a, o, i=i: calls.__setitem__(i, calls[i] + 1))
             for i in range(L)]
    lm(input_ids=torch.randint(0, 128, (1, 8)))
    for h in hooks:
        h.remove()
    assert calls == [3 if A <= i <= B else 1 for i in range(L)], calls


def deep_equivalent(base, T, a=A, b=B):
    """Stock Granite with layer sequence [0..a-1] + [a..b]*T + [b+1..L-1] (weights copied from `base`)."""
    seq = list(range(a)) + list(range(a, b + 1)) * T + list(range(b + 1, L))
    deep = tiny(n_layers=len(seq))
    deep.model.embed_tokens.load_state_dict(base.model.embed_tokens.state_dict())
    deep.model.norm.load_state_dict(base.model.norm.state_dict())
    for new, old in enumerate(seq):
        deep.model.layers[new].load_state_dict(base.model.layers[old].state_dict())
    deep.tie_weights()
    return deep.eval()


def test_semantics_plain_repetition():
    ids = torch.randint(0, 128, (2, 16))
    base = tiny()
    for T in (2, 3, 4):
        lm = core(base, T)
        want = deep_equivalent(base, T)(input_ids=ids).logits
        got = lm(input_ids=ids).logits
        assert torch.allclose(got, want, atol=1e-5, rtol=1e-5), (T, (got - want).abs().max().item())
        assert not torch.equal(got, base(input_ids=ids).logits), T


def test_kv_cache_equivalence():
    base = tiny()
    lm = core(base, 3)
    ids = torch.randint(0, 128, (1, 6))
    with torch.no_grad():
        a = lm.generate(ids, max_new_tokens=8, do_sample=False, use_cache=True)
        b = lm.generate(ids, max_new_tokens=8, do_sample=False, use_cache=False)
    assert torch.equal(a, b), (a, b)
    # incremental logits with cache == full-forward logits
    with torch.no_grad():
        full = lm(input_ids=a[:, :-1]).logits[:, -1]
        out = lm(input_ids=a[:, :5], use_cache=True)
        for i in range(5, a.shape[1] - 1):
            out = lm(input_ids=a[:, i:i + 1], past_key_values=out.past_key_values, use_cache=True)
    assert torch.allclose(out.logits[:, -1], full, atol=1e-4), (out.logits[:, -1] - full).abs().max().item()


def test_kv_cache_more_passes_than_config():
    """A T=2 checkpoint run at set_passes(4) needs 4 KV slots per core layer: cached == uncached == a T=4 model."""
    base = tiny()
    with tempfile.TemporaryDirectory() as d:
        core(base, 2).save_pretrained(d)
        lm = AutoModelForCausalLM.from_pretrained(d).eval()
    assert lm.config.loop_cfg.T == 2
    lm.model.set_passes(4)
    ids = torch.randint(0, 128, (1, 6))
    with torch.no_grad():
        a = lm.generate(ids, max_new_tokens=8, do_sample=False, use_cache=True)
        b = lm.generate(ids, max_new_tokens=8, do_sample=False, use_cache=False)
        assert torch.equal(a, b), (a, b)
        full = lm(input_ids=a[:, :-1], use_cache=False).logits[:, -1]
        assert torch.equal(full, core(base, 4)(input_ids=a[:, :-1], use_cache=False).logits[:, -1])  # really 4 passes
        out = lm(input_ids=a[:, :5], use_cache=True)
        for i in range(5, a.shape[1] - 1):
            out = lm(input_ids=a[:, i:i + 1], past_key_values=out.past_key_values, use_cache=True)
    assert torch.allclose(out.logits[:, -1], full, atol=1e-4), (out.logits[:, -1] - full).abs().max().item()


def test_grads_nonzero():
    base = tiny()
    lm = core(base, 3).train()
    ids = torch.randint(0, 128, (2, 16))
    tgt = tiny(seed=1)(input_ids=ids).logits.detach()
    loss = torch.nn.functional.kl_div(lm(input_ids=ids).logits.log_softmax(-1), tgt.softmax(-1), reduction="batchmean")
    loss.backward()
    dead = [n for n, p in lm.named_parameters() if p.grad is None or p.grad.abs().max() == 0]
    assert not dead, dead


def test_grad_checkpointing_same_gradients():
    """EXTRA_TRAIN=--grad-checkpoint fallback: same loss and gradients with and without checkpointing."""
    ids = torch.randint(0, 128, (2, 16))
    tgt = tiny(seed=1)(input_ids=ids).logits.detach()
    out = []
    for ckpt in (False, True):
        lm = core(tiny(), 4).train()
        lm.config.use_cache = False
        if ckpt:
            lm.gradient_checkpointing_enable()
            assert any(getattr(l, "gradient_checkpointing", False) for l in lm.model.layers)
        loss = torch.nn.functional.kl_div(lm(input_ids=ids).logits.log_softmax(-1), tgt.softmax(-1), reduction="batchmean")
        loss.backward()
        out.append((loss.item(), {n: p.grad.clone() for n, p in lm.named_parameters()}))
    assert abs(out[0][0] - out[1][0]) < 1e-6
    for n in out[0][1]:
        assert torch.allclose(out[0][1][n], out[1][1][n], atol=1e-6), n


def test_roundtrip_and_verify():
    base = tiny()
    lm = core(base, 4)
    ids = torch.randint(0, 128, (2, 16))
    with tempfile.TemporaryDirectory() as d:
        lm.save_pretrained(d)
        r = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32).eval()
        assert type(r) is LoopedGraniteForCausalLM and r.config.loop_cfg.mechanism == "core_loop"
        assert (r.config.loop_cfg.T, r.config.loop_cfg.core_start, r.config.loop_cfg.core_end) == (4, A, B)
        assert torch.equal(r(input_ids=ids).logits, lm(input_ids=ids).logits)
        info = verify_looped(r, d, ids, atol=1e-5)
        assert info["looped_layers"] == B - A + 1 and info["max_abs_logit_change_if_T1"] > 0, info
        # set_passes(1) reproduces the stock student exactly
        r.model.set_passes(1)
        assert torch.equal(r(input_ids=ids).logits, base(input_ids=ids).logits)


def test_flop_ratio():
    cfg = tiny().config
    assert counters.core_loop_flop_ratio(cfg, 1, A, B) == 1.0
    r2, r4 = (counters.core_loop_flop_ratio(cfg, T, A, B) for T in (2, 4))
    assert 1 < r2 < r4 < 1 + 3 * (B - A + 1) / L + 1e-9


def test_old_checkpoint_config_and_unsupported_mechanism():
    """A depth-run checkpoint's `loop` dict still carries the pilot keys (scope, lora_rank, ...): they are ignored.
    A config naming a removed mechanism is refused loudly instead of silently running a stock model."""
    old = {"T": 4, "core_end": B, "core_start": A, "ghost_eps": 0.01, "init_seed": 0, "kv_mode": "fresh",
           "layers": "all", "lora_rank": 16, "mechanism": "core_loop", "norm_per_iter": True, "scope": "layer_ffn",
           "widen_by": 0}
    lc = LoopConfig.from_dict(old)
    assert (lc.T, lc.core_start, lc.core_end, lc.mechanism) == (4, A, B, "core_loop")
    assert not hasattr(lc, "scope") and not hasattr(lc, "lora_rank")
    base = tiny()
    with tempfile.TemporaryDirectory() as d:
        core(base, 4).save_pretrained(d)
        cj = os.path.join(d, "config.json")
        import json
        c = json.load(open(cj)); c["loop"] = old; json.dump(c, open(cj, "w"))
        m = AutoModelForCausalLM.from_pretrained(d).eval()
        assert type(m) is LoopedGraniteForCausalLM and m.config.loop_cfg.T == 4
        c["loop"] = {**old, "mechanism": "gated_loop"}; json.dump(c, open(cj, "w"))
        try:
            AutoModelForCausalLM.from_pretrained(d)
        except ValueError as e:
            assert "gated_loop" in str(e)
        else:
            raise AssertionError("a removed mechanism was accepted")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
