"""Scope-aware tests (layer_ffn, layer_block; stack added when approved) for gated_loop and lora_loop.

Run:  .venv/bin/python tests/test_scopes.py     (prints the first-gradient-step table)  |  pytest tests/
"""
import itertools
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from torch.utils.flop_counter import FlopCounterMode

import loops  # noqa: F401
from loops import LoopConfig, counters
from loops.convert import convert
from test_gated_lora import tiny

SCOPES = ["layer_ffn", "layer_block", "stack"]
MECHS = ["gated_loop", "lora_loop"]
TS = [1, 2, 3]


def cfg(scope, mech, T, r=4, layers="all"):
    return LoopConfig(mechanism=mech, scope=scope, T=T, lora_rank=r, layers=layers)


def perturb(lm, seed=0, scale=0.3):
    """Make every new parameter non-trivial (so cache / equivalence tests are not vacuous)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in lm.loop_parameters().items():
            leaf = n.rsplit(".", 1)[-1]
            noise = torch.randn(p.shape, generator=g) * (scale if leaf in ("alpha", "beta") else 0.05)
            p.add_(noise.to(p.dtype))


def test_identity_all_scopes():
    ids = torch.randint(0, 128, (2, 16))
    for dtype in (torch.float32, torch.bfloat16):
        base = tiny().to(dtype)
        ref = base(input_ids=ids).logits
        for scope, mech, T in itertools.product(SCOPES, MECHS, TS):
            lm = convert(base, cfg(scope, mech, T)).eval()
            out = lm(input_ids=ids).logits
            tol = 1e-4 if dtype == torch.float32 else 1e-2
            assert (ref - out).abs().max().item() < tol, (dtype, scope, mech, T)
            assert torch.equal(ref, out), ("not bit-equal", dtype, scope, mech, T)  # plan: bit-equal
            lm.train()
            assert torch.equal(ref, lm(input_ids=ids).logits), ("train-mode", dtype, scope, mech, T)


def _grads(lm, ids, target):
    lm.zero_grad()
    loss = torch.nn.functional.kl_div(lm(input_ids=ids).logits.log_softmax(-1), target.softmax(-1),
                                      reduction="batchmean")
    loss.backward()
    return loss.item()


def test_lora_r0_equals_gated_loop():
    """lora_loop with r=0 must give identical outputs AND gradients as gated_loop (same new params)."""
    ids = torch.randint(0, 128, (2, 16))
    base = tiny()
    target = tiny(seed=1)(input_ids=ids).logits.detach()
    for scope in SCOPES:
        a = convert(base, cfg(scope, "gated_loop", 3)).train()
        b = convert(base, cfg(scope, "lora_loop", 3, r=0)).train()
        perturb(a), perturb(b)  # same seed -> same values (no LoRA params exist at r=0)
        assert set(a.loop_parameters()) == set(b.loop_parameters())
        assert torch.equal(a(input_ids=ids).logits, b(input_ids=ids).logits), scope
        _grads(a, ids, target), _grads(b, ids, target)
        for (n, p), q in zip(a.named_parameters(), b.parameters()):
            assert (p.grad is None and q.grad is None) or torch.equal(p.grad, q.grad), (scope, n)


def _groups(lm, lr_base=3e-5, lr_gate=1e-2, lr_gamma=1e-3, lr_lora=3e-4):
    g = {"base": [], "alpha": [], "gamma": [], "lora": []}
    for n, p in lm.named_parameters():
        leaf = n.rsplit(".", 1)[-1]
        k = "base" if ".loop." not in n else "alpha" if leaf in ("alpha", "beta") else \
            "gamma" if leaf.startswith("gamma") else "lora"  # Bridge (3e-4) shares the LoRA group
        g[k].append(p)
    lrs = {"base": lr_base, "alpha": lr_gate, "gamma": lr_gamma, "lora": lr_lora}
    return [{"params": v, "lr": lrs[k]} for k, v in g.items() if v]


def first_grad_steps(scope, mech, T=2, steps=20):
    """Train `steps` AdamW steps on one tiny batch; return {param-kind: first step with non-zero grad}."""
    torch.manual_seed(0)
    ids = torch.randint(0, 128, (4, 32))
    base = tiny()
    target = tiny(seed=1)(input_ids=ids).logits.detach()
    lm = convert(base, cfg(scope, mech, T)).train()
    opt = torch.optim.AdamW(_groups(lm), betas=(0.9, 0.95), weight_decay=0.0)
    first = {}
    for step in range(steps):
        _grads(lm, ids, target)
        for n, p in lm.loop_parameters().items():
            if not p.requires_grad:
                continue
            if p.grad is not None and p.grad.abs().max() > 0:
                first.setdefault(n.split(".loop.")[1], step)
        torch.nn.utils.clip_grad_norm_(lm.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
    allnames = {n.split(".loop.")[1] for n, p in lm.loop_parameters().items() if p.requires_grad}
    if scope == "stack":
        frozen = [n for n, p in lm.loop_parameters().items() if not p.requires_grad]
        assert frozen == ["model.loop.norm.weight"], frozen
    return first, allnames


def test_gradients_20_steps():
    """Every new parameter gets a non-zero gradient within 20 steps; report first step for B and A per scope."""
    rows = []
    for scope in SCOPES:
        for mech in MECHS:
            first, names = first_grad_steps(scope, mech)
            assert set(first) == names, (scope, mech, names - set(first))
            if scope == "stack":
                assert first["beta"] == 0, "beta must have a gradient at step 0"
                assert first["bridge.weight"] == 0, "Bridge must have a gradient at step 0 (ghost gate)"
            if mech == "lora_loop":
                b = max(v for k, v in first.items() if k.startswith("B_"))
                a = min(v for k, v in first.items() if k.startswith("A_"))
                rows.append((scope, b, a, max(first.values())))
                assert b == 0, "ghost gate: B must have a gradient at step 0"
                assert a == 1, "A gets a gradient only after B's first update"
    print("\nfirst step with non-zero grad (scope, B, A, last-new-param):")
    for r in rows:
        print("  %-12s B@%d  A@%d  (all new params by step %d)" % r)


def _kv_count(cache):
    return sum(l.keys.numel() + l.values.numel() for l in cache.layers if getattr(l, "keys", None) is not None)


def test_generate_cache_equals_no_cache():
    """Greedy generate (32 new tokens) with cache == without cache, non-trivial loop params, all scopes."""
    base = tiny()
    prompt = torch.randint(1, 128, (1, 8))
    for scope, mech in itertools.product(SCOPES, MECHS):
        for T in (2, 3):
            lm = convert(base, cfg(scope, mech, T)).eval()
            perturb(lm)
            kw = dict(max_new_tokens=32, do_sample=False, pad_token_id=0, eos_token_id=None,
                      output_scores=True, return_dict_in_generate=True)
            with torch.no_grad():
                a = lm.generate(prompt, use_cache=True, **kw)
                b = lm.generate(prompt, use_cache=False, **kw)
            assert torch.equal(a.sequences, b.sequences), (scope, mech, T)
            drift = max((x - y).abs().max().item() for x, y in zip(a.scores, b.scores))
            assert drift < 1e-4, (scope, mech, T, drift)
            # cache slots really are fresh per pass: layer_block => K,V stored T times for every layer
            cache = a.past_key_values
            L = base.config.num_hidden_layers
            if scope in ("layer_block", "stack"):
                assert len(cache.layers) == L * T
                assert _kv_count(cache) == T * _kv_count(type("C", (), {"layers": cache.layers[:L]})), (scope, T)
            else:
                assert len(cache.layers) == L


def test_counters_match_model():
    for scope, mech, T in itertools.product(SCOPES, MECHS, (1, 2, 3)):
        base = tiny()
        lc = cfg(scope, mech, T, r=4, layers="all" if scope == "stack" else "middle:2")
        lm = convert(base, lc)
        K = len(lc.layer_set(base.config.num_hidden_layers))
        new = sum(p.numel() for p in lm.loop_parameters().values())
        exp = counters.loop_params(base.config, K, mech, T, 4, scope=scope) if T > 1 else 0
        assert new == exp, (scope, mech, T, new, exp)
        if mech == "lora_loop" and T > 1:
            d, f = base.config.hidden_size, base.config.intermediate_size
            lora = sum(p.numel() for n, p in lm.loop_parameters().items() if ".A_" in n or ".B_" in n)
            assert lora == (T - 1) * K * 3 * 4 * (d + f) == counters.lora_params(base.config, T, 4, K)


def test_counters_real_student():
    """distill_1B config: d=1024, d_ff=4096, L=24. LoRA r=16, T=2 -> 24*3*16*(1024+4096) = 5,898,240 params."""
    class C:
        hidden_size, intermediate_size, num_attention_heads, num_key_value_heads = 1024, 4096, 16, 8
        num_hidden_layers, vocab_size = 24, 49152
    lora = counters.lora_params(C, 2, 16, 24)
    assert lora == 1 * 24 * 3 * 16 * (1024 + 4096) == 5_898_240
    assert counters.loop_params(C, 24, "lora_loop", 2, 16, scope="stack") == 1024 * 1024 + 1024 + 1 + lora
    assert counters.widen_for_params(C, lora) == 80            # C3 for L-ffn: +80 hidden units / layer
    assert counters.widen_for_params(C, counters.loop_params(C, 24, "lora_loop", 2, 16, scope="stack")) == 94
    f1 = counters.fwd_flops_per_token(C)
    assert abs(counters.matched_k(C, f1) - 8) < 1e-9
    # layer_ffn T=2 all layers (no LoRA) == k=16 exactly; block / stack ~18 (+ score term, bridge, LoRA)
    assert abs(counters.matched_k(C, counters.fwd_flops_per_token(C, 24, 2, 0, "gated_loop", "layer_ffn")) - 16) < 1e-9
    kb = counters.matched_k(C, counters.fwd_flops_per_token(C, 24, 2, 16, "lora_loop", "layer_block"))
    ks = counters.matched_k(C, counters.fwd_flops_per_token(C, 24, 2, 16, "lora_loop", "stack"))
    assert 17.5 < kb < 19 and 17.5 < ks < 19, (kb, ks)


def test_flops_vs_flop_counter():
    """Extra forward matmul FLOPs/token from FlopCounterMode == counters.extra_flops (attention scores aside)."""
    ids = torch.randint(0, 128, (1, 64))
    base = tiny()

    def flops(m):
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            m(input_ids=ids)
        return fc.get_total_flops()

    f0 = flops(base)
    d, S = base.config.hidden_size, ids.shape[1]
    for scope, mech in itertools.product(SCOPES, MECHS):
        lc = cfg(scope, mech, 3, r=4, layers="all")
        K = base.config.num_hidden_layers
        measured = (flops(convert(base, lc).eval()) - f0) / S
        # FlopCounterMode does not count SDPA here, so compare matmul FLOPs only: drop the formula's score term
        pred = counters.extra_flops_per_token(base.config, K, 3, 4, mech, scope, S=S)
        if scope in ("layer_block", "stack"):
            pred -= K * 2 * 2 * S * d  # K layers * (T-1)=2 passes * 2*S*d score FLOPs (formula-only, hand-checked)
        assert abs(measured - pred) / pred < 0.02, (scope, mech, measured, pred)


def test_verify_looped_hookup():
    """run_eval's check: a saved looped checkpoint loaded through the Auto classes passes; a model that is
    NOT the checkpoint (loop gates zeroed / un-looped class) is rejected."""
    import tempfile
    from transformers import AutoModelForCausalLM
    from loops.verify import verify_looped
    ids = torch.randint(0, 128, (2, 16))
    for scope in SCOPES:
        lm = convert(tiny(), cfg(scope, "lora_loop", 2)).eval()
        perturb(lm, scale=1.0)
        with tempfile.TemporaryDirectory() as d:
            lm.save_pretrained(d)
            loaded = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32).eval()
            info = verify_looped(loaded, d, ids, atol=1e-5)
            assert info["max_gate"] > 0 and info["max_abs_logit_change_if_gates_zeroed"] > 0, info
            for p in loaded.loop_parameters().values():  # "evaluated model silently lost its loop"
                if p.ndim == 1:
                    p.data.zero_()
            try:
                verify_looped(loaded, d, ids, atol=1e-5)
            except AssertionError:
                pass
            else:
                raise AssertionError("verify_looped accepted a model with zeroed loop gates")
            try:
                verify_looped(tiny(), d, ids, atol=1e-5)
            except AssertionError:
                pass
            else:
                raise AssertionError("verify_looped accepted a stock (un-looped) model")


def test_widen_c3():
    """C3: identity at init (bit-equal), only `down` gets a gradient at step 0 (gate/up at step 1), counter exact,
    and a saved C3 checkpoint round-trips + passes the looped-model check."""
    import tempfile
    from transformers import AutoModelForCausalLM
    from loops.verify import verify_looped
    ids = torch.randint(0, 128, (2, 16))
    base = tiny()
    lc = LoopConfig(mechanism="widen", T=1, widen_by=8)
    for dtype in (torch.float32, torch.bfloat16):
        b = tiny().to(dtype)
        assert torch.equal(b(input_ids=ids).logits, convert(b, lc).eval()(input_ids=ids).logits), dtype
    lm = convert(base, lc).train()
    n = sum(p.numel() for p in lm.loop_parameters().values())
    assert n == counters.loop_params(base.config, 0, "widen", 1, widen=8) == 3 * 64 * 8 * 4
    target = tiny(seed=1)(input_ids=ids).logits.detach()
    opt = torch.optim.AdamW(_groups(lm), weight_decay=0.0)
    first = {}
    for step in range(3):
        _grads(lm, ids, target)
        for k, p in lm.loop_parameters().items():
            if p.grad is not None and p.grad.abs().max() > 0:
                first.setdefault(k.split(".loop.")[1].split(".")[0], step)
        opt.step(), opt.zero_grad()
    assert first == {"down": 0, "gate": 1, "up": 1}, first
    lm = convert(base, lc).eval()
    with torch.no_grad():
        for p in lm.loop_parameters().values():
            p.add_(torch.randn_like(p) * 0.3)
    with tempfile.TemporaryDirectory() as d:
        lm.save_pretrained(d)
        verify_looped(AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32).eval(), d, ids, atol=1e-5)


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("PASS", n)
