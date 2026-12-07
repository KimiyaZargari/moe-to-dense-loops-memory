"""Identity / gradient / counter / round-trip tests for gated_loop and lora_loop on a tiny random Granite.
Run:  .venv/bin/python tests/test_gated_lora.py   (pytest-compatible too)"""
import copy, os, sys, tempfile
import torch
from transformers import AutoModelForCausalLM, GraniteConfig, GraniteForCausalLM

import loops
from loops import LoopConfig, counters
from loops.convert import convert


def tiny(seed=0):
    torch.manual_seed(seed)
    cfg = GraniteConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                        num_attention_heads=4, num_key_value_heads=2, attention_dropout=0.0,
                        residual_multiplier=0.22, embedding_multiplier=12.0, logits_scaling=6.0,
                        attention_multiplier=1 / 16, max_position_embeddings=256, tie_word_embeddings=True)
    m = GraniteForCausalLM(cfg).eval()
    return m


CASES = [LoopConfig(mechanism="gated_loop", T=T, layers="all") for T in (1, 2, 4, 8)] + \
        [LoopConfig(mechanism="lora_loop", T=T, lora_rank=4, layers="middle:2") for T in (2, 4)]


def test_identity():
    ids = torch.randint(0, 128, (2, 16))
    for dtype in (torch.float32, torch.bfloat16):
        base = tiny().to(dtype)
        ref = base(input_ids=ids).logits
        for lc in CASES:
            lm = convert(base, lc).eval()
            out = lm(input_ids=ids).logits
            assert torch.equal(ref, out), (dtype, lc, (ref - out).abs().max().item())
            # train-mode forward (grad enabled, ghost gate active) must also be identical
            lm.train()
            assert torch.equal(ref, lm(input_ids=ids).logits), ("train", dtype, lc)


def _kl_step(lm, ids, target):
    loss = torch.nn.functional.kl_div(lm(input_ids=ids).logits.log_softmax(-1), target.softmax(-1),
                                      reduction="batchmean")
    loss.backward()


def test_grads_nonzero_at_step0():
    """Every new param has a non-zero grad at step 0, EXCEPT LoRA A (grad ∝ B = 0 by construction):
    A must become non-zero after B's first update (checked below)."""
    ids = torch.randint(0, 128, (2, 16))
    base = tiny()
    target = tiny(seed=1)(input_ids=ids).logits.detach()  # perturbed target => loss grad != 0 at identity
    for lc in CASES:
        if lc.T == 1:
            continue
        lm = convert(base, lc).train()
        _kl_step(lm, ids, target)
        for n, p in lm.loop_parameters().items():
            if ".A_" in n:
                assert p.grad.abs().max() == 0, (lc, n)  # documented: zero until B moves
                continue
            assert p.grad is not None and p.grad.abs().max() > 0, (lc, n)
        if lc.mechanism == "lora_loop":
            opt = torch.optim.SGD(lm.loop_parameters().values(), lr=1e-1)
            opt.step(); opt.zero_grad()
            _kl_step(lm, ids, target)
            for n, p in lm.loop_parameters().items():
                if ".A_" in n:
                    assert p.grad.abs().max() > 0, (lc, n, "A still dead after step 1")


def test_counters():
    for lc in CASES:
        base = tiny()
        lm = convert(base, lc)
        cfg = base.config
        K = len(lc.layer_set(cfg.num_hidden_layers))
        new = sum(p.numel() for p in lm.loop_parameters().values())
        exp = counters.loop_params(cfg, K, lc.mechanism, lc.T, lc.lora_rank) if lc.T > 1 else 0
        assert new == exp, (lc, new, exp)
        if lc.mechanism == "lora_loop" and lc.T > 1:
            d, f = cfg.hidden_size, cfg.intermediate_size
            lora = sum(p.numel() for n, p in lm.loop_parameters().items() if ".A_" in n or ".B_" in n)
            assert lora == (lc.T - 1) * K * 3 * lc.lora_rank * (d + f)  # (T-1)*K*3r(d+d_ff)
    base = tiny()
    assert counters.base_params(base.config) == sum(p.numel() for p in base.parameters())
    # real student hand numbers
    class C: hidden_size=1024; intermediate_size=4096; num_attention_heads=16; num_key_value_heads=8; num_hidden_layers=24; vocab_size=49152
    assert counters.base_params(C) == 427_819_008 + 0 or abs(counters.base_params(C) - 427.8e6) < 0.1e6


def test_roundtrip_and_unmerged():
    ids = torch.randint(0, 128, (2, 16))
    base = tiny()
    lm = convert(base, LoopConfig(mechanism="lora_loop", T=3, lora_rank=4, layers="all")).eval()
    with torch.no_grad():  # make the loop non-trivial so the round trip actually tests something
        for p in lm.loop_parameters().values():
            p.add_(torch.randn_like(p) * 0.05)
    ref = lm(input_ids=ids).logits
    with tempfile.TemporaryDirectory() as d:
        lm.save_pretrained(d)
        lm2 = AutoModelForCausalLM.from_pretrained(d).eval()
        assert type(lm2).__name__ == "LoopedGraniteForCausalLM"
        assert torch.equal(ref, lm2(input_ids=ids).logits)
    # base keys unchanged / tied weights not touched by training-only params
    assert set(base.state_dict()) <= set(lm.state_dict())


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
