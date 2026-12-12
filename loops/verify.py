"""Check that a model handed to an evaluator is really the looped checkpoint (not a silently un-looped one).

`verify_looped(model, ckpt_dir, ids)` rebuilds the TRAINING-side model independently (stock Granite from the
checkpoint's weights, in the evaluated model's dtype -> loops.convert with the checkpoint's loop config) and compares
logits on one batch:
  * the evaluated model is a LoopedGraniteForCausalLM running the core_loop mechanism, and adds no parameters,
  * its logits match the training-side model (same dtype, so only kernel-level noise is allowed: a few 1e-2 in
    bf16, ~0 in fp32; a real defect changes the logits by O(1)),
  * with passes forced to 1 it reproduces the stock student (the loop is an exact add-on),
  * for T > 1, forcing passes to 1 changes the logits: a model that loaded but ignored its loop is caught.
"""
import glob
import json
import os

import torch
from safetensors.torch import load_file
from transformers import GraniteConfig, GraniteForCausalLM

from .config import LoopConfig
from .convert import convert
from .modeling import LoopedGraniteForCausalLM


def _training_side(ckpt_dir, device, dtype):
    """(stock student, looped model) rebuilt from the checkpoint's weights and its loop config."""
    cfg = json.load(open(os.path.join(ckpt_dir, "config.json")))
    loop = LoopConfig.from_dict(cfg["loop"])
    for k in ("model_type", "architectures", "transformers_version", "loop", "auto_map", "dtype", "torch_dtype"):
        cfg.pop(k, None)
    sd = {}
    for f in sorted(glob.glob(os.path.join(ckpt_dir, "*.safetensors"))):
        sd.update(load_file(f))
    stock = GraniteForCausalLM(GraniteConfig(**cfg))
    res = stock.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
    assert not res.unexpected_keys, res.unexpected_keys
    stock.tie_weights()
    for p in stock.parameters():  # parameters only: buffers (RoPE inv_freq) stay fp32, as with from_pretrained(dtype=)
        p.data = p.data.to(dtype)
    stock = stock.eval()
    return stock.to(device), convert(stock, loop).to(device).eval()


@torch.no_grad()
def verify_looped(model, ckpt_dir, ids, atol=0.05):
    """Raise AssertionError if `model` is not the looped checkpoint; returns a dict of diagnostics."""
    assert isinstance(model, LoopedGraniteForCausalLM), f"evaluated model is {type(model).__name__}, not looped"
    device = next(model.parameters()).device
    lc = model.config.loop_cfg
    assert lc.mechanism == "core_loop", lc.mechanism
    a, b = lc.core_range(model.config.num_hidden_layers)
    n_looped = (b - a + 1) if lc.T > 1 else 0
    assert not model.loop_parameters(), "core_loop must not add parameters"
    assert model.model.is_core == (lc.T > 1)

    stock, ref = _training_side(ckpt_dir, device, next(model.parameters()).dtype)
    ids = ids.to(device)
    out = model.eval()(input_ids=ids).logits.float()
    d_ref = (out - ref(input_ids=ids).logits.float()).abs().max().item()
    assert d_ref < atol, f"evaluated model != training-side model (max|dlogit|={d_ref:.6f})"

    d_t1 = None
    model.model.set_passes(1)
    try:
        t1 = model(input_ids=ids).logits.float()
    finally:
        model.model.set_passes(None)
    d_stock = (t1 - stock(input_ids=ids).logits.float()).abs().max().item()
    assert d_stock < atol, f"passes=1 does not reproduce the stock student (max|dlogit|={d_stock:.6f})"
    if lc.T > 1:  # the loop must actually act
        d_t1 = (t1 - out).abs().max().item()
        assert d_t1 > 0, "forcing passes=1 gives the same logits: the loop is dead"
    return {"type": type(model).__name__, "looped_layers": n_looped, "T": lc.T,
            "max_abs_logit_diff_vs_training_side": d_ref, "max_abs_logit_diff_T1_vs_stock": d_stock,
            "max_abs_logit_change_if_T1": d_t1}
