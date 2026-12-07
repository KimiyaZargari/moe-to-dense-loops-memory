"""Check that a model handed to an evaluator is really the looped checkpoint (not a silently un-looped one).

`verify_looped(model, ckpt_dir, ids)` rebuilds the TRAINING-side model independently (stock Granite from the
checkpoint's base keys -> loops.convert -> load the checkpoint's loop params) and compares logits with the
evaluated model on one batch:
  * the evaluated model is a LoopedGraniteForCausalLM and every looped layer carries its loop params,
  * its logits match the training-side model (atol depends on the eval dtype; fp16 eval vs fp32 reference),
  * if any gate is non-zero, zeroing the evaluated model's own gates changes its logits (same dtype, so no
    precision noise): a model that loaded but ignored its loop is caught.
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


def gate_params(model):
    """What gates the loop's contribution: alpha/beta, or the zero-initialised down_proj of the C3 widening."""
    return {n: p for n, p in model.named_parameters()
            if n.rsplit(".", 1)[-1] in ("alpha", "beta") or n.endswith(".loop.down.weight")}


def _training_side(ckpt_dir, device):
    cfg = json.load(open(os.path.join(ckpt_dir, "config.json")))
    loop = LoopConfig.from_dict(cfg["loop"])
    for k in ("model_type", "architectures", "transformers_version", "loop", "auto_map", "dtype", "torch_dtype"):
        cfg.pop(k, None)
    sd = {}
    for f in sorted(glob.glob(os.path.join(ckpt_dir, "*.safetensors"))):
        sd.update(load_file(f))
    stock = GraniteForCausalLM(GraniteConfig(**cfg))
    stock.load_state_dict({k: v.float() for k, v in sd.items() if ".loop." not in k}, strict=False)
    stock.tie_weights()
    ref = convert(stock.float(), loop)
    res = ref.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
    assert not res.unexpected_keys, res.unexpected_keys
    assert all(k == "lm_head.weight" for k in res.missing_keys), res.missing_keys
    return ref.to(device).eval()


@torch.no_grad()
def verify_looped(model, ckpt_dir, ids, atol=0.1):
    """Raise AssertionError if `model` is not the looped checkpoint; returns a dict of diagnostics."""
    assert isinstance(model, LoopedGraniteForCausalLM), f"evaluated model is {type(model).__name__}, not looped"
    device = next(model.parameters()).device
    core = model.config.loop_cfg.mechanism == "core_loop"
    if core:  # plain repetition of layers [core_start, core_end]: no parameters, so no per-layer loop modules
        a, b = model.config.loop_cfg.core_range(model.config.num_hidden_layers)
        n_looped = (b - a + 1) if model.config.loop_cfg.T > 1 else 0
        assert not model.loop_parameters(), "core_loop must not add parameters"
        assert model.model.is_core == (model.config.loop_cfg.T > 1)
    elif model.config.loop_cfg.mechanism == "widen":
        n_looped = sum(getattr(l, "widen", False) for l in model.model.layers)
        assert n_looped == len(model.model.layers)
    elif model.model.is_stack:  # whole-stack loop: Bridge/beta live on the model
        n_looped = len(model.model.layers)
        assert hasattr(model.model, "loop") and model.model.loop.beta.numel() == model.config.loop_cfg.T - 1
    else:
        n_looped = sum(getattr(l, "looped", False) for l in model.model.layers)
        assert n_looped > 0 and all(hasattr(l, "loop") for l in model.model.layers if l.looped)
    ref = _training_side(ckpt_dir, device)
    ids = ids.to(device)
    out = model.eval()(input_ids=ids).logits.float()
    want = ref(input_ids=ids).logits.float()
    d_ref = (out - want).abs().max().item()
    assert d_ref < atol, f"evaluated model != training-side model (max|dlogit|={d_ref:.6f})"
    gates = {n: p.detach().abs().max().item() for n, p in gate_params(ref).items()}
    gate_max = max(gates.values()) if gates else 0.0
    d_zeroed = None
    if gate_max > 0:
        gp = gate_params(model)
        saved = {n: p.detach().clone() for n, p in gp.items()}
        for p in gp.values():
            p.zero_()
        d_zeroed = (model(input_ids=ids).logits.float() - out).abs().max().item()
        for n, p in gp.items():
            p.copy_(saved[n])
        assert d_zeroed > 0, "zeroing the loop gates does not change the evaluated model's logits: loop is dead"
    if core and model.config.loop_cfg.T > 1:  # the loop must actually act: forcing T=1 must change the logits
        model.model.T_override = 1
        try:
            d_zeroed = (model(input_ids=ids).logits.float() - out).abs().max().item()
        finally:
            model.model.T_override = None
        assert d_zeroed > 0, "core_loop with T forced to 1 gives the same logits: the loop is dead"
    return {"type": type(model).__name__, "looped_layers": n_looped, "max_abs_logit_diff_vs_training_side": d_ref,
            "max_abs_logit_change_if_gates_zeroed": d_zeroed, "max_gate": gate_max}
