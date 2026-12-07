"""Turn a loaded stock student (or a path to one) into a looped model without touching Stage-1 code."""
import torch
from transformers import AutoModelForCausalLM

from .config import LoopConfig, LoopedGraniteConfig
from .modeling import LoopedGraniteForCausalLM


def convert(student, loop_cfg: LoopConfig, dtype=None):
    if isinstance(student, str):
        student = AutoModelForCausalLM.from_pretrained(student, dtype=dtype or torch.float32)
    d = student.config.to_dict()
    for k in ("model_type", "architectures", "transformers_version"):
        d.pop(k, None)
    cfg = LoopedGraniteConfig(loop=loop_cfg, **d)
    model = LoopedGraniteForCausalLM(cfg).to(dtype=next(student.parameters()).dtype)
    res = model.load_state_dict(student.state_dict(), strict=False)
    assert not res.unexpected_keys, res.unexpected_keys
    bad = [k for k in res.missing_keys if ".loop." not in k and k != "lm_head.weight"]
    assert not bad, f"base weights missing after conversion: {bad[:5]}"
    model.tie_weights()
    # `.to(dtype)` above also rounds floating BUFFERS (RoPE inv_freq) to bf16/fp16, while a stock model loaded with
    # from_pretrained(dtype=...) keeps them in fp32. Copy the student's buffers back so the looped model is bit-faithful.
    for name, buf in student.named_buffers():
        mod, _, leaf = name.rpartition(".")
        setattr(model.get_submodule(mod), leaf, buf.detach().clone().cpu())
    model.reset_loop_parameters()
    return model.to(next(student.parameters()).device)
