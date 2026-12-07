"""LoopConfig + the HF config subclass that carries it (so checkpoints round-trip)."""
from dataclasses import asdict, dataclass, field, fields

from transformers import GraniteConfig


@dataclass
class LoopConfig:
    """How a dense Granite student is turned into a looped model.

    mechanism: "gated_loop" tied gated FFN loop (rank 0), "lora_loop" = gated_loop + per-iteration unmerged LoRA,
               "widen" = C3 control: param-matched untied FFN widening (no loop),
               "core_loop" = PLAIN repetition of the contiguous layer range [core_start, core_end] T times in sequence
               (no gates, no LoRA, no input re-injection, NO new parameters; every pass has its own KV slot, kv_mode
               "fresh"); T=1 is the unmodified student. scope/layers/lora_rank/ghost_eps/norm_per_iter are ignored.
               (further mechanisms attn_loop / routed_loop are added in their own modules).
    scope:     what one pass re-applies: "layer_ffn" (FFN of every looped layer; attention once),
               "layer_block" (whole decoder layer incl. attention, in place: L1 L1 L2 L2 ...),
               "stack" (whole layer stack, breadth-first; Bridge + beta_t, layers/alpha/gamma unused).
    widen_by:  mechanism "widen" (control C3): extra untied FFN hidden units per layer (gate/up random, down zero).
    kv_mode:   "fresh" (every attention pass keeps its own K/V -> KV x T) -- the only mode implemented.
    T:         total iterations of the looped FFN (T=1 -> identical to the student).
    layers:    "all" | "middle:K" (K layers centred) | list of layer indices.
    lora_rank: r for lora_loop (ignored for gated_loop).
    ghost_eps: surrogate gate used ONLY in the backward pass while alpha_t==0 (see gates.py).
    norm_per_iter: per-iteration learned norm gain gamma_t (init 1).
    """
    mechanism: str = "gated_loop"
    scope: str = "layer_ffn"
    kv_mode: str = "fresh"
    widen_by: int = 0
    T: int = 2
    layers: object = "all"
    lora_rank: int = 16
    ghost_eps: float = 1e-2
    norm_per_iter: bool = True
    init_seed: int = 0
    core_start: int = 8    # core_loop: first layer of the repeated block (inclusive)
    core_end: int = 15     # core_loop: last layer of the repeated block (inclusive)

    def layer_set(self, n_layers):
        if self.layers == "all":
            return set(range(n_layers))
        if isinstance(self.layers, str) and self.layers.startswith("middle:"):
            k = int(self.layers.split(":")[1])
            start = (n_layers - k) // 2
            return set(range(start, start + k))
        return set(int(i) for i in self.layers)

    def core_range(self, n_layers):
        """core_loop: (start, end) inclusive, validated against the model depth."""
        assert 0 <= self.core_start <= self.core_end < n_layers, (self.core_start, self.core_end, n_layers)
        return self.core_start, self.core_end

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


class LoopedGraniteConfig(GraniteConfig):
    """GraniteConfig + a `loop` dict (serialised into config.json)."""
    model_type = "granite_loop"

    def __init__(self, loop=None, **kwargs):
        super().__init__(**kwargs)
        self.loop = loop if isinstance(loop, dict) else (loop.to_dict() if loop is not None else LoopConfig().to_dict())

    @property
    def loop_cfg(self):
        return LoopConfig.from_dict(self.loop)
