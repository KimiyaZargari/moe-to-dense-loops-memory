"""LoopConfig + the HF config subclass that carries it (so checkpoints round-trip)."""
from dataclasses import asdict, dataclass, fields

from transformers import GraniteConfig


@dataclass
class LoopConfig:
    """How a dense Granite student is turned into a looped model.

    mechanism: "core_loop" (the only one): PLAIN repetition of the contiguous layer range [core_start, core_end]
               T times in sequence (no gates, no LoRA, no input re-injection, NO new parameters; every pass has its
               own KV slot, kv_mode "fresh"); T=1 is the unmodified student.
    kv_mode:   "fresh" (every attention pass keeps its own K/V -> KV x T) -- the only mode implemented.
    T:         total passes over the core block (T=1 -> identical to the student).
    core_start / core_end: first / last layer of the repeated block (inclusive).

    Older checkpoints (the gated / LoRA / widen pilot, tag `loops-before-cleanup`) carry more keys in their
    `loop` dict; `from_dict` ignores keys it does not know, so the `core_loop` checkpoints still load.
    """
    mechanism: str = "core_loop"
    kv_mode: str = "fresh"
    T: int = 2
    core_start: int = 8
    core_end: int = 15

    def core_range(self, n_layers):
        """(start, end) inclusive, validated against the model depth."""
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
