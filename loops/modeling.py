"""Looped Granite: subclasses the stock dense classes and keeps every base parameter name.

The only mechanism is the plain core loop (loops/config.py): layers [0, a) once, layers [a, b] repeated T times in
sequence, layers (b, L) once. It adds no parameters, so the state_dict is the student's. Pass 1 of every layer is the
unmodified stock layer, so T=1 reproduces the student bit for bit.
"""
import torch
import torch.nn as nn
from transformers import GraniteForCausalLM
from transformers.cache_utils import DynamicCache, DynamicLayer
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.granite.modeling_granite import GraniteDecoderLayer, GraniteModel

from .config import LoopedGraniteConfig


class LoopedGraniteDecoderLayer(GraniteDecoderLayer):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.n_layers = config.num_hidden_layers
        self.layer_index = layer_idx

    def _attn_branch(self, x, slot, attention_mask, position_ids, past_key_values, use_cache, position_embeddings,
                     **kwargs):
        """Shared attention module, writing its K/V to cache slot `slot` (fresh-KV passes get their own slot)."""
        attn = self.self_attn
        keep = attn.layer_idx
        attn.layer_idx = slot
        try:
            out, _ = attn(hidden_states=x, attention_mask=attention_mask, position_ids=position_ids,
                          past_key_values=past_key_values, use_cache=use_cache,
                          position_embeddings=position_embeddings, **kwargs)
        finally:
            attn.layer_idx = keep
        return out

    def _extra_pass(self, hidden_states, t, attention_mask, position_ids, past_key_values, use_cache,
                    position_embeddings, **kwargs):
        """Pass t>=2 over the core block: the stock layer applied to the previous pass's output, with its own KV
        slot (layer + L*(t-1)); same weights, no new parameters."""
        m = self.residual_multiplier
        residual = hidden_states
        a = self._attn_branch(self.input_layernorm(hidden_states), self.layer_index + self.n_layers * (t - 1),
                              attention_mask, position_ids, past_key_values, use_cache, position_embeddings, **kwargs)
        hidden_states = residual + a * m
        residual = hidden_states
        x = self.post_attention_layernorm(hidden_states)
        return residual + self.mlp(x) * m

    def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_values=None,
                use_cache=False, position_embeddings=None, pass_idx=1, **kwargs):
        if pass_idx > 1:
            return self._extra_pass(hidden_states, pass_idx, attention_mask, position_ids, past_key_values,
                                    use_cache, position_embeddings, **kwargs)
        # pass 1: exactly the stock layer (original modules, original op order)
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states, attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=past_key_values, use_cache=use_cache,
            position_embeddings=position_embeddings, **kwargs)
        hidden_states = residual + hidden_states * self.residual_multiplier

        residual = hidden_states
        x = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(x)
        return residual + hidden_states * self.residual_multiplier


class LoopedGraniteModel(GraniteModel):
    def __init__(self, config):
        super().__init__(config)
        lc = config.loop_cfg
        if lc.mechanism != "core_loop":
            raise ValueError(f"unsupported loop mechanism {lc.mechanism!r}: only 'core_loop' is implemented "
                             "(the gated / LoRA / widen pilot lives at git tag loops-before-cleanup)")
        lc.core_range(config.num_hidden_layers)
        # is_core: the checkpoint's own T > 1. set_passes(1) (or T=1 in the config) gives the stock forward.
        self.is_core = lc.T > 1
        self._passes = None  # set_passes(): runtime override of the number of passes
        self.layers = nn.ModuleList(
            [LoopedGraniteDecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.rec = None  # trainer sets a dict on logging steps (per-pass residual statistics)
        self.post_init()

    def set_passes(self, T=None):
        """Run the core block T times instead of the config's T (None = back to the config's T). The loop has no
        parameters, so any T can be evaluated on any checkpoint (test-time T sweeps, per-step T sampling in training).
        Only takes effect on a checkpoint whose own config T is > 1 (`is_core`)."""
        self._passes = T

    @property
    def passes(self):
        """Number of passes the next forward will make over the core block."""
        return self._passes or self.config.loop_cfg.T

    def _extend_cache(self, past_key_values):
        # fresh-KV passes need extra cache slots: slot(l, t) = l + L*(t-1).
        # DynamicCache(config=...) only has L layers and does not grow, so extend it in place.
        # Sized for the passes actually run: set_passes() may ask for more than the config's T.
        n_slots = self.config.num_hidden_layers * max(self.config.loop_cfg.T, self.passes)
        while len(past_key_values.layers) < n_slots:
            past_key_values.layers.append(DynamicLayer())

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, use_cache=None, **kwargs):
        lc = self.config.loop_cfg
        if use_cache is None:
            use_cache = self.config.use_cache
        if use_cache and max(lc.T, self.passes) > 1:
            if past_key_values is None:
                past_key_values = DynamicCache(config=self.config)
            self._extend_cache(past_key_values)
        if self.is_core and self.passes > 1:
            return self._core_forward(input_ids, attention_mask, position_ids, past_key_values, inputs_embeds,
                                      use_cache, **kwargs)
        return super().forward(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                               past_key_values=past_key_values, inputs_embeds=inputs_embeds,
                               use_cache=use_cache, **kwargs)

    def _core_forward(self, input_ids, attention_mask, position_ids, past_key_values, inputs_embeds, use_cache,
                      **kwargs):
        """Plain core loop: layers [0, a) once; layers [a, b] applied T times in sequence (pass t uses KV slot
        layer + L*(t-1)); layers (b, L) once. Pass 1 of every layer is the unmodified stock layer."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        for k in ("output_hidden_states", "output_attentions", "return_dict"):
            if kwargs.pop(k, None) is True and k != "return_dict":
                raise NotImplementedError(f"core_loop does not support {k}")
        lc = self.config.loop_cfg
        T = self.passes
        a, b = lc.core_range(self.config.num_hidden_layers)
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        h = inputs_embeds * self.embedding_multiplier
        if position_ids is None:
            past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = (torch.arange(h.shape[1], device=h.device) + past_seen).unsqueeze(0)
        causal_mask = create_causal_mask(config=self.config, inputs_embeds=h, attention_mask=attention_mask,
                                         past_key_values=past_key_values, position_ids=position_ids)
        position_embeddings = self.rotary_emb(h, position_ids=position_ids)

        def run(i, h, t):
            return self.layers[i](h, attention_mask=causal_mask, position_ids=position_ids,
                                  past_key_values=past_key_values, use_cache=use_cache,
                                  position_embeddings=position_embeddings, pass_idx=t, **kwargs)

        def norm_of(x):
            return x.float().norm(dim=-1).mean().item()

        for i in range(a):
            h = run(i, h, 1)
        rec = self.rec
        if rec is not None:  # residual-stream statistics at the core boundary (token-mean L2 norms)
            with torch.no_grad():
                rec["core_h"] = {0: norm_of(h)}
                rec["core_update"] = {}
        for t in range(1, T + 1):
            prev = h
            for i in range(a, b + 1):
                h = run(i, h, t)
            if rec is not None:
                with torch.no_grad():
                    rec["core_h"][t] = norm_of(h)
                    rec["core_update"][t] = ((h - prev).float().norm(dim=-1) / prev.float().norm(dim=-1).clamp_min(1e-12)).mean().item()
        for i in range(b + 1, self.config.num_hidden_layers):
            h = run(i, h, 1)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(h), past_key_values=past_key_values)


class LoopedGraniteForCausalLM(GraniteForCausalLM):
    config_class = LoopedGraniteConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = LoopedGraniteModel(config)
        self.post_init()

    def loop_parameters(self):
        """Parameters added by the loop: none for core_loop (kept as a guard, asserted by the tests)."""
        return {n: p for n, p in self.named_parameters() if ".loop." in n}
