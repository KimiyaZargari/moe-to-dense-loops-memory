"""Looped Granite: subclasses the stock dense classes, keeps every base parameter name.

New parameters live under `<layer>.loop.*`, so the looped state_dict is a strict superset of
the student's. Iteration 1 re-uses the ORIGINAL modules and op order => bit-identical output
when alpha_{t>=2} == 0.
"""
import math

import torch
import torch.nn as nn
from transformers import GraniteForCausalLM
from transformers.cache_utils import DynamicCache, DynamicLayer
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.granite.modeling_granite import GraniteDecoderLayer, GraniteModel, GraniteRMSNorm

from .config import LoopedGraniteConfig
from .gates import gated

_PROJ = ("gate", "up", "down")


class LoopFFN(nn.Module):
    """Per-layer loop parameters for iterations t=2..T (index t-2)."""

    def __init__(self, config, rank, gates=True):
        super().__init__()
        lc = config.loop_cfg
        n, d, f = lc.T - 1, config.hidden_size, config.intermediate_size
        # stack scope: no per-layer gates / norm gains (beta_t and the Bridge live on the model); LoRA only
        self.alpha = nn.Parameter(torch.zeros(n)) if gates else None
        self.gamma = nn.Parameter(torch.ones(n, d)) if (gates and lc.norm_per_iter) else None  # FFN-input norm gain
        # layer_block also re-applies the attention branch, so it gets its own per-pass input-norm gain
        self.gamma_attn = nn.Parameter(torch.ones(n, d)) if (gates and lc.norm_per_iter and lc.scope == "layer_block") else None
        self.rank = rank
        if rank > 0:
            dims = {"gate": (d, f), "up": (d, f), "down": (f, d)}
            for p, (i, o) in dims.items():
                setattr(self, f"A_{p}", nn.Parameter(torch.empty(n, rank, i)))
                setattr(self, f"B_{p}", nn.Parameter(torch.zeros(n, o, rank)))

    def reset(self, generator=None):
        with torch.no_grad():
            if self.alpha is not None:
                self.alpha.zero_()
            for g in (self.gamma, self.gamma_attn):
                if g is not None:
                    g.fill_(1.0)
            if self.rank > 0:
                for p in _PROJ:
                    A, B = getattr(self, f"A_{p}"), getattr(self, f"B_{p}")
                    bound = 1.0 / math.sqrt(A.shape[-1])  # Kaiming-uniform (a=sqrt5) bound
                    A.copy_(torch.empty_like(A).uniform_(-bound, bound, generator=generator))
                    B.zero_()

    def lora(self, name, j, x):
        """Unmerged low-rank term B_j A_j x for projection `name`."""
        A, B = getattr(self, f"A_{name}")[j], getattr(self, f"B_{name}")[j]
        return (x @ A.t().to(x.dtype)) @ B.t().to(x.dtype)


class WidenFFN(nn.Module):
    """C3 control: `w` extra untied SwiGLU hidden units added to a layer's FFN (== a d_ff+w FFN).
    gate/up rows random (std matched to the layer's own gate_proj), down columns zero => exact identity at init."""

    def __init__(self, d, w, act_fn):
        super().__init__()
        self.gate = nn.Linear(d, w, bias=False)
        self.up = nn.Linear(d, w, bias=False)
        self.down = nn.Linear(w, d, bias=False)
        self.act_fn = act_fn

    def reset(self, generator=None, ref_std=0.02):
        with torch.no_grad():
            for lin in (self.gate, self.up):
                lin.weight.copy_(torch.randn(lin.weight.shape, generator=generator) * ref_std)
            self.down.weight.zero_()

    def forward(self, x):
        return self.down(self.act_fn(self.gate(x)) * self.up(x))


class LoopedGraniteDecoderLayer(GraniteDecoderLayer):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        lc = config.loop_cfg
        assert lc.scope in ("layer_ffn", "layer_block", "stack"), lc.scope
        # stack scope loops the whole stack from LoopedGraniteModel, never layer by layer
        self.looped = (lc.mechanism in ("gated_loop", "lora_loop") and lc.scope != "stack"
                       and layer_idx in lc.layer_set(config.num_hidden_layers) and lc.T > 1)
        self.ghost_eps = lc.ghost_eps
        self.scope = lc.scope
        self.n_layers = config.num_hidden_layers
        self.layer_index = layer_idx
        self.rec = None  # set to a dict by the trainer on logging steps -> per-pass norm statistics
        if self.looped:
            rank = lc.lora_rank if lc.mechanism == "lora_loop" else 0
            self.loop = LoopFFN(config, rank)
        self.widen = lc.mechanism == "widen" and lc.widen_by > 0
        if self.widen:
            self.loop = WidenFFN(config.hidden_size, lc.widen_by, self.mlp.act_fn)
        elif lc.scope == "stack" and lc.T > 1 and lc.mechanism == "lora_loop":
            self.loop = LoopFFN(config, lc.lora_rank, gates=False)  # per-pass LoRA only

    def _ffn_iter(self, x, j):
        """FFN for iteration t=j+2: tied weights (+ unmerged LoRA if rank>0)."""
        m, lp = self.mlp, self.loop
        g, u = m.gate_proj(x), m.up_proj(x)
        rec = self.rec is not None and lp.rank > 0
        if lp.rank > 0:
            lg, lu = lp.lora("gate", j, x), lp.lora("up", j, x)
            g, u = g + lg, u + lu
        hid = m.act_fn(g) * u
        y = m.down_proj(hid)
        if lp.rank > 0:
            ld = lp.lora("down", j, hid)
            if rec:  # ||LoRA out|| / ||base out|| for gate, up, down (token-mean norms, detached)
                with torch.no_grad():
                    nr = lambda a, b: (a.float().norm(dim=-1).mean() / b.float().norm(dim=-1).mean().clamp_min(1e-12)).item()
                    self.rec.setdefault("lora_ratio", []).append(
                        (j + 2, nr(lg, g - lg), nr(lu, u - lu), nr(ld, y)))
            y = y + ld
        return y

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

    def _eps(self):
        return self.ghost_eps if (self.training or torch.is_grad_enabled()) else 0.0

    def _rec_h(self, t, h):
        if self.rec is not None:
            with torch.no_grad():
                self.rec.setdefault("h_norm", {})[t] = h.float().norm(dim=-1).mean().item()

    def _stack_pass(self, hidden_states, t, attention_mask, position_ids, past_key_values, use_cache,
                    position_embeddings, **kwargs):
        """Stack scope, pass t>=2: the stock layer on the pass input, own KV slot, per-pass LoRA if present."""
        m = self.residual_multiplier
        residual = hidden_states
        a = self._attn_branch(self.input_layernorm(hidden_states), self.layer_index + self.n_layers * (t - 1),
                              attention_mask, position_ids, past_key_values, use_cache, position_embeddings, **kwargs)
        hidden_states = residual + a * m
        residual = hidden_states
        x = self.post_attention_layernorm(hidden_states)
        y = self._ffn_iter(x, t - 2) if hasattr(self, "loop") else self.mlp(x)
        return residual + y * m

    def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_values=None,
                use_cache=False, position_embeddings=None, stack_pass=1, **kwargs):
        if stack_pass > 1:
            return self._stack_pass(hidden_states, stack_pass, attention_mask, position_ids, past_key_values,
                                    use_cache, position_embeddings, **kwargs)
        # iteration 1: exactly the stock layer (original modules, original op order)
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
        if self.widen:
            hidden_states = hidden_states + self.loop(x)
        hidden_states = residual + hidden_states * self.residual_multiplier
        self._rec_h(1, hidden_states)

        if not self.looped:
            return hidden_states
        lp = self.loop
        m = self.residual_multiplier
        for j in range(lp.alpha.shape[0]):  # pass t = j + 2
            if self.scope == "layer_ffn":
                # h <- h + 0.22 * alpha_t * FFN_t(gamma_t * RMSNorm(h))
                x = self.post_attention_layernorm(hidden_states)
                if lp.gamma is not None:
                    x = x * lp.gamma[j].to(x.dtype)
                y = self._ffn_iter(x, j)
                y = gated(lp.alpha[j].to(y.dtype), y, self._eps())
                hidden_states = hidden_states + y * m  # 0.22 on every added branch
                self._rec_h(j + 2, hidden_states)
            else:  # layer_block: h <- h + alpha_t * (Block_t(h) - h);  Block_t = layer with its own norms/KV slot
                h0 = hidden_states
                x = self.input_layernorm(h0)
                if lp.gamma_attn is not None:
                    x = x * lp.gamma_attn[j].to(x.dtype)
                slot = self.layer_index + self.n_layers * (j + 1)
                a = self._attn_branch(x, slot, attention_mask, position_ids, past_key_values, use_cache,
                                      position_embeddings, **kwargs)
                h1 = h0 + a * m
                x = self.post_attention_layernorm(h1)
                if lp.gamma is not None:
                    x = x * lp.gamma[j].to(x.dtype)
                h2 = h1 + self._ffn_iter(x, j) * m
                hidden_states = h0 + gated(lp.alpha[j].to(h2.dtype), h2 - h0, self._eps())
                self._rec_h(j + 2, hidden_states)
        return hidden_states


class StackLoop(nn.Module):
    """Stack-scope parameters: Bridge (d x d, init I), frozen bridge-norm weight, one beta_t per pass t>=2."""

    NORM_INIT = 0.245  # RMS of embedding_multiplier*embed_tokens(real FineWeb-Edu text) on distill_1B (0.2446)

    def __init__(self, config):
        super().__init__()
        d, n = config.hidden_size, config.loop_cfg.T - 1
        self.norm = GraniteRMSNorm(d, eps=config.rms_norm_eps)
        self.norm.weight.requires_grad_(False)
        self.bridge = nn.Linear(d, d, bias=False)
        self.beta = nn.Parameter(torch.zeros(n))

    def reset(self, generator=None):
        with torch.no_grad():
            self.norm.weight.fill_(self.NORM_INIT)
            self.bridge.weight.copy_(torch.eye(self.bridge.weight.shape[0]))
            self.beta.zero_()


class LoopedGraniteModel(GraniteModel):
    def __init__(self, config):
        super().__init__(config)
        lc = config.loop_cfg
        self.is_stack = lc.mechanism in ("gated_loop", "lora_loop") and lc.scope == "stack" and lc.T > 1
        # core_loop: plain repetition of layers [core_start, core_end]; T=1 (or T_override=1) is the stock forward
        self.is_core = lc.mechanism == "core_loop" and lc.T > 1
        if lc.mechanism == "core_loop":
            lc.core_range(config.num_hidden_layers)
        self.T_override = None  # diagnostics only: run the core_loop model with another T (no new params exist)
        if self.is_stack and lc.layers != "all":
            raise ValueError("scope=stack loops the whole stack; use layers='all'")
        self.layers = nn.ModuleList(
            [LoopedGraniteDecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        if self.is_stack:
            self.loop = StackLoop(config)
        self.ghost_eps = lc.ghost_eps
        self.rec = None  # trainer sets a dict on logging steps (stack: per-pass ||h_t||)
        self.post_init()

    def _extend_cache(self, past_key_values):
        # fresh-KV passes (layer_block / stack) need extra cache slots: slot(l, t) = l + L*(t-1).
        # DynamicCache(config=...) only has L layers and does not grow, so extend it in place.
        while len(past_key_values.layers) < self.config.num_hidden_layers * self.config.loop_cfg.T:
            past_key_values.layers.append(DynamicLayer())

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, use_cache=None, **kwargs):
        lc = self.config.loop_cfg
        if use_cache is None:
            use_cache = self.config.use_cache
        core = lc.mechanism == "core_loop" and max(lc.T, self.T_override or 1) > 1
        if use_cache and (core or (lc.mechanism in ("gated_loop", "lora_loop")
                                   and lc.scope in ("layer_block", "stack") and lc.T > 1)):
            if past_key_values is None:
                past_key_values = DynamicCache(config=self.config)
            self._extend_cache(past_key_values)
        if self.is_core and (self.T_override or lc.T) > 1:
            return self._core_forward(input_ids, attention_mask, position_ids, past_key_values, inputs_embeds,
                                      use_cache, **kwargs)
        if not self.is_stack:
            return super().forward(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                                   past_key_values=past_key_values, inputs_embeds=inputs_embeds,
                                   use_cache=use_cache, **kwargs)
        return self._stack_forward(input_ids, attention_mask, position_ids, past_key_values, inputs_embeds,
                                   use_cache, **kwargs)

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
        T = self.T_override or lc.T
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
                                  position_embeddings=position_embeddings, stack_pass=t, **kwargs)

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

    def _stack_forward(self, input_ids, attention_mask, position_ids, past_key_values, inputs_embeds, use_cache,
                       **kwargs):
        """e = embed*mult; h_1 = Stack(e); u_t = e + beta_t*Bridge(RMSNorm(h_{t-1})); h_t = Stack_t(u_t)."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        for k in ("output_hidden_states", "output_attentions", "return_dict"):
            if kwargs.pop(k, None) is True and k != "return_dict":
                raise NotImplementedError(f"scope=stack does not support {k}")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        e = inputs_embeds * self.embedding_multiplier
        if position_ids is None:
            past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = (torch.arange(e.shape[1], device=e.device) + past_seen).unsqueeze(0)
        causal_mask = create_causal_mask(config=self.config, inputs_embeds=e, attention_mask=attention_mask,
                                         past_key_values=past_key_values, position_ids=position_ids)
        position_embeddings = self.rotary_emb(e, position_ids=position_ids)
        eps = self.ghost_eps if (self.training or torch.is_grad_enabled()) else 0.0
        h, h1_norm = e, None
        for t in range(1, self.config.loop_cfg.T + 1):
            if t > 1:
                f = self.loop.bridge(self.loop.norm(h))
                h = e + gated(self.loop.beta[t - 2].to(f.dtype), f, eps)  # beta=0 -> exactly e
            for layer in self.layers:
                h = layer(h, attention_mask=causal_mask, position_ids=position_ids,
                          past_key_values=past_key_values, use_cache=use_cache,
                          position_embeddings=position_embeddings, stack_pass=t, **kwargs)
            if self.rec is not None:
                with torch.no_grad():
                    self.rec.setdefault("h_norm", {})[t] = h.float().norm(dim=-1).mean().item()
        return BaseModelOutputWithPast(last_hidden_state=self.norm(h), past_key_values=past_key_values)


class LoopedGraniteForCausalLM(GraniteForCausalLM):
    config_class = LoopedGraniteConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = LoopedGraniteModel(config)
        self.post_init()

    def loop_parameters(self):
        return {n: p for n, p in self.named_parameters() if ".loop." in n}

    def reset_loop_parameters(self):
        g = torch.Generator().manual_seed(self.config.loop_cfg.init_seed)
        if self.model.is_stack:
            self.model.loop.reset(g)
        for layer in self.model.layers:
            if getattr(layer, "widen", False):
                layer.loop.reset(g, ref_std=layer.mlp.gate_proj.weight.float().std().item())
            elif getattr(layer, "loop", None) is not None:
                layer.loop.reset(g)
