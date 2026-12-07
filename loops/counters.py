"""Parameter / FLOP / KV counters from the hand formulas (checked against the model in tests).

Scopes (see loops/config.py): layer_ffn, layer_block, stack.  K = number of looped layers (ignored for stack,
which loops all L).  FLOPs are forward FLOPs/token (training ~3x); the attention-score term is 2*S*d per
attention pass per layer (causal, average over a context of S tokens).
"""


def dims(cfg):
    d, f = cfg.hidden_size, cfg.intermediate_size
    hd = cfg.hidden_size // cfg.num_attention_heads
    return d, f, cfg.num_key_value_heads * hd, cfg.num_hidden_layers, cfg.vocab_size


def p_attn(cfg):
    d, _, dkv, _, _ = dims(cfg)
    return 2 * d * d + 2 * d * dkv


def p_ffn(cfg):
    d, f, *_ = dims(cfg)
    return 3 * d * f


def base_params(cfg):
    d, f, dkv, L, V = dims(cfg)
    return L * (p_attn(cfg) + p_ffn(cfg) + 2 * d) + d + V * d  # + 2 layernorms/layer, final norm, tied emb


def lora_params(cfg, T, r, n_layers):
    """(T-1) * n_layers * 3r(d+d_ff): gate/up/down adapters on every pass t>=2 (FFN only)."""
    d, f, *_ = dims(cfg)
    return (T - 1) * n_layers * 3 * r * (d + f)


def loop_params(cfg, K, mechanism, T, r=0, norm_per_iter=True, scope="layer_ffn", widen=0):
    """New parameters.
    layer_ffn : K*(T-1)*(1 alpha + d gamma)
    layer_block: K*(T-1)*(1 alpha + 2d gammas)
    stack     : Bridge d*d + bridge-norm d + (T-1) betas   (no per-layer gates; LoRA is added on top)
    lora_loop adds lora_params over the looped layers (all L for stack)."""
    d, f, dkv, L, V = dims(cfg)
    if mechanism == "widen":
        return 3 * d * widen * L
    if scope == "stack":
        n = d * d + d + (T - 1)
        n_lora_layers = L
    else:
        n = K * (T - 1) * (1 + (d * (2 if scope == "layer_block" else 1) if norm_per_iter else 0))
        n_lora_layers = K
    if mechanism == "lora_loop":
        n += lora_params(cfg, T, r, n_lora_layers)
    return n


def fwd_flops_per_token(cfg, K=0, T=1, r=0, mechanism="none", scope="layer_ffn", S=1024, widen=0):
    """Total forward FLOPs/token: 2*(matmul params incl. tied LM head) + attention scores (2*S*d per layer)."""
    d, f, dkv, L, V = dims(cfg)
    base = 2 * (L * (p_attn(cfg) + p_ffn(cfg)) + V * d) + L * 2 * S * d
    if mechanism in ("none", "widen"):
        return base + cfg.num_hidden_layers * 2 * 3 * d * widen
    return base + extra_flops_per_token(cfg, K, T, r, mechanism, scope, S)


def extra_flops_per_token(cfg, K, T, r=0, mechanism="gated_loop", scope="layer_ffn", S=1024):
    """Added forward FLOPs/token of the loop (T-1 extra passes)."""
    d, f, dkv, L, V = dims(cfg)
    lora = 2 * 3 * r * (d + f) if mechanism == "lora_loop" else 0
    if scope == "layer_ffn":
        return K * (T - 1) * (2 * p_ffn(cfg) + lora)
    if scope == "layer_block":
        return K * (T - 1) * (2 * p_attn(cfg) + 2 * S * d + 2 * p_ffn(cfg) + lora)
    # stack: every layer again + bridge matmul (d*d)
    return (T - 1) * (L * (2 * p_attn(cfg) + 2 * S * d + 2 * p_ffn(cfg) + lora) + 2 * d * d)


def matched_k(cfg, flops, S=1024, block=512):
    """FLOP-matched dense width in 512-wide expert blocks: k such that an unlooped student with
    d_ff = k*block has `flops` forward FLOPs/token (real-valued)."""
    d, f, dkv, L, V = dims(cfg)
    non_ffn = 2 * (L * p_attn(cfg) + V * d) + L * 2 * S * d
    return (flops - non_ffn) / (2 * 3 * d * block * L)


def widen_for_params(cfg, extra_params, tied_gamma=0):
    """Hidden units to add to EVERY layer's FFN (3*d params per unit) to match `extra_params` new parameters."""
    d, f, dkv, L, V = dims(cfg)
    return round(extra_params / (3 * d * L))


def kv_bytes_per_token(cfg, bytes_per=2, mult=1):
    """Baseline KV bytes/token = L*2*d_kv*bytes; `mult` = fresh-KV multiplier on looped layers (see kv_mult)."""
    d, f, dkv, L, V = dims(cfg)
    return L * 2 * dkv * bytes_per * mult


def kv_mult(cfg, K, T, scope):
    """KV-cache multiplier vs the student for fresh-KV scopes (layer_ffn re-uses attention once -> x1)."""
    L = cfg.num_hidden_layers
    if scope == "layer_ffn":
        return 1.0
    n = L if scope == "stack" else K
    return (L - n + n * T) / L


def core_loop_fwd_flops(cfg, T, core_start, core_end, S=1024):
    """Forward FLOPs/token of the plain core loop: the stock student plus (T-1) extra passes over layers
    [core_start, core_end] (same matmul + attention-score FLOPs as a stock layer; embeddings/LM head once)."""
    d, f, dkv, L, V = dims(cfg)
    per_layer = 2 * (p_attn(cfg) + p_ffn(cfg)) + 2 * S * d
    k = core_end - core_start + 1
    return 2 * V * d + L * per_layer + (T - 1) * k * per_layer


def core_loop_flop_ratio(cfg, T, core_start, core_end, S=1024):
    """Looped / stock forward FLOPs per token."""
    return core_loop_fwd_flops(cfg, T, core_start, core_end, S) / core_loop_fwd_flops(cfg, 1, core_start, core_end, S)
