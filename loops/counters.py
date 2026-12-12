"""FLOP counter of the core loop from the hand formula (checked against the model in tests/test_core_loop.py).

FLOPs are forward FLOPs/token (training ~3x); the attention-score term is 2*S*d per attention pass per layer
(causal, average over a context of S tokens).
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
