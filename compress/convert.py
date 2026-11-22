"""Dense-config derivation and MoE -> dense weight conversion."""
import torch
from transformers import GraniteConfig, GraniteForCausalLM

# GraniteMoe config fields that must not be passed to the dense GraniteConfig.
MOE_KEYS = {
    "num_local_experts", "num_experts_per_tok", "output_router_logits",
    "router_aux_loss_coef", "model_type", "architectures",
}


def dense_config(moe_cfg, k):
    """Derive a dense GraniteConfig from the MoE config.

    Drops MoE-only fields and sets the FFN width to k * (per-expert width), since
    the k selected experts are concatenated into a single MLP.
    """
    d = {key: v for key, v in moe_cfg.to_dict().items() if key not in MOE_KEYS}
    d["intermediate_size"] = k * moe_cfg.intermediate_size
    d["mlp_bias"] = False
    return GraniteConfig(**d)


@torch.no_grad()
def convert(moe, selection, k):
    """Build the dense student from the teacher and per-layer expert selection.

    Args:
        moe: the loaded GraniteMoeForCausalLM teacher.
        selection: per-layer lists of expert indices (from ``select_experts``).
        k: experts per layer; sets the dense intermediate size and the 1/k scale.

    Returns:
        (dense GraniteForCausalLM, number of non-MLP tensors copied from the teacher).
    """
    cfg = dense_config(moe.config, k)
    dense = GraniteForCausalLM(cfg).to(dtype=next(moe.parameters()).dtype)
    I = moe.config.intermediate_size
    alpha = 1.0 / k  # uniform down-projection scaling (paper's default)

    # non-MoE parameters (embeddings, attention, norms, lm_head): copy by name.
    # Dense MLP weights (".mlp.") are filled per layer below.
    moe_sd = moe.state_dict()
    dense_sd = dense.state_dict()
    copied = 0
    for name in dense_sd:
        if ".mlp." in name:
            continue
        dense_sd[name].copy_(moe_sd[name])
        copied += 1

    for l, experts in enumerate(selection):
        ex = moe.model.layers[l].block_sparse_moe.experts
        # gate_up_proj[e] is [2I, H]: rows [:I] are gate, rows [I:] are up.
        gate = torch.cat([ex.gate_up_proj[e, :I] for e in experts], dim=0)  # [kI, H]
        up = torch.cat([ex.gate_up_proj[e, I:] for e in experts], dim=0)  # [kI, H]
        down = torch.cat([ex.down_proj[e] * alpha for e in experts], dim=1)  # [H, kI]
        mlp = dense.model.layers[l].mlp
        mlp.gate_proj.weight.copy_(gate)
        mlp.up_proj.weight.copy_(up)
        mlp.down_proj.weight.copy_(down)
    dense.tie_weights()
    return dense, copied


@torch.no_grad()
def check_layer(moe, dense, selection, layer=0):
    """Sanity check: dense MLP must equal the uniform-weight (1/k) sum of the chosen experts.

    Feeds random inputs through the dense MLP of ``layer`` and through the selected
    teacher experts (averaged), and prints/returns the max absolute difference.
    Expect ~0 up to dtype rounding; a large value indicates a conversion bug.
    """
    x = torch.randn(16, moe.config.hidden_size, dtype=next(moe.parameters()).dtype)
    ex = moe.model.layers[layer].block_sparse_moe.experts
    I = moe.config.intermediate_size
    ref = 0
    for e in selection[layer]:
        g, u = torch.nn.functional.linear(x, ex.gate_up_proj[e]).chunk(2, dim=-1)
        ref = ref + torch.nn.functional.linear(ex.act_fn(g) * u, ex.down_proj[e]) / len(selection[layer])
    out = dense.model.layers[layer].mlp(x)
    err = (out.float() - ref.float()).abs().max().item()
    print(f"layer {layer} max abs diff dense vs. 1/k expert sum: {err:.3e}")
    return err
