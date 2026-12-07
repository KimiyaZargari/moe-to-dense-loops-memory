"""Tiny random GraniteMoE (CPU): the router patch used by scripts/teacher_routing_diagnostics.py."""
import os, sys
import torch
from transformers import GraniteMoeConfig, GraniteMoeForCausalLM

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from teacher_routing_diagnostics import patch_routers, routers


def tiny():
    torch.manual_seed(0)
    cfg = GraniteMoeConfig(vocab_size=128, hidden_size=64, intermediate_size=32, num_hidden_layers=2, num_attention_heads=4,
                           num_key_value_heads=2, num_local_experts=8, num_experts_per_tok=2, max_position_embeddings=64)
    return GraniteMoeForCausalLM(cfg).eval()


def test_patch():
    ids = torch.randint(0, 128, (2, 12))
    m = tiny()
    base = m(input_ids=ids).logits
    all_kept = torch.ones(2, 8, dtype=torch.bool)
    patch_routers(m, all_kept, uniform=False)           # keeping every expert changes nothing
    assert torch.equal(base, m(input_ids=ids).logits)
    m = tiny()
    kept = torch.zeros(2, 8, dtype=torch.bool)
    kept[:, [1, 3]] = True                                # only 2 kept experts and top_k=2 -> both always selected
    patch_routers(m, kept, uniform=False)
    seen = []
    hooks = [r.register_forward_hook(lambda mod, i, o, l=l: seen.append((l, o[2].unique().tolist()))) for l, r in enumerate(routers(m))]
    out_pruned = m(input_ids=ids).logits
    assert all(set(u) == {1, 3} for _, u in seen), seen
    assert not torch.equal(out_pruned, base)
    for h in hooks:
        h.remove()
    m2 = tiny(); patch_routers(m2, kept, uniform=True)
    out_unif = m2(input_ids=ids).logits
    assert not torch.equal(out_unif, out_pruned) and torch.isfinite(out_unif).all()


if __name__ == "__main__":
    test_patch(); print("ok test_patch")
