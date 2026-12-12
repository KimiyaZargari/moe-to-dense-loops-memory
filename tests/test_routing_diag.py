"""Tiny random GraniteMoE (CPU): the router patch used by scripts/teacher_routing_diagnostics.py.
Run:  PYTHONPATH=scripts .venv/bin/python tests/test_routing_diag.py   (pytest-compatible too)"""
import torch
from transformers import GraniteMoeConfig, GraniteMoeForCausalLM

from compress.convert import convert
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


def test_all_kept():
    ids = torch.randint(0, 128, (2, 12))
    kept = torch.zeros(2, 8, dtype=torch.bool)
    kept[:, [1, 3]] = True                                # as many kept as top_k -> all_kept == uniform, bit-equal
    a, b = tiny(), tiny()
    patch_routers(a, kept, uniform=True)
    patch_routers(b, kept, uniform=True, all_kept=True)
    assert torch.equal(a(input_ids=ids).logits, b(input_ids=ids).logits)
    selection = [[1, 3, 4, 6], [0, 2, 5, 7]]              # more kept than top_k: must equal the dense 4-expert model
    kept = torch.zeros(2, 8, dtype=torch.bool)
    for l, e in enumerate(selection):
        kept[l, e] = True
    dense = convert(tiny(), selection, 4)[0].eval()
    m = tiny(); patch_routers(m, kept, uniform=True, all_kept=True)
    seen = []
    for l, r in enumerate(routers(m)):
        r.register_forward_hook(lambda mod, i, o, l=l: seen.append((l, o[1], o[2])))
    out = m(input_ids=ids).logits
    for l, w, idx in seen:
        assert idx.shape[1] == 4 and torch.equal(idx.sort(-1).values, torch.tensor(selection[l]).expand_as(idx))
        assert torch.equal(w, torch.full_like(w, 0.25))
    torch.testing.assert_close(out, dense(input_ids=ids).logits, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    test_patch(); print("ok test_patch")
    test_all_kept(); print("ok test_all_kept")
