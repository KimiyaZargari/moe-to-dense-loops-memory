"""CPU tests of experiments/selection_sweep on a tiny random GraniteMoe model.
Run:  PYTHONPATH=. .venv/bin/python tests/test_selection_sweep.py   (pytest-compatible too)"""
import itertools

import numpy as np
import torch
from transformers import GraniteMoeConfig, GraniteMoeForCausalLM

from compress.calibrate_experts import Collector
from compress.convert import convert
from compress.selection import d_optimal_select
from experiments.selection_sweep import scores as S
from experiments.selection_sweep import stats as ST

E, TOPK, H, I, L = 8, 2, 16, 8, 2


def tiny(seed=0):
    torch.manual_seed(seed)
    cfg = GraniteMoeConfig(vocab_size=64, hidden_size=H, intermediate_size=I, num_hidden_layers=L, num_attention_heads=2,
                           num_key_value_heads=2, num_local_experts=E, num_experts_per_tok=TOPK, max_position_embeddings=64)
    m = GraniteMoeForCausalLM(cfg).float().eval()
    with torch.no_grad():  # make every expert / router weight non-trivial
        for p in m.parameters():
            if p.abs().sum() == 0 or not torch.isfinite(p).all():
                p.normal_(0, 0.2)
        for layer in m.model.layers:
            layer.block_sparse_moe.router.weight.normal_(0, 1.0)
    return m


def seqs(n=5, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 64, (int(torch.randint(6, 20, (1,), generator=g)),), generator=g).tolist() for _ in range(n)]


@torch.no_grad()
def brute(model, id_lists):
    """Independent per-token python reference of every cached statistic, from hidden states captured by a hook."""
    xs = [[] for _ in range(L)]
    hs = [layer.block_sparse_moe.register_forward_pre_hook(lambda m, a, l=l: xs[l].append(a[0].reshape(-1, H).detach()))
          for l, layer in enumerate(model.model.layers)]
    with torch.no_grad():
        for ids in id_lists:
            model.model(input_ids=torch.tensor([ids]))
    for h in hs:
        h.remove()
    ref = {k: [] for k in ("count", "p_all_sum", "p_sel_sum", "cp_sum", "sq_sum", "sq_all_sum", "gram_sum")}
    for l in range(L):
        moe = model.model.layers[l].block_sparse_moe
        x = torch.cat(xs[l]).double()
        cnt, pa, ps, cs, sq, sqa = (np.zeros(E) for _ in range(6))
        gram = np.zeros((E, E))
        for t in range(x.shape[0]):
            logit = (moe.router.weight.double() @ x[t])
            p = torch.softmax(logit, 0)
            top = torch.topk(logit, TOPK).indices.tolist()
            w = torch.softmax(logit[top], 0)
            f = []
            for e in range(E):
                gate, up = (moe.experts.gate_up_proj[e].double() @ x[t]).chunk(2)
                f.append(moe.experts.down_proj[e].double() @ (torch.nn.functional.silu(gate) * up))
            f = torch.stack(f)
            gram += (f @ f.T).numpy()
            pa += p.numpy()
            sqa += (f**2).sum(1).numpy()
            for j, e in enumerate(top):
                cnt[e] += 1
                ps[e] += p[e].item()
                cs[e] += w[j].item()
                sq[e] += (f[e] ** 2).sum().item()
        for k, v in zip(ref, (cnt, pa, ps, cs, sq, sqa, gram)):
            ref[k].append(v)
    return {k: torch.tensor(np.stack(v)) for k, v in ref.items()}, sum(len(i) for i in id_lists)


def test_stats_match_bruteforce():
    m, ids = tiny(), seqs()
    raw = ST.calibrate(m, ids, device="cpu", log=lambda *_: None)
    ref, n = brute(m, ids)
    assert raw["n_tokens"].item() == n
    for k, v in ref.items():
        assert torch.allclose(raw[k], v, rtol=2e-4, atol=1e-4), (k, (raw[k] - v).abs().max())


def test_identities_and_repo_compat():
    m, ids = tiny(), seqs()
    raw = ST.calibrate(m, ids, device="cpu", log=lambda *_: None)
    d = S.derive(raw)
    assert torch.allclose(d["sf"].sum(1), torch.full((L,), float(TOPK), dtype=torch.float64))  # top-k slots per token
    assert torch.allclose(d["pp"].sum(1), torch.ones(L, dtype=torch.float64))  # softmax over all E sums to 1
    assert torch.allclose(d["ps"], d["sf"] * d["cp"])  # PS = SF x CP
    assert (d["pp"] >= d["ps"] - 1e-12).all()
    # same pass reproduces the existing collector's cp / rms / freq / gram
    old = [Collector(layer.block_sparse_moe) for layer in m.model.layers]
    hs = [layer.block_sparse_moe.register_forward_pre_hook(c) for layer, c in zip(m.model.layers, old)]
    with torch.no_grad():
        for i in ids:
            m.model(input_ids=torch.tensor([i]))
    for h in hs:
        h.remove()
    for k in ("cp", "rms", "freq", "gram"):
        ref = torch.stack([c.result()[k] for c in old])
        assert torch.allclose(d["repo_stats"][k], ref, rtol=1e-5, atol=1e-6), k
    # the paper's CP differs from the repo's (top-k renormalisation): the paper's is the smaller one
    assert (d["cp"] <= d["repo_stats"]["cp"].double() + 1e-9).all() and not torch.allclose(d["cp"], d["repo_stats"]["cp"].double())


def rand_psd(n=12, r=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    f = torch.randn(n, r, generator=g, dtype=torch.float64)
    return f @ f.T, torch.rand(n, generator=g, dtype=torch.float64) + 0.1


def brute_greedy(K, k, lam):
    S_ = []
    for _ in range(k):
        best = max((e for e in range(K.shape[0]) if e not in S_),
                   key=lambda e: torch.linalg.slogdet(K[S_ + [e]][:, S_ + [e]] + lam * torch.eye(len(S_) + 1, dtype=K.dtype))[1].item())
        S_.append(best)
    return S_


def test_do_greedy_is_logdet_greedy_with_paper_lambda():
    G, imp = rand_psd()
    k = 4
    Km = imp.sqrt()[:, None] * G * imp.sqrt()[None, :]
    lam = Km.diagonal().sum().item() / (k * G.shape[0])  # (1/(K E)) sum_e K_ee
    assert S.do_greedy(imp, G, k) == brute_greedy(Km, k, lam)
    # the existing routine is the same objective iff its ridge is 1/K (it normalises K to mean diagonal 1) ...
    assert S.do_greedy(imp, G, k) == d_optimal_select(imp, G, k, reg=1 / k)
    # ... and a different one at its default 1e-3 (here the sets happen to differ; if not, pick another seed)
    diffs = 0
    for seed in range(20):
        G2, imp2 = rand_psd(seed=seed)
        diffs += S.do_greedy(imp2, G2, k) != d_optimal_select(imp2, G2, k, reg=1e-3)
    assert diffs > 0


def test_do_greedy_properties():
    G, imp = rand_psd()
    sel = S.do_greedy(imp, G, 5)
    assert len(set(sel)) == 5
    dead = imp.clone(); dead[3] = 0.0
    assert 3 not in S.do_greedy(dead, G, 5)  # a zero-importance expert adds log(lam) only, never the best gain
    # diagonal G -> experts independent -> DO equals top-K by I * G_ee
    Gd = torch.diag(torch.rand(12, dtype=torch.float64) + 0.5)
    assert set(S.do_greedy(imp, Gd, 4)) == set((imp * Gd.diagonal()).topk(4).indices.tolist())


def test_select_all_methods_and_random():
    m, ids = tiny(), seqs()
    d = S.derive(ST.calibrate(m, ids, device="cpu", log=lambda *_: None))
    sels = {n: S.select(d, n, 3) for n in S.PAPER + S.REPO}
    for n, s in sels.items():
        assert len(s) == L and all(len(set(x)) == 3 and all(0 <= e < E for e in x) for x in s), n
    assert sels["sf"] == [d["sf"][l].topk(3).indices.tolist() for l in range(L)]
    r0, r0b, r1 = (S.select(d, "random", 3, seed=s) for s in (0, 0, 1))
    assert r0 == r0b and r0 != r1
    names, M = S.jaccard_matrix(sels)
    assert np.allclose(np.diag(M), 1) and np.allclose(M, M.T) and (M >= 0).all() and (M <= 1).all()


def test_convert_roundtrip_uses_selection():
    m, ids = tiny(), seqs()
    d = S.derive(ST.calibrate(m, ids, device="cpu", log=lambda *_: None))
    sel = S.select(d, "do-acp", 2)
    dense, _ = convert(m, sel, 2)
    ex = m.model.layers[0].block_sparse_moe.experts
    assert torch.equal(dense.model.layers[0].mlp.up_proj.weight[:I], ex.gate_up_proj[sel[0][0], I:])




def test_router_probabilities_sum_to_one_per_token():
    m = tiny()
    x = torch.randn(37, H)
    for layer in m.model.layers:
        logits, w, idx = layer.block_sparse_moe.router(x)
        p = torch.softmax(logits.float(), -1)
        assert logits.shape == (37, E) and torch.allclose(p.sum(-1), torch.ones(37), atol=1e-6)
        # Granite's own weights are the softmax over the top-k logits only = p renormalised over the top-k set
        pk = p.gather(1, idx)
        assert torch.allclose(w.float(), pk / pk.sum(-1, keepdim=True), atol=1e-5)
        assert (pk.sum(-1) < 1).all()  # so the paper's p(e|t) is strictly smaller than Granite's weight


def test_paper_definitions_on_tiny_model():
    m, ids = tiny(), seqs()
    raw = ST.calibrate(m, ids, device="cpu", log=lambda *_: None)
    d = S.derive(raw)
    N = d["N"]
    assert torch.allclose(d["acp"], d["cp"] * d["gram"].diagonal(dim1=1, dim2=2).sqrt())  # ACP = CP * sqrt(E_t ||f||^2), all tokens
    assert torch.allclose(d["ps"] * N + (d["pp"] * N - d["ps"] * N), d["pp"] * N)
    assert (d["pp"] >= d["ps"]).all()  # PP adds the mass on tokens where e was not selected
    # PP - PS = mean prob on the tokens where e is NOT selected  ->  CP*SF + that = PP
    assert torch.allclose(d["ps"], d["cp"] * d["sf"])
    # all-token mean square >= routed-only mean square times SF (routed tokens are a subset)
    assert (raw["sq_all_sum"] >= raw["sq_sum"] - 1e-9).all()


def test_do_picks_diverse_under_synthetic_gram():
    E_, K_ = 10, 4
    f = torch.zeros(E_, E_, dtype=torch.float64)
    f[:4, 0] = 1.0  # experts 0-3: the same direction (duplicates), strongest importance
    for e in range(4, E_):
        f[e, e] = 1.0  # experts 4-9: orthogonal directions
    G = f @ f.T
    imp = torch.tensor([1.0, 0.99, 0.98, 0.97] + [0.5] * 6, dtype=torch.float64)
    top = set(imp.topk(K_).indices.tolist())
    do = S.do_greedy(imp, G, K_)
    assert top == {0, 1, 2, 3}  # independent top-K takes all four duplicates
    assert len(set(do) & {0, 1, 2, 3}) == 1 and len(set(do)) == K_  # D-optimal takes one of them and 3 orthogonal ones


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
