"""Scoring methods and selection from the cached sums (stats.py). No model, no calibration.

Paper-faithful methods (Kim et al., Sec 3.2, App B/C; formulas checked against the authors' released code
github.com/krafton-ai/moe-to-dense, modules/expert_importance.py and modules/gram_logdet.py):
  sf      (1/N) sum_t 1[e in S(t)]
  pp      (1/N) sum_t p(e|t)                     p = softmax over ALL E router logits
  ps      (1/N) sum_{t: e in S(t)} p(e|t)        (= sf * cp)
  cp      mean of p(e|t) over the tokens where e in S(t)
  acp     cp * sqrt(E_t ||f_e(t)||^2)            E_t over ALL calibration tokens (= sqrt(G_ee)); the released code uses G_ee
  do-cp   greedy log det(K_S + lam I), K_ij = sqrt(I_i I_j) G_ij, I = cp,  lam = (1/(K E)) sum_e K_ee   (Alg. 2, Schur complement)
  do-acp  the same with I = acp
Reference versions of the existing repo code (compress/selection.py), same calibration pass, kept separate:
  repo-cp     mean of Granite's top-k-renormalised weights (softmax over the top-k logits only)
  repo-acp    repo-cp * sqrt(E ||f||^2 over the ROUTED tokens only)
  repo-do-cp / repo-do-acp   d_optimal_select with its fixed ridge reg = 1e-3 after normalising K to mean diagonal 1
                             (the paper's lam is 1/K = 0.125 in those units)
"""
import random

import numpy as np
import torch

from compress.selection import select_experts


def derive(raw):
    """Per-layer score tensors [L, E] and Gram [L, E, E] (float64) from the cached sums."""
    N = raw["n_tokens"].item()
    cnt = raw["count"].clamp(min=1)
    G = raw["gram_sum"] / N
    cp = raw["p_sel_sum"] / cnt
    return {
        "N": N,
        "sf": raw["count"] / N,
        "pp": raw["p_all_sum"] / N,
        "ps": raw["p_sel_sum"] / N,
        "cp": cp,
        "acp": cp * (raw["sq_all_sum"] / N).sqrt(),
        "gram": G,
        # repo-format stats (compress/calibrate_experts.py result()), consumed by compress.selection.select_experts
        "repo_stats": {"cp": (raw["cp_sum"] / cnt).float(), "rms": (raw["sq_sum"] / cnt).sqrt().float(),
                       "freq": (raw["count"] / N).float(), "gram": G.float()},
    }


def do_greedy(importance, gram, K, lam=None):
    """Algorithm 2: greedy log det(K_S + lam I) by Schur-complement gains. lam = (1/(K*E)) sum_e K_ee by default."""
    I = importance.double().clamp(min=0)
    s = I.sqrt()
    Km = s[:, None] * gram.double() * s[None, :]
    Km = (Km + Km.T) / 2
    E = Km.shape[0]
    lam = Km.diagonal().sum().item() / (K * E) if lam is None else lam
    d = Km.diagonal().numpy()
    S = []
    for _ in range(K):
        if not S:
            gain = np.log(d + lam)
        else:
            A_inv = torch.linalg.inv(Km[S][:, S] + lam * torch.eye(len(S), dtype=Km.dtype))
            KeS = Km[:, S]
            sigma = d + lam - torch.einsum("es,st,et->e", KeS, A_inv, KeS).numpy()
            gain = np.log(np.maximum(sigma, 1e-300))
        gain[S] = -np.inf
        S.append(int(np.argmax(gain)))  # first maximum on ties
    return S


def random_selection(n_layers, E, K, seed):
    rng = random.Random(seed)
    return [rng.sample(range(E), K) for _ in range(n_layers)]


PAPER = ["sf", "pp", "ps", "cp", "acp", "do-cp", "do-acp"]
REPO = ["repo-cp", "repo-acp", "repo-do-cp", "repo-do-acp"]


def select(d, method, K, seed=0):
    """List (per layer) of K expert indices for `method` (see module docstring)."""
    L, E = d["sf"].shape
    if method.startswith("random"):
        return random_selection(L, E, K, seed)
    if method in ("sf", "pp", "ps", "cp", "acp"):
        return [d[method][l].topk(K).indices.tolist() for l in range(L)]
    if method in ("do-cp", "do-acp"):
        base = d["cp" if method == "do-cp" else "acp"]
        return [do_greedy(base[l], d["gram"][l], K) for l in range(L)]
    if method in REPO:
        return select_experts(d["repo_stats"], K, method[len("repo-"):], 1e-3)
    raise ValueError(method)


def jaccard_matrix(sels):
    """{name: selection} -> (names, mean over layers of |A & B| / |A | B|)."""
    names = list(sels)
    L = len(next(iter(sels.values())))
    M = np.zeros((len(names), len(names)))
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            M[i, j] = np.mean([len(set(sels[a][l]) & set(sels[b][l])) / len(set(sels[a][l]) | set(sels[b][l])) for l in range(L)])
    return names, M
