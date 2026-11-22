"""Expert scoring and per-layer selection (ACP / CP / SF / D-optimal)."""
import torch


def acp_scores(stats, layer):
    """ACP importance [E] for one layer: conditional probability x output RMS.

    Combines how strongly the router weights an expert when it is picked (cp)
    with how large its output is (rms), approximating its contribution magnitude.
    """
    return stats["cp"][layer] * stats["rms"][layer]


def cp_scores(stats, layer):
    """Conditional-probability importance [E] for one layer."""
    return stats["cp"][layer]


def freq_scores(stats, layer):
    """Selection-frequency importance [E] for one layer."""
    return stats["freq"][layer]


def d_optimal_select(importance, gram, k, reg=1e-3):
    """Greedy maximisation of logdet(K_S + reg*I), K_ij = sqrt(I_i I_j) G_ij.

    The objective is monotone submodular, so greedy has a (1-1/e) guarantee.
    G is normalised by its mean diagonal so `reg` is scale-free.

    Intuition: logdet of a Gram-like matrix grows with the volume spanned by the
    chosen experts' outputs, so it rewards experts that are both important
    (large I) and non-redundant (low correlation in G) with those already chosen.

    Args:
        importance: [E] per-expert importance (e.g. ACP or cp scores).
        gram: [E, E] mean output inner products from calibration.
        k: number of experts to select.
        reg: ridge term keeping each sub-matrix positive definite.

    Returns:
        List of k expert indices, in the order they were picked.
    """
    imp = importance.double().clamp(min=1e-12)  # avoid sqrt(0) for dead experts
    g = gram.double()
    g = g / g.diagonal().mean()
    s = imp.sqrt()
    K = s[:, None] * g * s[None, :]  # K_ij = sqrt(I_i I_j) G_ij
    K = K / K.diagonal().mean()
    chosen = []
    for _ in range(k):
        # Greedy step: add the expert that increases logdet the most.
        best, best_val = None, -float("inf")
        for e in range(K.shape[0]):
            if e in chosen:
                continue
            idx = chosen + [e]
            sub = K[idx][:, idx] + reg * torch.eye(len(idx), dtype=K.dtype)
            val = torch.linalg.slogdet(sub)[1].item()
            if val > best_val:
                best, best_val = e, val
        chosen.append(best)
    return chosen


def select_experts(stats, k, method="do-acp", reg=1e-3):
    """Choose k experts per layer.

    Args:
        stats: dict loaded from calibrate_experts.py output.
        k: experts to keep per layer.
        method: "do-acp" | "do-cp" (greedy D-optimal, see ``d_optimal_select``) or
            "acp" | "cp" | "sf" (plain top-k by the corresponding score).
        reg: ridge term for the D-optimal methods (ignored otherwise).

    Returns:
        List (one entry per layer) of lists of k selected expert indices.
    """
    n_layers = stats["cp"].shape[0]
    sel = []
    for l in range(n_layers):
        if method == "do-acp":
            sel.append(d_optimal_select(acp_scores(stats, l), stats["gram"][l], k, reg))
        elif method == "do-cp":
            sel.append(d_optimal_select(cp_scores(stats, l), stats["gram"][l], k, reg))
        else:
            score = {"acp": acp_scores, "cp": cp_scores, "sf": freq_scores}[method](stats, l)
            sel.append(score.topk(k).indices.tolist())
    return sel
