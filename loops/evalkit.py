"""Teacher-KL / NLL evaluation on a fixed token set, with per-sequence outputs (for paired bootstrap).

Sets are dicts {"ids": [N,S] int tokens, "mask": optional [N,S] bool marking the positions that are SCORED
(e.g. GSM8K gold-solution tokens; padding and the question are False), "meta": {...}}.  Without a mask every
next-token position is scored.  Per sequence we keep sums and token counts so both the equal-weight-per-sequence
mean and the token-weighted mean are available.
"""
import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def seq_losses(s_logits, t_logits, labels, mask=None, chunk=256):
    """Per-sequence SUM of KL(teacher||student) and of NLL over scored positions, plus the token count.

    s_logits, t_logits: [B, S, V]; labels: [B, S] (aligned with the logits); mask: [B, S] bool or None.
    Returns (kl_sum[B], nll_sum[B], n_tok[B]) as float64 numpy arrays.
    """
    B, S, _ = s_logits.shape
    kl = torch.zeros(B, dtype=torch.float64, device=s_logits.device)
    nll = torch.zeros_like(kl)
    for a in range(0, S, chunk):
        s_lp = F.log_softmax(s_logits[:, a:a + chunk].float(), dim=-1)
        t_lp = F.log_softmax(t_logits[:, a:a + chunk].float(), dim=-1)
        k = (t_lp.exp() * (t_lp - s_lp)).sum(-1)
        n = -s_lp.gather(-1, labels[:, a:a + chunk, None]).squeeze(-1)
        if mask is not None:
            m = mask[:, a:a + chunk].to(k.dtype)
            k, n = k * m, n * m
        kl += k.sum(1).double()
        nll += n.sum(1).double()
    cnt = (mask.sum(1) if mask is not None else torch.full((B,), S)).double().cpu().numpy()
    return kl.cpu().numpy(), nll.cpu().numpy(), cnt


@torch.no_grad()
def heldout_eval(student, teacher, ids, device, batch_size=2, mask=None, progress=True):
    """ids: LongTensor [N, S]; mask: optional bool [N, S] over the TARGET positions (index = position of the label).
    Student runs in its own dtype (fp32 for checkpoints), teacher as loaded (bf16)."""
    student.eval()
    N = ids.shape[0]
    kl, nll, cnt = np.zeros(N), np.zeros(N), np.zeros(N)
    for a in range(0, N, batch_size):
        x = ids[a:a + batch_size].to(device)
        m = mask[a:a + batch_size, 1:].to(device) if mask is not None else None
        s = student(input_ids=x).logits[:, :-1]
        t = teacher(input_ids=x).logits[:, :-1]
        sl = slice(a, a + len(x))
        kl[sl], nll[sl], cnt[sl] = seq_losses(s, t, x[:, 1:], m)
        if progress and (a // batch_size) % 100 == 0:
            print(f"  eval {a}/{N}", flush=True)
    return summarize(kl, nll, cnt)


def summarize(kl_sum, nll_sum, cnt):
    kl_seq, nll_seq = kl_sum / cnt, nll_sum / cnt  # per-sequence means (the paired-bootstrap unit)
    return {"kl_seq": kl_seq, "nll_seq": nll_seq, "kl_sum": kl_sum, "nll_sum": nll_sum, "n_tok": cnt,
            "kl": float(kl_sum.sum() / cnt.sum()), "nll": float(nll_sum.sum() / cnt.sum()),
            "ppl": float(np.exp(nll_sum.sum() / cnt.sum())), "kl_seqmean": float(kl_seq.mean()),
            "nll_seqmean": float(nll_seq.mean())}


def paired_bootstrap(a, b, reps=10_000, seed=0):
    """Paired (same-sequence) bootstrap of mean(a) - mean(b). Returns (delta, se, lo95, hi95)."""
    a, b = np.asarray(a), np.asarray(b)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(reps, len(d)))
    means = d[idx].mean(1)
    return float(d.mean()), float(means.std()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
