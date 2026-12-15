"""One calibration pass that caches everything the 7 scoring methods of Kim et al. need (arXiv 2605.28207).

Extends compress.calibrate_experts.Collector (reused: hook, chunking, dense evaluation of all experts, float64 CPU
sums). Additions over the existing collector, per layer and expert:

  p_all_sum   sum over ALL tokens of the softmax over ALL E router logits          -> PP
  p_sel_sum   the same, only where the expert is in the top-k                      -> PS (/N) and CP (/count)
  sq_all_sum  sum over ALL tokens of ||f_e(t)||^2                                  -> paper ACP, = N * G_ee
and, kept unchanged from the existing collector (so the repo's own cp / acp / do-* can be recomputed from the same pass):
  cp_sum      sum of Granite's top-k-renormalised router weights where selected    -> repo "cp"
  sq_sum      sum of ||f_e(t)||^2 where selected                                   -> repo "rms"
  count, gram (gram over all tokens, all experts)

Granite's router softmaxes over the top-k logits only (router returns logits, weights, indices), so the paper's
p(e|t) (softmax over all E experts) is NOT what the existing `cp` stores; it is rebuilt here from the logits.
"""
import os
import sys

import numpy as np
import torch

from compress.calibrate_experts import Collector


class SweepCollector(Collector):
    def __init__(self, moe, chunk=2048):
        super().__init__(moe, chunk)
        z = lambda: torch.zeros(self.E, dtype=torch.float64)
        self.p_all_sum, self.p_sel_sum, self.sq_all_sum = z(), z(), z()

    @torch.no_grad()
    def _update(self, x):
        moe, ex = self.moe, self.moe.experts
        logits, w, idx = moe.router(x)  # logits [T,E] (float32), top-k renormalised weights [T,k], indices [T,k]
        T = x.shape[0]
        gu = torch.einsum("th,eoh->teo", x, ex.gate_up_proj)
        gate, up = gu.chunk(2, dim=-1)
        out = torch.einsum("tei,ehi->teh", ex.act_fn(gate) * up, ex.down_proj).float()  # [T,E,H], every expert
        mask = torch.zeros(T, self.E, device=x.device)
        wfull = torch.zeros(T, self.E, device=x.device)
        mask.scatter_(1, idx, 1.0)
        wfull.scatter_(1, idx, w.float())
        sqnorm = (out**2).sum(-1)
        p = torch.softmax(logits.float(), dim=-1)  # paper's p(e|t): softmax over all E experts

        self.cp_sum += wfull.sum(0).double().cpu()
        self.count += mask.sum(0).double().cpu()
        self.sq_sum += (sqnorm * mask).sum(0).double().cpu()
        a = out.permute(1, 0, 2).reshape(self.E, -1)
        self.gram += (a @ a.T).double().cpu()
        self.p_all_sum += p.sum(0).double().cpu()
        self.p_sel_sum += (p * mask).sum(0).double().cpu()
        self.sq_all_sum += sqnorm.sum(0).double().cpu()
        self.n_tokens += T

    def raw(self):
        return {"count": self.count, "p_all_sum": self.p_all_sum, "p_sel_sum": self.p_sel_sum, "cp_sum": self.cp_sum,
                "sq_sum": self.sq_sum, "sq_all_sum": self.sq_all_sum, "gram_sum": self.gram}


def wikitext103_paragraphs(n, min_chars=100, split="train"):
    """The first n WikiText-103 train rows with len(text.strip()) > min_chars, in dataset order.

    This is what the authors' released code does (scripts/run_gram_logdet_experiment.py, run_cross_model_validation.py,
    run_base_ppl_sweep.py: filter on length > 100, take the first n, tokenise each row alone, truncate at 2048). The
    paper's 85,352 tokens for n = 512 (~167 per sample) match single paragraphs, not packed 2048-token chunks.
    Released code pads every sample to 2048 and passes an attention mask, but the MoE layers still see (and the
    importance hooks still count) the pad positions; here there is no padding, as the paper's token count implies.
    Returns (texts, dataset row indices).
    """
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)
    rows = []
    for i, t in enumerate(ds["text"]):
        if len(t.strip()) > min_chars:
            rows.append(i)
            if len(rows) == n:
                break
    return [ds[i]["text"] for i in rows], rows


@torch.no_grad()
def calibrate(model, id_lists, device="cuda", log=print):
    """Run the unmodified teacher over each token list (batch of 1, no padding) and return the raw sums, stacked [L, ...]."""
    cols = [SweepCollector(layer.block_sparse_moe) for layer in model.model.layers]
    hooks = [layer.block_sparse_moe.register_forward_pre_hook(c) for layer, c in zip(model.model.layers, cols)]
    seen = 0
    for i, ids in enumerate(id_lists):
        model.model(input_ids=torch.tensor([ids], device=device))
        seen += len(ids)
        if (i + 1) % 64 == 0:
            log(f"  {i + 1}/{len(id_lists)} sequences, {seen:,} tokens")
    for h in hooks:
        h.remove()
    assert all(c.n_tokens == seen for c in cols)
    raw = {k: torch.stack([c.raw()[k] for c in cols]) for k in cols[0].raw()}
    raw["n_tokens"] = torch.tensor(seen)
    return raw
