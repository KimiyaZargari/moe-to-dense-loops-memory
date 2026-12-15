#!/usr/bin/env python
"""Calibrate ONCE (paper configuration) and cache every statistic the 7 scoring methods need.

  python -m experiments.selection_sweep.run_calibration [--n 512] [--max-len 2048] [--tokens-cap N]

WikiText-103 train, n paragraphs (> 100 characters, first n in dataset order), each tokenised alone, truncated to max-len, no packing,
no padding, no BOS. The same sequences are used for every method. --tokens-cap keeps the shortest prefix of the sample
whose token count reaches the cap (the paper's 85,352 tokens), for the truncated variant.
"""
import argparse
import json
import os
import platform
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.selection_sweep import stats as ST


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="ibm-granite/granite-3.1-1b-a400m-base")
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--tokens-cap", type=int, default=0)
    p.add_argument("--out", default="results/selection_sweep/calib/wikitext103_n512.pt")
    a = p.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    texts, rows = ST.wikitext103_paragraphs(a.n)
    ids = [tok(t)["input_ids"][: a.max_len] for t in texts]
    if a.tokens_cap:
        keep, tot = 0, 0
        while tot < a.tokens_cap:
            tot += len(ids[keep]); keep += 1
        ids, rows = ids[:keep], rows[:keep]
    lens = [len(i) for i in ids]
    print(f"{len(ids)} sequences, {sum(lens):,} tokens (min {min(lens)}, mean {sum(lens)/len(lens):.0f}, max {max(lens)}, "
          f"truncated: {sum(l == a.max_len for l in lens)})", flush=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
    cfg = model.config
    t0 = time.time()
    raw = ST.calibrate(model, ids, device="cuda", log=lambda s: print(s, flush=True))
    meta = {"model": a.model, "dataset": "Salesforce/wikitext wikitext-103-raw-v1 train", "n_seq": len(ids), "tokens": int(raw["n_tokens"]),
            "max_len": a.max_len, "min_chars": 100, "tokens_cap": a.tokens_cap, "dtype": "bfloat16",
            "num_layers": cfg.num_hidden_layers, "num_experts": cfg.num_local_experts, "top_k": cfg.num_experts_per_tok,
            "expert_intermediate": cfg.intermediate_size, "rows": rows, "seconds": round(time.time() - t0),
            "torch": str(torch.__version__), "transformers": str(transformers.__version__), "python": platform.python_version()}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save({**raw, "meta": meta}, a.out)
    json.dump({k: v for k, v in meta.items() if k != "rows"}, open(a.out + ".meta.json", "w"), indent=1)
    print("saved", a.out, {k: meta[k] for k in ("tokens", "n_seq", "seconds", "num_layers", "num_experts", "top_k", "expert_intermediate")})


if __name__ == "__main__":
    main()
