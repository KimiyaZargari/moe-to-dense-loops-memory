#!/usr/bin/env python
"""Build the dense starting point of one run from a saved selection file (Phase 1 output) and save it as a bf16 HF dir.

  python -m experiments.selection_sweep.build_student --selection results/selection_sweep/selections/full/do-acp.json --out DIR

Same conversion as Phase 1 (compress.convert.convert + fp32 rotary buffer); selection.json is copied into DIR, which
compress/distill.py carries over to the final model.
"""
import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.selection_sweep.phase1 import build_dense


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--selection", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--teacher", default="ibm-granite/granite-3.1-1b-a400m-base")
    args = a.parse_args()
    sel = json.load(open(args.selection))
    k = len(sel["selection"][0])
    assert k == sel["k"] and all(len(set(l)) == k for l in sel["selection"])
    moe = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=torch.bfloat16)
    assert len(sel["selection"]) == moe.config.num_hidden_layers
    dense = build_dense(moe, sel["selection"], k)
    os.makedirs(args.out, exist_ok=True)
    dense.save_pretrained(args.out)
    AutoTokenizer.from_pretrained(args.teacher).save_pretrained(args.out)
    json.dump(sel, open(os.path.join(args.out, "selection.json"), "w"))
    print(f"built {args.out}: {sum(p.numel() for p in dense.parameters()) / 1e6:.1f}M params, k={k}, method {sel['method']}")


if __name__ == "__main__":
    main()
