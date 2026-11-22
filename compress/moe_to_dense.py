#!/usr/bin/env python
"""Convert Granite MoE -> dense GraniteForCausalLM (Kim et al., arXiv 2605.28207).

Recipe (paper's best): per layer pick the top-k experts with DO-ACP
(K = k, pure pruning), concatenate them into one dense SwiGLU FFN
(gate/up row-concat, down column-concat, down scaled by 1/k), and copy all
non-MoE weights unchanged. Distillation (compress/distill.py) follows.

Why the conversion is (nearly) function-preserving per expert:
  A MoE layer computes sum_e w_e * Down_e(act(Gate_e x) * Up_e x). Stacking the
  chosen experts' gate/up rows gives a hidden vector that is the concatenation of
  each expert's hidden activation; multiplying by the column-concatenated down
  matrices then sums the experts' outputs. Scaling down by alpha = 1/k turns that
  sum into a uniform average, i.e. the MoE output with all router weights = 1/k.
  The router (and its input-dependent weights) is dropped, so the dense model
  only approximates the teacher; distillation recovers the gap.

Inputs:  calibration stats from compress/calibrate_experts.py (cp, rms, freq, gram).
Outputs (in --out): dense HF checkpoint, tokenizer, and selection.json
         ({"method", "k", "selection": [[expert ids] per layer]}).

Methods (--method):
  acp     top-k by ACP score = cp * rms            (importance only)
  cp      top-k by conditional probability
  sf      top-k by selection frequency
  do-acp  D-optimal selection with ACP importance   (importance + diversity; default)
  do-cp   D-optimal selection with cp importance

Usage:
  python compress/moe_to_dense.py --stats models/granite_calib_stats.pt \
      --out models/granite-1b-dense-doacp-k8
"""
import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM

from compress.convert import check_layer, convert
from compress.selection import select_experts


def main():
    """CLI: load teacher + stats, select experts, convert, verify, and save."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="ibm-granite/granite-3.1-1b-a400m-base")
    p.add_argument("--stats", default="models/granite_calib_stats.pt")
    p.add_argument("--method", default="do-acp", choices=["do-acp", "do-cp", "acp", "cp", "sf"])
    p.add_argument("--k", type=int, default=None, help="experts kept per layer (default: top-k of model)")
    p.add_argument("--reg", type=float, default=1e-3)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--out", default="models/granite-1b-dense-doacp-k8")
    args = p.parse_args()

    moe = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype), device_map="cpu")
    k = args.k or moe.config.num_experts_per_tok
    stats = torch.load(args.stats)
    selection = select_experts(stats, k, args.method, args.reg)
    dense, copied = convert(moe, selection, k)

    n_moe = sum(p.numel() for p in moe.parameters())
    n_dense = sum(p.numel() for p in dense.parameters())
    print(f"params: MoE {n_moe/1e6:.1f}M -> dense {n_dense/1e6:.1f}M (copied {copied} non-MLP tensors)")
    check_layer(moe, dense, selection, 0)  # quick correctness check on layer 0

    os.makedirs(args.out, exist_ok=True)
    dense.save_pretrained(args.out)
    from transformers import AutoTokenizer
    AutoTokenizer.from_pretrained(args.model).save_pretrained(args.out)
    with open(os.path.join(args.out, "selection.json"), "w") as f:
        json.dump({"method": args.method, "k": k, "selection": selection}, f)
    print("saved", args.out)


if __name__ == "__main__":
    main()
