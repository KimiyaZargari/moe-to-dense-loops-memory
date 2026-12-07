#!/usr/bin/env python
"""Training-free core-loop 'checkpoints': a config.json that turns a dense student into the plain core loop, plus
SYMLINKS to the student's weights/tokenizer (no weight copy, ~0 disk). The core loop adds no parameters, so the
weights are the student's own.

  python scripts/make_core_loop_ckpts.py --base models/math_distill_100M --T 1 2 3 4 --out-root models/core_loop_s1

writes <out-root>/core8-15_T<k>/ for every T (names are unique so eval_kl.py's per-model outputs do not collide).
The directories load with `import loops` + AutoModelForCausalLM (class LoopedGraniteForCausalLM).
"""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loops import LoopConfig, LoopedGraniteConfig  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default="models/math_distill_100M")
    p.add_argument("--T", type=int, nargs="+", default=[1, 2, 3, 4])
    p.add_argument("--core-start", type=int, default=8)
    p.add_argument("--core-end", type=int, default=15)
    p.add_argument("--out-root", default="models/core_loop_s1")
    a = p.parse_args()
    base = os.path.abspath(a.base)
    cfg = json.load(open(os.path.join(base, "config.json")))
    for k in ("model_type", "architectures", "transformers_version"):
        cfg.pop(k, None)
    for T in a.T:
        out = os.path.join(a.out_root, f"core{a.core_start}-{a.core_end}_T{T}")
        os.makedirs(out, exist_ok=True)
        lc = LoopConfig(mechanism="core_loop", T=T, core_start=a.core_start, core_end=a.core_end)
        LoopedGraniteConfig(loop=lc, **cfg).save_pretrained(out)
        for f in os.listdir(base):
            if f in ("config.json", "train_state.pt") or os.path.isdir(os.path.join(base, f)):
                continue
            dst = os.path.join(out, f)
            if os.path.lexists(dst):
                os.remove(dst)
            if f.endswith((".safetensors", ".json", ".model")) and f not in ("selection.json", "generation_config.json"):
                os.symlink(os.path.join(base, f), dst)   # weights + tokenizer files: no copy
            elif f in ("selection.json", "generation_config.json"):
                shutil.copy(os.path.join(base, f), dst)
        print("wrote", out, "-> weights from", base, "| loop:", lc.to_dict())


if __name__ == "__main__":
    main()
