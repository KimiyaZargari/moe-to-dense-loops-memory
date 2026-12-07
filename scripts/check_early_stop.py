#!/usr/bin/env python
"""Early-stop rule (set by the user, checked manually): if arm L's finemath KL at 40M tokens is still WORSE (higher) than
arm C1''s at 40M tokens, stop L.   Reads the eval_kl.py outputs of the two 40M snapshots; prints the numbers, the paired
bootstrap CI over the held-out sequences, and the verdict by the point estimate (the CI is shown for context).

  bash scripts/run_core_loop.sh eval-L40 && bash scripts/run_core_loop.sh check40
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l-name", default="L")
    ap.add_argument("--c1-names", nargs="+", default=None,
                    help="control arms to compare against; STOP only if L is worse than ALL of them. Default: C1 for L, C1 C1_s1 otherwise")
    a = ap.parse_args()
    controls = a.c1_names or (["C1"] if a.l_name == "L" else ["C1", "C1_s1"])
    f = lambda arm: os.path.join(ROOT, "results", "core_loop", "stage2", arm, "heldout", "finemath", f"core_loop_{arm}_ckpt_40M.npz")
    for p in [f(a.l_name)] + [f(c) for c in controls]:
        if not os.path.exists(p):
            sys.exit(f"missing {p}")
    zl = np.load(f(a.l_name))
    kl = lambda z: z["kl_sum"].sum() / z["n_tok"].sum()
    rng = np.random.default_rng(0)
    n = len(zl["n_tok"])
    idx = rng.integers(0, n, size=(5000, n))
    boot = lambda z: z["kl_sum"][idx].sum(1) / z["n_tok"][idx].sum(1)
    worse = []
    for c in controls:
        zc = np.load(f(c))
        assert len(zc["n_tok"]) == n, "different held-out sets"
        lo, hi = np.percentile(boot(zl) - boot(zc), [2.5, 97.5])
        d = kl(zl) - kl(zc)
        worse.append(d > 0)
        print(f"finemath KL at 40M tokens: {a.l_name} = {kl(zl):.4f}, {c} = {kl(zc):.4f}, delta = {d:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")
    if all(worse):
        print(f"RULE: {a.l_name} is worse than {' and '.join(controls)} at 40M tokens -> STOP {a.l_name}.")
    else:
        print(f"RULE: {a.l_name} is not worse than every control ({', '.join(controls)}) at 40M tokens -> continue {a.l_name}.")


if __name__ == "__main__":
    main()
