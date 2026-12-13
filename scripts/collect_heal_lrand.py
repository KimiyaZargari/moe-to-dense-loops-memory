#!/usr/bin/env python
"""Tables and pre-registered verdicts of results/heal_lrand_fineweb/PREREG.md (C1 vs L-rand healed on FineWeb-Edu).

Rule, bootstrap, Holm and report are collect_depth_transfer.py with the arms of this study; added here: the
descriptive held-out KL table.
"""
import argparse
from pathlib import Path

import numpy as np

import collect_depth_transfer as T
import collect_math_distill as M

ROOT = T.ROOT
OUT = ROOT / "results" / "heal_lrand_fineweb"
T.CONTROLS = ("heal_fw_C1_s0", "heal_fw_C1_s1")
T.ARM = ("heal_fw_Lrand_s0", "heal_fw_Lrand_s1")
SETS = ("finemath", "fineweb")
REF_KL = "math_distill_100M"


def npz(path):
    if not path.exists():
        return None
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def kl_table(heldout, ref_heldout):
    """L-rand minus C1 of the seed-mean KL per held-out set; lower KL is better. No verdict."""
    L = ["## Held-out KL to teacher (nats; descriptive, lower is better)", "",
         "| set | " + " | ".join((REF_KL,) + T.CONTROLS + T.ARM) + " | L-rand - C1 | 95% CI | C1 seed diff |",
         "|---" * 9 + "|"]
    for s in SETS:
        ref = npz(Path(ref_heldout) / s / "core8-15_T1.npz")
        runs = [npz(Path(heldout) / s / f"{m}.npz") for m in T.CONTROLS + T.ARM]
        have = [z for z in [ref] + runs if z]
        for z in have[1:]:
            assert np.array_equal(z["n_tok"], have[0]["n_tok"]), f"{s}: models scored other sequences"
        cells = [f"{M.agg(z)[0]:.4f}" if z else "n/a" for z in [ref] + runs]
        if all(runs):
            c, a = runs[:2], runs[2:]
            mean = lambda rs: {"kl_sum": np.mean([r["kl_sum"] for r in rs], axis=0), "n_tok": rs[0]["n_tok"]}
            d, lo, hi = M.boot_delta(mean(a), mean(c), "kl_sum", reps=T.H.REPS, seed=T.H.SEED)
            cells += [f"{d:+.4f}", f"[{lo:+.4f}, {hi:+.4f}]", f"{abs(M.agg(c[1])[0] - M.agg(c[0])[0]):.4f}"]
        else:
            cells += ["n/a"] * 3
        L.append(f"| {s} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def report(ref_runs, runs, heldout, ref_heldout):
    body = T.report(*T.collect(ref_runs, runs)).split("\n", 1)[1]
    return "# C1 vs L-rand healed on FineWeb-Edu (rule: PREREG.md)\n" + body + "\n" + kl_table(heldout, ref_heldout)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref-runs", default=str(ROOT / "results" / "screening" / "runs"))
    ap.add_argument("--runs", default=str(OUT / "runs"))
    ap.add_argument("--heldout", default=str(OUT / "heldout"))
    ap.add_argument("--ref-heldout", default=str(ROOT / "results" / "core_loop" / "stage1" / "heldout"))
    ap.add_argument("--out", default=str(OUT / "RESULTS.md"))
    a = ap.parse_args()
    text = report(a.ref_runs, a.runs, a.heldout, a.ref_heldout)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
