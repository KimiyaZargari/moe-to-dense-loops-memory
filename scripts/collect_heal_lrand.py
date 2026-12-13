#!/usr/bin/env python
"""Tables and pre-registered verdicts of results/heal_fw_distill1B/PREREG.md (C1-fw vs Lrand-fw healed on FineWeb-Edu).

Rule, bootstrap, Holm and report are collect_depth_transfer.py with the arms of this study and distill_1B (the start
model) as the lower end of the teacher gap; added here: the descriptive held-out KL table. distill_1B's runs are read
from this study's runs folder, the teacher's from the screening.
"""
import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import collect_depth_transfer as T
import collect_math_distill as M

ROOT = T.ROOT
OUT = ROOT / "results" / "heal_fw_distill1B"
CONTROLS = ("heal_fw_C1_s0", "heal_fw_C1_s1")
ARM = ("heal_fw_Lrand_s0", "heal_fw_Lrand_s1")
START = "distill_1B"
SETS = ("finemath", "fineweb")


@contextmanager
def study(runs):
    """This study's models in the reused collectors, undone on exit (their own studies and tests stay as they are)."""
    saved = T.CONTROLS, T.ARM, T.H.REFS, T.H.load
    load = T.H.load
    T.CONTROLS, T.ARM, T.H.REFS = CONTROLS, ARM, ("teacher", START)
    T.H.load = lambda root, name, task: load(runs if name == START else root, name, task)
    try:
        yield
    finally:
        T.CONTROLS, T.ARM, T.H.REFS, T.H.load = saved


def npz(path):
    if not path.exists():
        return None
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def kl_table(heldout):
    """Lrand-fw minus C1-fw of the seed-mean KL per held-out set; lower KL is better. No verdict."""
    L = ["## Held-out KL to teacher (nats; descriptive, lower is better)", "",
         "| set | " + " | ".join((START,) + CONTROLS + ARM) + " | Lrand-fw - C1-fw | 95% CI | C1-fw seed diff |",
         "|---" * 9 + "|"]
    for s in SETS:
        ref = npz(Path(heldout) / s / f"{START}.npz")
        runs = [npz(Path(heldout) / s / f"{m}.npz") for m in CONTROLS + ARM]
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


def report(ref_runs, runs, heldout):
    with study(runs):
        text = T.report(*T.collect(ref_runs, runs)).split("\n", 1)[1]
    for old, new in (("math_distill_100M", START), ("C1 seed", "C1-fw seed")):
        assert old in text, old
        text = text.replace(old, new)
    title = "# C1-fw vs Lrand-fw healed on FineWeb-Edu from distill_1B (rule: PREREG.md)\n"
    return title + text + "\n" + kl_table(heldout)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref-runs", default=str(ROOT / "results" / "screening" / "runs"))
    ap.add_argument("--runs", default=str(OUT / "runs"))
    ap.add_argument("--heldout", default=str(OUT / "heldout"))
    ap.add_argument("--out", default=str(OUT / "RESULTS.md"))
    a = ap.parse_args()
    text = report(a.ref_runs, a.runs, a.heldout)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
