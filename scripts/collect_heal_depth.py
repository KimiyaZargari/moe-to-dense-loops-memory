#!/usr/bin/env python
"""Descriptive tables of results/heal_fw_depth (no verdict): the FineWeb-healed C1-fw / Lrand-fw models on the depth
files (5-shot, as in the depth calibration, next to distill_1B's calibration values) and the bAbI qa1 / qa2 T sweep, with the
most frequent qa2 answer of each model.

Writes results/heal_fw_depth/RESULTS.md. A missing run shows as n/a.
"""
import argparse
import glob
import json
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np

import collect_heal_loop as H

ROOT = Path(__file__).resolve().parent.parent
TASKS = ("chains", "proofwriter")
SEEDS = (0, 1)
DEPTH_T = (1, 3, 4)
BABI = ("babi_qa2", "babi_qa1")
BABI_T = (1, 2, 3, 4, 5, 6)
ANSWERS_TASK = "babi_qa2"  # the task with the answer-distribution table
STUDY_T = 3  # the T at which results/heal_fw_distill1B evaluated Lrand-fw
# (column header, run name, T)
MODELS = [(f"C1-fw s{s}", f"heal_fw_C1_s{s}", 1) for s in SEEDS] + \
         [(f"Lrand-fw s{s} T={t}", f"heal_fw_Lrand_s{s}", t) for s in SEEDS for t in DEPTH_T]


def depth_run(folder, name, T):
    """{level: {acc, se, n}} at T from the latest finished eval_depth run of `name`, or {}."""
    done = sorted(d for d in glob.glob(os.path.join(folder, f"{name}_2*"))
                  if os.path.exists(os.path.join(d, "results.json")))
    if not done:
        return {}
    res = json.load(open(os.path.join(done[-1], "results.json")))
    assert res["limit"] is None and res["shots"] == 5, f"{done[-1]}: not a full 5-shot run"
    return res["by_T"].get(str(T), {})


def cell(m, f):
    if m is None:
        return "n/a"
    assert m["n"] == f["n"]
    low = m["acc"] - 2 * m["se"]
    mark = " **" if low > max(f["floor"], f["chance"]) else (" *" if low > f["chance"] else "")
    return f"{100 * m['acc']:.1f} +- {100 * m['se']:.1f}{mark}"


def depth_tables(man, calib, runs):
    cols = [("distill_1B", depth_run(calib, "distill_1B", 1))] + [(h, depth_run(runs, n, t)) for h, n, t in MODELS]
    L = []
    for task in TASKS:
        levels = sorted((k for k in man if k.startswith(task + "_")), key=lambda k: int(k.rsplit("_", 1)[1]))
        L += [f"## {task}", "", "| depth | n | chance | floor | " + " | ".join(h for h, _ in cols) + " |",
              "|---" * (4 + len(cols)) + "|"]
        for k in levels:
            f = man[k]
            L.append(f"| {k.rsplit('_', 1)[1]} | {f['n']} | {100 * f['chance']:.1f} | {100 * f['floor']:.1f} | "
                     + " | ".join(cell(r.get(k), f) for _, r in cols) + " |")
        L.append("")
    return L


def balanced_se(run):
    """Binomial SE of H.balanced: the classes are independent groups of items."""
    gold = np.array(run["gold"])
    groups = [run["ok"][gold == g] for g in sorted(set(run["gold"]))]
    return math.sqrt(sum(x.mean() * (1 - x.mean()) / len(x) for x in groups)) / len(groups)


def babi_row(label, T, run):
    if not run:
        return f"| {label} | {T} | n/a | n/a |"
    p, se = H.acc_se(run["ok"])
    return f"| {label} | {T} | {100 * H.balanced(run):.1f} +- {100 * balanced_se(run):.1f} | {100 * p:.1f} +- {100 * se:.1f} |"


def top_answer(run):
    """(most frequent prediction, its count, number of items); ties go to the alphabetically first."""
    answer, n = min(Counter(run["pred"]).items(), key=lambda x: (-x[1], x[0]))
    return answer, n, len(run["pred"])


def answer_table(study, sweep):
    """The most frequent ANSWERS_TASK prediction of the four models (Lrand-fw at every T of the sweep)."""
    runs = [(f"C1-fw s{s}", 1, H.load(study, f"heal_fw_C1_s{s}", ANSWERS_TASK)) for s in SEEDS]
    runs += [(f"Lrand-fw s{s}", t, H.load(sweep, f"heal_fw_Lrand_s{s}_T{t}", ANSWERS_TASK))
             for s in SEEDS for t in BABI_T]
    L = [f"## {ANSWERS_TASK}: most frequent prediction", ""]
    ref = next((r for _, _, r in runs if r), None)
    if ref:
        answer, n = min(Counter(ref["gold"]).items(), key=lambda x: (-x[1], x[0]))
        L += [f"For comparison, the most frequent gold answer is `{answer}` ({100 * n / len(ref['gold']):.1f}% of items).", ""]
    L += ["| model | T | most frequent prediction | share of items |", "|---|---|---|---|"]
    for label, t, run in runs:
        if not run:
            L.append(f"| {label} | {t} | n/a | n/a |")
            continue
        answer, n, total = top_answer(run)
        L.append(f"| {label} | {t} | `{answer}` | {100 * n / total:.1f} |")
    return L + [""]


def babi_tables(study, sweep):
    L = []
    for task in BABI:
        ref = H.load(study, "distill_1B", task)
        head = f"## {task} T sweep (lm_eval, 5-shot)"
        if ref:
            head += f": chance {100 / len(set(ref['gold'])):.1f}, majority floor {100 * H.floor_of(ref['gold']):.1f}"
        L += [head, "", "| model | T | balanced accuracy | accuracy |", "|---|---|---|---|", babi_row("distill_1B", 1, ref)]
        L += [babi_row(f"C1-fw s{s}", 1, H.load(study, f"heal_fw_C1_s{s}", task)) for s in SEEDS]
        check = []
        for s in SEEDS:
            for t in BABI_T:
                run = H.load(sweep, f"heal_fw_Lrand_s{s}_T{t}", task)
                L.append(babi_row(f"Lrand-fw s{s}", t, run))
                old = H.load(study, f"heal_fw_Lrand_s{s}", task)
                if t == STUDY_T and run and old:
                    check.append(f"s{s}: {int((run['ok'] != old['ok']).sum())}")
        if check:
            L += ["", f"Items scored differently from the study's T={STUDY_T} run (expected 0): {', '.join(check)}."]
        L.append("")
    return L


def report(man, calib, depth, study, sweep):
    head = ["# C1-fw and Lrand-fw on the depth files, and the bAbI T sweep (descriptive; no verdict)", "",
            "Accuracy in %, +- binomial SE (items only; seed spread is the two seed columns). Depth files: 5-shot, the",
            "items and prompts of `results/depth_loops/CALIBRATION.md`; `distill_1B` is its calibration run.",
            "`*` = above chance by 2 SE; `**` = also above the floor by 2 SE. C1-fw has no loop (T=1); Lrand-fw was",
            "trained with T sampled from {2,3,4}.", ""]
    return "\n".join(head + depth_tables(man, calib, depth) + babi_tables(study, sweep) + answer_table(study, sweep))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "results" / "heal_fw_depth"))
    a = ap.parse_args()
    dl = ROOT / "results" / "depth_loops"
    man = json.load(open(dl / "data" / "eval" / "MANIFEST.json"))["files"]
    text = report(man, str(dl / "calib"), os.path.join(a.out, "depth"),
                  str(ROOT / "results" / "heal_fw_distill1B" / "runs"), os.path.join(a.out, "babi"))
    Path(a.out, "RESULTS.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
