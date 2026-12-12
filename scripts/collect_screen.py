#!/usr/bin/env python
"""Screening table: per task, each model's accuracy next to chance and the most-frequent-answer floor of the items.

Reads the run folders of scripts/run_lm_extra_task.py (<name>_<task>_<timestamp>/) and writes
results/screening/SCREENING.md. chance: mean of 1/(number of choices); bAbI: 1/(number of distinct gold answers).
floor: share of the most frequent gold answer (multiple choice: gold choice position).
"""
import argparse
import collections
import glob
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ("teacher", "math_distill_100M")
TASKS = ["arc_challenge", "babi_qa1", "babi_qa2", "babi_qa3",
         *[f"leaderboard_bbh_tracking_shuffled_objects_{n}_objects" for n in ("three", "five", "seven")],
         *[f"leaderboard_bbh_logical_deduction_{n}_objects" for n in ("three", "five", "seven")],
         "leaderboard_bbh_boolean_expressions", "piqa"]


def load(runs, model, task):
    dirs = sorted(d for d in glob.glob(os.path.join(runs, f"{model}_{task}_2*")) if os.path.exists(f"{d}/results.json"))
    if not dirs:
        return None
    res = json.load(open(f"{dirs[-1]}/results.json"))["results"][task]
    samples = [json.loads(l) for l in open(f"{dirs[-1]}/samples_{task}.jsonl")]
    return res, sorted(samples, key=lambda s: s["doc_id"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(ROOT / "results" / "screening" / "runs"))
    ap.add_argument("--out", default=str(ROOT / "results" / "screening" / "SCREENING.md"))
    a = ap.parse_args()
    L = ["# Screening: teacher vs math_distill_100M", "",
         "Accuracy in % +- binomial SE. Multiple choice: acc_norm (raw acc in brackets where lm_eval reports it); bAbI: "
         "exact match. 5-shot, except BBH (3-shot: the tasks ship 3 exemplars). bf16.", "",
         "| task | n | chance | floor | " + " | ".join(MODELS) + " |", "|---" * (4 + len(MODELS)) + "|"]
    for task in TASKS:
        runs = {m: load(a.runs, m, task) for m in MODELS}
        have = [r for r in runs.values() if r]
        if not have:
            L.append(f"| {task} | - | - | - | " + " | ".join("n/a" for _ in MODELS) + " |")
            continue
        samples = have[0][1]
        gold = [str(s["target"]).strip() for s in samples]
        for _, other in have[1:]:
            assert [str(s["target"]).strip() for s in other] == gold, f"{task}: the models saw different items"
        n = len(gold)
        if task.startswith("babi"):
            chance = 1 / len(set(gold))
        else:
            chance = sum(1 / len(s["resps"]) for s in samples) / n
        floor = collections.Counter(gold).most_common(1)[0][1] / n
        cells = []
        for m in MODELS:
            if not runs[m]:
                cells.append("n/a")
                continue
            res = runs[m][0]
            key = next(k for k in ("acc_norm,none", "exact_match,none", "acc,none") if k in res)
            p = res[key]
            cell = f"{100 * p:.1f} +- {100 * math.sqrt(p * (1 - p) / n):.1f}"
            if key == "acc_norm,none" and "acc,none" in res:
                cell += f" ({100 * res['acc,none']:.1f})"
            cells.append(cell)
        L.append(f"| {task} | {n} | {100 * chance:.1f} | {100 * floor:.1f} | " + " | ".join(cells) + " |")
    text = "\n".join(L) + "\n"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
