#!/usr/bin/env python
"""Tables and pre-registered verdicts of results/heal_loop_eval/PREREG.md.

Reads run_lm_extra_task.py run folders (<name>_<task>_<timestamp>/): teacher and math_distill_100M from the screening
runs, C1' s0/s1, L and L4 from results/heal_loop_eval/runs. Writes results/heal_loop_eval/RESULTS.md.
"""
import argparse
import glob
import json
import math
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REFS = ("teacher", "math_distill_100M")
CONTROLS = ("core_C1_s0", "core_C1_s1")
ARMS = ("core_L_T2", "core_L4_T4")
PRIMARY = ("babi_qa1", "babi_qa2", "leaderboard_bbh_boolean_expressions")
SECONDARY = ("arc_challenge", "piqa", "babi_qa3")
REPS, SEED, ALPHA = 10_000, 20261212, 0.05


def items_from_samples(path, task):
    """The fields the collectors need, one row per item of a samples_<task>.jsonl, sorted by doc_id.

    prediction is the generated answer (bAbI) or the choice position that `correct` scores (multiple choice: argmax of
    the log-likelihood per character, as in acc_norm); prediction_raw is the argmax without length normalisation.
    """
    babi = task.startswith("babi")
    with open(path) as fh:
        samples = sorted(map(json.loads, fh), key=lambda x: x["doc_id"])
    rows = []
    for x in samples:
        row = {"doc_id": x["doc_id"], "gold": str(x["target"]).strip()}
        if babi:
            row["prediction"] = x["filtered_resps"][0].strip()
        else:
            ll = [float(r[0]) for r in x["filtered_resps"]]
            raw = max(range(len(ll)), key=lambda i: ll[i])
            length = [len(a[1].removeprefix(" ")) for a in x["arguments"]] if "arguments" in x else [1] * len(ll)
            row["prediction"] = str(max(range(len(ll)), key=lambda i: ll[i] / length[i]))
            row["prediction_raw"] = str(raw)
        row["correct"] = float(x["exact_match" if babi else "acc_norm"])
        rows.append(row)
    return rows


def load(runs, name, task):
    """Per-item data of the latest complete run, sorted by doc_id; None if there is none.

    Reads the committed per_item.jsonl (scripts/write_per_item.py), or else the local samples_<task>.jsonl.
    """
    files = ("per_item.jsonl", f"samples_{task}.jsonl")
    dirs = sorted(d for d in glob.glob(os.path.join(runs, f"{name}_{task}_2*"))  # --limit runs do not match
                  if any(os.path.exists(os.path.join(d, f)) for f in files))
    if not dirs:
        return None
    path = os.path.join(dirs[-1], files[0])
    if os.path.exists(path):
        with open(path) as fh:
            s = [json.loads(line) for line in fh]
    else:
        s = items_from_samples(os.path.join(dirs[-1], files[1]), task)
    with open(os.path.join(dirs[-1], "results.json")) as fh:
        n = json.load(fh).get("n-samples", {}).get(task, {}).get("effective", len(s))
    assert len(s) == n, f"{dirs[-1]}: {len(s)} samples, {n} expected (incomplete run)"
    babi = task.startswith("babi")
    out = {"ids": [x["doc_id"] for x in s], "gold": [x["gold"] for x in s],
           "ok": np.array([x["correct"] for x in s])}
    if babi:  # descriptive: the same answer without a leading article
        out["pred"] = [x["prediction"] for x in s]
        out["nothe"] = float(np.mean([p.removeprefix("the ") == g for p, g in zip(out["pred"], out["gold"])]))
    else:  # descriptive: argmax of the raw log-likelihood (no length normalisation), by choice position
        out["pred"] = [x["prediction_raw"] for x in s]
    return out


def acc_se(ok):
    p = float(ok.mean())
    return p, math.sqrt(p * (1 - p) / len(ok))


def floor_of(gold):
    return max(gold.count(g) for g in set(gold)) / len(gold)


def balanced(run):
    """Mean over gold answers of the accuracy on their items."""
    gold = np.array(run["gold"])
    return float(np.mean([run["ok"][gold == g].mean() for g in sorted(set(run["gold"]))]))


def paired_bootstrap(d):
    """Percentile 95% CI of mean(d) and the two-sided bootstrap p-value of mean(d) = 0."""
    rng = np.random.default_rng(SEED)
    vals, counts = np.unique(d, return_counts=True)
    means = rng.multinomial(len(d), counts / len(d), size=REPS) @ vals / len(d)
    lo, hi = np.percentile(means, [2.5, 97.5])
    tail = min((means <= 1e-12).sum(), (means >= -1e-12).sum())
    return float(lo), float(hi), float(min(1.0, 2 * (1 + tail) / (REPS + 1)))


def holm(pvals):
    """Holm-adjusted p-values, in the input order."""
    out, worst = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(sorted(range(len(pvals)), key=lambda i: pvals[i])):
        worst = max(worst, min(1.0, (len(pvals) - rank) * pvals[i]))
        out[i] = worst
    return out


def judge(arm, c0, c1):
    p, se = acc_se(arm["ok"])
    a0, a1 = acc_se(c0["ok"])[0], acc_se(c1["ok"])[0]
    gain, seed_diff = p - (a0 + a1) / 2, abs(a1 - a0)
    lo, hi, pv = paired_bootstrap(arm["ok"] - (c0["ok"] + c1["ok"]) / 2)
    floor = floor_of(arm["gold"])
    return {"acc": p, "gain": gain, "seed_diff": seed_diff, "ci": (lo, hi), "p": pv, "floor": floor,
            "margin": bool(gain > 2 * seed_diff + 1e-12), "both": bool(p > max(a0, a1)), "ci_ok": bool(lo > 0),
            "above_floor": bool(p - 2 * se > floor)}


def collect(ref_runs, arm_runs):
    """{task: {name: run or None}}, {(arm, task): judgement}. Asserts that all runs of a task saw the same items."""
    data, out = {}, {}
    for task in PRIMARY + SECONDARY:
        data[task] = {m: load(ref_runs if m in REFS else arm_runs, m, task) for m in REFS + CONTROLS + ARMS}
        have = [(m, r) for m, r in data[task].items() if r]
        for m, r in have[1:]:
            assert (r["ids"], r["gold"]) == (have[0][1]["ids"], have[0][1]["gold"]), f"{task}: {m} saw other items"
        for arm in ARMS:
            runs = [data[task][m] for m in (arm,) + CONTROLS]
            if all(runs):
                out[arm, task] = judge(*runs)
    for arm in ARMS:
        if all((arm, t) in out for t in PRIMARY):  # Holm over the three primary tasks, per arm
            for t, adj in zip(PRIMARY, holm([out[arm, t]["p"] for t in PRIMARY])):
                j = out[arm, t]
                j["p_holm"] = adj
                j["helps"] = j["margin"] and j["both"] and j["ci_ok"] and adj <= ALPHA and j["above_floor"]
        for t in SECONDARY:
            if (arm, t) in out:
                j = out[arm, t]
                j["helps"] = j["margin"] and j["both"] and j["ci_ok"] and j["above_floor"]
    return data, out


def pc(x):
    return f"{100 * x:.1f}"


def report(data, out):
    models = REFS + CONTROLS + ARMS
    L = ["# Loop models on the screened tasks (rule: PREREG.md)", "",
         "Accuracy in %: exact match (bAbI), acc_norm (multiple choice).", "",
         "## Accuracy", "", "| task | floor | " + " | ".join(models) + " |", "|---" * (2 + len(models)) + "|"]
    for task, runs in data.items():
        have = [r for r in runs.values() if r]
        cells = [f"{pc(acc_se(r['ok'])[0])} +- {pc(acc_se(r['ok'])[1])}" if r else "n/a" for r in runs.values()]
        L.append(f"| {task} | {pc(floor_of(have[0]['gold'])) if have else 'n/a'} | " + " | ".join(cells) + " |")
    for title, tasks in (("## Primary verdicts", PRIMARY), ("## Secondary (cannot change a verdict)", SECONDARY)):
        L += ["", title, "", "| arm | task | gain (pp) | 2 x C1' seed diff | 95% CI | p | p (Holm) | > margin | "
              "beats both | above floor | verdict |", "|---" * 11 + "|"]
        for arm in ARMS:
            for t in tasks:
                j = out.get((arm, t))
                if not j or "helps" not in j:
                    L.append(f"| {arm} | {t} | " + "n/a | " * 8 + "no verdict (runs missing) |")
                    continue
                yn = ["yes" if j[k] else "no" for k in ("margin", "both", "above_floor")]
                L.append(f"| {arm} | {t} | {100 * j['gain']:+.2f} | {pc(2 * j['seed_diff'])} | "
                         f"[{100 * j['ci'][0]:+.2f}, {100 * j['ci'][1]:+.2f}] | {j['p']:.4f} | "
                         f"{format(j['p_holm'], '.4f') if 'p_holm' in j else '-'} | " + " | ".join(yn)
                         + f" | {'helps' if j['helps'] else 'no effect established'} |")
    L += ["", "## Teacher gap recovered", "", "(model - math_distill_100M) / (teacher - math_distill_100M). "
          "gain/gap: the arm's gain over the C1' seed mean, as a part of the same gap.", "",
          "| task | gap (pp) | " + " | ".join(CONTROLS) + " | C1' mean | " + " | ".join(ARMS) + " | "
          + " | ".join(f"gain/gap {a}" for a in ARMS) + " |", "|---" * (5 + 2 * len(ARMS)) + "|"]
    for task, runs in data.items():
        acc = {m: acc_se(r["ok"])[0] for m, r in runs.items() if r}
        if not all(m in acc for m in REFS) or acc[REFS[0]] <= acc[REFS[1]]:
            L.append(f"| {task} | n/a |" + " n/a |" * (3 + 2 * len(ARMS)))
            continue
        gap, base = acc[REFS[0]] - acc[REFS[1]], acc[REFS[1]]
        if all(c in acc for c in CONTROLS):
            acc["mean"] = sum(acc[c] for c in CONTROLS) / 2
        frac = [f"{(acc[m] - base) / gap:.2f}" if m in acc else "n/a" for m in CONTROLS + ("mean",) + ARMS]
        frac += [f"{out[a, task]['gain'] / gap:.2f}" if (a, task) in out else "n/a" for a in ARMS]
        L.append(f"| {task} | {pc(gap)} | " + " | ".join(frac) + " |")
    L += ["", "## Descriptive", "",
          "balanced: mean over gold answers of the accuracy on their items. top pred: the most frequent prediction and "
          "its share (multiple choice: choice position, raw log-likelihood). other: bAbI accuracy ignoring a leading "
          "\"the\"; multiple choice: accuracy of the raw argmax.", "",
          "| task | model | balanced | top pred | other |", "|---|---|---|---|---|"]
    for task, runs in data.items():
        for m, r in runs.items():
            if not r:
                continue
            top = max(sorted(set(r["pred"])), key=r["pred"].count)
            if "nothe" in r:
                other = r["nothe"]
            else:  # gold is the choice position, except boolean_expressions ("False"/"True" = positions 0/1)
                pos = [{"False": "0", "True": "1"}.get(g, g) for g in r["gold"]]
                other = float(np.mean([p == g for p, g in zip(r["pred"], pos)]))
            L.append(f"| {task} | {m} | {pc(balanced(r))} | {top} ({pc(r['pred'].count(top) / len(r['pred']))}) "
                     f"| {pc(other)} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref-runs", default=str(ROOT / "results" / "screening" / "runs"))
    ap.add_argument("--runs", default=str(ROOT / "results" / "heal_loop_eval" / "runs"))
    ap.add_argument("--out", default=str(ROOT / "results" / "heal_loop_eval" / "RESULTS.md"))
    a = ap.parse_args()
    text = report(*collect(a.ref_runs, a.runs))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
