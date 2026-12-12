#!/usr/bin/env python
"""Tables and pre-registered verdicts of results/depth_transfer_eval/PREREG.md (depth arms on the screened tasks).

Loading, Holm and the per-run measures come from collect_heal_loop.py. Different here: the primary measure is balanced
accuracy, control and arm have two seeds each, the floor is 1/K, and the bootstrap resamples within each gold answer.
"""
import argparse
from pathlib import Path

import numpy as np

import collect_heal_loop as H

ROOT = H.ROOT
CONTROLS = ("depth_C1_s0", "depth_C1_s1")
ARM = ("depth_Lrand_s0", "depth_Lrand_s1")
TASKS = H.PRIMARY + H.SECONDARY


def paired_bootstrap(d, gold):
    """Percentile 95% CI and two-sided p of the mean over gold answers of mean(d), resampling within each answer."""
    rng = np.random.default_rng(H.SEED)
    means = 0
    classes = sorted(set(gold.tolist()))
    for g in classes:
        vals, counts = np.unique(d[gold == g], return_counts=True)
        n = counts.sum()
        means = means + rng.multinomial(n, counts / n, size=H.REPS) @ vals / n
    means = means / len(classes)
    lo, hi = np.percentile(means, [2.5, 97.5])
    tail = min((means <= 1e-12).sum(), (means >= -1e-12).sum())
    return float(lo), float(hi), float(min(1.0, 2 * (1 + tail) / (H.REPS + 1)))


def judge(arm, ctl):
    """arm, ctl: the two seed runs of each."""
    gold = np.array(arm[0]["gold"])
    a, c = [H.balanced(r) for r in arm], [H.balanced(r) for r in ctl]
    gain, seed_diff = float(np.mean(a) - np.mean(c)), abs(c[1] - c[0])
    ok_a = np.mean([r["ok"] for r in arm], axis=0)
    lo, hi, p = paired_bootstrap(ok_a - np.mean([r["ok"] for r in ctl], axis=0), gold)
    classes = sorted(set(gold.tolist()))
    pk = [(ok_a[gold == g].mean(), (gold == g).sum()) for g in classes]
    se = float(np.sqrt(sum(q * (1 - q) / n for q, n in pk))) / len(classes)
    floor = 1 / len(classes)
    return {"gain": gain, "seed_diff": seed_diff, "ci": (lo, hi), "p": p, "floor": floor,
            "margin": bool(gain > 2 * seed_diff + 1e-12), "both": bool(min(a) > max(c) + 1e-12), "ci_ok": bool(lo > 0),
            "above_floor": bool(np.mean(a) - 2 * se > floor)}


def collect(ref_runs, runs):
    data, out = {}, {}
    for task in TASKS:
        data[task] = {m: H.load(ref_runs if m in H.REFS else runs, m, task) for m in H.REFS + CONTROLS + ARM}
        have = [(m, r) for m, r in data[task].items() if r]
        for m, r in have[1:]:
            assert (r["ids"], r["gold"]) == (have[0][1]["ids"], have[0][1]["gold"]), f"{task}: {m} saw other items"
        arm, ctl = [data[task][m] for m in ARM], [data[task][m] for m in CONTROLS]
        if all(arm + ctl):
            out[task] = judge(arm, ctl)
    primary_done = all(t in out for t in H.PRIMARY)
    if primary_done:
        for t, adj in zip(H.PRIMARY, H.holm([out[t]["p"] for t in H.PRIMARY])):
            out[t]["p_holm"] = adj
    for t, j in out.items():
        if t in H.PRIMARY and not primary_done:
            continue
        j["helps"] = j["margin"] and j["both"] and j["ci_ok"] and j["above_floor"] and j.get("p_holm", 0) <= H.ALPHA
    return data, out


def report(data, out):
    models = H.REFS + CONTROLS + ARM
    L = ["# Depth arms on the screened tasks (rule: PREREG.md)", ""]
    for title, value in (("Balanced accuracy (primary)", H.balanced),
                         ("Accuracy (reported only)", lambda r: H.acc_se(r["ok"])[0])):
        L += [f"## {title}", "", "| task | " + " | ".join(models) + " |", "|---" * (1 + len(models)) + "|"]
        for task, runs in data.items():
            L.append(f"| {task} | " + " | ".join(H.pc(value(r)) if r else "n/a" for r in runs.values()) + " |")
        L.append("")
    for title, tasks in (("Primary verdicts", H.PRIMARY), ("Secondary (cannot change a verdict)", H.SECONDARY)):
        L += [f"## {title}", "", "| task | gain (pp) | 2 x C1 seed diff | 95% CI | p | p (Holm) | > margin | "
              "both seeds beat both | above 1/K | verdict |", "|---" * 10 + "|"]
        for t in tasks:
            j = out.get(t)
            if not j or "helps" not in j:
                L.append(f"| {t} | " + "n/a | " * 8 + "no verdict (runs missing) |")
                continue
            yn = ["yes" if j[k] else "no" for k in ("margin", "both", "above_floor")]
            L.append(f"| {t} | {100 * j['gain']:+.2f} | {H.pc(2 * j['seed_diff'])} | "
                     f"[{100 * j['ci'][0]:+.2f}, {100 * j['ci'][1]:+.2f}] | {j['p']:.4f} | "
                     f"{format(j['p_holm'], '.4f') if 'p_holm' in j else '-'} | " + " | ".join(yn)
                     + f" | {'helps' if j['helps'] else 'no effect established'} |")
        L.append("")
    L += ["## Teacher gap recovered", "", "(model - math_distill_100M) / (teacher - math_distill_100M); balanced / "
          "plain accuracy. gain/gap is in balanced accuracy.", "",
          "| task | " + " | ".join(CONTROLS + ARM) + " | gain/gap |", "|---" * (2 + len(CONTROLS + ARM)) + "|"]
    for task, runs in data.items():
        cells = []
        for m in CONTROLS + ARM:
            parts = []
            for value in (H.balanced, lambda r: H.acc_se(r["ok"])[0]):
                t, md = runs[H.REFS[0]], runs[H.REFS[1]]
                gap = value(t) - value(md) if t and md else 0
                parts.append(f"{(value(runs[m]) - value(md)) / gap:.2f}" if runs[m] and gap > 0 else "n/a")
            cells.append(" / ".join(parts))
        t, md = runs[H.REFS[0]], runs[H.REFS[1]]
        gap = H.balanced(t) - H.balanced(md) if t and md else 0
        cells.append(f"{out[task]['gain'] / gap:.2f}" if task in out and gap > 0 else "n/a")
        L.append(f"| {task} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref-runs", default=str(ROOT / "results" / "screening" / "runs"))
    ap.add_argument("--runs", default=str(ROOT / "results" / "depth_transfer_eval" / "runs"))
    ap.add_argument("--out", default=str(ROOT / "results" / "depth_transfer_eval" / "RESULTS.md"))
    a = ap.parse_args()
    text = report(*collect(a.ref_runs, a.runs))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
