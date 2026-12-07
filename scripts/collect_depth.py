#!/usr/bin/env python
"""Tables, plots and the pre-registered verdicts of the reasoning-depth experiment (results/depth_loops/PREREG.md).

Decisive: chains under the amended rule (D non-inferior, O gain). ProofWriter (C1 saturated) and the original rule are
reported but non-decisive; the chains depth 5-8 curve is secondary.

  calib  -> CALIBRATION.md   (5-shot accuracy per depth against chance and floor)
  gate   -> learnability gate on C1 seed 0 (printed)
  all    -> RESULTS.md + depth.png + chains_ood.png
"""
import argparse
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import numpy as np

from loops import depth as D

R = os.environ.get("DEPTH_RESULTS") or os.path.join(ROOT, "results", "depth_loops")
ARMS = ("C1", "L2", "L4", "Lrand")
SEEDS = (0, 1)
REPS = 10_000
D_MARGIN = 0.01  # amended rule (PREREG.md, 2026-12-07): D non-inferiority margin, 1.0 pp
PRIMARY_TASK = "chains"  # second amendment: the only decisive task; ProofWriter is descriptive (C1 saturated)


def latest(pattern):
    d = sorted(x for x in glob.glob(pattern) if os.path.exists(os.path.join(x, "results.json")))
    return d[-1] if d else None


def load_run(d, T=None):
    """(summary by level, {level: correctness array in id order}) of one eval_depth run, at T (default: native)."""
    res = json.load(open(os.path.join(d, "results.json")))
    assert res["limit"] is None, f"{d} is a --limit debugging run"
    T = res["native_T"] if T is None else T
    rows = {}
    for r in map(json.loads, open(os.path.join(d, "per_item.jsonl"))):
        if r["T"] == T:
            rows.setdefault(r["level"], []).append((r["id"], float(r["ok"])))
    return res["by_T"][str(T)], {k: np.array([ok for _, ok in sorted(v)]) for k, v in rows.items()}


def arm_run(arm, seed, ckpt=None):
    name = f"depth_{arm}_s{seed}" + (f"_ckpt_{ckpt}M" if ckpt else "")
    d = latest(os.path.join(R, "arms", f"{arm}_s{seed}", "depth", f"{name}_2*"))
    return load_run(d) if d else None


def manifest():
    return json.load(open(os.path.join(R, "data", "eval", "MANIFEST.json")))["files"]


# ------------------------------------------------------------------ rule ---
def level_value(items, levels):
    """Accuracy over the items of all `levels` POOLED, and its binomial SE."""
    x = np.concatenate([items[k] for k in levels])
    p = float(x.mean())
    return p, math.sqrt(p * (1 - p) / len(x))


def decide(arm_items, c1_items, levels, floor, rng):
    """arm_items / c1_items: [seed0 {level: correct[]}, seed1 {...}]. One metric (D or O) of the pre-registered rule."""
    arm = [level_value(s, levels)[0] for s in arm_items]
    c1 = [level_value(s, levels)[0] for s in c1_items]
    gain = float(np.mean(arm) - np.mean(c1))
    seed_diff = abs(c1[1] - c1[0])
    for k in levels:
        assert len({s[k].shape for s in arm_items + c1_items}) == 1, k  # paired by item
    a = np.concatenate([np.mean([s[k] for s in arm_items], axis=0) for k in levels])  # seed-averaged, pooled
    b = np.concatenate([np.mean([s[k] for s in c1_items], axis=0) for k in levels])
    d = a - b
    # a mean of len(d) draws with replacement = multinomial counts over the distinct difference values
    vals, counts = np.unique(d, return_counts=True)
    lo, hi = np.percentile(rng.multinomial(len(d), counts / len(d), size=REPS) @ vals / len(d), [2.5, 97.5])
    value = float(a.mean())
    se = math.sqrt(value * (1 - value) / len(a))
    checks = {"margin": bool(gain > 2 * seed_diff), "both_seeds": bool(min(arm) > max(c1)), "ci": bool(lo > 0),
              "above_floor": bool(value - 2 * se > floor)}
    return {"arm": arm, "c1": c1, "gain": gain, "seed_diff": seed_diff, "ci": (float(lo), float(hi)), "value": value,
            "floor": floor, **{f"ok_{k}": v for k, v in checks.items()}, "ok": all(checks.values())}


def task_levels(task):
    return {"D": [f"{task}_{D.DEEPEST[task]}"], "O": [f"{task}_{d}" for d in D.OOD[task]]}


def verdict(arm_items, c1_items, task, man, rng):
    out = {}
    for m, levels in task_levels(task).items():
        floor = float(np.average([man[k]["floor"] for k in levels], weights=[man[k]["n"] for k in levels]))
        out[m] = decide(arm_items, c1_items, levels, floor, rng)
    out["helps"] = out["D"]["ok"] and out["O"]["ok"]  # original rule
    # amended rule: D only has to be non-inferior (seed means; 1e-9 keeps an exact -1.0 pp inside), O is unchanged
    out["D_noninferior"] = bool(out["D"]["gain"] >= -D_MARGIN - 1e-9)
    out["helps_amended"] = out["D_noninferior"] and out["O"]["ok"]
    return out


# --------------------------------------------------------------- reports ---
def cmd_calib():
    man = manifest()
    runs = {}
    for name in ("teacher", "distill_1B", "math_distill_100M"):
        d = latest(os.path.join(R, "calib", f"{name}_2*"))
        if d:
            runs[name] = load_run(d)[0]
    assert runs, "no calibration runs"
    L = ["# Calibration: 5-shot accuracy per depth (%, +- SE)", "",
         "`*` = above chance by 2 SE; `**` = also above the floor by 2 SE.", ""]
    for task in ("chains", "proofwriter", "clutrr"):
        levels = sorted((k for k in man if k.startswith(task + "_")), key=lambda k: int(k.rsplit("_", 1)[1]))
        L += [f"## {task}", "", "| depth | n | chance | floor | " + " | ".join(runs) + " |",
              "|---" * (4 + len(runs)) + "|"]
        for k in levels:
            f = man[k]
            cells = []
            for res in runs.values():
                if k not in res:
                    cells.append("n/a")
                    continue
                m = res[k]
                low = m["acc"] - 2 * m["se"]
                mark = " **" if low > max(f["floor"], f["chance"]) else (" *" if low > f["chance"] else "")
                cells.append(f"{100 * m['acc']:.1f} +- {100 * m['se']:.1f}{mark}")
            L.append(f"| {k.rsplit('_', 1)[1]} | {f['n']} | {100 * f['chance']:.1f} | {100 * f['floor']:.1f} | "
                     + " | ".join(cells) + " |")
        L.append("")
    text = "\n".join(L)
    open(os.path.join(R, "CALIBRATION.md"), "w").write(text)
    print(text)


def cmd_gate():
    man, run = manifest(), arm_run("C1", 0)
    assert run, "evaluate ARM=C1 SEED=0 first"
    passed = []
    for task in ("chains", "proofwriter"):
        k = task_levels(task)["D"][0]
        m = run[0][k]
        ok = m["acc"] - 2 * m["se"] > man[k]["floor"]
        passed.append(ok)
        print(f"C1 s0 {k}: {100 * m['acc']:.1f} +- {100 * m['se']:.1f}% vs floor {100 * man[k]['floor']:.1f}% -> "
              f"{'above' if ok else 'at the floor'}")
    print("GATE PASSED: continue with the other runs." if any(passed) else
          "GATE FAILED: at the floor on both tasks. Stop and revisit the budget or format (PREREG.md).")


def plots(runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for i, (task, depths) in enumerate((("chains", D.CHAIN_EVAL_DEPTHS), ("proofwriter", D.PW_EVAL_DEPTHS))):
        for arm in ARMS:
            seeds = [runs[arm, s] for s in SEEDS if (arm, s) in runs]
            if seeds:
                y = [100 * np.mean([r[0][f"{task}_{d}"]["acc"] for r in seeds]) for d in depths]
                ax[i].plot(depths, y, marker="o", label=f"{arm} ({len(seeds)} seed{'s' * (len(seeds) > 1)})")
        man = manifest()
        ax[i].plot(depths, [100 * man[f"{task}_{d}"]["floor"] for d in depths], "k:", label="floor")
        ax[i].axvline(D.DEEPEST[task] + 0.5, color="grey", lw=0.8)
        ax[i].set(title=f"{task} (zero-shot)", xlabel="depth", ylabel="accuracy %")
        ax[i].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(R, "depth.png"), dpi=150)
    plt.close(fig)


def yes(ok):
    return "HELPS" if ok else "no effect established"


def verdict_sections(results):
    """results: {arm: {task: verdict()} or None if a seed of the arm or of C1 is missing}."""
    L = [f"## Primary verdict (decisive): {PRIMARY_TASK}, amended rule", "",
         "D gain >= -1.0 pp (non-inferiority) and all four checks on O.", "",
         "| arm | verdict | D gain (pp) | D non-inferior | O passes |", "|---" * 5 + "|"]
    for a, r in results.items():
        if r is None:
            L.append(f"| {a} | no verdict (a seed of {a} or C1 is missing) | n/a | n/a | n/a |")
            continue
        v = r[PRIMARY_TASK]
        L.append(f"| {a} | **{yes(v['helps_amended'])}** | {100 * v['D']['gain']:+.2f} | "
                 f"{'yes' if v['D_noninferior'] else 'no'} | {'yes' if v['O']['ok'] else 'no'} |")
    L += ["", "## All verdicts under both rules", "",
          "Only the chains verdict under the amended rule is decisive. ProofWriter is non-decisive because C1 is "
          "saturated; the original rule is shown for the record.", "",
          "| arm | task | original rule | amended rule |", "|---" * 4 + "|"]
    for a, r in results.items():
        for task, v in (r or {}).items():
            amended = "decisive" if task == PRIMARY_TASK else "non-decisive"
            L.append(f"| {a} | {task} | {yes(v['helps'])} (non-decisive) | {yes(v['helps_amended'])} ({amended}) |")
    return L


def chains_curve(runs):
    """Secondary, not decisive: chains accuracy by out-of-distribution depth for every arm (table + chains_ood.png)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    depths = D.OOD["chains"]
    L = ["## Secondary (not decisive): chains accuracy % by depth " + f"{depths[0]}-{depths[-1]}", "",
         "| arm | seeds | " + " | ".join(map(str, depths)) + " |", "|---" * (2 + len(depths)) + "|"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for a in ARMS:
        seeds = [s for s in SEEDS if (a, s) in runs]
        if not seeds:
            L.append(f"| {a} | none | " + " | ".join("n/a" for _ in depths) + " |")
            continue
        acc = np.array([[100 * runs[a, s][0][f"chains_{d}"]["acc"] for d in depths] for s in seeds])
        for s, row in zip(seeds, acc):
            L.append(f"| {a} | s{s} | " + " | ".join(f"{x:.1f}" for x in row) + " |")
        if len(seeds) > 1:
            L.append(f"| {a} | mean | " + " | ".join(f"{x:.1f}" for x in acc.mean(axis=0)) + " |")
        ax.plot(depths, acc.mean(axis=0), marker="o", label=f"{a} ({len(seeds)} seed{'s' * (len(seeds) > 1)})")
    ax.set(title="chains, unseen depths (secondary)", xlabel="depth", ylabel="accuracy %", xticks=list(depths))
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(R, "chains_ood.png"), dpi=150)
    plt.close(fig)
    return L


def cmd_all():
    man = manifest()
    runs = {(a, s): r for a in ARMS for s in SEEDS if (r := arm_run(a, s))}
    assert runs, "no evaluated final models"
    rng = np.random.default_rng(0)
    L = ["# Loops for reasoning depth: results", "", "Rule: PREREG.md. Zero-shot, training format.", ""]
    for a in ARMS:
        for s in SEEDS:
            if os.path.exists(os.path.join(ROOT, "models", f"depth_{a}_s{s}", "ABORTED.json")):
                L.append(f"**WARNING: depth_{a}_s{s} was aborted during training.**")

    for task, depths in (("chains", D.CHAIN_EVAL_DEPTHS), ("proofwriter", D.PW_EVAL_DEPTHS)):
        L += [f"## {task}: accuracy % by depth, final checkpoints", "",
              "| run | " + " | ".join(map(str, depths)) + " |", "|---" * (1 + len(depths)) + "|",
              "| floor | " + " | ".join(f"{100 * man[f'{task}_{d}']['floor']:.1f}" for d in depths) + " |"]
        for (a, s), r in runs.items():
            L.append(f"| {a} s{s} | " + " | ".join(f"{100 * r[0][f'{task}_{d}']['acc']:.1f}" for d in depths) + " |")
        L.append("")

    checks = ["## Verdicts: checks per metric", "",
          "The four checks on D and O are the original rule. The amended rule replaces the D checks by non-inferiority.", "",
          "| arm | task | metric | arm s0 / s1 | C1 s0 / s1 | gain (pp) [95% CI] | 2 x seed diff | margin | both seeds | CI>0 | above floor |",
          "|---" * 11 + "|"]
    results = {}
    for a in ARMS[1:]:
        if not all((x, s) in runs for x in (a, "C1") for s in SEEDS):
            results[a] = None
            continue
        results[a] = {}
        for task in ("chains", "proofwriter"):
            v = results[a][task] = verdict([runs[a, s][1] for s in SEEDS], [runs["C1", s][1] for s in SEEDS], task, man, rng)
            for m in ("D", "O"):
                x = v[m]
                pair = lambda p: " / ".join(f"{100 * q:.1f}" for q in p)
                yn = lambda k: "yes" if x[f"ok_{k}"] else "no"
                checks.append(f"| {a} | {task} | {m} | {pair(x['arm'])} | {pair(x['c1'])} | {100 * x['gain']:+.2f} "
                         f"[{100 * x['ci'][0]:+.2f}, {100 * x['ci'][1]:+.2f}] | {200 * x['seed_diff']:.2f} | "
                         f"{yn('margin')} | {yn('both_seeds')} | {yn('ci')} | {yn('above_floor')} |")
    L += verdict_sections(results) + [""] + chains_curve(runs) + [""] + checks
    L += ["", "## Snapshots (descriptive): D and O accuracy %", "",
                           "| run | tokens | chains D | chains O | proofwriter D | proofwriter O |", "|---" * 6 + "|"]
    for (a, s), final in runs.items():
        for tag in (10, 20, 30, None):
            r = final if tag is None else arm_run(a, s, tag)
            if r:
                v = [100 * level_value(r[1], lv)[0] for t in ("chains", "proofwriter") for lv in task_levels(t).values()]
                L.append(f"| {a} s{s} | {f'{tag}M' if tag else 'final'} | " + " | ".join(f"{x:.1f}" for x in v) + " |")

    L += ["", "## Forgetting (KL to teacher, lower is better)", "", "| run | finemath KL | fineweb KL |", "|---|---|---|"]
    kl = {}
    for a, s in runs:
        for st in ("finemath", "fineweb"):
            f = os.path.join(R, "arms", f"{a}_s{s}", "heldout", st, f"depth_{a}_s{s}.json")
            if os.path.exists(f):
                kl[a, s, st] = json.load(open(f))["kl"]
        L.append(f"| {a} s{s} | " + " | ".join(f"{kl[a, s, st]:.4f}" if (a, s, st) in kl else "n/a"
                                            for st in ("finemath", "fineweb")) + " |")
    for a in ARMS[1:]:
        for st in ("finemath", "fineweb"):
            if all((x, s, st) in kl for x in (a, "C1") for s in SEEDS):
                gap = np.mean([kl[a, s, st] for s in SEEDS]) - np.mean([kl["C1", s, st] for s in SEEDS])
                if gap > 2 * abs(kl["C1", 1, st] - kl["C1", 0, st]):
                    L.append(f"\n**Forgetting flag:** {a} {st} KL is {gap:+.4f} worse than C1.")

    from collect_core_loop import arith_summary, samples
    L += ["", "## Arithmetic A and asdiv_spaced (5-shot lm_eval, final models; descriptive)", "",
          "| run | A % | asdiv_spaced % |", "|---|---|---|"]
    for a, s in runs:
        root, name = os.path.join(R, "arms", f"{a}_s{s}"), f"depth_{a}_s{s}"
        ar = arith_summary(samples(root, name, "arith"))
        asd = samples(root, name, "asdiv_spaced")
        L.append(f"| {a} s{s} | " + (f"{100 * ar['A'][0]:.1f} +- {100 * ar['A'][1]:.1f}" if ar else "n/a") + " | "
                 + (f"{100 * asd['asdiv_spaced'][0].mean():.1f}" if "asdiv_spaced" in asd else "n/a") + " |")

    sweeps = {}
    for a, s in runs:
        d = latest(os.path.join(R, "arms", f"{a}_s{s}", "tsweep", f"depth_{a}_s{s}_2*"))
        if d:
            sweeps[a, s] = json.load(open(os.path.join(d, "results.json")))["by_T"]
    if sweeps:
        L += ["", "## Test-time T sweep (descriptive): D / O accuracy %", ""]
        for task in ("chains", "proofwriter"):
            Ts = sorted(next(iter(sweeps.values())), key=int)
            L += [f"### {task}", "", "| run | " + " | ".join(f"T={t}" for t in Ts) + " |", "|---" * (1 + len(Ts)) + "|"]
            for (a, s), by in sweeps.items():
                cells = [" / ".join(f"{100 * np.average([by[t][k]['acc'] for k in lv], weights=[by[t][k]['n'] for k in lv]):.1f}"
                                    for lv in task_levels(task).values()) for t in Ts]
                L.append(f"| {a} s{s} | " + " | ".join(cells) + " |")
            L.append("")
    plots(runs)
    text = "\n".join(L) + "\n"
    open(os.path.join(R, "RESULTS.md"), "w").write(text)
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["calib", "gate", "all"])
    {"calib": cmd_calib, "gate": cmd_gate, "all": cmd_all}[p.parse_args().cmd]()


if __name__ == "__main__":
    main()
