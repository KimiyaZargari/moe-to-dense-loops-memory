#!/usr/bin/env python3
"""
Plot lm-evaluation-harness results as a slide-ready horizontal bar chart.

Each --series is one bar colour: a label plus one or more result folders whose
results.json files are merged (e.g. a knowledge run + a reasoning run). With
several series, each task gets one grouped bar per series.

Usage:
  # the baseline figure (knowledge + reasoning runs merged into one series)
  python scripts/plot_results.py \
      --series "Granite MoE=results/baseline_knowledge_medium2_20261103T131441Z,results/baseline_reasoning_medium_20261103T145939Z" \
      --caption "First-N subsets, except GSM8K and Winogrande (full sets)." \
      --out figures/baseline_results

  # compare stages; label is optional (defaults to the first folder's name)
  python scripts/plot_results.py \
      --series "Teacher=results/baseline_knowledge_*,results/baseline_reasoning_*" \
      --series "Dense 200M=results/distill_200M_knowledge_*,results/distill_200M_reasoning_*" \
      --out figures/teacher_vs_dense

  # pick tasks explicitly (lm_eval task names; any task in results.json works)
  python scripts/plot_results.py --series results/loop_r1_x --tasks arc_easy,hellaswag

Folder arguments accept globs. If several folders in one series report the same
task, the later one wins. Tasks known to TASKS below get a display name, chosen
metric and chance marker; any other task is plotted with its first available
primary metric and no chance marker. Add a row to TASKS to customise one.
Output: <out>.png and <out>.svg (transparent background).
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import blended_transform_factory

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# lm_eval task -> (display name, metric key in results.json, metric label, chance level or None).
# Order here is the default top-to-bottom order of the chart.
TASKS = {
    "arc_easy":          ("ARC-Easy",   "acc_norm,none",                      "normalised accuracy", 0.25),
    "arc_challenge":     ("ARC-Challenge", "acc_norm,none",                   "normalised accuracy", 0.25),
    "mmlu_continuation": ("MMLU",       "acc,none",                           "accuracy",            0.25),
    "triviaqa":          ("TriviaQA",   "exact_match,remove_whitespace",      "exact match",         None),
    "gsm8k":             ("GSM8K",      "exact_match,strict-match",           "exact match, strict", None),
    "hellaswag":         ("HellaSwag",  "acc_norm,none",                      "normalised accuracy", 0.25),
    "winogrande":        ("Winogrande", "acc,none",                           "accuracy",            0.5),
    "piqa":              ("PIQA",       "acc_norm,none",                      "normalised accuracy", 0.5),
}
# Fallback metric preference for tasks not listed above.
FALLBACK_METRICS = ("exact_match,flexible-extract", "exact_match,strict-match", "exact_match,none",
                    "acc_norm,none", "acc,none")

# No orange here: orange is reserved for the chance marker.
PALETTE = ["#3573DF", "#2E9E6B", "#8E5BD0", "#C9A227", "#D0455F", "#5B6B7F"]
ERR_COLOR = INK = "#16202E"
CHANCE_COLOR = "#EA6C13"
GREY = "#8A8A8A"


def pick_font():
    available = {f.name for f in fm.fontManager.ttflist}
    for name in ("IBM Plex Sans", "Arial", "Helvetica"):
        if name in available:
            return name
    return "sans-serif"


def parse_series(spec):
    """'Label=dir1,dir2' or 'dir1,dir2' -> (label, [dirs]) with globs expanded."""
    label, _, paths = spec.partition("=") if "=" in spec else ("", "", spec)
    dirs = []
    for pat in paths.split(","):
        matches = sorted(glob.glob(pat.strip()))
        if not matches:
            raise SystemExit(f"no folder matches {pat!r}")
        dirs += matches
    return label or os.path.basename(dirs[0].rstrip("/")), dirs


def load_series(dirs):
    """Merge the `results` dicts of every folder (later folders override earlier ones)."""
    merged = {}
    for d in dirs:
        f = os.path.join(d, "results.json")
        if not os.path.exists(f):
            raise SystemExit(f"missing {f}")
        with open(f) as fh:
            merged.update(json.load(fh)["results"])
    return merged


def task_spec(task, results_list):
    """(display name, metric key, metric label, chance) for a task, with fallback for unknown ones."""
    if task in TASKS:
        return TASKS[task]
    for res in results_list:
        for key in FALLBACK_METRICS:
            if key in res.get(task, {}):
                return task, key, key.split(",")[0].replace("_", " "), None
    return None


def collect(series, tasks):
    """Rows: dict(name, metric, chance, vals=[(val, se)|None per series]) for tasks found in any series."""
    results_list = [r for _, r in series]
    rows = []
    for t in tasks:
        spec = task_spec(t, results_list)
        if spec is None:
            continue
        name, key, mlabel, chance = spec
        vals = []
        for _, res in series:
            m = res.get(t, {})
            vals.append((m[key], m.get(key.replace(",", "_stderr,"), 0.0)) if key in m else None)
        if any(vals):
            rows.append(dict(name=name, metric=mlabel, chance=chance, vals=vals))
    return rows


def plot(rows, labels, caption, out):
    import matplotlib as mpl
    mpl.rcParams["font.family"] = pick_font()
    S, n = len(labels), len(rows)
    rows = rows[::-1]  # first task at the top of the horizontal chart

    fig, ax = plt.subplots(figsize=(16, 0.75 * n * max(1.0, 0.6 * S) + 0.1))
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)

    spacing = 0.85 * max(1.0, 0.6 * S)
    ypos = np.arange(n) * spacing
    group_h = 0.42 * max(1.0, 0.6 * S)
    bar_h = group_h / S
    label_fs = 12.5 if S == 1 else 10.5

    top = 0.0
    for i, row in enumerate(rows):
        for s, v in enumerate(row["vals"]):
            if v is None:
                continue
            val, se = v
            y = ypos[i] + (S - 1 - s - (S - 1) / 2) * bar_h  # series 0 on top within a group
            ax.barh(y, val, height=bar_h * 0.92, color=PALETTE[s % len(PALETTE)],
                    xerr=2 * se, zorder=3,
                    error_kw=dict(ecolor=ERR_COLOR, elinewidth=1.3, capsize=4 if S > 1 else 5, capthick=1.3))
            ax.text(val + 2 * se + 0.016, y, f"{val:.3f} ± {se:.3f}", va="center", ha="left",
                    fontsize=label_fs, color=INK, clip_on=False)
            top = max(top, val + 2 * se)
        if row["chance"] is not None:
            ax.plot([row["chance"]] * 2, [ypos[i] - group_h / 2, ypos[i] + group_h / 2], color=CHANCE_COLOR,
                    linewidth=3.0, zorder=5, solid_capstyle="butt", clip_on=False)

    trans = blended_transform_factory(ax.transAxes, ax.transData)
    for i, row in enumerate(rows):
        ax.text(-0.025, ypos[i] + 0.125, row["name"], va="center", ha="right", fontsize=14,
                fontweight="bold", color=INK, transform=trans, clip_on=False)
        ax.text(-0.025, ypos[i] - 0.125, row["metric"], va="center", ha="right", fontsize=10,
                color=GREY, transform=trans, clip_on=False, style="italic")

    xmax = 0.8 if top <= 0.75 else 1.0
    ax.set_xlim(0, xmax)
    ax.set_ylim(ypos[0] - spacing / 2, ypos[-1] + spacing / 2)
    ax.set_yticks([])
    ax.set_xticks(np.arange(0, xmax + 1e-9, 0.2))
    ax.tick_params(axis="x", labelsize=13, length=5, color=GREY)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(GREY)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.grid(False)

    if S > 1:
        handles = [plt.Rectangle((0, 0), 1, 1, color=PALETTE[s % len(PALETTE)]) for s in range(S)]
        fig.legend(handles, labels, loc="upper center", ncol=S, frameon=False, fontsize=12,
                   bbox_to_anchor=(0.54, 1.0))
    text = "Dark line: ±2 standard errors." + (" Orange tick: chance." if any(r["chance"] for r in rows) else "")
    fig.text(0.5, 0.012, f"{text} {caption}".strip(), ha="center", va="bottom", fontsize=10, color=GREY,
             style="italic")
    plt.subplots_adjust(left=0.30, right=0.78, top=0.95 if S == 1 else 0.90, bottom=0.12)

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    for ext, kw in (("png", dict(dpi=317)), ("svg", {})):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight", transparent=True, **kw)
        print(f"Saved {out}.{ext}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--series", action="append", required=True, metavar="[LABEL=]DIR[,DIR...]",
                   help="one bar colour; repeat for grouped bars. Globs allowed.")
    p.add_argument("--tasks", help="comma-separated lm_eval task names (default: every known task found)")
    p.add_argument("--caption", default="", help="extra text appended to the footnote")
    p.add_argument("--out", default=os.path.join(BASE, "figures", "results"),
                   help="output path without extension (default: figures/results)")
    args = p.parse_args()

    series = []
    for spec in args.series:
        label, dirs = parse_series(spec)
        series.append((label, load_series(dirs)))
    if args.tasks:
        tasks = [t.strip() for t in args.tasks.split(",")]
    else:
        tasks = [t for t in TASKS if any(t in res for _, res in series)]
    rows = collect(series, tasks)
    if not rows:
        raise SystemExit("none of the requested tasks were found in the given results")
    plot(rows, [label for label, _ in series], args.caption, args.out)


if __name__ == "__main__":
    main()
