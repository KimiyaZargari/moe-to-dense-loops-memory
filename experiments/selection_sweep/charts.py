"""Charts from results/selection_sweep/phase1.csv and jaccard_*.csv: PPL bars and the Jaccard heatmap."""
import csv
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = sys.argv[1] if len(sys.argv) > 1 else "results/selection_sweep"
rows = list(csv.DictReader(open(f"{out}/phase1.csv")))
for calib in ("full", "cap85k"):
    r = [x for x in rows if x["calib"] == calib]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    colors = {"paper": "#2a6fb0", "random": "#999999", "repo-reference": "#d98a2b"}
    ax.bar([x["method"] for x in r], [float(x["ppl"]) for x in r], color=[colors[x["kind"]] for x in r])
    ax.set_yscale("log"); ax.set_ylabel("WikiText-2 PPL (log), before distillation")
    ref = {x["method"]: float(x["ppl"]) for x in rows if x["kind"] == "reference"}
    ax.axhline(ref["teacher_moe"], color="k", ls="--", lw=1); ax.text(0, ref["teacher_moe"] * 1.15, "teacher MoE", fontsize=8)
    plt.xticks(rotation=40, ha="right"); ax.set_title(f"Pre-distillation PPL, K=k=8, calibration {calib}")
    plt.tight_layout(); plt.savefig(f"{out}/ppl_bars_{calib}.png", dpi=130); plt.close()
    names = [n for n in json.load(open(f"{out}/jaccard_names.json"))]
    M = np.loadtxt(f"{out}/jaccard_{calib}.csv", delimiter=",")
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right"); ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6, color="w" if M[i, j] < .6 else "k")
    plt.colorbar(im, label="mean per-layer Jaccard"); ax.set_title(f"Selection overlap (K=8), calibration {calib}")
    plt.tight_layout(); plt.savefig(f"{out}/jaccard_{calib}.png", dpi=130); plt.close()
print("charts written")
