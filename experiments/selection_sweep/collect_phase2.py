#!/usr/bin/env python
"""Rebuild results/selection_sweep/phase2_summary.csv from runs/*/results.json (+ Phase 1 PPL for the methods not distilled).

  python -m experiments.selection_sweep.collect_phase2 [--out results/selection_sweep]

Idempotent; safe to run at any time. Also prints paired-bootstrap differences (same held-out sequences) of loss and KL to the
single random run, with the reminder that one random run is a draw, not a noise estimate.
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

ORDER = ["DO-ACP", "ACP", "DO-CP", "SF", "RANDOM-S0", "CP"]
PHASE1_ONLY = {"PP": "pp", "PS": "ps", "RANDOM-S1": "random_s1", "repo-CP": "repo-cp", "repo-ACP": "repo-acp",
               "repo-DO-CP": "repo-do-cp", "repo-DO-ACP": "repo-do-acp"}
TASKS = ["winogrande", "hellaswag", "arc_easy", "arc_challenge", "mmlu"]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", default="results/selection_sweep")
    out = a.parse_args().out
    runs = {os.path.basename(os.path.dirname(p)): json.load(open(p)) for p in glob.glob(f"{out}/runs/*/results.json")}
    p1 = {r["method"]: r for r in csv.DictReader(open(f"{out}/phase1.csv")) if r["calib"] == "full"}
    cols = ["method", "status", "phase1_ppl_before_distillation", "heldout_nll", "nll_lo95", "nll_hi95", "heldout_kl", "kl_lo95", "kl_hi95",
            "wikitext2_ppl"] + [f"{t}_{s}" for t in TASKS for s in ("acc", "se")] + ["lm_eval_mean", "lm_eval_limit", "n_near_chance"]
    rows = []
    for m in ORDER:
        sel = {"RANDOM-S0": "random_s0"}.get(m, m.lower())
        row = {"method": m, "phase1_ppl_before_distillation": p1.get(sel, {}).get("ppl", "")}
        if m in runs:
            r = runs[m]
            h = r["heldout_fineweb"]
            row.update(status="distilled", heldout_nll=h["nll"]["value"], nll_lo95=h["nll"]["lo95"], nll_hi95=h["nll"]["hi95"],
                       heldout_kl=h["kl"]["value"], kl_lo95=h["kl"]["lo95"], kl_hi95=h["kl"]["hi95"], wikitext2_ppl=r["wikitext2"]["ppl"],
                       lm_eval_mean=r["lm_eval_mean_primary"], lm_eval_limit=r["lm_eval_limit"],
                       n_near_chance=sum(v["within_2se_of_chance"] for v in r["lm_eval"].values()))
            for t in TASKS:
                if t in r["lm_eval"]:
                    row[f"{t}_acc"], row[f"{t}_se"] = r["lm_eval"][t]["primary"], r["lm_eval"][t]["primary_stderr"]
        else:
            row["status"] = "pending"
        rows.append(row)
    for m, sel in PHASE1_ONLY.items():
        rows.append({"method": m, "status": "Phase 1 only, not distilled", "phase1_ppl_before_distillation": p1.get(sel, {}).get("ppl", "")})
    with open(f"{out}/phase2_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}/phase2_summary.csv ({len(runs)} distilled)")
    if "RANDOM-S0" in runs:
        rnd = np.load(f"{out}/heldout/fineweb/RANDOM-S0.npz")
        rng = np.random.default_rng(0)
        for m in ORDER:
            if m == "RANDOM-S0" or m not in runs:
                continue
            x = np.load(f"{out}/heldout/fineweb/{m}.npz")
            idx = rng.integers(0, len(x["n_tok"]), size=(10_000, len(x["n_tok"])))
            txt = []
            for k in ("nll_sum", "kl_sum"):
                d = (x[k][idx].sum(1) / x["n_tok"][idx].sum(1)) - (rnd[k][idx].sum(1) / rnd["n_tok"][idx].sum(1))
                pt = x[k].sum() / x["n_tok"].sum() - rnd[k].sum() / rnd["n_tok"].sum()
                txt.append(f"{k[:-4]} {pt:+.4f} [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}]")
            print(f"{m} - RANDOM-S0 (paired over sequences): " + "  ".join(txt))
        print("NOTE: one random run is one draw, not a noise estimate.")


if __name__ == "__main__":
    main()
