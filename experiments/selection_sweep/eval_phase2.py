#!/usr/bin/env python
"""Evaluate one distilled student; write results/selection_sweep/runs/<name>/results.json (written LAST: its existence = run done).

  python -m experiments.selection_sweep.eval_phase2 --name DO-ACP --model DIR --out results/selection_sweep

1. held-out FineWeb-Edu (data/heldout_fineweb_ids.pt, 1024-token packed sequences, docs >= 5M, never trained on): token-weighted
   NLL and KL(teacher || student) via scripts/eval_kl.py (unmodified), plus 95% bootstrap CIs resampling the SEQUENCES
   (the evaluation unit; they are cut from ~1.8k documents, so this is a slightly optimistic stand-in for resampling documents).
2. WikiText-2 test PPL (experiments/selection_sweep/ppl.py, same protocol as Phase 1).
3. lm_eval (python API): winogrande 5, hellaswag 10, arc_easy 25, arc_challenge 25, mmlu 5 shots; acc and acc_norm with stderr
   where the task has them; chance level and "within 2 SE of chance" flag.
Env: P2_LIMIT (lm_eval --limit, debugging only), P2_WT2_WINDOWS (first n WikiText-2 windows, debugging only), P2_TASKS (comma list).
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

TASKS = [("winogrande", 5, 0.5), ("hellaswag", 10, 0.25), ("arc_easy", 25, 0.25), ("arc_challenge", 25, 0.25), ("mmlu", 5, 0.25)]
PRIMARY = {"winogrande": "acc", "hellaswag": "acc_norm", "arc_easy": "acc_norm", "arc_challenge": "acc_norm", "mmlu": "acc"}


def bootstrap(npz, reps=10_000, seed=0):
    """Token-weighted NLL and KL with 95% percentile CIs over resampled sequences."""
    nll, kl, n = npz["nll_sum"], npz["kl_sum"], npz["n_tok"]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n), size=(reps, len(n)))
    out = {}
    for name, x in (("nll", nll), ("kl", kl)):
        draws = x[idx].sum(1) / n[idx].sum(1)
        out[name] = {"value": float(x.sum() / n.sum()), "lo95": float(np.percentile(draws, 2.5)), "hi95": float(np.percentile(draws, 97.5))}
    return out


def lm_eval_all(model_dir, limit, tasks, batch_size):
    import lm_eval

    res = {}
    for name, shots, chance in TASKS:
        if name not in tasks:
            continue
        t0 = time.time()
        r = lm_eval.simple_evaluate(model="hf", model_args=f"pretrained={model_dir},dtype=bfloat16", tasks=[name], num_fewshot=shots,
                                    batch_size=batch_size, limit=limit, log_samples=False)
        m = r["results"][name]
        row = {"shots": shots, "chance": chance, "seconds": round(time.time() - t0), "n_samples": r.get("n-samples", {}).get(name)}
        for key in ("acc", "acc_norm"):
            if key + ",none" in m:
                row[key] = m[key + ",none"]
                row[key + "_stderr"] = m.get(key + "_stderr,none")
        p = PRIMARY[name]
        row["primary_metric"] = p
        row["primary"], row["primary_stderr"] = row[p], row[p + "_stderr"]
        row["within_2se_of_chance"] = bool(abs(row["primary"] - chance) < 2 * row["primary_stderr"])
        res[name] = row
        print(f"  lm_eval {name} {shots}-shot: {p} {row['primary']:.4f} +- {row['primary_stderr']:.4f} ({row['seconds']}s)", flush=True)
    return res


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--name", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("--out", default="results/selection_sweep")
    a.add_argument("--teacher", default="ibm-granite/granite-3.1-1b-a400m-base")
    a.add_argument("--heldout", default="data/heldout_fineweb_ids.pt")
    a.add_argument("--meta", default="{}", help="JSON merged into results.json (run configuration)")
    args = a.parse_args()
    rd = os.path.join(args.out, "runs", args.name)
    os.makedirs(rd, exist_ok=True)
    limit = float(os.environ["P2_LIMIT"]) if os.environ.get("P2_LIMIT") else None
    limit = int(limit) if limit and limit >= 1 else limit
    tasks = os.environ.get("P2_TASKS", ",".join(t[0] for t in TASKS)).split(",")
    res = {"name": args.name, "model": args.model, "lm_eval_limit": limit, **json.loads(args.meta)}
    t0 = time.time()

    # 1. held-out loss / KL (scripts/eval_kl.py, unmodified; per-sequence arrays kept for paired comparisons)
    hd = os.path.join(args.out, "heldout")
    subprocess.run([sys.executable, "scripts/eval_kl.py", "eval", "--model", args.model, "--set", f"fineweb={args.heldout}",
                    "--out-dir", hd, "--teacher", args.teacher, "--batch-size", "2"], check=True, env={**os.environ, "PYTHONPATH": "."})
    base = os.path.basename(args.model.rstrip("/"))
    npz = np.load(os.path.join(hd, "fineweb", base + ".npz"))
    summ = json.load(open(os.path.join(hd, "fineweb", base + ".json")))
    bs = bootstrap(npz)
    assert abs(bs["nll"]["value"] - summ["nll"]) < 1e-9 and abs(bs["kl"]["value"] - summ["kl"]) < 1e-9
    res["heldout_fineweb"] = {"n_seq": summ["n_seq"], "n_scored_tokens": summ["n_scored_tokens"], "set_sha256": summ["set_sha256"],
                              "nll": bs["nll"], "kl": bs["kl"], "ppl": summ["ppl"], "bootstrap": "sequences, 10000 resamples, seed 0"}
    if base != args.name:  # per-sequence arrays under the run name (the unique key the summary looks up)
        for ext in ("npz", "json"):
            os.replace(os.path.join(hd, "fineweb", f"{base}.{ext}"), os.path.join(hd, "fineweb", f"{args.name}.{ext}"))
    print("held-out:", json.dumps(res["heldout_fineweb"]), flush=True)

    # 2. WikiText-2
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from experiments.selection_sweep import ppl as P

    tok = AutoTokenizer.from_pretrained(args.teacher)
    windows, _ = P.wikitext2_windows(tok)
    if os.environ.get("P2_WT2_WINDOWS"):
        windows = windows[: int(os.environ["P2_WT2_WINDOWS"])]
    m = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda()
    p, nll, n = P.ppl(m, windows)
    res["wikitext2"] = {"ppl": p, "nll": nll, "n_pred_tokens": n, "n_windows": len(windows)}
    del m
    torch.cuda.empty_cache()
    print(f"wikitext2 PPL {p:.3f}", flush=True)

    # 3. lm_eval
    res["lm_eval"] = lm_eval_all(args.model, limit, tasks, os.environ.get("P2_BATCH", "8"))
    prim = [v["primary"] for v in res["lm_eval"].values()]
    res["lm_eval_mean_primary"] = float(np.mean(prim))
    res["eval_seconds"] = round(time.time() - t0)
    json.dump(res, open(os.path.join(rd, "results.json"), "w"), indent=1)  # last: marks the run as done
    print("wrote", os.path.join(rd, "results.json"), flush=True)


if __name__ == "__main__":
    main()
