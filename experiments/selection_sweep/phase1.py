#!/usr/bin/env python
"""Phase 1: selections from the cached statistics, dense models built in memory, WikiText-2 PPL, regression check, overlap.

  python -m experiments.selection_sweep.phase1 [--out results/selection_sweep]

No calibration here (run_calibration.py ran once). No dense weights are written, except the regression reference that the
UNMODIFIED compress/moe_to_dense.py CLI writes to a scratch directory (--scratch) for the identity check.
"""
import argparse
import csv
import gc
import json
import os
import subprocess
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from compress.convert import convert
from compress.selection import select_experts
from experiments.selection_sweep import ppl as P
from experiments.selection_sweep import scores as S

K = 8
CALIBS = {"full": "calib/wikitext103_n512.pt", "cap85k": "calib/wikitext103_n512_cap85k.pt"}
METHODS = [("sf", 0), ("pp", 0), ("ps", 0), ("cp", 0), ("acp", 0), ("do-cp", 0), ("do-acp", 0),
           ("random", 0), ("random", 1), ("repo-cp", 0), ("repo-acp", 0), ("repo-do-cp", 0), ("repo-do-acp", 0)]


def build_dense(moe, sel, k=K):
    """compress.convert.convert (unmodified) + the rotary buffer in fp32.

    convert() casts the freshly built model with .to(bf16), which also truncates the non-persistent rotary inv_freq buffer
    to bf16; a checkpoint loaded with from_pretrained keeps it in fp32. Without this fix an in-memory model differs from
    its saved checkpoint by ~1e-3 relative in PPL.
    """
    dense, _ = convert(moe, sel, k)
    dense.model.rotary_emb = type(dense.model.rotary_emb)(config=dense.config)
    return dense


def name(m, seed):
    return f"random_s{seed}" if m == "random" else m


def kind(m):
    return "random" if m == "random" else "repo-reference" if m.startswith("repo-") else "paper"


def slot_share(d, sel):
    """Mean over layers of the fraction of the teacher's top-k routing slots that go to the kept experts (per calibration)."""
    return float(np.mean([d["sf"][l, s].sum().item() / K for l, s in enumerate(sel)]))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", default="results/selection_sweep")
    a.add_argument("--model", default="ibm-granite/granite-3.1-1b-a400m-base")
    a.add_argument("--scratch", default="/tmp/claude-24849/s/675392229119/scratchpad/regression")
    a.add_argument("--legacy-stats", default="models/granite_calib_stats.pt")
    a.add_argument("--student", default="models/distill_1B")
    args = a.parse_args()
    out = args.out
    os.makedirs(f"{out}/selections", exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    windows, n_ids = P.wikitext2_windows(tok)
    log = lambda *s: print(*s, flush=True)
    log(f"WikiText-2 test: {n_ids:,} tokens, {len(windows)} windows of <=2048 ({sum(len(w) - 1 for w in windows):,} predicted tokens)")
    moe = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)  # CPU copy: source of every conversion
    rows = []

    def evaluate(model):
        model = model.cuda()
        r = P.ppl(model, windows)
        model.cpu(); del model; gc.collect(); torch.cuda.empty_cache()
        return r

    # ---- references
    t_ppl, t_nll, n_pred = evaluate(AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16))
    rows.append(dict(method="teacher_moe", kind="reference", calib="-", calib_tokens="", seed="", ppl=t_ppl, nll=t_nll, n_pred=n_pred))
    log(f"teacher MoE PPL {t_ppl:.3f}")
    s_ppl, s_nll, _ = evaluate(AutoModelForCausalLM.from_pretrained(args.student, dtype=torch.bfloat16))
    rows.append(dict(method="distill_1B (distilled DO-ACP student)", kind="reference", calib="fineweb1M", calib_tokens=1002496, seed="", ppl=s_ppl, nll=s_nll, n_pred=n_pred))
    log(f"distilled student {args.student} PPL {s_ppl:.3f}")

    # ---- regression check: the existing pipeline vs. the new code path, on the EXISTING calibration stats
    legacy = torch.load(args.legacy_stats)
    ref_sel = json.load(open(f"{args.student}/selection.json"))["selection"]
    new_path_sel = S.select({"sf": legacy["freq"], "repo_stats": legacy}, "repo-do-acp", K)
    old_path_sel = select_experts(legacy, K, "do-acp", 1e-3)
    reg = {"selection_equals_student_selection_json": new_path_sel == ref_sel,
           "selection_equals_select_experts": new_path_sel == old_path_sel}
    os.makedirs(args.scratch, exist_ok=True)
    ref_dir = f"{args.scratch}/doacp_cli"
    subprocess.run([sys.executable, "-m", "compress.moe_to_dense", "--stats", args.legacy_stats, "--method", "do-acp",
                    "--out", ref_dir], check=True, env={**os.environ, "PYTHONPATH": "."}, stdout=subprocess.DEVNULL)
    cli_sel = json.load(open(f"{ref_dir}/selection.json"))["selection"]
    dense_new = build_dense(moe, new_path_sel)
    dense_cli = AutoModelForCausalLM.from_pretrained(ref_dir, dtype=torch.bfloat16)
    sd_new, sd_cli = dense_new.state_dict(), dense_cli.state_dict()
    reg["selection_equals_cli_selection_json"] = new_path_sel == cli_sel
    reg["weights_bit_identical_to_cli_checkpoint"] = all(torch.equal(sd_new[k], sd_cli[k]) for k in sd_cli) and set(sd_new) == set(sd_cli)
    p_new = evaluate(dense_new)
    p_cli = evaluate(dense_cli)
    reg.update(ppl_new_pipeline=p_new[0], ppl_cli_checkpoint=p_cli[0], ppl_abs_diff=abs(p_new[0] - p_cli[0]))
    log("regression:", json.dumps(reg))
    json.dump(reg, open(f"{out}/regression_check.json", "w"), indent=1)
    rows.append(dict(method="repo-do-acp@fineweb1M (existing checkpoint rebuilt by CLI)", kind="reference", calib="fineweb1M", calib_tokens=1002496, seed="", ppl=p_cli[0], nll=p_cli[1], n_pred=n_pred))
    if not (reg["selection_equals_student_selection_json"] and reg["weights_bit_identical_to_cli_checkpoint"] and reg["ppl_abs_diff"] < 1e-6 * p_cli[0]):
        log("REGRESSION CHECK FAILED - stopping before the sweep"); json.dump(rows, open(f"{out}/phase1_partial.json", "w"), default=float); sys.exit(1)
    del dense_cli, dense_new

    # ---- the sweep, once per calibration file
    all_sel = {}
    for cname, path in CALIBS.items():
        raw = torch.load(f"{out}/{path}", weights_only=False)  # our own cache
        d = S.derive(raw)
        tokens = raw["meta"]["tokens"]
        sels = {}
        for m, seed in METHODS:
            n = name(m, seed)
            sel = S.select(d, m, K, seed)
            sels[n] = sel
            dense = build_dense(moe, sel)
            p, nll, npred = evaluate(dense)
            rows.append(dict(method=n, kind=kind(m), calib=cname, calib_tokens=tokens, seed=seed if m == "random" else "",
                             ppl=p, nll=nll, n_pred=npred, kept_slot_share=slot_share(d, sel)))
            log(f"[{cname}] {n:12s} PPL {p:12.2f}  kept routing-slot share {rows[-1]['kept_slot_share']:.3f}")
            os.makedirs(f"{out}/selections/{cname}", exist_ok=True)
            json.dump({"method": n, "k": K, "calibration": path, "calib_tokens": tokens, "selection": sel}, open(f"{out}/selections/{cname}/{n}.json", "w"))
        all_sel[cname] = sels
        names, M = S.jaccard_matrix(sels)
        np.savetxt(f"{out}/jaccard_{cname}.csv", M, delimiter=",", header=",".join(names), fmt="%.4f")
        ov = np.array([[np.mean([len(set(sels[x][l]) & set(sels[y][l])) / K for l in range(len(sels[x]))]) for y in names] for x in names])
        np.savetxt(f"{out}/overlap_fraction_{cname}.csv", ov, delimiter=",", header=",".join(names), fmt="%.4f")
        json.dump(names, open(f"{out}/jaccard_names.json", "w"))
    # selections of the main calibration vs. the cap85k one (calibration sensitivity), per method
    sens = {n: float(np.mean([len(set(all_sel["full"][n][l]) & set(all_sel["cap85k"][n][l])) / K for l in range(len(all_sel["full"][n]))])) for n in all_sel["full"]}
    json.dump(sens, open(f"{out}/calibration_sensitivity_full_vs_cap85k.json", "w"), indent=1)
    with open(f"{out}/phase1.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "kind", "calib", "calib_tokens", "seed", "ppl", "nll", "n_pred", "kept_slot_share"])
        w.writeheader(); w.writerows(rows)
    log("wrote", f"{out}/phase1.csv")


if __name__ == "__main__":
    main()
