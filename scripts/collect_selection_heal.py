#!/usr/bin/env python
"""Tables and pre-registered verdict of results/selection_heal/PREREG.md (healing of the cp vs the doacp selection).

Reads what COMMANDS.md writes under results/selection_heal/ (heldout/, lm_eval/, synthetic/, runs/) plus the screening
runs of teacher and math_distill_100M; writes results/selection_heal/RESULTS.md. Gaps are cp - doacp of the seed means.
The verdict uses GSM8K gold NLL and FineWeb-Edu KL at 100M only; everything else is descriptive.
"""
import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np

import collect_heal_loop as H
import collect_math_distill as M

ROOT = Path(__file__).resolve().parent.parent
SELS, SEEDS, POINTS = ("doacp", "cp"), (0, 1), (0, 20, 50, 100)
DENSE = {"doacp": "granite-1b-dense-doacp-k8", "cp": "granite-1b-dense-cp-k8"}
TASKS = H.PRIMARY + H.SECONDARY
SETS = ("gsm8k", "finemath", "fineweb")
MARGIN, MARGIN_WEB = 0.02, 0.01
PRIMARY, WEB = "GSM8K gold NLL", "FineWeb-Edu KL"
DEPTHS, ADD_N = M.MAIN_DEPTHS, M.ADD_N
# measure -> (scale, decimals) for display; accuracies are shown in %
NLL, ACC = (1, 4), (100, 2)
MEASURES = {PRIMARY: NLL, "finemath KL": NLL, WEB: NLL,
            "arithmetic A %": ACC, "arithmetic mean of 10 %": ACC, "arithmetic gold NLL": NLL,
            "asdiv_spaced %": ACC, "asdiv_spaced gold NLL": NLL,
            "V: chains depth 2-6 %": ACC, "addition mean %": ACC, "addition gold NLL": NLL}
for _t in TASKS:
    MEASURES[f"{_t} balanced %"] = ACC
    MEASURES[f"{_t} accuracy %"] = ACC


def model_name(sel, seed, point):
    if point == 0:
        return DENSE[sel]  # one starting model, shared by both seeds
    return f"heal_{sel}_s{seed}" + ("" if point == 100 else f"_ckpt_{point}M")


def latest(pattern, need="results.json"):
    d = [x for x in sorted(glob.glob(pattern)) if os.path.exists(os.path.join(x, need))]
    return d[-1] if d else None


def npz(root, s, name):
    path = os.path.join(root, "heldout", s, name + ".npz")
    if not os.path.exists(path):
        return None
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def measures(root, runs_dir, name):
    """{measure: value} of one model; measures without complete data are left out."""
    out = {}
    for s, label, key in (("gsm8k", PRIMARY, 1), ("finemath", "finemath KL", 0), ("fineweb", WEB, 0)):
        z = npz(root, s, name)
        if z:
            out[label] = float(M.agg(z)[key])
    d = latest(os.path.join(root, "lm_eval", f"{name}_arith_2*"))
    if d:
        files = {t: os.path.join(d, f"samples_arithmetic_{t}.jsonl") for t in M.ARITH}
        a = {t: M.samples_stats(f) for t, f in files.items() if os.path.exists(f)}
        if all(t in a for t in M.MAIN_ARITH):
            out["arithmetic A %"] = float(np.mean([a[t][0] for t in M.MAIN_ARITH]))
        if len(a) == len(M.ARITH):
            out["arithmetic mean of 10 %"] = float(np.mean([x[0] for x in a.values()]))
            out["arithmetic gold NLL"] = float(sum(x[2] * x[4] for x in a.values()) / sum(x[4] for x in a.values()))
    d = latest(os.path.join(root, "lm_eval", f"{name}_asdiv_spaced_2*"))
    if d:
        x = M.samples_stats(os.path.join(d, "samples_asdiv_spaced.jsonl"))
        out["asdiv_spaced %"], out["asdiv_spaced gold NLL"] = float(x[0]), float(x[2])
    d = latest(os.path.join(root, "synthetic", f"{name}_2*"))
    if d:
        with open(os.path.join(d, "results.json")) as fh:
            r = json.load(fh)
        out["V: chains depth 2-6 %"] = float(np.mean([r[f"varassign_depth{k}"]["argmax_acc"] for k in DEPTHS]))
        out["addition mean %"] = float(np.mean([r[f"addition_n{k}"]["greedy_acc"] for k in ADD_N]))
        out["addition gold NLL"] = float(np.mean([r[f"addition_n{k}"]["nll_mean"] for k in ADD_N]))
    for t in TASKS:
        r = H.load(runs_dir, name, t)
        if r:
            out[f"{t} balanced %"], out[f"{t} accuracy %"] = H.balanced(r), H.acc_se(r["ok"])[0]
    return out


def check_same_items(root, runs_dir, ref_runs, names):
    """All models must have been scored on the same held-out sequences and the same task items."""
    for s in SETS:
        have = [(n, z) for n in names if (z := npz(root, s, n))]
        for n, z in have[1:]:
            assert np.array_equal(z["n_tok"], have[0][1]["n_tok"]), f"{s}: {n} scored other sequences"
    for t in TASKS:
        have = [(n, r) for n in names if (r := H.load(runs_dir, n, t))]
        have += [(n, r) for n in H.REFS if (r := H.load(ref_runs, n, t))]
        for n, r in have[1:]:
            assert (r["ids"], r["gold"]) == (have[0][1]["ids"], have[0][1]["gold"]), f"{t}: {n} saw other items"


def seed_mean(vals, sel, point, m):
    """Mean over the seeds that have the measure (the 0-token model counts once); None if none has it."""
    xs = [vals[n][m] for n in dict.fromkeys(model_name(sel, s, point) for s in SEEDS) if m in vals[n]]
    return float(np.mean(xs)) if xs else None


def gap(vals, point, m):
    cp, do = seed_mean(vals, "cp", point, m), seed_mean(vals, "doacp", point, m)
    return None if cp is None or do is None else cp - do


def retained(vals, m):
    """(gap at 0, gap at 100M, share retained); the share is None without a starting gap."""
    g0, g1 = gap(vals, 0, m), gap(vals, 100, m)
    share = None if g0 is None or g1 is None or abs(g0) < 1e-12 else g1 / g0
    return g0, g1, share


def judge(root, vals):
    """The rule of PREREG.md at 100M. cp s1 may be missing (cp s0 then stands for cp); anything else: no verdict."""
    def ok(sel, seed):
        v = vals[model_name(sel, seed, 100)]
        return PRIMARY in v and WEB in v

    if not (ok("doacp", 0) and ok("doacp", 1) and ok("cp", 0)):
        return None
    seeds = {"doacp": SEEDS, "cp": SEEDS if ok("cp", 1) else (0,)}
    v = {m: {s: [vals[model_name(s, i, 100)][m] for i in seeds[s]] for s in SELS} for m in (PRIMARY, WEB)}
    delta = {m: float(np.mean(v[m]["cp"]) - np.mean(v[m]["doacp"])) for m in v}
    d = {m: max(max(x) - min(x) for x in v[m].values()) for m in v}  # larger seed difference of the two selections
    margin, margin_web = max(2 * d[PRIMARY], MARGIN), max(2 * d[WEB], MARGIN_WEB)
    z = {}
    for s in SELS:
        runs = [npz(root, "gsm8k", model_name(s, i, 100)) for i in seeds[s]]
        z[s] = {"nll_sum": np.mean([r["nll_sum"] for r in runs], axis=0), "n_tok": runs[0]["n_tok"]}
    _, lo, hi = M.boot_delta(z["cp"], z["doacp"], "nll_sum", reps=H.REPS, seed=H.SEED)
    cond = {}
    for win, lose, sign in (("cp", "doacp", 1), ("doacp", "cp", -1)):  # sign * delta < 0 means `win` is better
        cond[win] = {"margin": bool(sign * delta[PRIMARY] < -margin),
                     "all seeds": bool(max(v[PRIMARY][win]) < min(v[PRIMARY][lose])),
                     "95% CI": bool(hi < 0 if sign == 1 else lo > 0),
                     "FineWeb-Edu": bool(sign * delta[WEB] <= margin_web)}
    verdict = "no difference established"
    for s in SELS:
        c = cond[s]
        if c["margin"] and c["all seeds"] and c["95% CI"]:
            verdict = f"{s} ends better" if c["FineWeb-Edu"] else f"mixed ({s} better on GSM8K, fails on FineWeb-Edu)"
    return {"verdict": verdict, "values": v, "delta": delta, "d": d, "margin": margin, "margin_web": margin_web,
            "ci": (lo, hi), "cond": cond, "one_cp_seed": len(seeds["cp"]) == 1}


def fmt(m, x, sign=False):
    if x is None:
        return "n/a"
    scale, dec = MEASURES[m]
    return format(scale * x, f"{'+' if sign else ''}.{dec}f")


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"] + ["| " + " | ".join(r) + " |" for r in rows]


def report(vals, refs, j):
    L = ["# Matched healing: cp vs doacp (rule: PREREG.md)", "",
         "Gap = mean(cp) - mean(doacp) over seeds. NLL / KL: lower is better (negative gap favours cp); accuracies (%): "
         "higher is better (positive gap favours cp).", "",
         "**Seen before the rule was written:** at 0 tokens cp already had a 2.24-nat head start on the primary measure "
         "(GSM8K gold NLL 6.86 vs 9.10, selection comparison).", ""]
    missing = [n for n, v in vals.items() if len(v) < len(MEASURES)]
    if missing:
        L += ["**Incomplete (models with missing measures):** " + ", ".join(missing), ""]

    L += ["## Verdict (primary: GSM8K gold NLL at 100M)", ""]
    if j is None:
        L += ["**No verdict:** doacp s0, doacp s1 or cp s0 has no 100M GSM8K / FineWeb-Edu evaluation.", ""]
    else:
        L += [f"**{j['verdict']}**" + (" (cp s1 missing: cp s0 alone)" if j["one_cp_seed"] else ""), ""]
        rows = []
        for m in (PRIMARY, WEB):
            v = j["values"][m]
            cells = [" / ".join(fmt(m, x) for x in v[s]) for s in SELS]
            rows.append([m] + cells + [fmt(m, j["delta"][m], True), fmt(m, j["d"][m])])
        L += table(["measure", "doacp s0 / s1", "cp s0 / s1", "gap", "d (larger seed diff)"], rows)
        L += ["", f"Margin on GSM8K = max(2d, {MARGIN}) = {j['margin']:.4f}; FineWeb-Edu allowance = "
              f"max(2d, {MARGIN_WEB}) = {j['margin_web']:.4f}; paired bootstrap 95% CI of the GSM8K gap: "
              f"[{j['ci'][0]:+.4f}, {j['ci'][1]:+.4f}].", ""]
        keys = list(j["cond"]["cp"])
        L += table(["direction"] + keys, [[f"{s} better"] + ["yes" if j["cond"][s][k] else "no" for k in keys]
                                          for s in SELS])
        L.append("")

    L += ["## Primary gap over healing (descriptive)", "",
          "A gap that shrinks with tokens means the 100M verdict may not hold for longer healing. The 20M and 50M points "
          "are snapshots on the 100M LR schedule.", ""]
    rows = []
    for p in POINTS:
        cells = [" / ".join(fmt(PRIMARY, vals[n].get(PRIMARY))
                            for n in dict.fromkeys(model_name(s, i, p) for i in SEEDS)) for s in SELS]
        rows.append([f"{p}M"] + cells + [fmt(PRIMARY, gap(vals, p, PRIMARY), True)])
    L += table(["tokens", "doacp (s0 / s1)", "cp (s0 / s1)", "gap"], rows)

    L += ["", "## Share of the starting gap retained (descriptive)", "",
          "gap at 100M / gap at 0 tokens, seed means. 1 = healing did not change the gap, 0 = it closed, negative = the "
          "order flipped, above 1 = it grew. A small starting gap makes the ratio unstable: read the two gaps with it.", ""]
    rows = []
    for m in MEASURES:
        g0, g1, share = retained(vals, m)
        rows.append([m, fmt(m, g0, True), fmt(m, g1, True), "n/a" if share is None else f"{share:+.2f}"])
    L += table(["measure", "gap at 0", "gap at 100M", "share retained"], rows)

    L += ["", "## All measures (descriptive)", ""]
    for p in POINTS:
        names = list(dict.fromkeys(model_name(s, i, p) for s in SELS for i in SEEDS))
        head = ["measure"] + names + ["gap"] + (list(refs) if p == 100 else [])
        rows = []
        for m in MEASURES:
            row = [m] + [fmt(m, vals[n].get(m)) for n in names] + [fmt(m, gap(vals, p, m), True)]
            if p == 100:
                row += [fmt(m, r.get(m)) for r in refs.values()]
            rows.append(row)
        L += [f"### {p}M tokens", ""] + table(head, rows) + [""]
    return "\n".join(L) + "\n"


def collect(root, runs_dir, ref_runs):
    """(values per model, screened-task values of the references, verdict or None)."""
    names = list(dict.fromkeys(model_name(s, i, p) for p in POINTS for s in SELS for i in SEEDS))
    check_same_items(root, runs_dir, ref_runs, names)
    vals = {n: measures(root, runs_dir, n) for n in names}
    refs = {}
    for n in H.REFS:
        refs[n] = {}
        for t in TASKS:
            r = H.load(ref_runs, n, t)
            if r:
                refs[n][f"{t} balanced %"], refs[n][f"{t} accuracy %"] = H.balanced(r), H.acc_se(r["ok"])[0]
    return vals, refs, judge(root, vals)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT / "results" / "selection_heal"))
    ap.add_argument("--ref-runs", default=str(ROOT / "results" / "screening" / "runs"))
    ap.add_argument("--out", default=None, help="default: <root>/RESULTS.md")
    a = ap.parse_args()
    text = report(*collect(a.root, os.path.join(a.root, "runs"), a.ref_runs))
    Path(a.out or os.path.join(a.root, "RESULTS.md")).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
