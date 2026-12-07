#!/usr/bin/env python
"""Collect the core-loop evaluation into results/core_loop/RESULTS.md (+ plots).

Stage 1 (training-free): math_distill_100M with the plain core loop at T = 1,2,3,4 (names core8-15_T<k>).
Stage 2 (after training): arm L (core loop T=4) vs arm C1' (no loop), same 100M tokens, same order, checkpoints every 20M.

Pre-registered Stage-2 comparison, L vs C1' at equal tokens: PRIMARY = GSM8K gold-solution NLL and arithmetic
gold-answer NLL; then finemath KL; fineweb KL as the forgetting check. Deltas are L - C1' (negative = L better) with a
paired bootstrap 95% CI (GSM8K / finemath / fineweb: over questions or sequences, token-weighted; arithmetic NLL: over
the pooled items of the 10 subtasks, paired by doc_id). Also reported: the pre-registered A (arithmetic 1dc, 2dm, 4da,
5ds), asdiv_spaced, and V (chains depth >= 2) when the synthetic runs exist.
"""
import argparse
import glob
import json
import math
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.environ.get("CORE_LOOP_RESULTS") or os.path.join(ROOT, "results", "core_loop")
ARITH = ["1dc", "2da", "2dm", "2ds", "3da", "3ds", "4da", "4ds", "5da", "5ds"]
MAIN_ARITH = ["1dc", "2dm", "4da", "5ds"]
TOKS = [20, 40, 60, 80, 100]
rng = np.random.default_rng(0)


def latest(pattern, need="results.json"):
    d = sorted(x for x in glob.glob(os.path.join(ROOT, pattern)) if os.path.exists(os.path.join(x, need)))
    return d[-1] if d else None


def npz(root, s, name):
    f = os.path.join(root, "heldout", s, name + ".npz")
    if not os.path.exists(f):
        return None
    z = np.load(f)
    return {k: z[k] for k in z}


def agg(z):
    n = z["n_tok"].sum()
    return z["kl_sum"].sum() / n, z["nll_sum"].sum() / n


def boot(za, zb, key, reps=2000):
    n = len(za["n_tok"])
    idx = rng.integers(0, n, size=(reps, n))
    f = lambda z: z[key][idx].sum(1) / z["n_tok"][idx].sum(1)
    d = f(za) - f(zb)
    return za[key].sum() / za["n_tok"].sum() - zb[key].sum() / zb["n_tok"].sum(), np.percentile(d, 2.5), np.percentile(d, 97.5)


def samples(root, name, kind):
    """{subtask or 'asdiv_spaced': (acc[], nll[])} in doc_id order."""
    d = latest(os.path.relpath(os.path.join(root, "lm_eval", f"{name}_{kind}_2*"), ROOT))
    out = {}
    if not d:
        return out
    for f in glob.glob(os.path.join(d, "samples_*.jsonl")):
        t = os.path.basename(f)[8:-6].replace("arithmetic_", "")
        rows = sorted((json.loads(l) for l in open(f)), key=lambda r: r["doc_id"])
        out[t] = (np.array([float(r["resps"][0][0][1]) for r in rows]), np.array([-float(r["resps"][0][0][0]) for r in rows]))
    return out


def fmt(m, s=None, pct=False):
    if m is None:
        return "n/a"
    return (f"{100*m:.1f}" + (f" ± {100*s:.1f}" if s is not None else "")) if pct else (f"{m:.4f}" + (f" ± {s:.4f}" if s is not None else ""))


def se(a):
    return a.std(ddof=1) / math.sqrt(len(a))


def arith_summary(sm):
    if not all(t in sm for t in ARITH):
        return None
    accs = {t: sm[t][0] for t in ARITH}
    A = np.mean([accs[t].mean() for t in MAIN_ARITH])
    A_se = math.sqrt(sum(se(accs[t]) ** 2 for t in MAIN_ARITH)) / len(MAIN_ARITH)
    nll = np.concatenate([sm[t][1] for t in ARITH])
    return {"A": (A, A_se), "mean_acc": np.mean([accs[t].mean() for t in ARITH]), "nll": (nll.mean(), se(nll))}


def synth_V(root, name):
    d = latest(os.path.relpath(os.path.join(root, "synthetic", f"{name}_2*"), ROOT))
    if not d:
        return None
    j = json.load(open(os.path.join(d, "results.json")))
    v = [(j[f"varassign_depth{k}"]["argmax_acc"], j[f"varassign_depth{k}"]["argmax_se"]) for k in range(2, 7)]
    return np.mean([a for a, _ in v]), math.sqrt(sum(s * s for _, s in v)) / len(v)


PREREG = """## Pre-registered decision rule (written 2026-11-30, before any Stage-2 checkpoint existed)

- **Arms:** C1' (no loop) is trained first, then L (plain core loop on layers 8-15, T = {lT}; T = 4 is a possible follow-up).
  Same 100M finemath-4plus tokens, same data order, same settings, snapshots every 20M tokens.
- **L counts as better than C1'** if, at 100M tokens, BOTH hold:
  1. **GSM8K gold-solution NLL:** L is lower than C1' by at least **0.02** nats/token (delta = L - C1' <= -0.02; token-weighted, same questions);
  2. **arithmetic gold-answer NLL** (items of the 10 subtasks pooled, paired by doc_id): the **paired bootstrap 95% CI of delta = L - C1' excludes 0**
     (upper bound < 0).
- Context, not part of the rule: finemath KL, fineweb KL (forgetting), A (arithmetic 1dc/2dm/4da/5ds), V, asdiv_spaced.
- **Early stop (manual, by the user):** if L's finemath KL at 40M tokens is still worse (higher) than C1''s at 40M tokens, L is stopped
  (`scripts/check_early_stop.py`).
"""

PREREG_T4 = """## Pre-registered rule for arm L4 (core loop T = 4; written 2026-12-05, before any L4 checkpoint existed)

- **Arm L4:** plain core loop on layers 8-15 with T = 4, same data file and same data order as L and C1' seed 0 (seed 0), same settings,
  snapshots every 20M tokens (kept).
- **L4 counts as better than C1'** only if at 100M tokens it beats **BOTH** C1' seeds on GSM8K gold-solution NLL by >= **0.02** nats/token
  (L4 - C1'(s) <= -0.02 for s = 0 and s = 1) **AND** on arithmetic gold-answer NLL by >= **0.12** (L4 - C1'(s) <= -0.12 for both seeds;
  0.12 = the measured C1' seed difference).
- **"More passes help"** requires L4 to beat L (T = 2) by the same margins (L4 - L <= -0.02 on GSM8K gold NLL AND <= -0.12 on arithmetic gold-answer NLL).
- **Otherwise: no effect established.**
- **Early stop (manual, by the user):** at 40M tokens, if L4's finemath KL is worse (higher) than both C1' seeds' at 40M
  (C1' s0 0.3327, s1 0.3163), L4 is stopped (`scripts/check_early_stop.py --l-name L4`).
- Point estimates decide the margins (token-weighted GSM8K NLL; arithmetic NLL pooled over the items of the 10 subtasks).
"""


def metric_value(root, name, metric):
    """One number for (arm results dir, checkpoint name, metric); None if not evaluated."""
    if metric in ("GSM8K gold NLL", "finemath KL", "fineweb KL"):
        z = npz(root, {"GSM8K gold NLL": "gsm8k", "finemath KL": "finemath", "fineweb KL": "fineweb"}[metric], name)
        return None if z is None else agg(z)[1 if metric == "GSM8K gold NLL" else 0]
    if metric == "V (%)":
        v = synth_V(root, name)
        return None if v is None else 100 * v[0]
    if metric == "asdiv_spaced (%)":
        a = samples(root, name, "asdiv_spaced").get("asdiv_spaced")
        return None if a is None else 100 * a[0].mean()
    sm = samples(root, name, "arith")
    if not all(t in sm for t in ARITH):
        return None
    if metric == "arithmetic gold NLL":
        return np.concatenate([sm[t][1] for t in ARITH]).mean()
    return 100 * np.mean([sm[t][0].mean() for t in MAIN_ARITH])  # A (%)


def arm_ckpt(name, k):
    return f"core_loop_{name}_ckpt_{k}M" if k < 100 else f"core_loop_{name}"


def t4_section(l4_name, l_name, seed_name):
    arms = [("L (T=2)", l_name), ("L4 (T=4)", l4_name), ("C1' seed 0", "C1"), ("C1' seed 1", seed_name)]
    metrics = ["GSM8K gold NLL", "arithmetic gold NLL", "finemath KL", "fineweb KL", "A (%)", "V (%)", "asdiv_spaced (%)"]
    vals = {(m, k, n): metric_value(os.path.join(R, "stage2", n), arm_ckpt(n, k), m) for m in metrics for k in TOKS for _, n in arms}
    out = ["## All arms side by side: L (T=2), L4 (T=4), C1' seed 0, C1' seed 1\n",
           "n/a = not evaluated (yet). NLL / KL: lower is better; accuracies: higher is better.\n",
           "| metric | tokens | " + " | ".join(a for a, _ in arms) + " |", "|---|---|" + "---|" * len(arms)]
    for m in metrics:
        for k in TOKS:
            cells = [vals[(m, k, n)] for _, n in arms]
            out.append(f"| {m} | {k}M | " + " | ".join("n/a" if c is None else (f"{c:.2f}" if "%" in m else f"{c:.4f}") for c in cells) + " |")
    out.append("\n**Verdict for L4 under its pre-registered rule (100M tokens):**\n")
    need = [("GSM8K gold NLL", 0.02), ("arithmetic gold NLL", 0.12)]
    if any(vals[(m, 100, n)] is None for m, _ in need for n in (l4_name, "C1", seed_name, l_name)):
        out.append("- pending (L4 at 100M tokens is not evaluated yet)\n")
        return out
    passes = {}
    for ref_label, ref in (("C1' seed 0", "C1"), ("C1' seed 1", seed_name), ("L (T=2)", l_name)):
        oks = []
        for m, margin in need:
            d = vals[(m, 100, l4_name)] - vals[(m, 100, ref)]
            ok = bool(d <= -margin)
            oks.append(ok)
            out.append(f"- L4 - {ref_label}, {m}: {d:+.4f} (need <= -{margin}) -> {'PASS' if ok else 'FAIL'}")
        passes[ref] = all(oks)
    better = passes["C1"] and passes[seed_name]
    more = passes[l_name]
    out.append(f"- **L4 better than C1' (beats both seeds on both metrics): {'YES' if better else 'NO'}.**")
    out.append(f"- **More passes help (L4 beats L by the same margins): {'YES' if more else 'NO'}.**")
    if not better and not more:
        out.append("- **No effect established.**")
    out.append("")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l-name", default="L", help="arm L directory/name suffix (models/core_loop_<name>)")
    ap.add_argument("--l-T", type=int, default=2, help="T of arm L (labels only)")
    ap.add_argument("--c1-seed-name", default="C1_s1", help="arm name of the C1' seed repeat (noise section)")
    ap.add_argument("--l4-name", default="L4", help="arm name of the T=4 loop arm")
    args = ap.parse_args()
    lname, lT = args.l_name, args.l_T
    L = ["# Plain core loop (layers 8-15 repeated T times) on math_distill_100M\n", PREREG.format(lT=lT), PREREG_T4]
    # ------------------------------------------------------------ stage 1
    s1 = os.path.join(R, "stage1")
    names = {T: f"core8-15_T{T}" for T in (1, 2, 3, 4)}
    L.append("## Stage 1: training-free (the loop applied to math_distill_100M, T = 1..4)\n")
    L.append("T=1 is the student itself (bit-equal, asserted by `core_loop_diagnostics.py`). KL = KL(teacher || model); GSM8K = gold-solution tokens; "
             "A = mean acc over arithmetic 1dc, 2dm, 4da, 5ds.\n")
    L.append("| T | finemath KL / ppl | fineweb KL | GSM8K gold NLL / KL | arithmetic A % | arithmetic mean acc % (10) | arithmetic gold NLL | asdiv_spaced acc % / NLL |\n|---|---|---|---|---|---|---|---|")
    for T, n in names.items():
        zf, zw, zg = npz(s1, "finemath", n), npz(s1, "fineweb", n), npz(s1, "gsm8k", n)
        ar = arith_summary(samples(s1, n, "arith"))
        asd = samples(s1, n, "asdiv_spaced").get("asdiv_spaced")
        L.append(f"| {T} | " + (f"{agg(zf)[0]:.4f} / {math.exp(agg(zf)[1]):.3f}" if zf else "n/a") + " | " + (f"{agg(zw)[0]:.4f}" if zw else "n/a") + " | "
                 + (f"{agg(zg)[1]:.4f} / {agg(zg)[0]:.4f}" if zg else "n/a") + " | " + (fmt(*ar["A"], pct=True) if ar else "n/a") + " | "
                 + (f"{100*ar['mean_acc']:.2f}" if ar else "n/a") + " | " + (fmt(*ar["nll"]) if ar else "n/a") + " | "
                 + (f"{100*asd[0].mean():.1f} / {asd[1].mean():.3f}" if asd else "n/a") + " |")
    rn = os.path.join(s1, "resnorm.json")
    if os.path.exists(rn):
        j = json.load(open(rn))
        L.append("\nResidual stream after each pass of the repeated block (token-mean L2 norm; h_0 = block input; ratio_prev = ||h_t||/||h_(t-1)||; "
                 "rel_update = mean ||h_t - h_(t-1)|| / ||h_(t-1)||). KL(student || looped) is the mean per-token KL of the looped model from the student.\n")
        for T in ("2", "3", "4"):
            if T not in j["T"]:
                continue
            for sname, r in j["T"][T].items():
                if "norm" not in r:
                    continue
                L.append(f"**T={T}, {sname}**: KL(student||looped) {r['kl_student_to_looped']:.4f}, ppl {r['ppl']:.3f}")
                L.append("\n| pass t | ||h_t|| | vs input | vs pass 1 | vs previous | rel_update |\n|---|---|---|---|---|---|")
                for t in range(1, int(T) + 1):
                    k = str(t)
                    L.append(f"| {t} | {r['norm'][k]:.2f} | {r['ratio_vs_input'][k]:.3f} | {r['ratio_vs_pass1'][k]:.3f} | {r['ratio_prev'][k]:.3f} | {r['rel_update'][k]:.3f} |")
                L.append("")
    # ------------------------------------------------------------ stage 2
    s2 = {"L": os.path.join(R, "stage2", lname), "C1": os.path.join(R, "stage2", "C1")}
    nm = lambda arm, k: (f"core_loop_{lname if arm == 'L' else arm}_ckpt_{k}M" if k < 100 else f"core_loop_{lname if arm == 'L' else arm}")
    have = {arm: any(npz(s2[arm], "gsm8k", nm(arm, k)) for k in TOKS) for arm in s2}
    if all(have.values()):
        L.append(f"## Stage 2: arm L (core loop, T={lT}) vs arm C1' (no loop), same 100M tokens\n")
        L.append("Delta = L - C1' (negative = L better); [95% CI]; * = CI excludes 0.\n")
        L.append("| tokens | GSM8K gold NLL: L / C1' / delta | arithmetic gold NLL: L / C1' / delta | finemath KL: L / C1' / delta | fineweb KL (forgetting): L / C1' / delta |\n|---|---|---|---|---|")
        series = {a: {m: [] for m in ("gsm8k", "arith_nll", "finemath", "fineweb", "A", "asdiv")} for a in s2}
        stats = {}
        for k in TOKS:
            cells = []
            z = {a: {s: npz(s2[a], s, nm(a, k)) for s in ("gsm8k", "finemath", "fineweb")} for a in s2}
            smp = {a: samples(s2[a], nm(a, k), "arith") for a in s2}
            for s, key, mkey in (("gsm8k", "nll_sum", "gsm8k"), (None, None, "arith_nll"), ("finemath", "kl_sum", "finemath"), ("fineweb", "kl_sum", "fineweb")):
                if s:
                    zl, zc = z["L"][s], z["C1"][s]
                    if zl is None or zc is None:
                        cells.append("n/a"); continue
                    d, lo, hi = boot(zl, zc, key)
                    vl, vc = (agg(zl)[1], agg(zc)[1]) if key == "nll_sum" else (agg(zl)[0], agg(zc)[0])
                else:
                    if not (all(t in smp["L"] for t in ARITH) and all(t in smp["C1"] for t in ARITH)):
                        cells.append("n/a"); continue
                    a_l = np.concatenate([smp["L"][t][1] for t in ARITH]); a_c = np.concatenate([smp["C1"][t][1] for t in ARITH])
                    dd = a_l - a_c
                    bs = dd[rng.integers(0, len(dd), size=(2000, len(dd)))].mean(1)
                    d, lo, hi = dd.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
                    vl, vc = a_l.mean(), a_c.mean()
                star = "*" if (lo > 0 or hi < 0) else ""
                cells.append(f"{vl:.4f} / {vc:.4f} / {d:+.4f} [{lo:+.4f}, {hi:+.4f}]{star}")
                series["L"][mkey].append((k, vl)); series["C1"][mkey].append((k, vc))
                stats[(k, mkey)] = (float(d), float(lo), float(hi))
            L.append(f"| {k}M | " + " | ".join(cells) + " |")
        g, ar = stats.get((100, "gsm8k")), stats.get((100, "arith_nll"))
        L.append("\n**Verdict under the pre-registered rule (100M tokens):** ")
        if g and ar:
            ok1, ok2 = g[0] <= -0.02, ar[2] < 0
            L.append(f"- GSM8K gold NLL: delta = {g[0]:+.4f} [{g[1]:+.4f}, {g[2]:+.4f}]; need delta <= -0.02 -> {'PASS' if ok1 else 'FAIL'}")
            L.append(f"- arithmetic gold-answer NLL: delta = {ar[0]:+.4f} [{ar[1]:+.4f}, {ar[2]:+.4f}]; need the 95% CI to exclude 0 on the L-better side -> {'PASS' if ok2 else 'FAIL'}")
            L.append(f"- **L is {'BETTER' if (ok1 and ok2) else 'NOT better'} than C1' under the rule.**\n")
        else:
            L.append("- pending (the 100M checkpoints of both arms are not evaluated yet)\n")
        L.append("\nPre-registered main metric and secondary metrics per checkpoint (accuracy %, ± SE): A = arithmetic 1dc/2dm/4da/5ds; V = chains depth 2-6 (if run); asdiv_spaced.\n")
        L.append("| tokens | A: L | A: C1' | V: L | V: C1' | asdiv_spaced: L | asdiv_spaced: C1' |\n|---|---|---|---|---|---|---|")
        for k in TOKS:
            row = []
            for arm in ("L", "C1"):
                row.append(arith_summary(samples(s2[arm], nm(arm, k), "arith")))
            vs = [synth_V(s2[a], nm(a, k)) for a in ("L", "C1")]
            asd = [samples(s2[a], nm(a, k), "asdiv_spaced").get("asdiv_spaced") for a in ("L", "C1")]
            L.append(f"| {k}M | " + " | ".join([fmt(*r["A"], pct=True) if r else "n/a" for r in row] + [fmt(*v, pct=True) if v else "n/a" for v in vs]
                                                + [fmt(a[0].mean(), se(a[0]), pct=True) if a else "n/a" for a in asd]) + " |")
        fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
        for a_, (m, title) in zip(ax, (("gsm8k", "GSM8K gold NLL"), ("arith_nll", "arithmetic gold-answer NLL"), ("finemath", "finemath KL"), ("fineweb", "fineweb KL (forgetting)"))):
            for arm, lab in (("L", f"L (core loop T={lT})"), ("C1", "C1' (no loop)")):
                if series[arm][m]:
                    a_.plot(*zip(*series[arm][m]), "o-", label=lab)
            a_.set_title(title); a_.set_xlabel("tokens (M)"); a_.grid(alpha=.3); a_.legend(fontsize=7)
        plt.tight_layout(); plt.savefig(os.path.join(R, "stage2.png"), dpi=140)
    else:
        L.append("## Stage 2\n\n(not run yet)\n")

    # ------------------------------------------------------------ noise: C1' seed repeat
    L.append("## Noise: C1' seed repeat vs the L - C1' gap\n")
    L.append("Descriptive; it does not change the pre-registered verdict above. The seed repeat trains C1' on the SAME sequences in a different "
             "data order (seed 1; C1' has no new parameters, so order is the only thing the seed changes). Seed difference = C1'(seed 1) - C1'(seed 0); "
             "gap = L - C1'(seed 0). With two seeds, the SD of one seed is estimated by |difference|/sqrt(2), which is itself very uncertain. "
             "The item-level bootstrap CIs in the table above do NOT include this training noise.\n")
    sname = args.c1_seed_name
    sroot = os.path.join(R, "stage2", sname)
    snm = lambda k: f"core_loop_{sname}_ckpt_{k}M" if k < 100 else f"core_loop_{sname}"
    if not (all(have.values()) and any(npz(sroot, "gsm8k", snm(k)) for k in TOKS)):
        L.append("(pending: run the C1' seed repeat, `C1_NAME=C1_s1 SEED=1 bash scripts/run_core_loop.sh train-C1`, then `... eval-C1`, then `collect`)\n")
    else:
        def value(root, name, metric):
            if metric == "GSM8K gold NLL":
                z = npz(root, "gsm8k", name); return agg(z)[1] if z else None
            if metric == "finemath KL":
                z = npz(root, "finemath", name); return agg(z)[0] if z else None
            if metric == "fineweb KL":
                z = npz(root, "fineweb", name); return agg(z)[0] if z else None
            sm = samples(root, name, "arith")
            if not all(t in sm for t in ARITH):
                return None
            return np.concatenate([sm[t][1] for t in ARITH]).mean() if metric == "arithmetic gold NLL" else 100 * np.mean([sm[t][0].mean() for t in MAIN_ARITH])
        mets = ["GSM8K gold NLL", "arithmetic gold NLL", "finemath KL", "fineweb KL", "A (%)"]
        rows, last = [], {}
        L.append("| metric | tokens | L | C1' seed 0 | C1' seed 1 | gap L - C1'(s0) | seed diff C1'(s1) - C1'(s0) | abs(gap) / abs(seed diff) |\n|---|---|---|---|---|---|---|---|")
        for m in mets:
            for k in TOKS:
                vl, v0, v1 = (value(s2["L"], nm("L", k), m), value(s2["C1"], nm("C1", k), m), value(sroot, snm(k), m))
                if None in (vl, v0, v1):
                    continue
                gap, sd = vl - v0, v1 - v0
                ratio = abs(gap) / abs(sd) if sd else float("inf")
                L.append(f"| {m} | {k}M | {vl:.4f} | {v0:.4f} | {v1:.4f} | {gap:+.4f} | {sd:+.4f} | {ratio:.2f} |")
                if k == 100:
                    last[m] = (gap, sd, ratio)
        if last:
            L.append("\nAt 100M tokens: " + "; ".join(f"{m}: |gap|/|seed diff| = {r:.2f}" for m, (g, d, r) in last.items()) +
                     ". A ratio well above 1 (say > 2) means the L - C1' gap is larger than the seed-to-seed difference; near or below 1 means it is within noise. Caution: with only two seeds a single ratio can be huge by chance when the seed difference happens to be near zero (compare the seed differences across checkpoints before trusting it; note that before 100M the two seeds have seen different data subsets).\n")
        else:
            L.append("\n**Incomplete: the seed repeat has not been evaluated at 100M tokens yet, so no noise conclusion can be drawn.** "
                     "Early checkpoints alone are not the pre-registered comparison point.\n")
    L += t4_section(args.l4_name, lname, args.c1_seed_name)
    os.makedirs(R, exist_ok=True)
    open(os.path.join(R, "RESULTS.md"), "w").write("\n".join(L) + "\n")
    print("wrote", os.path.join(R, "RESULTS.md"))


if __name__ == "__main__":
    main()
