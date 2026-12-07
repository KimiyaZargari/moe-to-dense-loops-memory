#!/usr/bin/env python
"""Collect the math-distillation checkpoints' evaluation into results/math_distill/RESULTS.md + progress.png.

Points: distill_1B (0 tokens of math distillation; evaluated earlier with identical settings), the four snapshots
math_distill_100M_ckpt_{20,40,60,80}M and the final math_distill_100M. The teacher is shown as a reference row.

PRE-REGISTERED main metric (decided 2026-11-29, before any math-distilled checkpoint was evaluated):
  A        = mean accuracy over lm_eval arithmetic subtasks 1dc, 2dm, 4da, 5ds           (5-shot, bf16, full sets)
  V        = mean variable-chain accuracy (digit-argmax protocol) over depths 2..6         (500 items per depth)
  combined = (A + V) / 2         A and V are reported separately AND as this average.
Secondary: asdiv_spaced, multi-number addition (n = 2,3,4,6,8), GSM8K gold-solution NLL.
Sanity:    held-out finemath KL / ppl and held-out FineWeb-Edu KL (forgetting).

Read from:
  results/math_distill/synthetic/<name>_*/results.json     run_reasoning_eval.py  (variable chains, addition)
  results/math_distill/lm_eval/<name>_arith_*/             lm_eval arithmetic: samples_*.jsonl (acc + gold-answer NLL)
  results/math_distill/lm_eval/<name>_asdiv_spaced_*/      asdiv_spaced
  results/math_distill/heldout/<set>/<name>.npz            eval_kl.py (gsm8k gold, finemath, fineweb)
  baselines (distill_1B, teacher): results/reasoning_eval/{runs,lm_eval}/, results/loop_lora_pilot/heldout/
Gold-answer NLL = -loglikelihood of the gold answer string (lm_eval `resps`), averaged over items (nats / answer).
GSM8K gold NLL / KL are token-weighted (sum / scored tokens); deltas vs distill_1B use a paired bootstrap over questions.
"""
import glob
import json
import math
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "math_distill")
RUN = "math_distill_100M"
POINTS = [("distill_1B", 0)] + [(f"{RUN}_ckpt_{k}M", k) for k in (20, 40, 60, 80)] + [(RUN, 100)]
SETS = ["gsm8k", "finemath", "fineweb"]
ARITH = ["1dc", "2da", "2dm", "2ds", "3da", "3ds", "4da", "4ds", "5da", "5ds"]
MAIN_ARITH = ["1dc", "2dm", "4da", "5ds"]
MAIN_DEPTHS = [2, 3, 4, 5, 6]
ADD_N = [2, 3, 4, 6, 8]
FLOOR_V = 0.25  # effective floor of the variable-chain task at depths >= 1 (heuristic check, results/reasoning_eval/data_check.txt)


def latest(pattern, need=None):
    d = sorted(glob.glob(os.path.join(ROOT, pattern)))
    if need:
        d = [x for x in d if os.path.exists(os.path.join(x, need))]
    return d[-1] if d else None


def tokens_of(name):
    if name in ("distill_1B", "teacher"):
        return 0 if name == "distill_1B" else None
    if "_ckpt_" in name:
        snap = os.path.join(ROOT, "models", RUN, "ckpt_" + name.rsplit("_", 1)[-1], "snapshot.json")
        return json.load(open(snap))["tokens"] if os.path.exists(snap) else None
    log = os.path.join(ROOT, "models", RUN, "train_log.jsonl")
    return json.loads(open(log).read().strip().splitlines()[-1])["tokens"] if os.path.exists(log) else None


# ------------------------------------------------------------------ held-out (eval_kl.py)
def heldout(name, s):
    cands = [os.path.join(OUT, "heldout", s, name + ".npz")]
    if name == "distill_1B":
        cands.append(os.path.join(ROOT, "results", "loop_lora_pilot", "heldout", s, name + ".npz"))
    for c in cands:
        if os.path.exists(c):
            z = np.load(c)
            return {k: z[k] for k in z}
    return None


def agg(z):
    n = z["n_tok"].sum()
    return z["kl_sum"].sum() / n, z["nll_sum"].sum() / n


def boot_delta(za, zb, key, reps=2000, seed=0):
    """Token-weighted mean(a) - mean(b) over the same sequences, bootstrap over sequences -> (delta, lo95, hi95)."""
    rng = np.random.default_rng(seed)
    n = len(za["n_tok"])
    idx = rng.integers(0, n, size=(reps, n))
    f = lambda z: z[key][idx].sum(1) / z["n_tok"][idx].sum(1)
    d = f(za) - f(zb)
    full = za[key].sum() / za["n_tok"].sum() - zb[key].sum() / zb["n_tok"].sum()
    return float(full), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


# ------------------------------------------------------------------ lm_eval samples
def lm_dir(name, kind):
    pats = [f"results/math_distill/lm_eval/{name}_{kind}_2*"]
    if name in ("distill_1B", "teacher"):
        pats += [f"results/reasoning_eval/lm_eval/{name}_{'arith_asdiv' if kind == 'arith' else kind}_2*"]
    for p in pats:
        d = latest(p, need="results.json")
        if d:
            return d
    return None


def samples_stats(path):
    """(acc, acc_se, nll, nll_se, n) from an lm_eval samples file of a loglikelihood task."""
    acc, nll = [], []
    for l in open(path):
        r = json.loads(l)
        ll, greedy = r["resps"][0][0]
        acc.append(float(greedy)); nll.append(-float(ll))
    a, b = np.array(acc), np.array(nll)
    return a.mean(), a.std(ddof=1) / math.sqrt(len(a)), b.mean(), b.std(ddof=1) / math.sqrt(len(b)), len(a)


# ------------------------------------------------------------------ synthetic (run_reasoning_eval.py)
def synth(name):
    pats = [f"results/math_distill/synthetic/{name}_2*"]
    if name in ("distill_1B", "teacher"):
        pats += [f"results/reasoning_eval/runs/{name}_2*"]
    for p in pats:
        d = latest(p, need="results.json")
        if d:
            return json.load(open(os.path.join(d, "results.json")))
    return None


def mean_se(vals):
    """mean of independent accuracies and the SE of that mean."""
    m = np.mean([v[0] for v in vals])
    return m, math.sqrt(sum(v[1] ** 2 for v in vals)) / len(vals)


def pct(m, s):
    return f"{100*m:.1f} ± {100*s:.1f}"


def main():
    os.makedirs(OUT, exist_ok=True)
    names = [n for n, _ in POINTS]
    allnames = ["teacher"] + names
    toks = {n: tokens_of(n) for n in allnames}
    tk = lambda n: "ref" if n == "teacher" else ("n/a" if toks[n] is None else f"{toks[n]/1e6:.1f}M")

    A = {}   # name -> {subtask: samples_stats}
    for n in allnames:
        d = lm_dir(n, "arith")
        A[n] = {t: samples_stats(os.path.join(d, f"samples_arithmetic_{t}.jsonl")) for t in ARITH
                if d and os.path.exists(os.path.join(d, f"samples_arithmetic_{t}.jsonl"))}
    S = {n: synth(n) for n in allnames}
    H = {n: {s: heldout(n, s) for s in SETS} for n in names}

    main_m = {}   # name -> dict(A=(m,se), V=(m,se), C=(m,se))
    for n in allnames:
        if all(t in A[n] for t in MAIN_ARITH) and S[n] and all(f"varassign_depth{d}" in S[n] for d in MAIN_DEPTHS):
            a = mean_se([(A[n][t][0], A[n][t][1]) for t in MAIN_ARITH])
            v = mean_se([(S[n][f"varassign_depth{d}"]["argmax_acc"], S[n][f"varassign_depth{d}"]["argmax_se"]) for d in MAIN_DEPTHS])
            main_m[n] = {"A": a, "V": v, "C": ((a[0] + v[0]) / 2, math.sqrt(a[1] ** 2 + v[1] ** 2) / 2)}

    L = ["# Math-distilled base (distill_1B -> ~100M finemath-4plus tokens): checkpoint evaluation\n",
         "Tokens = math-distillation tokens (distill_1B itself = 0; the teacher is a reference). All lm_eval numbers 5-shot, bf16, full sets; "
         "synthetic sets bf16, 500 items per level, 5-shot with same-level examples. ± = standard error.\n"]
    L.append("## Main metric (pre-registered 2026-11-29)\n")
    L.append("**A** = mean accuracy over arithmetic 1dc, 2dm, 4da, 5ds. **V** = mean variable-chain accuracy (digit-argmax protocol) over depths 2–6. "
             "**combined** = (A + V) / 2. A and V are reported separately and as the average. Note: V's effective floor (best heuristic) is "
             f"{100*FLOOR_V:.0f}%, uniform chance is 10%.\n")
    L.append("| model | tokens | A: arithmetic (%) | V: chains depth>=2 (%) | combined (%) |\n|---|---|---|---|---|")
    for n in allnames:
        if n in main_m:
            m = main_m[n]
            L.append(f"| {n} | {tk(n)} | {pct(*m['A'])} | {pct(*m['V'])} | {pct(*m['C'])} |")
        else:
            L.append(f"| {n} | {tk(n)} | n/a | n/a | n/a |")
    L.append("\nComponents of the main metric (accuracy %, ± SE):\n")
    L.append("| model | " + " | ".join(f"arith {t}" for t in MAIN_ARITH) + " | " + " | ".join(f"chain d{d}" for d in MAIN_DEPTHS) + " |\n|---|"
             + "---|" * (len(MAIN_ARITH) + len(MAIN_DEPTHS)))
    for n in allnames:
        ac = [pct(A[n][t][0], A[n][t][1]) if t in A[n] else "n/a" for t in MAIN_ARITH]
        ch = [pct(S[n][f"varassign_depth{d}"]["argmax_acc"], S[n][f"varassign_depth{d}"]["argmax_se"])
              if S[n] and f"varassign_depth{d}" in S[n] else "n/a" for d in MAIN_DEPTHS]
        L.append(f"| {n} | " + " | ".join(ac + ch) + " |")

    L.append("\n## Secondary metrics\n")
    L.append("**asdiv_spaced** (2305 items, greedy exact match on the whole answer string) and **multi-number addition** "
             "(3-digit operands, greedy exact match, accuracy %):\n")
    L.append("| model | tokens | asdiv_spaced acc | asdiv_spaced NLL | " + " | ".join(f"add n={k}" for k in ADD_N) + " |\n|---|---|---|---|" + "---|" * len(ADD_N))
    asd = {}
    for n in allnames:
        d = lm_dir(n, "asdiv_spaced")
        f = os.path.join(d, "samples_asdiv_spaced.jsonl") if d else None
        if f and os.path.exists(f):
            asd[n] = samples_stats(f)
        c1 = f"{pct(asd[n][0], asd[n][1])} | {asd[n][2]:.3f} ± {asd[n][3]:.3f}" if n in asd else "n/a | n/a"
        ad = [pct(S[n][f"addition_n{k}"]["greedy_acc"], S[n][f"addition_n{k}"]["greedy_se"]) if S[n] and f"addition_n{k}" in S[n] else "n/a" for k in ADD_N]
        L.append(f"| {n} | {tk(n)} | {c1} | " + " | ".join(ad) + " |")
    L.append("\nGold-answer NLL of multi-number addition (nats per answer, mean over 500 items):\n")
    L.append("| model | " + " | ".join(f"n={k}" for k in ADD_N) + " |\n|---|" + "---|" * len(ADD_N))
    for n in allnames:
        L.append(f"| {n} | " + " | ".join(f"{S[n][f'addition_n{k}']['nll_mean']:.2f}" if S[n] and f"addition_n{k}" in S[n] else "n/a" for k in ADD_N) + " |")
    L.append("\n**GSM8K gold-solution NLL** (minor metric; token-weighted, nats/token) with the KL to the teacher; paired-bootstrap delta vs distill_1B "
             "(negative = better; 95% CI over questions):\n")
    L.append("| model | tokens | GSM8K gold NLL | GSM8K gold KL | delta NLL vs distill_1B |\n|---|---|---|---|---|")
    for n in names:
        z = H[n]["gsm8k"]
        if z is None:
            L.append(f"| {n} | {tk(n)} | n/a | n/a | n/a |"); continue
        kl, nll = agg(z)
        zb = H["distill_1B"]["gsm8k"]
        dd = "-" if n == "distill_1B" or zb is None or len(zb["n_tok"]) != len(z["n_tok"]) else \
            "{:+.4f} [{:+.4f}, {:+.4f}]".format(*boot_delta(z, zb, "nll_sum"))
        L.append(f"| {n} | {tk(n)} | {nll:.4f} | {kl:.4f} | {dd} |")

    L.append("\n## Sanity: held-out text (no forgetting, no domain overfit)\n")
    L.append("KL to the teacher at T=1 on fixed held-out token sets (finemath docs >= 5M; FineWeb-Edu docs >= 5M). Delta vs distill_1B: paired bootstrap over sequences.\n")
    L.append("| model | tokens | finemath KL | finemath ppl | fineweb KL | delta finemath KL | delta fineweb KL |\n|---|---|---|---|---|---|---|")
    for n in names:
        zf, zw, zb_f, zb_w = H[n]["finemath"], H[n]["fineweb"], H["distill_1B"]["finemath"], H["distill_1B"]["fineweb"]
        def dlt(z, zb):
            if n == "distill_1B" or z is None or zb is None or len(z["n_tok"]) != len(zb["n_tok"]):
                return "-" if n == "distill_1B" else "n/a"
            return "{:+.4f} [{:+.4f}, {:+.4f}]".format(*boot_delta(z, zb, "kl_sum"))
        fm = (agg(zf) if zf is not None else None)
        fw = (agg(zw) if zw is not None else None)
        L.append(f"| {n} | {tk(n)} | {'n/a' if fm is None else f'{fm[0]:.4f}'} | {'n/a' if fm is None else f'{math.exp(fm[1]):.3f}'} | "
                 f"{'n/a' if fw is None else f'{fw[0]:.4f}'} | {dlt(zf, zb_f)} | {dlt(zw, zb_w)} |")

    L.append("\n## Appendix\n")
    L.append("**All variable-chain depths** (digit-argmax accuracy %; depth 0 = retrieval sanity check, not a reasoning level; effective floor 25% at depths >= 1):\n")
    L.append("| model | " + " | ".join(f"d{d}" for d in range(7)) + " |\n|---|" + "---|" * 7)
    for n in allnames:
        L.append(f"| {n} | " + " | ".join(pct(S[n][f"varassign_depth{d}"]["argmax_acc"], S[n][f"varassign_depth{d}"]["argmax_se"])
                                          if S[n] and f"varassign_depth{d}" in S[n] else "n/a" for d in range(7)) + " |")
    L.append("\n**arithmetic, all 10 subtasks** (acc % ± SE | gold NLL):\n")
    L.append("| model | " + " | ".join(ARITH) + " |\n|---|" + "---|" * len(ARITH))
    for n in allnames:
        L.append(f"| {n} | " + " | ".join(f"{pct(A[n][t][0], A[n][t][1])} \\| {A[n][t][2]:.2f}" if t in A[n] else "n/a" for t in ARITH) + " |")
    open(os.path.join(OUT, "RESULTS.md"), "w").write("\n".join(L) + "\n")

    # ---------------- plot
    xs = {n: toks[n] / 1e6 for n in names if toks[n] is not None}
    fig, ax = plt.subplots(3, 3, figsize=(14, 10))
    for a in ax.ravel():
        a.grid(alpha=.3); a.set_xlabel("math-distillation tokens (M)")

    def line(a, vals, title, ylabel, hline=None, ref=None):
        pts = [(xs[n], vals[n]) for n in names if n in vals and n in xs]
        if pts:
            a.plot(*zip(*pts), "o-")
        if hline is not None:
            a.axhline(hline, color="gray", ls=":", label="effective floor")
        if ref is not None:
            a.axhline(ref, color="C3", ls="--", label="teacher")
        a.set_title(title); a.set_ylabel(ylabel)
        if hline is not None or ref is not None:
            a.legend(fontsize=7)
    t = main_m.get("teacher")
    line(ax[0, 0], {n: 100 * m["A"][0] for n, m in main_m.items()}, "MAIN A: arithmetic 1dc/2dm/4da/5ds", "acc %", ref=100 * t["A"][0] if t else None)
    line(ax[0, 1], {n: 100 * m["V"][0] for n, m in main_m.items()}, "MAIN V: variable chains, depth 2-6", "acc %", hline=100 * FLOOR_V, ref=100 * t["V"][0] if t else None)
    line(ax[0, 2], {n: 100 * m["C"][0] for n, m in main_m.items()}, "MAIN combined (A+V)/2", "acc %", ref=100 * t["C"][0] if t else None)
    ta = asd.get("teacher")
    line(ax[1, 0], {n: 100 * v[0] for n, v in asd.items()}, "asdiv_spaced acc", "acc %", ref=100 * ta[0] if ta else None)
    addm = {n: 100 * np.mean([S[n][f"addition_n{k}"]["greedy_acc"] for k in (2, 3, 4)]) for n in allnames if S[n]}
    line(ax[1, 1], addm, "multi-number addition, mean acc n=2,3,4", "acc %", ref=addm.get("teacher"))
    line(ax[1, 2], {n: agg(H[n]["gsm8k"])[1] for n in names if H[n]["gsm8k"] is not None}, "GSM8K gold-solution NLL (minor)", "nats / token")
    line(ax[2, 0], {n: agg(H[n]["finemath"])[0] for n in names if H[n]["finemath"] is not None}, "sanity: finemath held-out KL", "nats / token")
    line(ax[2, 1], {n: agg(H[n]["fineweb"])[0] for n in names if H[n]["fineweb"] is not None}, "sanity: fineweb-edu held-out KL (forgetting)", "nats / token")
    ax[2, 2].axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "progress.png"), dpi=140)
    print("wrote", os.path.join(OUT, "RESULTS.md"), "and progress.png")


if __name__ == "__main__":
    main()
