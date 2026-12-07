#!/usr/bin/env python
"""Build results/loop_lora_pilot/REPORT.md (+ loss.png, gates.png) from training logs and evals.

Inputs under results/loop_lora_pilot/: <run>/train_log.jsonl, heldout/<set>/<run>.npz (sets: gsm8k, finemath, fineweb;
seed repeats are <run>_s1, <run>_s2), lm_eval/loop_lora_pilot_<run>_*/results.json (GSM8K accuracy, seed 0 only),
data/train_finemath_5M.pt.contamination.json.   Run:  python scripts/analyze_loop_pilot.py

Metrics. Decision metrics: GSM8K gold-solution NLL (primary) and KL to the teacher, TOKEN-WEIGHTED (sum over all scored
solution tokens / token count; the bootstrap resamples whole questions); then held-out finemath KL/ppl and FineWeb-Edu KL
(forgetting). GSM8K accuracy (5-shot, strict + flexible) is only a "must not get significantly worse" check and a
tie-breaker.  Deltas are signed so POSITIVE = the run is better than the reference.

Significance rule (user decision 2026-11-23): a delta passes only if  Δ > 2 x max(paired question-SE, seed SD of the
difference).  The seed SD of a difference is the SD over seeds {0,1,2} of the per-seed difference when both arms have >= 2
seeds; otherwise sqrt(2) x the pooled single-run seed SD (from the arms that have repeats), and the cell is marked "~".
The pilot never concludes that looping fails.
"""
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "results", "loop_lora_pilot")

from loops import counters as C  # noqa: E402
from loops.evalkit import paired_bootstrap  # noqa: E402


class Cfg:  # distill_1B
    hidden_size, intermediate_size, num_attention_heads, num_key_value_heads = 1024, 4096, 16, 8
    num_hidden_layers, vocab_size = 24, 49152


L = Cfg.num_hidden_layers
SPEC = {  # run -> (mechanism, scope, T, r, widen)
    "C1": ("none", None, 1, 0, 0),
    "C2-block": ("gated_loop", "layer_block", 2, 0, 0), "L-block": ("lora_loop", "layer_block", 2, 16, 0),
    "C2-stack": ("gated_loop", "stack", 2, 0, 0), "L-stack": ("lora_loop", "stack", 2, 16, 0),
    "C3-5.9M": ("widen", None, 1, 0, 80), "C3-stack": ("widen", None, 1, 0, 94),
}
TWIN = {"L-block": "C2-block", "L-stack": "C2-stack"}
C3_OF = {"L-block": "C3-5.9M", "L-stack": "C3-stack"}
LOOP_OF = {"block": ("C2-block", "L-block"), "stack": ("C2-stack", "L-stack")}
SETS = ("gsm8k", "finemath", "fineweb")
SEEDS = (0, 1, 2)
DIAG = ["C3-5.9M", "C3-5.9M_s1", "C3-5.9M_s2", "C3-5.9M-lr3e-5", "C3-5.9M-init1", "C3-5.9M-init2"]
REPS = 10_000
_cache = {}


def rn(run, seed):
    return run if seed == 0 else f"{run}_s{seed}"


def H(run, s):
    """per-sequence arrays of `run` on set `s`, or None."""
    k = (run, s)
    if k not in _cache:
        f = os.path.join(RES, "heldout", s, f"{run}.npz")
        if os.path.exists(f):
            z = np.load(f)
            _cache[k] = {a: z[a] for a in z.files}
        else:
            _cache[k] = None
    return _cache[k]


def ratio(z, m):  # token-weighted mean of metric m ("nll" | "kl")
    return float(z[m + "_sum"].sum() / z["n_tok"].sum())


def boot(ref, run, m):
    """Paired bootstrap over questions of the token-weighted metric. Returns (delta = ref - run, SE); positive = run better."""
    n = len(ref["n_tok"])
    idx = np.random.default_rng(0).integers(0, n, size=(REPS, n))
    den = ref["n_tok"][idx].sum(1)
    d = (ref[m + "_sum"][idx].sum(1) - run[m + "_sum"][idx].sum(1)) / den
    return ratio(ref, m) - ratio(run, m), float(d.std())


def seed_sd_diff(ref, run, s, m):
    ds = [ratio(H(rn(ref, sd), s), m) - ratio(H(rn(run, sd), s), m)
          for sd in SEEDS if H(rn(ref, sd), s) is not None and H(rn(run, sd), s) is not None]
    return (float(np.std(ds, ddof=1)), len(ds)) if len(ds) >= 2 else (None, len(ds))


POOL_ARMS = ("C1", "C2-block", "L-block", "C3-5.9M")  # arms with seed repeats


def pooled_single_sd(s, m, with_df=False):
    """Per-run seed SD pooled over ALL arms that have >= 2 seeds: sqrt(sum_i (n_i-1) var_i / sum_i (n_i-1))."""
    num, df = 0.0, 0
    for r in POOL_ARMS:
        v = [ratio(H(rn(r, sd), s), m) for sd in SEEDS if H(rn(r, sd), s) is not None]
        if len(v) >= 2:
            num += (len(v) - 1) * np.var(v, ddof=1)
            df += len(v) - 1
    sd = float(np.sqrt(num / df)) if df else None
    return (sd, df) if with_df else sd


def test(ref, run, s, m):
    """Δ(ref-run), question SE, seed noise, pass flag. Seed noise is NOT a single SD from 3 runs: it is the larger of
    (i) the SD of this pair's per-seed differences and (ii) sqrt(2) x the per-run SD pooled over all arms; the pass rule is
    Δ > 2 x max(question SE, seed noise)."""
    a, b = H(ref, s), H(run, s)
    if a is None or b is None:
        return None
    d, se = boot(a, b, m)
    sd_pair, n = seed_sd_diff(ref, run, s, m)
    p = pooled_single_sd(s, m)
    sd_pool = np.sqrt(2) * p if p is not None else None
    cands = [x for x in (sd_pair, sd_pool) if x is not None]
    sd = max(cands) if cands else 0.0
    approx = None if not cands else (sd_pair is None)  # True: no repeats for this pair, pooled estimate only
    return {"d": d, "se": se, "sd": sd, "sd_pair": sd_pair, "sd_pool": sd_pool, "approx": approx, "ok": d > 2 * max(se, sd)}


def tstr(t):
    if t is None:
        return "–"
    tag = {False: "", True: "~", None: " (no seed data)"}[t["approx"]]
    return f"{t['d']:+.4f} (q {t['se']:.4f}, seed {t['sd']:.4f}{tag}) {'PASS' if t['ok'] else 'fail'}"


def counters_row(run):
    mech, scope, T, r, w = SPEC[run]
    base = C.base_params(Cfg)
    if mech == "none":
        return base, 0, C.fwd_flops_per_token(Cfg), 1.0
    if mech == "widen":
        return base, C.loop_params(Cfg, L, "widen", 1, widen=w), C.fwd_flops_per_token(Cfg, mechanism="widen", widen=w), 1.0
    new = C.loop_params(Cfg, L, mech, T, r, scope=scope)
    return base, new, C.fwd_flops_per_token(Cfg, L, T, r, mech, scope), C.kv_mult(Cfg, L, T, scope)


def load_log(run):
    f = os.path.join(RES, run, "train_log.jsonl")
    return [json.loads(x) for x in open(f)] if os.path.exists(f) else []


def lm_scores(run):
    """{name: (value, per-question 0/1 array)}: gsm8k_strict, gsm8k_flex."""
    out = {}
    dirs = sorted(glob.glob(os.path.join(RES, "lm_eval", f"loop_lora_pilot_{run}_*")))
    if not dirs and run == "distill_1B":  # Stage-1 eval (same settings: 5-shot, full test set)
        dirs = sorted(glob.glob(os.path.join(ROOT, "results", "distill_1B_reasoning_medium_*")))[-1:]
    for d in dirs:
        res = json.load(open(os.path.join(d, "results.json")))["results"]
        for name, key, filt in (("gsm8k_strict", "exact_match,strict-match", "strict-match"),
                                ("gsm8k_flex", "exact_match,flexible-extract", "flexible-extract")):
            if "gsm8k" not in res or key not in res["gsm8k"]:
                continue
            rows = {}
            sf = glob.glob(os.path.join(d, "samples_gsm8k*.jsonl"))
            if sf:
                for line in open(sf[0]):
                    s = json.loads(line)
                    if s.get("filter") == filt:
                        rows[s["doc_id"]] = float(s["exact_match"])
            out[name] = (res["gsm8k"][key], np.array([rows[k] for k in sorted(rows)]))
    return out


def acc_delta(lm, ref, run, name):
    a, b = lm.get(ref, {}).get(name), lm.get(run, {}).get(name)
    if not a or not b or len(a[1]) == 0 or len(a[1]) != len(b[1]):
        return None
    d, se, _, _ = paired_bootstrap(b[1], a[1], REPS)  # run - ref
    return d, se


def fmt(x, nd=4):
    return "–" if x is None else f"{x:.{nd}f}"


def main():
    logs = {r: load_log(r) for r in SPEC}
    lm = {r: lm_scores(r) for r in list(SPEC) + ["distill_1B"]}
    has_seeds = any(H(rn("C1", sd), "gsm8k") is not None for sd in (1, 2))
    md = ["# Loop LoRA pilot: 5M tokens of finemath-4plus, distill_1B, all 24 layers", "",
          "Scopes in the pilot: **layer_block** (each full layer applied twice, in place) and **stack** (whole 24-layer stack "
          "applied twice). The layer_ffn scope was dropped. Pilot decides: (1) implementation correct, (2) nothing "
          "diverges, (3) gates open, (4) which scope gets a 100M-token run. **It does not decide whether looping works.**", "",
          "Decision metrics: GSM8K gold-solution **NLL** (primary) and **KL** to the teacher (token-weighted over the "
          "175,648 scored solution tokens; bootstrap over the 1,319 questions), then held-out finemath KL/ppl and "
          "FineWeb-Edu KL (forgetting). GSM8K accuracy is only a no-worse check and tie-breaker. Deltas: positive = better.", "",
          "**Significance rule:** Δ must exceed 2 × max(paired question-SE, seed SD of the difference). "
          + ("Seed SDs come from seeds 0,1,2 (C1, C2-block, L-block); `~` = estimated as √2 × pooled single-run SD "
             "because that pair has no seed repeats." if has_seeds else
             "**Seed repeats are not available yet, so the seed SD is 0 here and every verdict below is provisional.**"), "",
          "## Table A: cost and absolute metrics (seed 0)", "",
          "| run | new params | fwd GFLOP/tok | KV × | FLOP-matched k | final |gate| pass 2 | GSM8K NLL | GSM8K KL | "
          "GSM8K acc strict | GSM8K acc flex | finemath KL | finemath ppl | fineweb KL |", "|" + "---|" * 13]
    for r in ["distill_1B"] + list(SPEC):
        if r == "distill_1B":
            new, fl, kv, k, gates = 0, C.fwd_flops_per_token(Cfg), 1.0, 8.0, "–"
        else:
            _, new, fl, kv = counters_row(r)
            k = C.matched_k(Cfg, fl)
            g = logs[r][-1].get("alpha_absmean") if logs[r] else None
            gates = "–" if g is None else ", ".join(f"{x:.3f}" for x in g)
        zs = {s: H(r, s) for s in SETS}
        v = lambda s, m: ratio(zs[s], m) if zs[s] is not None else None
        gs, gf = lm.get(r, {}).get("gsm8k_strict"), lm.get(r, {}).get("gsm8k_flex")
        ppl = float(np.exp(v("finemath", "nll"))) if zs["finemath"] is not None else None
        md.append(f"| {'distill_1B (start)' if r == 'distill_1B' else r} | {new:,} | {fl / 1e9:.3f} | {kv:.2f} | {k:.2f} | {gates} | "
                  f"{fmt(v('gsm8k', 'nll'))} | {fmt(v('gsm8k', 'kl'))} | {fmt(gs[0] if gs else None)} | "
                  f"{fmt(gf[0] if gf else None)} | {fmt(v('finemath', 'kl'))} | {fmt(ppl, 3)} | {fmt(v('fineweb', 'kl'))} |")

    # ---------------- per-arm mean ± seed SD
    md += ["", "## Table S: seed repeats (mean ± SD over the available seeds; n = number of seeds)", "",
           "| arm | n | GSM8K NLL | GSM8K KL | finemath KL | fineweb KL |", "|---|---|---|---|---|---|"]
    for r in ["C1", "C2-block", "L-block", "C3-5.9M"]:
        cells, n_seeds = [], 0
        for s, m in (("gsm8k", "nll"), ("gsm8k", "kl"), ("finemath", "kl"), ("fineweb", "kl")):
            v = [ratio(H(rn(r, sd), s), m) for sd in SEEDS if H(rn(r, sd), s) is not None]
            n_seeds = max(n_seeds, len(v))
            cells.append("–" if not v else (f"{np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}" if len(v) > 1 else f"{v[0]:.4f} (n=1)"))
        md.append(f"| {r} | {n_seeds} | " + " | ".join(cells) + " |")

    # ---------------- noise analysis
    md += ["", "## Noise analysis: seed-to-seed variation (GSM8K gold-solution metrics, token-weighted)", "",
           "Within a seed every arm reads the identical sequence order (permutation depends only on the seed; seed 0 = the "
           "original file order); seeds differ only in order and in the init of new parameters (LoRA A, C3 rows). "
           "GPU non-determinism is included in the spread.", ""]
    for m, mname in (("nll", "NLL"), ("kl", "KL")):
        md += [f"### {mname}", "", "**(a) per-seed values and per-seed paired differences** (positive = second arm better):", "",
               "| quantity | seed 0 | seed 1 | seed 2 | mean | SD (ddof=1) |", "|---|---|---|---|---|---|"]
        rows = [(f"{r} value", lambda sd, r=r: (ratio(H(rn(r, sd), "gsm8k"), m) if H(rn(r, sd), "gsm8k") is not None else None))
                for r in POOL_ARMS]
        for a_, b_ in (("C1", "C2-block"), ("C1", "L-block"), ("C2-block", "L-block"), ("C1", "C3-5.9M")):
            rows.append((f"Δ {b_} vs {a_}  ({a_} − {b_})", lambda sd, a_=a_, b_=b_: (
                ratio(H(rn(a_, sd), "gsm8k"), m) - ratio(H(rn(b_, sd), "gsm8k"), m)
                if H(rn(a_, sd), "gsm8k") is not None and H(rn(b_, sd), "gsm8k") is not None else None)))
        for name, fn in rows:
            v = [fn(sd) for sd in SEEDS]
            have = [x for x in v if x is not None]
            cells = ["–" if x is None else (f"{x:+.4f}" if name.startswith("Δ") else f"{x:.4f}") for x in v]
            mean = f"{np.mean(have):+.4f}" if have and name.startswith("Δ") else (f"{np.mean(have):.4f}" if have else "–")
            sdv = f"{np.std(have, ddof=1):.4f}" if len(have) > 1 else "–"
            md.append(f"| {name} | " + " | ".join(cells) + f" | {mean} | {sdv} |")
        pooled, df = pooled_single_sd("gsm8k", m, with_df=True)
        md += ["", f"**(b) pooled per-run SD across all arms:** " +
               (f"{pooled:.4f} (df = {df}; arms with ≥2 seeds: " + ", ".join(
                   r for r in POOL_ARMS if sum(H(rn(r, sd), 'gsm8k') is not None for sd in SEEDS) >= 2) + ")"
                if pooled is not None else "not available yet (needs seed repeats)"),
               "", "**(c) SD of the paired differences** (the noise that matters for a comparison; compare with √2 × pooled "
               "= " + (f"{np.sqrt(2) * pooled:.4f}" if pooled is not None else "–") + "):", ""]
        for a_, b_ in (("C1", "C2-block"), ("C1", "L-block"), ("C2-block", "L-block")):
            sd_, n_ = seed_sd_diff(a_, b_, "gsm8k", m)
            md.append(f"- {a_} vs {b_}: " + (f"{sd_:.4f} (n = {n_} seeds)" if sd_ is not None else f"not available (n = {n_} seeds)"))
        md.append("")
    md += ["The significance rule uses max(question SE, SD of this pair's differences, √2 × pooled per-run SD): no verdict "
           "rests on one SD from three runs. Also check that the per-seed differences above have the same sign in every seed.", ""]

    # ---------------- Table B: effect of every arm vs C1
    md += ["", "## Table B: every arm vs C1 on GSM8K gold-solution NLL and KL", "",
           "| arm | ΔNLL vs C1 | ΔKL vs C1 |", "|---|---|---|"]
    for r in SPEC:
        if r != "C1":
            md.append(f"| {r} | {tstr(test('C1', r, 'gsm8k', 'nll'))} | {tstr(test('C1', r, 'gsm8k', 'kl'))} |")

    # ---------------- Table R: decision rule per scope
    md += ["", "## Table R: the two questions per scope (GSM8K gold NLL and KL)", "",
           "1. **Does the loop help?** C2 (loop, no LoRA) vs C1 (no loop). 2. **Does per-pass LoRA add anything?** L vs its C2 "
           "twin, and L vs the param-matched C3 (is it looping or just extra parameters?). An L arm **COUNTS** only if it "
           "also beats C1 and passes the accuracy no-worse check.", "",
           "| scope | loop effect: C2 vs C1 (NLL) | (KL) | LoRA effect: L vs twin (NLL) | (KL) | L vs C3 (NLL) | (KL) | "
           "L vs C1 (NLL) | (KL) | accuracy check | verdict |", "|" + "---|" * 11]
    verdicts = {}
    for scope, (c2, l) in LOOP_OF.items():
        c3 = C3_OF[l]
        T = {k: test(*a, 'gsm8k', m) for k, a, m in (
            ("c2n", ("C1", c2), "nll"), ("c2k", ("C1", c2), "kl"), ("tn", (c2, l), "nll"), ("tk", (c2, l), "kl"),
            ("3n", (c3, l), "nll"), ("3k", (c3, l), "kl"), ("1n", ("C1", l), "nll"), ("1k", ("C1", l), "kl"))}
        worse = []
        for name in ("gsm8k_strict", "gsm8k_flex"):
            x = acc_delta(lm, "C1", l, name)
            if x is not None and x[1] > 0 and x[0] < -2 * x[1]:
                worse.append(name)
        acc_check = "SIGNIFICANTLY WORSE (" + ", ".join(worse) + ")" if worse else (
            "ok" if acc_delta(lm, "C1", l, "gsm8k_flex") is not None else "–")
        ok = lambda t: t is not None and t["ok"]
        loop_helps = ok(T["c2n"]) and ok(T["c2k"])
        lora_adds = all(ok(T[k]) for k in ("tn", "tk", "3n", "3k", "1n", "1k"))
        if lora_adds and not worse:
            verdict = "COUNTS: L beats C1, its twin and C3"
        elif lora_adds:
            verdict = "no: beats controls but accuracy significantly worse than C1"
        elif loop_helps:
            verdict = "loop helps (C2 beats C1); LoRA adds nothing beyond it"
        else:
            verdict = "no gain over C1 beyond noise"
        if not has_seeds:
            verdict = "PROVISIONAL (no seed repeats yet): " + verdict
        verdicts[scope] = verdict
        md.append(f"| {scope} | " + " | ".join(tstr(T[k]) for k in ("c2n", "c2k", "tn", "tk", "3n", "3k", "1n", "1k")) +
                  f" | {acc_check} | {verdict} |")
    md += ["", "The relevant result per scope is the loop effect (C2 vs C1). The LoRA's own contribution is small "
               "(per-pass LoRA output is about 1% of the base FFN output) and is judged against the noise floor above.", ""]

    # ---------------- secondary sets
    md += ["## Table C: secondary held-out sets vs C1 (finemath = domain gain, fineweb = forgetting; seed 0 only)", "",
           "| arm | Δ finemath KL | Δ fineweb KL |", "|---|---|---|"]
    for r in SPEC:
        if r != "C1":
            md.append(f"| {r} | {tstr(test('C1', r, 'finemath', 'kl'))} | {tstr(test('C1', r, 'fineweb', 'kl'))} |")

    # ---------------- C3 diagnostic
    md += ["", "## C3-5.9M diagnostic: why is it worse than C1 on GSM8K gold although it starts identical?", "",
           "C3-5.9M adds 80 untied FFN hidden units per layer (gate/up random with std matched to the layer's own gate_proj, "
           "down columns zero, so the function is identical at init) and trains them at lr 3e-4. On the TRAINING data it is not "
           "worse (final train loss 0.7548 vs C1 0.7569; C3-stack 0.7547); the gap is specific to the GSM8K gold set. "
           "Variants: the same run with new rows at the base lr 3e-5, with a different init (same data order), and with "
           "different seeds (data order + init).", "",
           "| run | GSM8K NLL | GSM8K KL | ΔNLL vs C1 |", "|---|---|---|---|"]
    for r in DIAG:
        z = H(r, "gsm8k")
        if z is not None and H("C1", "gsm8k") is not None:
            md.append(f"| {r} | {ratio(z, 'nll'):.4f} | {ratio(z, 'kl'):.4f} | {tstr(test('C1', r, 'gsm8k', 'nll'))} |")
    md += ["", "Measured facts: new down-projection columns end at rms 0.0021 (base down_proj rms 0.0041) in both C3 runs; "
               "the new rows carry only about 3-7% of the gradient norm, so global clipping does not distort the base update. "
               "Read the table above: if lr 3e-5 or other inits/seeds land back near C1, the C3 gap was run-to-run noise or "
               "the high lr on small-gradient rows (Adam amplifies noise there); if every variant stays worse, the widening "
               "itself hurts on this set.", ""]

    # ---------------- accuracy MDD
    n_q = 1319
    md += ["## GSM8K accuracy: base rate and minimum detectable difference", ""]
    base = lm.get("distill_1B", {})
    for name, label in (("gsm8k_strict", "strict"), ("gsm8k_flex", "flexible")):
        x = base.get(name)
        if x:
            p = x[0]
            se_ub = np.sqrt(2 * p * (1 - p) / n_q)
            md.append(f"- distill_1B {label}: {p:.4f} ({round(p * n_q)}/{n_q}); paired, n={n_q}, 95%: MDD ≤ {100 * 1.96 * se_ub:.2f} "
                      f"points (≤ {100 * 2.8 * se_ub:.2f} for 80% power), upper bound assuming independent errors.")
            if p >= 0.05:
                md.append(f"- **NOTE: {label} accuracy ≥ 5%: tell the user, reconsider the weight of accuracy.**")
    emp = []
    for r in SPEC:
        a_, b_ = lm.get("C1", {}).get("gsm8k_flex"), lm.get(r, {}).get("gsm8k_flex")
        if r != "C1" and a_ and b_ and len(a_[1]) == len(b_[1]) and len(a_[1]):
            disc = float(np.mean(a_[1] != b_[1]))
            emp.append(f"{r}: discordant {disc:.4f} → MDD {100 * 1.96 * np.sqrt(disc / n_q):.2f} pts")
    if emp:
        md.append("- Empirical (flexible, vs C1): " + "; ".join(emp))
    acc_rows = []
    for r in SPEC:
        x, y = acc_delta(lm, "C1", r, "gsm8k_flex"), acc_delta(lm, "C1", r, "gsm8k_strict")
        if r != "C1" and (x or y):
            acc_rows.append(f"{r}: flex {x[0] * 100:+.2f} ± {x[1] * 100:.2f}, strict {y[0] * 100:+.2f} ± {y[1] * 100:.2f}" if x and y else r)
    if acc_rows:
        md += ["- Δ accuracy vs C1 (points ± paired SE, positive = better): " + "; ".join(acc_rows)]
    md += ["", "## FLOP-matched dense k (loops/counters.py, ctx 1024; the plan's C4 = k=16 is not in the pilot)", "",
           "| run | k |", "|---|---|"]
    for r in SPEC:
        _, _, fl, _ = counters_row(r)
        md.append(f"| {r} | {C.matched_k(Cfg, fl):.2f} |")
    md += ["", "C3-5.9M = +80 FFN hidden units/layer = 5,898,240 params (L-block adds 5,947,416, so it has 0.8% fewer "
               "added params); C3-stack = +94 (matches L-stack). New C3 rows train at lr 3e-4. Parity note for later: a C4 k=16 "
               "control must have the same total distillation tokens as distill_1B (1B + 5M finemath tokens)."]

    md += ["", "## Verdicts (one line per scope)", ""]
    for scope, (c2, l) in LOOP_OF.items():
        lg = logs.get(l, [])
        if not lg:
            md.append(f"- **{scope}**: not run")
            continue
        if any("aborted" in x for x in lg):
            md.append(f"- **{scope}**: unstable (aborted: {'; '.join(lg[-1]['aborted'])})")
            continue
        gate = lg[-1].get("alpha_absmean")
        gtxt = f"; mean |gate| {max(gate):.3f}" if gate else ""
        if gate is not None and max(gate) < 0.05:
            md.append(f"- **{scope}**: gates stayed small (below the plan's 0.05 threshold){gtxt}; {verdicts.get(scope, '')}")
        else:
            md.append(f"- **{scope}**: {verdicts.get(scope, 'no eval yet')}{gtxt}")
    md += ["", "Recommendation for the 100M-token run: the scopes whose loop effect passes the rule above; if none pass, the "
               "pilot cannot rank them, which is not evidence that looping fails.", "", "## Data and contamination", ""]
    cf = os.path.join(RES, "data", "train_finemath_5M.pt.contamination.json")
    if os.path.exists(cf):
        c = json.load(open(cf))
        md += [f"- training file: {c['n_tokens']:,} tokens from {c['dataset']}/{c['config']}, docs {c['docs_first']:,}-{c['docs_end']:,} "
               f"(earlier math pilots used 1,500,000-1,503,178), sha256 {c['sha256'][:16]}…",
               f"- GSM8K test 13-gram check ({c['gsm8k_test_questions']} questions): {c['docs_dropped_gsm8k_overlap']} of "
               f"{c['docs_read']} docs overlapped and were dropped ({c['ngram_hits_in_dropped_docs']} hits); hits in the packed "
               f"training tokens after filtering: {c.get('ngram_hits_after_filter')}"]
    md += ["", "## Plots", "", "![loss](loss.png)", "", "![gates](gates.png)", ""]
    open(os.path.join(RES, "REPORT.md"), "w").write("\n".join(md))
    print("wrote", os.path.join(RES, "REPORT.md"))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing: skipped plots (pip install matplotlib, then rerun)")
        return
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for r in SPEC:
        lg = logs[r]
        if lg:
            x = [e["step"] for e in lg]
            ax[0].plot(x, [e["loss"] for e in lg], label=r)
            ax[1].plot(x, [e["kl"] for e in lg], label=r)
    ax[0].set_title("train loss"), ax[1].set_title("train KL")
    for a in ax:
        a.set_xlabel("step"), a.legend(fontsize=7)
    fig.tight_layout(), fig.savefig(os.path.join(RES, "loss.png"), dpi=120)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for r in SPEC:
        lg = [e for e in logs[r] if "alpha_absmean" in e]
        if lg:
            ax[0].plot([e["step"] for e in lg], [e["alpha_absmean"][0] for e in lg], label=r)
            if "bridge_dev" in lg[0]:
                ax[1].plot([e["step"] for e in lg], [e["bridge_dev"] for e in lg], label=f"{r} ‖Bridge−I‖/√d")
        hr = [e for e in logs[r] if "h_ratio" in e]
        if hr:
            ax[1].plot([e["step"] for e in hr], [e["h_ratio"][0] for e in hr], "--", label=f"{r} ‖h2‖/‖h1‖")
    ax[0].set_title("mean |gate| (alpha, or beta for stack), pass 2"), ax[1].set_title("Bridge dev / norm ratio")
    for a in ax:
        a.set_xlabel("step"), a.legend(fontsize=6)
    fig.tight_layout(), fig.savefig(os.path.join(RES, "gates.png"), dpi=120)


if __name__ == "__main__":
    main()
