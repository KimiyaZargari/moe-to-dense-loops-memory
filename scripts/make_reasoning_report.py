"""Build results/reasoning_eval/REPORT.md + plots from the run directories (no models)."""
import json, glob, math
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RE = ROOT / "results" / "reasoning_eval"
MODELS = [("teacher", "teacher (granite-3.1-1b-a400m)"), ("k8_0tok", "k8 dense, 0 tok"),
          ("distill_1B", "distill_1B")]
VA = [f"varassign_depth{d}" for d in range(7)]
AD = [f"addition_n{n}" for n in (2, 3, 4, 6, 8)]
FLOOR_VA = 0.25   # effective floor from the heuristic check (fresh 20k samples, all heuristics 25 +- 1%)
rng = np.random.default_rng(0)


def latest(name):
    d = sorted(glob.glob(str(RE / "runs" / f"{name}_2*")))
    return Path(d[-1]) if d else None


def load(name):
    d = latest(name)
    if d is None or not (d / "results.json").exists():
        return None
    res = json.load(open(d / "results.json"))
    items = {}
    for l in open(d / "per_item.jsonl"):
        r = json.loads(l); items.setdefault(r["level"], []).append(r)
    for v in items.values(): v.sort(key=lambda r: r["id"])
    return {"res": res, "items": items, "dir": d}


R = {k: load(k) for k, _ in MODELS}
avail = [(k, n) for k, n in MODELS if R[k]]
missing = [n for k, n in MODELS if not R[k]]


def chance_add(n): return 1 / (999 * n + 1)


def prim(level):  # primary correctness key
    return "argmax_ok" if level.startswith("varassign") else "greedy_ok"


def acc(k, lv):
    it = R[k]["items"][lv]; x = np.array([r[prim(lv)] for r in it], float)
    return x.mean(), math.sqrt(x.mean() * (1 - x.mean()) / len(x))


def fmt(p, s): return f"{100*p:.1f} ± {100*s:.1f}"


def table(levels, key, hdr, extra_rows=()):
    out = ["| model | " + " | ".join(hdr) + " |", "|---|" + "---|" * len(hdr)]
    for k, n in avail:
        cells = []
        for lv in levels:
            m = R[k]["res"][lv]
            if key == "primary":
                p, s = acc(k, lv); cells.append(fmt(p, s))
            elif key == "greedy":
                cells.append(fmt(m["greedy_acc"], m["greedy_se"]))
            elif key == "nll":
                nl = [r["nll"] for r in R[k]["items"][lv]]
                cells.append(f"{np.mean(nl):.2f} ± {np.std(nl, ddof=1)/math.sqrt(len(nl)):.2f}")
        out.append(f"| {n} | " + " | ".join(cells) + " |")
    out += list(extra_rows)
    return "\n".join(out)


def paired(a, b, lv):
    """paired bootstrap of acc(a)-acc(b) -> (diff, lo, hi)"""
    xa = np.array([r[prim(lv)] for r in R[a]["items"][lv]], float)
    xb = np.array([r[prim(lv)] for r in R[b]["items"][lv]], float)
    d = xa - xb; idx = rng.integers(0, len(d), (10000, len(d)))
    bs = d[idx].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def chance(lv): return FLOOR_VA if lv.startswith("varassign") else chance_add(int(lv.split("_n")[1]))


# ---------- plots ----------
def plot(levels, xs, xlabel, fname, title, floor_fn, uniform=None):
    plt.figure(figsize=(6.4, 4))
    for k, n in avail:
        p = [acc(k, lv)[0] for lv in levels]; s = [acc(k, lv)[1] for lv in levels]
        plt.errorbar(xs, p, yerr=[1.96 * e for e in s], marker="o", capsize=3, label=n)
    plt.plot(xs, [floor_fn(lv) for lv in levels], "k--", label="effective floor")
    if uniform is not None: plt.axhline(uniform, color="gray", ls=":", label="uniform chance")
    plt.xlabel(xlabel); plt.ylabel("accuracy"); plt.title(title); plt.legend(fontsize=7); plt.ylim(0, 1)
    plt.tight_layout(); plt.savefig(RE / fname, dpi=150); plt.close()


plot(VA[1:], list(range(1, 7)), "depth (reasoning levels)", "varassign_acc_vs_depth.png",
     "Variable assignment: digit-argmax accuracy (95% CI)", chance, uniform=0.10)
plot(AD, [2, 3, 4, 6, 8], "n operands", "addition_acc_vs_n.png",
     "Multi-number addition: greedy exact match (95% CI)", chance)

# ---------- lm_eval ----------
lm_rows = {}
for k, _ in MODELS:
    ds = sorted(glob.glob(str(RE / "lm_eval" / f"{k}_arith_asdiv_2*")))
    if ds and (Path(ds[-1]) / "results.json").exists():
        j = json.load(open(Path(ds[-1]) / "results.json"))
        lm_rows[k] = j.get("results", j)
for k, _ in MODELS:
    ds = sorted(glob.glob(str(RE / "lm_eval" / f"{k}_asdiv_spaced_2*")))
    if ds and k in lm_rows:
        j = json.load(open(Path(ds[-1]) / "results.json")); lm_rows[k].update(j.get("results", j))
tasks_lm = sorted({t for r in lm_rows.values() for t in r if t.startswith("arithmetic") or t in ("asdiv", "asdiv_spaced")})


def lm_cell(k, t):
    r = lm_rows[k].get(t)
    if not r: return "n/a"
    for key in ("acc,none", "exact_match,none"):
        if key in r:
            se = r.get(key.replace(",", "_stderr,"), float("nan"))
            return fmt(r[key], se) + ("‡" if t == "asdiv" else "")
    return "n/a"


GSM = {"teacher": "baseline_reasoning_medium_20261103T145939Z",
       "k8_0tok": "dense_doacp_k8_reasoning_medium_20261116T132905Z",
       "distill_1B": "distill_1B_reasoning_medium_20261122T094744Z"}


def gsm(k):
    d = GSM[k]
    if not d: return "n/a"
    r = json.load(open(ROOT / "results" / d / "results.json")); r = r.get("results", r)["gsm8k"]
    return (f"{100*r['exact_match,strict-match']:.1f} ± {100*r['exact_match_stderr,strict-match']:.1f} / "
            f"{100*r['exact_match,flexible-extract']:.1f} ± {100*r['exact_match_stderr,flexible-extract']:.1f}")


# ---------- findings ----------
find = []
for lv in VA[1:] + AD:
    t = "teacher"
    if not R.get(t): break
    pt, st = acc(t, lv)
    if not (pt - 2 * st > chance(lv)): continue
    for k, n in avail:
        if k == t: continue
        ps, ss = acc(k, lv)
        d, lo, hi = paired(t, k, lv)
        if lo > 0 and ps - 2 * ss > chance(lv):
            find.append((lv, n, pt, ps, d, lo, hi))

L = []
L.append("# Reasoning diagnostic: before / after compression\n")
L.append("Evaluation only, no training. Models are scored with bfloat16 weights, batched with left padding "
         "(explicit position_ids), greedy decoding. Data: `results/reasoning_eval/data/` (seed 20261129, sha256 in "
         "`MANIFEST.json`), 500 items per depth / n, 5-shot with same-depth examples drawn from a disjoint pool.\n")
L.append("## Caveats up front\n")
L.append("- **Models evaluated:** " + ", ".join(n for _, n in avail) + ". **distill_200M is dropped from all evaluations**: its weights no longer exist "
         "(`models/distill_200M/` is gone, only the training log remains) and it is not retrained. The distill_1B run directory has no intermediate checkpoints "
         "to use as a middle point: it contains only the final `model.safetensors`, `train_log.jsonl` and `train_args.json` (training keeps a single `train_state.pt` that is "
         "overwritten each save and deleted when training finishes). So the comparison is teacher vs k8 (0 tokens) vs distill_1B. "
         "Old distill_200M benchmark numbers are kept in a separate table below, from earlier runs.\n")
L.append("- **svamp** is not a task in the installed lm_eval (0.4.13), so it is skipped. `arithmetic` (all 10 subtasks) and "
         "`asdiv` were run, **5-shot** (my choice, not specified; the lm_eval tasks otherwise default to 0-shot). Upstream `asdiv` has a target-space scoring bug "
         "(0.0% for every model); the corrected `asdiv_spaced` task is reported instead (see the lm_eval section).\n")
L.append("- bfloat16 near-ties: when a model is close to indifferent, bf16 rounding makes the argmax depend on the batch "
         "composition (padding). In a 16-item check, float32 gave identical single/batched predictions, bf16 flipped a few. "
         "This adds noise of order a few points to near-floor cells; it does not bias them.\n")
L.append("- The format puts `=?` into a single BPE token (the tokenizer merges them). This is inherent to the specified "
         "prompt format and is the same in shots and test items.\n")
import yaml
chk = (RE / "data_check.txt").read_text().splitlines()
tab = [l for l in chk if l[:1].isdigit() and " | 500 | " in l]
fresh = [l for l in chk if l.startswith("FRESH") or (l[:1].isdigit() and "random_li=" in l)]
floor_notes = [l for l in fresh if "FAIL" in l]
L.append("## Method (the three confirmations)\n")
L.append("### 1. Data layout and heuristic floors\n")
L.append("Layout (Saunshi-style): literal block (the 4 literal statements in uniformly random order), reference block "
         "(all reference statements in a uniformly random topological order), then the query. 1 main chain + 3 distractor "
         "chains, **all exactly depth+1 statements long**, distinct literals, names from a 52-letter pool. Same generator for test "
         "items and the few-shot pool; no rejection filter. Exact solver agrees with stored answers on 100% of items "
         "(all depths, all addition n, all shots).\n")
L.append("Heuristics on **20,000 fresh samples per depth** (same generator, seed 777), accuracy %; the criterion was 25 ± 1 for depths 1–6:\n")
L.append("```\n" + "\n".join(fresh) + "\n```\n")
L.append("**Floors recorded under the stopping rule:** " + ("none needed, all heuristics within 25 ± 1% at depths 1–6, so the effective floor is 25% at every depth 1–6." if not floor_notes else "; ".join(floor_notes)) + "\n")
L.append("The same heuristics on the 500-item test files (columns: solver, random, first, last, nearest, most-frequent, best); "
         "deviations from 25 here are sampling noise (SE ≈ 2 points):\n")
L.append("```\n" + "\n".join(tab) + "\n```\n")
L.append("Depth 0 is a retrieval sanity check (nearest-literal heuristic = 100%), not a reasoning level. Tokenisation: `' d'` = token 225 + digit ids 34–43; "
         "shot and gold answer tokens identical and prefix tokenisation-stable in 36,000/36,000 checks.\n")
L.append("### 2. Kept logit positions for the gold-answer NLL\n")
vk = RE / "verify_kept_positions.json"
L.append("Forward passes use `logits_to_keep = max(len(gold_tokens)) + 1` over the batch, where gold tokens = [space token 225] + one token per answer digit, "
         "so the last `n_kept` positions contain the position that predicts every gold token (including the one before the space token). "
         "`run_reasoning_eval.py` asserts `n_kept >= max(len(gold_tokens)) + 1` for every batch. "
         "Teacher forcing over the full vocabulary softmax; NLL = sum over all gold tokens.\n")
if vk.exists():
    v = json.load(open(vk))
    L.append(f"Verification (`scripts/verify_kept_positions.py`, {v['model']}, first items of every level): n_kept vs gold tokens, and max |NLL(kept) − NLL(full logits)|:\n")
    L.append("| level | max gold tokens | n_kept | max abs NLL diff |\n|---|---|---|---|")
    for lv, d in v["levels"].items():
        L.append(f"| {lv} | {d['max_gold_tokens']} | {d['n_kept']} | {d['max_abs_nll_diff']:.2g} |")
    L.append("")
else:
    L.append("(verification file missing)\n")
L.append("### 3. lm_eval settings\n")
cfgs = {}
for k, _ in MODELS:
    ds = sorted(glob.glob(str(RE / "lm_eval" / f"{k}_arith_asdiv_2*")))
    if ds: cfgs[k] = yaml.safe_load(open(Path(ds[-1]) / "config.yaml"))
if cfgs:
    c0 = next(iter(cfgs.values()))
    L.append("Resolved config of the new arithmetic/asdiv runs (`results/reasoning_eval/lm_eval/*/config.yaml`), identical across models except `model`: "
             f"tasks = {c0.get('tasks')}, limit = {c0.get('limit')} (full sets), dtype = {c0.get('dtype')}, batch_size = {c0.get('batch_size')}, "
             f"max_length = {c0.get('max_length')}, device = {c0.get('device')}, seed = {c0.get('seed')}, log_samples = {c0.get('log_samples')}.\n")
    L.append("Differences from the earlier baseline / k8 / distill_1B configs (which produced the GSM8K numbers):\n")
    L.append("| setting | earlier GSM8K runs | new runs |\n|---|---|---|")
    old = yaml.safe_load(open(ROOT / "results" / GSM["teacher"] / "config.yaml"))
    for key in ("dtype", "batch_size", "device", "max_length", "seed", "limit"):
        L.append(f"| {key} | {old.get(key)} | {c0.get(key)} |")
    L.append(f"| tasks / few-shot | gsm8k 5-shot (+ hellaswag 10, winogrande 5) | arithmetic 5-shot, asdiv 5-shot |")
    L.append("\n**The GSM8K numbers below are the earlier fp16, batch-size-4 runs. GSM8K was not re-run, so there are no new GSM8K numbers, and they are not compared "
             "against anything from the bf16 runs.** (bf16 vs fp16 and batch size can change greedy generations slightly.)\n")
L.append("## Variable assignment\n")
L.append("Primary metric: argmax over digit ids 34–43 after appending token 225. Accuracy % ± SE. "
         "Uniform chance 10%; effective floor (best heuristic) 25% at depths 1–6.\n")
L.append(table(VA, "primary", ["depth 0 (retrieval)"] + [f"depth {d}" for d in range(1, 7)],
               ["| *uniform chance* | " + " | ".join(["10.0"] * 7) + " |",
                "| *effective floor* | 25.0† | " + " | ".join(["25.0"] * 6) + " |"]))
L.append("\n† at depth 0 the nearest-literal heuristic gets 100%; the 25% is the random-literal baseline.\n")
L.append("**Secondary: greedy exact match**\n")
L.append(table(VA, "greedy", ["depth 0 (retrieval)"] + [f"depth {d}" for d in range(1, 7)]))
L.append("\n**Summed gold-answer NLL** (nats, mean ± SE over items; includes the space token; uniform over 10 digits ≈ 2.30 + the space-token cost)\n")
L.append(table(VA, "nll", ["depth 0 (retrieval)"] + [f"depth {d}" for d in range(1, 7)]))
L.append("\n![](varassign_acc_vs_depth.png)\n")
L.append("## Multi-number addition\n")
L.append("Greedy exact match, accuracy % ± SE. Chance ≈ 1/(999n+1) ≈ 0.\n")
L.append(table(AD, "primary", [f"n={n}" for n in (2, 3, 4, 6, 8)],
               ["| *chance* | " + " | ".join(f"{100*chance_add(n):.2f}" for n in (2, 3, 4, 6, 8)) + " |"]))
L.append("\n**Summed gold-answer NLL** (nats)\n")
L.append(table(AD, "nll", [f"n={n}" for n in (2, 3, 4, 6, 8)]))
L.append("\n![](addition_acc_vs_n.png)\n")
L.append("## lm_eval: arithmetic, asdiv (5-shot, full sets) and GSM8K (existing numbers)\n")
if lm_rows:
    L.append("| model | " + " | ".join(tasks_lm) + " |")
    L.append("|---|" + "---|" * len(tasks_lm))
    for k, n in MODELS:
        if k in lm_rows: L.append(f"| {n} | " + " | ".join(lm_cell(k, t) for t in tasks_lm) + " |")
else:
    L.append("(lm_eval results not found)")
L.append("\n**‡ `asdiv` (upstream task): 0% by construction for Granite's tokenizer; the corrected `asdiv_spaced` task is reported instead.** "
         "Granite's tokenizer encodes a space before a number as its own token (`' 9'` → `['Ġ', '9']`, ids 225 + digit). In lm_eval 0.4.13 the upstream asdiv task scores the gold answer "
         "as a log-likelihood continuation *without* that leading space: the context ends in `Answer:` and the scored continuation is the bare `9` (`target_delimiter` is applied only "
         "between question and answer of the few-shot examples, not to the scored target; see `samples_asdiv.jsonl`). After `Answer:` the model's top-1 token is the space token "
         "(log-prob −0.04 … −0.2 on the five samples I inspected, vs −2.6 … −6.2 for the first digit), so the scored target can never be the greedy continuation and `acc` is 0 even for the teacher. "
         "**Fix** (`configs/lm_eval_tasks/asdiv_spaced.yaml`, run with `scripts/run_lm_extra_task.py`, 5-shot, bf16, full 2305 items): `target_delimiter: \"\"` and "
         "`doc_to_target: \"{{' ' + answer.split(' (')[0]}}\"`, i.e. the space is part of the target. Few-shot examples still read `Answer: 39`; everything else is identical to upstream. "
         "With the space the teacher's top-1 matches the gold tokens on the five inspected samples. The task is a greedy exact match on the whole answer string. svamp is skipped for now "
         "(not in this lm_eval version).\n")

import os
os.environ["HF_DATASETS_OFFLINE"] = "1"
try:
    from datasets import load_dataset
    import re, collections
    ds = load_dataset("EleutherAI/asdiv", split="validation")
    numre = re.compile(r"^-?\d+(\.\d+)?$")
    isnum = [bool(numre.match(x["answer"].split(" (")[0])) for x in ds]
    nn = len(ds) - sum(isnum)
    L.append("\n**asdiv_spaced breakdown.** ")
    L.append(f"Non-numeric answers (e.g. `Yes`, `Mrs. Hilt`, `3:30 p.m.`, `6th`; anything not matching a plain number once the ` (unit)` suffix is removed): "
             f"**{nn} of {len(ds)} items = {100*nn/len(ds):.1f}%**. The dataset version used by lm_eval (`EleutherAI/asdiv`, columns {ds.column_names}) has **no grade/difficulty field**, "
             "so accuracy per grade level cannot be reported. The only categorical field is `solution_type` (problem type); the table below uses that as a substitute.\n")
    samp = {}
    for k, _ in MODELS:
        d_ = sorted(glob.glob(str(RE / "lm_eval" / f"{k}_asdiv_spaced_2*")))
        if d_:
            samp[k] = {r["doc_id"]: r["acc"] for r in map(json.loads, open(Path(d_[-1]) / "samples_asdiv_spaced.jsonl"))}
    def grp(k, idx):
        v = [samp[k][i] for i in idx if i in samp[k]]
        return (sum(v) / len(v), math.sqrt(sum(v) / len(v) * (1 - sum(v) / len(v)) / len(v)), len(v)) if v else None
    def cellg(k, idx):
        g = grp(k, idx); return "n/a" if g is None else fmt(g[0], g[1])
    keys = [k for k, _ in MODELS if k in samp]
    names = dict(MODELS)
    L.append("| subset | n | " + " | ".join(names[k] for k in keys) + " |\n|---|---|" + "---|" * len(keys))
    allidx = list(range(len(ds)))
    L.append(f"| all | {len(ds)} | " + " | ".join(cellg(k, allidx) for k in keys) + " |")
    L.append(f"| numeric answers | {len(ds)-nn} | " + " | ".join(cellg(k, [i for i in allidx if isnum[i]]) for k in keys) + " |")
    L.append(f"| non-numeric answers | {nn} | " + " | ".join(cellg(k, [i for i in allidx if not isnum[i]]) for k in keys) + " |")
    types = collections.Counter(ds["solution_type"])
    for t_, c in types.most_common():
        if c >= 40:
            idx = [i for i in allidx if ds[i]["solution_type"] == t_]
            L.append(f"| solution_type = {t_} | {c} | " + " | ".join(cellg(k, idx) for k in keys) + " |")
    L.append(f"\n(solution_types with fewer than 40 items omitted; {sum(c for c in types.values() if c < 40)} items.)\n")
except Exception as e:  # keep the report buildable
    L.append(f"\n(asdiv breakdown unavailable: {e})\n")
L.append("\n**GSM8K** (5-shot, full test set, strict / flexible %, reused from earlier runs)\n")
L.append("| model | GSM8K strict / flexible |\n|---|---|")
for k, n in MODELS: L.append(f"| {n} | {gsm(k)} |")
import subprocess
def _res(path=None, gitpath=None):
    try:
        txt = open(ROOT / path).read() if path else subprocess.check_output(["git", "show", f"HEAD:{gitpath}"], cwd=ROOT, text=True)
        j = json.loads(txt); return j.get("results", j)
    except Exception:
        return None
OLD = {  # earlier runs: float16, batch_size 4, hellaswag/triviaqa/arc_easy limit 1000, mmlu_continuation limit 30/subject
    "teacher": ("results/baseline_reasoning_medium_20261103T145939Z/results.json", "results/baseline_knowledge_medium2_20261103T131441Z/results.json"),
    "k8 dense, 0 tok": ("results/dense_doacp_k8_reasoning_medium_20261116T132905Z/results.json", "results/dense_doacp_k8_knowledge_medium_20261114T133120Z/results.json"),
    "distill_200M (weights lost)": (None, None),
    "distill_1B": ("results/distill_1B_reasoning_medium_20261122T094744Z/results.json", "results/distill_1B_knowledge_medium_20261122T094429Z/results.json"),
}
GIT200 = ("results/distill_200M_reasoning_medium_20261121T103546Z/results.json", "results/distill_200M_knowledge_medium_20261121T103227Z/results.json")
def _cell(r, t, key, ek):
    if not r or t not in r or key not in r[t]: return "n/a"
    return fmt(r[t][key], r[t].get(ek, float("nan")))
L.append("\n## Earlier benchmark runs (NOT part of this evaluation)\n")
L.append("Numbers copied from the earlier benchmark runs (`results/*_reasoning_medium_*`, `results/*_knowledge_medium_*`): float16, batch size 4, "
         "hellaswag / triviaqa / arc_easy on the first 1000 items, mmlu_continuation on 30 items per subject, GSM8K and winogrande on the full sets. "
         "The settings differ from the bf16 runs above, so these are shown for reference only and are not compared with the new numbers. "
         "distill_200M's rows come from git HEAD (the result files were deleted from the working tree).\n")
L.append("| model | GSM8K strict | GSM8K flexible | winogrande | hellaswag acc_norm | triviaqa EM | arc_easy acc | mmlu_continuation |\n|---|---|---|---|---|---|---|---|")
for name, (pr, pk) in OLD.items():
    if name.startswith("distill_200M"):
        r, kn = _res(gitpath=GIT200[0]), _res(gitpath=GIT200[1])
    else:
        r, kn = _res(pr), _res(pk)
    L.append(f"| {name} | {_cell(r,'gsm8k','exact_match,strict-match','exact_match_stderr,strict-match')} | "
             f"{_cell(r,'gsm8k','exact_match,flexible-extract','exact_match_stderr,flexible-extract')} | "
             f"{_cell(r,'winogrande','acc,none','acc_stderr,none')} | {_cell(r,'hellaswag','acc_norm,none','acc_norm_stderr,none')} | "
             f"{_cell(kn,'triviaqa','exact_match,remove_whitespace','exact_match_stderr,remove_whitespace')} | "
             f"{_cell(kn,'arc_easy','acc,none','acc_stderr,none')} | {_cell(kn,'mmlu_continuation','acc,none','acc_stderr,none')} |")
L.append("\n## Where is the teacher above chance and a student between chance and the teacher?\n")
L.append("Criteria: teacher accuracy − 2 SE > chance/floor; student accuracy − 2 SE > chance/floor; paired bootstrap "
         "(10,000 resamples over the same 500 items) 95% CI of teacher − student entirely > 0. Depth 0 excluded. "
         "Primary metrics (digit argmax; addition greedy exact match).\n")
if find:
    L.append("| task / level | student | teacher % | student % | teacher − student (95% CI) |\n|---|---|---|---|---|")
    for lv, n, pt, ps, d, lo, hi in find:
        L.append(f"| {lv} | {n} | {100*pt:.1f} | {100*ps:.1f} | {100*d:.1f} ({100*lo:.1f}, {100*hi:.1f}) |")
else:
    L.append("**None.** No task/level meets all three criteria.")
L.append("\n**lm_eval arithmetic subtasks** (open-ended number answers, chance ≈ 0; upstream asdiv excluded, see ‡; asdiv_spaced included). Criteria: teacher − 2 SE > 0; student − 2 SE > 0; "
         "unpaired z = (teacher − student)/√(SE_t² + SE_s²) > 2 (per-item pairing not used here).\n")
rows = []
if "teacher" in lm_rows:
    for k, n in avail:
        if k == "teacher" or k not in lm_rows: continue
        for t in tasks_lm:
            if t == "asdiv": continue
            a_, b_ = lm_rows["teacher"][t], lm_rows[k][t]
            pt, st = a_["acc,none"], a_["acc_stderr,none"]; ps, ss = b_["acc,none"], b_["acc_stderr,none"]
            z = (pt - ps) / math.sqrt(st**2 + ss**2 + 1e-12)
            if pt - 2 * st > 0 and ps - 2 * ss > 0 and z > 2:
                rows.append(f"| {t} | {n} | {100*pt:.1f} | {100*ps:.1f} | {z:.1f} |")
if rows:
    L.append("| subtask | student | teacher % | student % | z |\n|---|---|---|---|---|"); L += rows
else:
    L.append("None.")
L.append("\n## Reading the results (written after the run; numbers from the tables above)\n"
         "- **Variable assignment is not a usable reasoning probe for these models in this format.** The teacher's digit-argmax accuracy at depths 1–6 "
         "(23.2, 17.6, 14.8, 13.2, 10.0, 10.6%) is at or *below* the 25% effective floor, and falls to uniform chance (10%) by depth 5. It is above 10% only at depths 1–4. "
         "So the teacher never clears the floor, and the requested list is empty for this task. Depth 0 (retrieval) is only 34% for the teacher.\n"
         "- distill_1B's point estimates at depths 3–6 (21.2, 18.6, 19.2, 15.8%) are above the teacher's, though still below the 25% floor; the difference was not tested "
         "for significance and should not be read as the student out-reasoning the teacher (both are near-floor, and bf16 near-tie noise applies).\n"
         "- k8 dense at 0 tokens is at or below chance everywhere and its NLLs are huge (16–52 nats): the untrained compressed model is broken, as expected.\n"
         "- **Addition** is where the teacher is clearly competent (94 / 83 / 56 / 9 / 0% for n = 2 / 3 / 4 / 6 / 8) and both students are at ≈0%. No student is clearly above chance there, so the "
         "'student between chance and teacher' set is empty for addition. distill_1B's NLL (7.7–8.7 nats) is far above the teacher's at small n.\n"
         "- **lm_eval arithmetic:** distill_1B is clearly above 0 but far below the teacher on five subtasks (table above) and on `asdiv_spaced` (teacher 38.8%, distill_1B 4.2%, k8 0%). These are the only places this diagnostic finds the pattern you asked about: arithmetic_1dc, 2da, 2dm, 2ds, 3ds and asdiv_spaced.\n"
         "- The upstream `asdiv` column is a scoring bug (see ‡); do not use it.\n"
         "- The fresh-sample log line says 'same generator + filter' only because of a label left in the check script; there is no filter any more.\n")
L.append("\n## Files\n- Run dirs (config, environment, metrics, per-item): `results/reasoning_eval/runs/`, `results/reasoning_eval/lm_eval/`\n"
         "- Scripts: `scripts/gen_reasoning_data.py`, `scripts/check_reasoning_data.py`, `scripts/run_reasoning_eval.py`, `scripts/make_reasoning_report.py`\n")
(RE / "REPORT.md").write_text("\n".join(L))
print("wrote", RE / "REPORT.md")
