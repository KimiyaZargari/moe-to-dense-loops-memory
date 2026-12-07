#!/usr/bin/env python
"""Data of the reasoning-depth experiment (formats: loops/depth.py).

  eval   evaluation items -> results/depth_loops/data/eval/<task>_<level>.jsonl + MANIFEST.json (with floors)
           chains       depths 1-8, 500 items each (scripts/gen_reasoning_data.py, 5 shots from a separate pool)
           proofwriter  test split, synthetic depth-* configs, QDep 0-5, True/False only, balanced, up to 500 per depth;
                        5 shots of the same QDep from the validation split
           clutrr       test split, every row, by hops; 5 shots from the validation split (same hops where it has them,
                        else its largest hop count)
  train  one mixed token file, 50/50 by default: finemath sequences (copied from the core-loop file) + task sequences
         (whole examples of one task and depth per sequence). Prints the number of training examples per task and depth.
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch
from transformers import AutoTokenizer

from gen_reasoning_data import gen_varassign
from loops import depth as D

SEED = 20261206
PW_REPO, PW_REV = "tasksource/proofwriter", "ee4d22d49b8486786cbc01c0b6f6f6266e56f3bd"
CL_REPO, CL_REV = "tasksource/clutrr", "3f0016e8d7bb5887f97bbf17dbe31c6860d4c56d"
N_ITEMS, N_SHOT = 500, 5
MIN_EXAMPLES = 20_000
LEXICAL_LIMIT = 0.65  # bag-of-words accuracy above this at a ProofWriter depth: tell the user before training
DATA = ROOT / "results" / "depth_loops" / "data"


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_tensors(*ts):
    h = hashlib.sha256()
    for t in ts:
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return {"n": len(rows), "sha256": sha_file(path)}


def pw_rows(split):
    """True/False questions of the synthetic depth-* configs, de-duplicated by (theory, statement)."""
    from datasets import load_dataset
    ds = load_dataset(PW_REPO, revision=PW_REV, split=split)
    ds = ds.select_columns(["id", "theory", "question", "answer", "QDep", "config"])
    seen, out = set(), []
    for r in ds:
        if not r["config"].startswith("depth-") or r["answer"] not in ("True", "False"):
            continue
        key = (r["theory"], r["question"])
        if key not in seen:
            seen.add(key)
            out.append({"theory": r["theory"], "statement": r["question"], "answer": r["answer"],
                        "depth": int(r["QDep"]), "pw_id": r["id"], "config": r["config"]})
    return out


def balanced(rows, n, rng, mode="label"):
    """Up to n rows, exactly half True and half False.
    mode "label": balanced overall. mode "strict": balanced WITHIN every value of D.pw_surface (statement negated,
    theory negates its last word), so no rule that looks only at those two features beats 50%."""
    strata = {}
    for r in rows:
        key = D.pw_surface(r["theory"], r["statement"]) if mode == "strict" else None
        strata.setdefault(key, {"True": [], "False": []})[r["answer"]].append(r)
    keys = sorted(strata, key=str)
    avail = [min(len(strata[k]["True"]), len(strata[k]["False"])) for k in keys]  # True/False pairs per stratum
    want = min(n // 2, sum(avail))
    take = [want * a // max(1, sum(avail)) for a in avail]
    for i in sorted(range(len(keys)), key=lambda i: take[i] - avail[i]):  # rounding remainder
        if sum(take) < want and take[i] < avail[i]:
            take[i] += 1
    out = []
    for k, t in zip(keys, take):
        out += rng.sample(strata[k]["True"], t) + rng.sample(strata[k]["False"], t)
    rng.shuffle(out)
    return out


def pw_item(r):
    return {"question": D.pw_question(r["theory"], r["statement"]), "answer": r["answer"]}


def lexical_shortcut(train_rows, test_sets):
    """Bag-of-words logistic regression (separate word counts for theory and statement), fitted on `train_rows`.
    test_sets: {name: rows}. Returns ({name: accuracy}, number of features)."""
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    vec = {k: CountVectorizer(lowercase=True).fit([r[k] for r in train_rows]) for k in ("theory", "statement")}
    X = lambda rows: hstack([vec[k].transform([r[k] for r in rows]) for k in vec]).tocsr()
    clf = LogisticRegression(max_iter=3000, C=1.0).fit(X(train_rows), [r["answer"] for r in train_rows])
    acc = {n: float((clf.predict(X(rows)) == [r["answer"] for r in rows]).mean()) for n, rows in test_sets.items()}
    return acc, sum(len(v.vocabulary_) for v in vec.values())


# ------------------------------------------------------------------- eval ---
def cmd_eval(a):
    out = Path(a.out) / "eval"
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    man = {"seed": SEED, "proofwriter": [PW_REPO, PW_REV], "clutrr": [CL_REPO, CL_REV],
           "pw_balance": a.pw_balance, "files": {}}

    def add(name, rows, **info):
        lens = [len(D.encode(tok, D.prompt_text(r["question"], r["shots"]))) for r in rows[:50]]
        zero = [len(D.encode(tok, r["question"])) for r in rows[:50]]
        man["files"][name] = {**write_jsonl(out / f"{name}.jsonl", rows), **info,
                              "prompt_tokens_5shot_max": max(lens), "prompt_tokens_0shot_max": max(zero)}
        print(name, json.dumps(man["files"][name]), flush=True)

    # chains: the generator's own files (depths 0-6 must be byte-identical to the existing reasoning_eval data)
    import subprocess
    gen_dir = Path(a.out) / "chains_raw"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "gen_reasoning_data.py"), "--out", str(gen_dir),
                    "--max-depth", str(max(D.CHAIN_EVAL_DEPTHS)), "--show", "0"], check=True, stdout=subprocess.DEVNULL)
    old = ROOT / "results" / "reasoning_eval" / "data" / "MANIFEST.json"
    if old.exists():
        new = json.load(open(gen_dir / "MANIFEST.json"))["files"]
        for k, v in json.load(open(old))["files"].items():
            assert new[k]["sha256"] == v["sha256"], f"{k} differs from the existing reasoning_eval data"
        print("chain files identical to results/reasoning_eval/data (depths 0-6)")
    for d in D.CHAIN_EVAL_DEPTHS:
        rows = [json.loads(l) for l in open(gen_dir / f"varassign_depth{d}.jsonl")]
        add(f"chains_{d}", rows, floor=D.CHAIN_FLOOR, chance=0.1)

    test, val, train = pw_rows("test"), pw_rows("validation"), pw_rows("train")
    # lexical-shortcut check: fitted on the whole train split, balanced like the evaluation items (all depths)
    fit_rows = []
    for d in sorted({r["depth"] for r in train}):
        part = [r for r in train if r["depth"] == d]
        fit_rows += balanced(part, len(part), random.Random(f"{SEED}/bow/train/{d}"), a.pw_balance)
    full, pw_eval = {}, {}
    for d in D.PW_EVAL_DEPTHS:
        part = [r for r in test if r["depth"] == d]
        full[d] = balanced(part, len(part), random.Random(f"{SEED}/bow/test/{d}"), a.pw_balance)
        pw_eval[d] = balanced(part, N_ITEMS, random.Random(f"{SEED}/pw/{d}"), a.pw_balance)  # the items below
    bow, n_feat = lexical_shortcut(fit_rows, {**{f"eval_{d}": v for d, v in pw_eval.items()},
                                              **{f"test_{d}": v for d, v in full.items()}})
    man["lexical"] = {"model": "bag-of-words logistic regression, theory and statement counted separately",
                      "n_fit": len(fit_rows), "n_features": n_feat, "limit": LEXICAL_LIMIT,
                      "by_depth": {str(d): {"eval_acc": bow[f"eval_{d}"], "eval_n": len(pw_eval[d]),
                                            "test_acc": bow[f"test_{d}"], "test_n": len(full[d])}
                                   for d in D.PW_EVAL_DEPTHS}}
    man["lexical_flags"] = [d for d in D.PW_EVAL_DEPTHS if max(bow[f"eval_{d}"], bow[f"test_{d}"]) > LEXICAL_LIMIT]
    print(f"lexical check (fitted on {len(fit_rows)} train rows, {n_feat} features):", flush=True)
    for d, v in man["lexical"]["by_depth"].items():
        print(f"  QDep {d}: eval items {v['eval_acc']:.3f} (n={v['eval_n']}), whole balanced test split "
              f"{v['test_acc']:.3f} (n={v['test_n']})", flush=True)
    for d in D.PW_EVAL_DEPTHS:
        rng = random.Random(f"{SEED}/pw/{d}")
        items = pw_eval[d]
        pool = balanced([r for r in val if r["depth"] == d], 400, rng, a.pw_balance)
        assert items and len(pool) >= 2 * N_SHOT, (d, len(items), len(pool))
        surface, best, per = D.pw_floor(items)
        floor = max(surface, bow[f"eval_{d}"])
        if floor > surface:
            best = "bag_of_words"
        rows = []
        for i, r in enumerate(items):
            shots, used = [], {r["theory"]}
            for s in rng.sample(pool, len(pool)):
                if s["theory"] not in used:
                    used.add(s["theory"])
                    shots.append(pw_item(s))
                if len(shots) == N_SHOT:
                    break
            rows.append({"id": i, **pw_item(r), "shots": shots, "theory": r["theory"], "statement": r["statement"]})
        add(f"proofwriter_{d}", rows, floor=floor, chance=0.5, floor_heuristic=best, heuristics=per,
            surface_floor=surface, bag_of_words=bow[f"eval_{d}"])

    from datasets import load_dataset
    cl = load_dataset(CL_REPO, revision=CL_REV)
    names = cl["test"].features["label"].names
    assert tuple(names) == D.CLUTRR_RELATIONS, names

    def cl_item(r):
        return {"question": D.clutrr_question(r["story"], r["query"]), "answer": names[r["label"]]}

    val_by = {}
    for r in cl["validation"]:
        val_by.setdefault(int(r["hops"]), []).append(r)
    test_by = {}
    for r in cl["test"]:
        test_by.setdefault(int(r["hops"]), []).append(r)
    for h in sorted(test_by):
        rng = random.Random(f"{SEED}/clutrr/{h}")
        pool_h = h if len(val_by.get(h, [])) >= 20 else max(k for k, v in val_by.items() if len(v) >= 20)
        rows = [{"id": i, **cl_item(r), "shots": [cl_item(s) for s in rng.sample(val_by[pool_h], N_SHOT)]}
                for i, r in enumerate(test_by[h])]
        labels = [r["answer"] for r in rows]
        add(f"clutrr_{h}", rows, floor=max(labels.count(x) for x in set(labels)) / len(labels),
            chance=1 / len(names), floor_heuristic="majority_class", shot_hops=pool_h)
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=1))
    print("wrote", out)
    if man["lexical_flags"]:
        print(f"\n*** Bag-of-words accuracy exceeds {LEXICAL_LIMIT:.0%} at ProofWriter QDep {man['lexical_flags']}. "
              "Do not train yet.")
    else:
        print(f"\nlexical check passed: bag-of-words <= {LEXICAL_LIMIT:.0%} at every ProofWriter depth")


# ------------------------------------------------------------------ train ---
class Source:
    """Endless stream of encoded examples of one (task, depth). Two examples with the same `group` (ProofWriter
    theory) are never put into one sequence."""

    def __init__(self, make):
        self.make, self.queue = make, []

    def next(self):
        return self.queue.pop() if self.queue else self.make()


def chain_source(tok, d, rng, banned):
    def make():
        while True:
            it = gen_varassign(rng, d)
            if it["question"] not in banned:
                banned.add(it["question"])  # also: no training chain is used twice
                ids, mask = D.encode_example(tok, it["question"], it["answer"])
                return (it["question"], None, it["answer"]), ids, mask
    return Source(make)


def pw_source(tok, rows, rng, mode="label"):
    state = {"order": [], "epoch": 0}

    def make():
        if not state["order"]:  # new epoch: balanced again, reshuffled
            state["order"], state["epoch"] = balanced(rows, len(rows), rng, mode), state["epoch"] + 1
        r = state["order"].pop()
        it = pw_item(r)
        ids, mask = D.encode_example(tok, it["question"], it["answer"])
        return (it["question"], r["theory"], it["answer"]), ids, mask
    return Source(make)


def build_task_sequence(tok, src, seq_len, sep, check=True):
    """One sequence of whole examples from `src`. Returns (ids, mask, keys)."""
    used, skipped = set(), []

    def nxt():
        for _ in range(1000):
            ex = src.next()
            key, ids, _ = ex
            assert len(ids) <= seq_len, "an example is longer than the sequence"
            if key[1] is not None and key[1] in used:
                skipped.append(ex)
                continue
            if key[1] is not None:
                used.add(key[1])
            return ex
        raise RuntimeError("no example with an unused theory")

    ids, mask, keys, leftover = D.pack_sequence(nxt, seq_len, sep, tok.pad_token_id or 0)
    src.queue.extend(skipped + ([leftover] if leftover else []))
    if check:  # the packed ids are exactly what the tokenizer gives for the joined text (what evaluation sees)
        text = D.SEP.join(D.example_text(k[0], k[2]) for k in keys)
        want = D.encode(tok, text)
        assert ids[:len(want)] == want, "packed sequence differs from the tokenisation of the joined text"
    return ids, mask, keys


def split_even(n, k):
    return [n // k + (i < n % k) for i in range(k)]


def cmd_train(a):
    out = Path(a.out)
    man = json.load(open(out / "eval" / "MANIFEST.json"))  # run `eval` first: its items are excluded from training
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    sep = D.sep_ids(tok)
    S = a.seq_len
    n_task = round(a.n_seq * a.task_share)
    n_distill = a.n_seq - n_task

    banned, eval_theories = set(), set()
    for name in man["files"]:
        if name.startswith(("chains_", "proofwriter_")):
            for r in map(json.loads, open(out / "eval" / f"{name}.jsonl")):
                if name.startswith("chains_"):
                    banned.update([r["question"]] + [s["question"] for s in r["shots"]])
                else:
                    eval_theories.add(r["theory"])
                    eval_theories.update(s["question"].split("\nStatement: ")[0] for s in r["shots"])
    n_banned = len(banned)

    train_rows = pw_rows("train")
    kept = [r for r in train_rows if r["theory"] not in eval_theories and r["depth"] in D.PW_TRAIN_DEPTHS]
    n_overlap = sum(r["theory"] in eval_theories for r in train_rows)

    n_chain, n_pw = split_even(n_task, 2)
    plan = ([("chains", d, n) for d, n in zip(D.CHAIN_TRAIN_DEPTHS, split_even(n_chain, len(D.CHAIN_TRAIN_DEPTHS)))]
            + [("proofwriter", d, n) for d, n in zip(D.PW_TRAIN_DEPTHS, split_even(n_pw, len(D.PW_TRAIN_DEPTHS)))])
    seqs, counts = [], []
    for task, d, n in plan:
        rng = random.Random(f"{SEED}/train/{task}/{d}")
        src = (chain_source(tok, d, rng, banned) if task == "chains"
               else pw_source(tok, [r for r in kept if r["depth"] == d], rng, man["pw_balance"]))
        n_ex, distinct, fill = 0, set(), 0
        for _ in range(n):
            ids, mask, keys = build_task_sequence(tok, src, S, sep)
            seqs.append((ids, mask, f"{task}_{d}"))
            n_ex += len(keys)
            distinct.update((k[0]) for k in keys)
            fill += sum(i != (tok.pad_token_id or 0) for i in ids)
        per_seq = n_ex / n
        counts.append({"task": task, "depth": d, "sequences": n, "examples": n_ex, "distinct": len(distinct),
                       "examples_per_seq": per_seq, "fill": fill / (n * S),
                       "sequences_needed_for_min": math.ceil(MIN_EXAMPLES / per_seq)})
        print(f"{task:12s} depth {d}: {n_ex:7d} examples ({len(distinct)} distinct) in {n} sequences "
              f"= {per_seq:.1f}/seq, fill {fill/(n*S):.0%}", flush=True)
    random.Random(f"{SEED}/order").shuffle(seqs)

    blob = torch.load(a.finemath)
    fm = blob["ids"]
    assert fm.shape[1] == S and len(fm) >= n_distill, (fm.shape, n_distill)
    slots = D.task_slots(a.n_seq, n_task)
    ids = torch.zeros(a.n_seq, S, dtype=torch.int32)
    mask = torch.zeros(a.n_seq, S, dtype=torch.bool)
    kinds, it_task, it_fm = [], iter(seqs), 0
    for i, is_task in enumerate(slots):
        if is_task:
            q_ids, q_mask, kind = next(it_task)
            ids[i], mask[i] = torch.tensor(q_ids, dtype=torch.int32), torch.tensor(q_mask)
        else:
            ids[i], kind = fm[it_fm], "finemath"
            it_fm += 1
        kinds.append(kind)
    is_task = torch.tensor(slots)
    short = [f"{c['task']}_{c['depth']}: {c['examples']}" for c in counts if c["examples"] < MIN_EXAMPLES]
    # sequences each depth needs for MIN_EXAMPLES, if the task sequences were allotted by need (n_distill unchanged)
    need = sum(c["sequences_needed_for_min"] for c in counts)
    meta = {"pw_balance": man["pw_balance"], "n_seq": a.n_seq, "seq_len": S, "n_tokens": a.n_seq * S, "task_share": a.task_share, "n_task": n_task,
            "n_distill": n_distill, "finemath_file": str(a.finemath), "finemath_source_sha256": blob["meta"]["sha256"],
            "counts": counts, "min_examples": MIN_EXAMPLES, "short_depths": short,
            "equal_split_share_needed": max(c["sequences_needed_for_min"] * (2 * len(
                D.CHAIN_TRAIN_DEPTHS if c["task"] == "chains" else D.PW_TRAIN_DEPTHS)) for c in counts) / a.n_seq,
            "by_need_task_sequences": need, "eval_chain_questions_excluded": n_banned,
            "pw_train_rows_dropped_theory_in_eval": n_overlap, "separator_ids": sep,
            "eval_manifest_sha256": sha_file(out / "eval" / "MANIFEST.json"),
            "sha256": sha_tensors(ids, mask, is_task)}
    path = out / a.name
    torch.save({"ids": ids, "mask": mask, "is_task": is_task, "kinds": kinds, "meta": meta}, path)
    Path(str(path) + ".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "counts"}, indent=1))
    if short:
        print(f"\n*** {len(short)} trained depth(s) have fewer than {MIN_EXAMPLES:,} examples: {short}\n"
              f"*** Do not train yet. With the equal split every depth reaches the minimum at TASK_SHARE ~ "
              f"{meta['equal_split_share_needed']:.2f} of {a.n_seq} sequences (>1 = the budget is too small).\n"
              f"*** Allotting task sequences by need would take {need} of them "
              f"({need / a.n_seq:.0%} of the current budget).", flush=True)
    else:
        print(f"\nall trained depths have >= {MIN_EXAMPLES:,} examples")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("eval", cmd_eval), ("train", cmd_train)):
        s = sub.add_parser(name)
        s.add_argument("--out", default=str(DATA))
        s.add_argument("--tokenizer", default=str(ROOT / "models" / "math_distill_100M"))
        s.set_defaults(f=fn)
    sub.choices["eval"].add_argument("--pw-balance", default="strict", choices=["label", "strict"],
                                     help="ProofWriter items; `train` follows whatever `eval` used")
    t = sub.choices["train"]
    t.add_argument("--finemath", default=str(ROOT / "results" / "core_loop" / "data" / "train_finemath_100M_b.pt"))
    t.add_argument("--n-seq", type=int, default=39040, help="total sequences (x seq-len = token budget)")
    t.add_argument("--task-share", type=float, default=0.5)
    t.add_argument("--seq-len", type=int, default=1024)
    t.add_argument("--name", default="train_mixed.pt")
    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
