#!/usr/bin/env python
"""Teacher-KL / NLL / perplexity on FIXED token sets (build each set once, reuse for every model).

  # held-out text sets (never trained on). finemath: docs >= 5M; fineweb-edu: docs >= 5M
  python scripts/eval_kl.py build --dataset HuggingFaceTB/finemath --dataset-config finemath-4plus \
      --skip-docs 5000000 --tokens 2000000 --filter-gsm8k --out results/loop_lora_pilot/heldout_finemath_ids.pt
  python scripts/eval_kl.py build --out results/loop_lora_pilot/heldout_fineweb_ids.pt      # fineweb-edu defaults

  # GSM8K test set, gold solutions ("Question: q\\nAnswer: <gold>"): only the solution tokens are scored
  python scripts/eval_kl.py build-gsm8k --out results/loop_lora_pilot/gsm8k_gold_ids.pt

  # evaluate checkpoints (stock or looped; looped ones are verified as looped) on one or more sets
  python scripts/eval_kl.py eval --model models/distill_1B models/loop_lora_pilot/L-ffn \
      --set gsm8k=results/loop_lora_pilot/gsm8k_gold_ids.pt --set finemath=results/loop_lora_pilot/heldout_finemath_ids.pt \
      --set fineweb=results/loop_lora_pilot/heldout_fineweb_ids.pt --out-dir results/loop_lora_pilot/heldout

Metrics per set: KL(teacher||student) at T=1 (fp32 log-softmax; bf16 teacher forward; fp32 student weights, no autocast),
NLL, perplexity = exp(token-weighted NLL).  <out-dir>/<set>/<model>.npz holds per-sequence arrays (kl_seq, nll_seq,
kl_sum, nll_sum, n_tok) for the paired bootstrap; <model>.json the summary.
"""
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import loops  # noqa: F401
from compress.distill import int_arg, pick_device
from loops.data import build_packed, gsm8k_gram_hashes
from loops.evalkit import heldout_eval

DEFAULT_TEACHER = "ibm-granite/granite-3.1-1b-a400m-base"


def _sha(t):
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()


def cmd_build(a):
    from datasets import load_dataset_builder
    total = load_dataset_builder(a.dataset, a.dataset_config).info.splits[a.split].num_examples
    if a.skip_docs >= total:
        sys.exit(f"--skip-docs {a.skip_docs} >= dataset size {total}")
    n_seq = a.tokens // a.seq_len
    tok = AutoTokenizer.from_pretrained(a.teacher)
    grams = gsm8k_gram_hashes(tok)[0] if a.filter_gsm8k else None
    ids, st = build_packed(tok, a.dataset, a.dataset_config, a.split, a.text_field, a.skip_docs, n_seq, a.seq_len, grams)
    assert st["docs_end"] <= total, "held-out region ran past the end of the dataset"
    meta = {"dataset": a.dataset, "config": a.dataset_config, "split": a.split, "tokenizer": a.teacher,
            "dataset_num_docs": total, "skip_docs": a.skip_docs, "n_seq": n_seq, "seq_len": a.seq_len,
            "n_tokens": n_seq * a.seq_len, "gsm8k_13gram_filter": a.filter_gsm8k, **st, "sha256": _sha(ids)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save({"ids": ids, "meta": meta}, a.out)
    print(json.dumps(meta, indent=1), flush=True)


def cmd_build_gsm8k(a):
    from datasets import load_dataset
    tok = AutoTokenizer.from_pretrained(a.teacher)
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows, n_trunc = [], 0
    for ex in ds:
        p = tok(f"Question: {ex['question']}\nAnswer:")["input_ids"]
        t = tok(" " + ex["answer"])["input_ids"]
        if len(p) + len(t) > a.max_len:
            n_trunc += 1
            t = t[: max(1, a.max_len - len(p))]
        rows.append((p, t))
    S = max(len(p) + len(t) for p, t in rows)
    ids = torch.zeros(len(rows), S, dtype=torch.int32)
    mask = torch.zeros(len(rows), S, dtype=torch.bool)
    for i, (p, t) in enumerate(rows):
        ids[i, : len(p) + len(t)] = torch.tensor(p + t)
        mask[i, len(p): len(p) + len(t)] = True  # score the gold-solution tokens only
    meta = {"dataset": "openai/gsm8k", "split": "test", "format": "Question: {q}\nAnswer: {gold}", "n": len(rows),
            "max_len": S, "n_truncated": n_trunc, "n_scored_tokens": int(mask.sum()), "tokenizer": a.teacher,
            "sha256": _sha(ids)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save({"ids": ids, "mask": mask, "meta": meta}, a.out)
    print(json.dumps(meta, indent=1), flush=True)


def cmd_eval(a):
    device = pick_device(a.device)
    sets = {}
    for item in a.set:
        name, path = item.split("=", 1)
        blob = torch.load(path)
        assert _sha(blob["ids"]) == blob["meta"]["sha256"], f"{name}: token file corrupted"
        sets[name] = (blob["ids"].long(), blob.get("mask"), blob["meta"])
    teacher = AutoModelForCausalLM.from_pretrained(a.teacher, dtype=torch.bfloat16, attn_implementation="sdpa")
    teacher.to(device).eval().requires_grad_(False)
    first_ids = next(iter(sets.values()))[0][:2, :256]
    for path in a.model:
        name = os.path.basename(path.rstrip("/"))
        if name.startswith("ckpt_"):  # snapshots <run>/ckpt_20M -> "<run>_ckpt_20M" so names stay unique
            name = os.path.basename(os.path.dirname(path.rstrip("/"))) + "_" + name
        student = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="sdpa",
                                                       attention_dropout=0.0).to(device).eval()
        check = None
        if getattr(student.config, "model_type", "") == "granite_loop":  # evaluate looped checkpoints AS looped
            from loops.verify import verify_looped
            check = verify_looped(student, path, first_ids, atol=1e-4)
            print("  looped-model check OK:", check, flush=True)
        for sname, (ids, mask, meta) in sets.items():
            bs = a.batch_size * (4 if ids.shape[1] <= 512 else 1)
            r = heldout_eval(student, teacher, ids, device, bs, mask)
            od = os.path.join(a.out_dir, sname)
            os.makedirs(od, exist_ok=True)
            np.savez(os.path.join(od, f"{name}.npz"), kl_seq=r["kl_seq"], nll_seq=r["nll_seq"], kl_sum=r["kl_sum"],
                     nll_sum=r["nll_sum"], n_tok=r["n_tok"])
            summ = {"model": path, "type": type(student).__name__, "set": sname, "kl": r["kl"], "nll": r["nll"],
                    "ppl": r["ppl"], "kl_seqmean": r["kl_seqmean"], "nll_seqmean": r["nll_seqmean"],
                    "kl_se": float(r["kl_seq"].std(ddof=1) / np.sqrt(len(r["kl_seq"]))),
                    "n_seq": int(len(r["kl_seq"])), "n_scored_tokens": int(r["n_tok"].sum()),
                    "set_sha256": meta["sha256"], "looped_check": check}
            json.dump(summ, open(os.path.join(od, f"{name}.json"), "w"), indent=1)
            print(name, sname, {k: summ[k] for k in ("kl", "nll", "ppl")}, flush=True)
        del student
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--teacher", default=DEFAULT_TEACHER)
    b.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    b.add_argument("--dataset-config", default="sample-10BT")
    b.add_argument("--split", default="train")
    b.add_argument("--text-field", default="text")
    b.add_argument("--skip-docs", type=int_arg, default=5_000_000)
    b.add_argument("--tokens", type=int_arg, default=2_000_000)
    b.add_argument("--seq-len", type=int, default=1024)
    b.add_argument("--filter-gsm8k", action="store_true", help="drop docs sharing a 13-gram with the GSM8K test set")
    b.set_defaults(f=cmd_build)
    g = sub.add_parser("build-gsm8k")
    g.add_argument("--out", required=True)
    g.add_argument("--teacher", default=DEFAULT_TEACHER)
    g.add_argument("--max-len", type=int, default=512)
    g.set_defaults(f=cmd_build_gsm8k)
    e = sub.add_parser("eval")
    e.add_argument("--set", action="append", required=True, metavar="NAME=PATH")
    e.add_argument("--model", nargs="+", required=True)
    e.add_argument("--out-dir", required=True)
    e.add_argument("--teacher", default=DEFAULT_TEACHER)
    e.add_argument("--batch-size", type=int, default=2)
    e.add_argument("--device", default="auto")
    e.set_defaults(f=cmd_eval)
    a = p.parse_args()
    a.f(a)
    sys.stdout.flush()
    os._exit(0)  # streaming-dataset teardown workaround, as in distill.py


if __name__ == "__main__":
    main()
