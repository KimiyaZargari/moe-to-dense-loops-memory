#!/usr/bin/env python
"""Pre-tokenise finemath-4plus training tokens ONCE (GSM8K-test 13-gram filtered) so every arm reads the same file.

  python scripts/build_finemath_data.py --out data/train_finemath_100M_b.pt --skip-docs 2_200_000 --n-seq 97632

Defaults: docs from --skip-docs 2_000_000 (earlier math pilots consumed finemath docs 1,500,000-1,503,178),
4864 sequences x 1024 tokens (--n-seq; 97632 gives 99,975,168 tokens = 3051 optimizer steps of 32,768 tokens).
GSM8K contamination: documents sharing a 13-gram (token ids) with any GSM8K *test* question / gold solution are
dropped before packing; the report (docs read / dropped / n-gram hits, and the post-filter scan = 0) is saved in the
file's meta and in <out>.contamination.json.
"""
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoTokenizer

from compress.distill import int_arg
from loops.data import build_packed, gsm8k_gram_hashes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--teacher", default="ibm-granite/granite-3.1-1b-a400m-base")
    p.add_argument("--dataset", default="HuggingFaceTB/finemath")
    p.add_argument("--dataset-config", default="finemath-4plus")
    p.add_argument("--split", default="train")
    p.add_argument("--text-field", default="text")
    p.add_argument("--skip-docs", type=int_arg, default=2_000_000)
    p.add_argument("--n-seq", type=int, default=4864)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--no-filter", action="store_true", help="skip the GSM8K 13-gram filter (never for training data)")
    a = p.parse_args()

    from datasets import load_dataset_builder
    total = load_dataset_builder(a.dataset, a.dataset_config).info.splits[a.split].num_examples
    tok = AutoTokenizer.from_pretrained(a.teacher)
    grams, n_q = (None, 0) if a.no_filter else gsm8k_gram_hashes(tok)
    ids, st = build_packed(tok, a.dataset, a.dataset_config, a.split, a.text_field, a.skip_docs, a.n_seq,
                           a.seq_len, grams)
    assert st["docs_end"] <= total
    meta = {"dataset": a.dataset, "config": a.dataset_config, "split": a.split, "tokenizer": a.teacher,
            "dataset_num_docs": total, "n_seq": a.n_seq, "seq_len": a.seq_len, "n_tokens": a.n_seq * a.seq_len,
            "gsm8k_test_questions": n_q, "gsm8k_13gram_filter": not a.no_filter, **st,
            "sha256": hashlib.sha256(ids.numpy().tobytes()).hexdigest()}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save({"ids": ids, "meta": meta}, a.out)
    json.dump(meta, open(a.out + ".contamination.json", "w"), indent=1)
    print(json.dumps(meta, indent=1), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
