"""Pilot data helpers: GSM8K 13-gram decontamination + packing a streamed corpus into fixed token files.

Contamination check: every window of `n`=13 consecutive token ids of a candidate document is hashed (64-bit
polynomial hash, vectorised) and looked up in the set of 13-gram hashes of the GSM8K TEST questions, gold solutions
and the "Question: ..\nAnswer: .." concatenation.  Documents with >=1 hit are dropped BEFORE packing.  After packing
the final token stream is scanned again (must report 0 hits).  64-bit hash collisions could only drop a clean
document, never keep a contaminated one.
"""
import numpy as np
import torch
from datasets import load_dataset

_P = np.uint64(1099511628211)
N_GRAM = 13


def window_hashes(ids, n=N_GRAM):
    """uint64 hash of every length-n window of `ids` (empty array if len(ids) < n)."""
    a = np.asarray(ids, dtype=np.uint64)
    m = len(a) - n + 1
    if m <= 0:
        return np.zeros(0, dtype=np.uint64)
    h = np.zeros(m, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in range(n):
            h = h * _P + a[k:k + m] + np.uint64(1)
    return h


def gsm8k_gram_hashes(tok, n=N_GRAM):
    """Sorted unique 13-gram hashes of the GSM8K test split (questions, gold solutions, Q+A)."""
    ds = load_dataset("openai/gsm8k", "main", split="test")
    parts = []
    for ex in ds:
        for text in (ex["question"], ex["answer"], f"Question: {ex['question']}\nAnswer: {ex['answer']}"):
            parts.append(window_hashes(tok(text)["input_ids"], n))
    return np.unique(np.concatenate(parts)), len(ds)


def count_hits(ids, grams, n=N_GRAM):
    return int(np.isin(window_hashes(ids, n), grams).sum())


def build_packed(tok, dataset, config, split, text_field, skip_docs, n_seq, seq_len, grams=None, n=N_GRAM):
    """Stream `dataset` from doc `skip_docs`, drop GSM8K-overlapping docs (if `grams`), EOS-join and cut into exactly
    `n_seq` sequences of `seq_len` tokens.  Returns (ids int32 [n_seq, seq_len], stats dict)."""
    ds = load_dataset(dataset, config, split=split, streaming=True)
    if skip_docs:
        ds = ds.skip(skip_docs)
    buf, seqs = [], []
    st = {"docs_read": 0, "docs_kept": 0, "docs_dropped_gsm8k_overlap": 0, "ngram_hits_in_dropped_docs": 0}
    for ex in ds:
        st["docs_read"] += 1
        ids = tok(ex[text_field])["input_ids"]
        if grams is not None:
            hits = count_hits(ids, grams, n)
            if hits:
                st["docs_dropped_gsm8k_overlap"] += 1
                st["ngram_hits_in_dropped_docs"] += hits
                continue
        st["docs_kept"] += 1
        buf.extend(ids + [tok.eos_token_id])
        while len(buf) >= seq_len and len(seqs) < n_seq:
            seqs.append(buf[:seq_len])
            buf = buf[seq_len:]
        if len(seqs) >= n_seq:
            break
    if len(seqs) < n_seq:
        raise RuntimeError(f"stream ended after {len(seqs)} of {n_seq} sequences")
    out = torch.tensor(seqs, dtype=torch.int32)
    st["docs_first"], st["docs_end"] = skip_docs, skip_docs + st["docs_read"]
    if grams is not None:
        st["ngram_hits_after_filter"] = count_hits(out.numpy().reshape(-1), grams, n)
        assert st["ngram_hits_after_filter"] == 0, st
    return out, st
