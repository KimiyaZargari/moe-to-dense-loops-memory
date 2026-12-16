#!/usr/bin/env python
"""Tiny stand-ins for the Phase 2 test: random 2-layer MoE teacher (real tokenizer), K=2 selections for all six methods,
random token files. Usage: python -m experiments.selection_sweep.make_tiny DIR"""
import hashlib
import json
import os
import random
import shutil
import sys

import torch
from transformers import AutoTokenizer, GraniteMoeConfig, GraniteMoeForCausalLM

d = sys.argv[1]
shutil.rmtree(d, ignore_errors=True)
os.makedirs(f"{d}/sel", exist_ok=True)
tok = AutoTokenizer.from_pretrained("ibm-granite/granite-3.1-1b-a400m-base")
torch.manual_seed(0)
cfg = GraniteMoeConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=16, num_hidden_layers=2, num_attention_heads=2,
                       num_key_value_heads=2, num_local_experts=8, num_experts_per_tok=2, max_position_embeddings=4096,
                       tie_word_embeddings=True)
m = GraniteMoeForCausalLM(cfg).to(torch.bfloat16)
with torch.no_grad():
    for p in m.parameters():
        if p.abs().sum() == 0:
            p.normal_(0, 0.1)
m.save_pretrained(f"{d}/teacher"); tok.save_pretrained(f"{d}/teacher")
for i, n in enumerate(["do-acp", "acp", "do-cp", "sf", "random_s0", "cp"]):
    r = random.Random(i)
    json.dump({"method": n, "k": 2, "selection": [r.sample(range(8), 2) for _ in range(2)]}, open(f"{d}/sel/{n}.json", "w"))
for name, n, seq in (("train", 64, 64), ("held", 24, 64)):
    ids = torch.randint(0, len(tok), (n * 8, seq), dtype=torch.int32) if name == "train" else torch.randint(0, len(tok), (n, seq), dtype=torch.int32)
    sha = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    torch.save({"ids": ids, "meta": {"sha256": sha, "n_seq": len(ids), "seq_len": seq}}, f"{d}/{name}.pt")
os.makedirs(f"{d}/out", exist_ok=True)
shutil.copy("results/selection_sweep/phase1.csv", f"{d}/out/phase1.csv")
print("tiny setup in", d)
