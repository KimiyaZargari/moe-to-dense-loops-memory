"""WikiText-2 (raw) test perplexity: the test split joined with "\\n\\n", tokenised once, cut into NON-OVERLAPPING windows of
2048 tokens (the last window is shorter); each window is scored independently (no context carried over), PPL =
exp(total NLL / number of predicted tokens), NLL in float32, model in its own dtype (bf16).

Not the protocol of the authors' released code (it scores the first 128 test paragraphs one by one), so absolute values
are not comparable with the paper's Tables 14-15.
"""
import math

import torch
import torch.nn.functional as F


def wikitext2_windows(tok, window=2048):
    from datasets import load_dataset

    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="pt").input_ids[0]
    return [ids[i : i + window] for i in range(0, len(ids), window) if len(ids[i : i + window]) > 1], len(ids)


@torch.no_grad()
def ppl(model, windows, device="cuda"):
    model.eval()
    nll, n = 0.0, 0
    for w in windows:
        logits = model(input_ids=w[None].to(device)).logits[0, :-1].float()
        nll += F.cross_entropy(logits, w[1:].to(device), reduction="sum").item()
        n += len(w) - 1
    return math.exp(nll / n), nll / n, n
