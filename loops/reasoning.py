"""Shared helpers of the reasoning-diagnostic scripts: the variable-chain generator and the batched scoring forward.

Moved here from scripts/gen_reasoning_data.py (gen_varassign) and scripts/run_reasoning_eval.py (SPACE, DIGITS,
logits_all) so that library and scripts no longer import each other. The code is unchanged.
"""
import string

import torch

SPACE, DIGITS = 225, list(range(34, 44))   # the space token, and the ids of the digits 0-9


def gen_varassign(rng, depth):
    """Saunshi-style layout: (1) literal block = the 4 literal statements in uniformly random
    order; (2) reference block = all reference statements in a uniformly random topological
    order (each reference after the statement defining its target); (3) the query.
    4 chains (1 main + 3 distractors), all exactly depth+1 statements long (Option A), distinct
    literal digits, names from a 52-letter pool (depth 6 needs up to 28)."""
    L = depth + 1
    names = rng.sample(string.ascii_letters, 4 * L)
    vals = rng.sample(range(10), 4)                    # vals[0] = main chain literal
    chains = [names[i * L:(i + 1) * L] for i in range(4)]
    lits = [f"{c[0]}={v}" for c, v in zip(chains, vals)]
    rng.shuffle(lits)
    pending = [[f"{c[j]}={c[j-1]}" for j in range(1, L)] for c in chains]
    refs = []
    while any(pending):   # uniform over all valid linear extensions of the 4 chains
        k = rng.choices(range(4), weights=[len(c) for c in pending])[0]
        refs.append(pending[k].pop(0))
    q = chains[0][-1]
    return {"question": ", ".join(lits + refs) + f", {q}=?", "answer": str(vals[0]), "depth": depth}


@torch.no_grad()
def logits_all(model, ids, pad_id, dev, keep=None):
    """ids: list[list[int]] -> (logits [B,L,V] float32, ids tensor, mask) left padded, explicit position_ids
    (cumsum of the mask) so padding never shifts RoPE positions."""
    L = max(map(len, ids))
    x = torch.full((len(ids), L), pad_id, dtype=torch.long)
    m = torch.zeros((len(ids), L), dtype=torch.long)
    for i, s in enumerate(ids):
        x[i, L - len(s):] = torch.tensor(s); m[i, L - len(s):] = 1
    pos = (m.cumsum(-1) - 1).clamp(min=0)
    out = model(input_ids=x.to(dev), attention_mask=m.to(dev), position_ids=pos.to(dev),
                **({"logits_to_keep": keep} if keep else {})).logits
    return out.float(), x, m
