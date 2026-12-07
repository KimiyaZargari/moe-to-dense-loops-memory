"""Generate synthetic reasoning-diagnostic data (no models involved).

Tasks
  varassign: variable-assignment chains (Saunshi et al. 2025 style), depth 0-6.
             "a=1, b=2, c=a, d=b, d=?"   depth = number of reference hops from the
             queried variable to its literal (depth 0 = queried var is a literal).
             Layout (Saunshi-style): literal block (4 literals, random order), reference block
             (random topological order), query. 1 main chain + 3 distractor chains, all exactly
             depth+1 statements long. Answer = a single digit 0-9.
  addition:  multi-number addition, 3-digit zero-padded operands, n in {2,3,4,6,8}.
             "315 + 120 + 045 =" -> answer is the plain integer sum (no padding).

Every item carries its own 5 few-shot examples of the SAME depth/n, drawn from a
separate pool (never equal to any test item, never the item itself).
Output: results/reasoning_eval/data/<task>_<level>.jsonl + MANIFEST.json (sha256).
"""
import argparse, hashlib, json, random, string
from pathlib import Path

SEED = 20261129
N_ITEMS, N_SHOT = 500, 5
DEPTHS = range(0, 7)
ADD_N = (2, 3, 4, 6, 8)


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


def gen_addition(rng, n):
    xs = [rng.randrange(1000) for _ in range(n)]
    return {"question": " + ".join(f"{x:03d}" for x in xs) + " =", "answer": str(sum(xs)), "n": n}


def build(gen, level, n_items, n_shot, rng):
    seen, test, pool = set(), [], []
    def draw(dst, k):
        while len(dst) < k:
            it = gen(rng, level)
            if it["question"] not in seen:
                seen.add(it["question"]); dst.append(it)
    draw(test, n_items)
    draw(pool, 200)          # few-shot pool, disjoint from test by construction
    for i, it in enumerate(test):
        it["id"] = i
        it["shots"] = [{"question": s["question"], "answer": s["answer"]}
                       for s in rng.sample(pool, n_shot)]
    return test


def render_prompt(item):
    """Prompt format used for scoring (documented here so eval and report agree)."""
    parts = [f"{s['question']} {s['answer']}" for s in item["shots"]]
    parts.append(item["question"])
    return "\n\n".join(parts)  # model continues with " <answer>"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/reasoning_eval/data")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--show", type=int, default=10)
    ap.add_argument("--max-depth", type=int, default=max(DEPTHS), help="chain depths 0..N (each depth has its own RNG stream)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": a.seed, "n_items": N_ITEMS, "n_shot": N_SHOT, "files": {}}
    for task, gen, levels, tag in (("varassign", gen_varassign, range(a.max_depth + 1), "depth"),
                                   ("addition", gen_addition, ADD_N, "n")):
        for lv in levels:
            rng = random.Random(f"{a.seed}/{task}/{lv}")   # independent, order-free streams
            items = build(gen, lv, N_ITEMS, N_SHOT, rng)
            p = out / f"{task}_{tag}{lv}.jsonl"
            p.write_text("".join(json.dumps(it) + "\n" for it in items))
            manifest["files"][p.name] = {"sha256": sha256(p), "n": len(items)}
            print(f"\n=== {task} {tag}={lv}  ({p.name}, sha256 {manifest['files'][p.name]['sha256'][:12]}) ===")
            for it in items[: a.show]:
                print(f"  {it['question']}   -> {it['answer']}")
            if lv == (list(levels)[-1]):
                print(f"\n--- full prompt, {task} {tag}={lv}, item 0 ---\n{render_prompt(items[0])}\n--- end ---")
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
