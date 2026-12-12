"""Sanity checks for results/reasoning_eval/data (no models).
(a) exact solver agreement with stored answers; (b) heuristic accuracies per depth
(expected accuracy; ties split uniformly) -> best heuristic = effective floor;
(c) optional tokenizer check (answer leading-space tokenisation, digit candidates)."""
import argparse, json, re
from pathlib import Path
from collections import Counter


def parse(q):
    stm = [s.strip() for s in q.rstrip().split(", ")]
    query = stm[-1][:-2]
    env = {}
    order = []
    for s in stm[:-1]:
        a, b = s.split("=")
        env[a] = b; order.append(a)
    return env, order, query


def solve(env, v):
    while not env[v].isdigit():
        v = env[v]
    return env[v]


def heuristics(q):
    """Return {name: probability of answering correctly-pick distribution}: dict name->{digit:prob}."""
    env, order, query = parse(q)
    lits = [(i, env[v]) for i, v in enumerate(order) if env[v].isdigit()]
    qpos = order.index(query)
    d = {}
    d["random_literal"] = {v: 1 / len(lits) for _, v in lits}
    d["first_literal"] = {lits[0][1]: 1.0}
    d["last_literal"] = {lits[-1][1]: 1.0}
    dist = [abs(i - qpos) for i, _ in lits]; m = min(dist)
    near = [v for (i, v), x in zip(lits, dist) if x == m]
    d["nearest_to_query_stmt"] = {v: 1 / len(near) for v in near}
    cnt = Counter(solve(env, v) for v in order)   # value of every variable
    top = [v for v, c in cnt.items() if c == max(cnt.values())]
    d["most_frequent_value"] = {v: 1 / len(top) for v in top}
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="results/reasoning_eval/data")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--fresh", type=int, default=0, help="also check N fresh samples/depth from the generator")
    a = ap.parse_args()
    D = Path(a.data)
    print("depth | n | solver | " + " | ".join(["random", "first", "last", "nearest", "most_freq"]) + " | best (floor)")
    ok_all = True
    for d in range(7):
        items = [json.loads(l) for l in open(D / f"varassign_depth{d}.jsonl")]
        agree = 0; acc = Counter()
        for it in items:
            env, order, q = parse(it["question"])
            agree += solve(env, q) == it["answer"]
            for k, dist in heuristics(it["question"]).items():
                acc[k] += dist.get(it["answer"], 0.0)
            for s in it["shots"]:       # shots must be solvable and correct too
                e2, _, q2 = parse(s["question"]); assert solve(e2, q2) == s["answer"]
        n = len(items); ok_all &= agree == n
        h = {k: v / n for k, v in acc.items()}
        best = max(h, key=h.get)
        print(f"{d} | {n} | {100*agree/n:.1f}% | " + " | ".join(f"{100*h[k]:.1f}" for k in
              ["random_literal", "first_literal", "last_literal", "nearest_to_query_stmt", "most_frequent_value"])
              + f" | {best} {100*h[best]:.1f}%")
    if a.fresh:
        import random, sys
        sys.path.insert(0, str(Path(__file__).parent))
        from gen_reasoning_data import build
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from loops.reasoning import gen_varassign
        print(f"\nFRESH samples ({a.fresh}/depth, seed 777, same generator + filter): heuristic accuracy %, 25 +- 1 required for depth>=1")
        fail = False
        for d in range(1, 7):
            items = build(gen_varassign, d, a.fresh, 0, random.Random(f"777/{d}"))
            acc = Counter()
            for it in items:
                for k, dist in heuristics(it["question"]).items():
                    acc[k] += dist.get(it["answer"], 0.0)
            h = {k: 100 * v / len(items) for k, v in acc.items()}
            bad = {k: v for k, v in h.items() if abs(v - 25) > 1}
            fail |= bool(bad)
            print(f"{d} | " + " ".join(f"{k[:9]}={v:.2f}" for k, v in h.items()) + ("  FAIL " + str(bad) if bad else "  ok"))
        print("FRESH CHECK " + ("FAILED" if fail else "PASSED"))
    for n_ in (2, 3, 4, 6, 8):
        items = [json.loads(l) for l in open(D / f"addition_n{n_}.jsonl")]
        ok = all(str(sum(int(x) for x in it["question"][:-2].split(" + "))) == it["answer"] for it in items)
        ok_all &= ok
        print(f"addition n={n_}: solver agreement {'100%' if ok else 'FAIL'}")
    print("ALL SOLVER CHECKS PASS" if ok_all else "SOLVER CHECK FAILED")
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
        sp = tok.encode(" ", add_special_tokens=False)
        dig = [tok.encode(str(d), add_special_tokens=False) for d in range(10)]
        sp_dig = [tok.encode(f" {d}", add_special_tokens=False) for d in range(10)]
        print("\n space token:", sp, "| bare digit ids:", dig,
              "| ' d' == space+digit for all d:", all(sp_dig[d] == sp + dig[d] for d in range(10)),
              "| digits single-token:", all(len(x) == 1 for x in dig))
        # In-context check: for every shot answer and the gold answer, tokens after the prefix must be
        # ['Ġ', <one token per char>] and the prefix must be tokenisation-stable.
        bad = 0; n = 0
        for f in sorted(D.glob("*.jsonl")):
            for l in map(json.loads, open(f)):
                text = ""
                segs = [(x["question"], x["answer"]) for x in l["shots"]] + [(l["question"], l["answer"])]
                for q, ans in segs:
                    pre = text + q
                    p_ids = tok.encode(pre, add_special_tokens=False)
                    g_ids = tok.encode(pre + " " + ans, add_special_tokens=False)
                    got = tok.convert_ids_to_tokens(g_ids[len(p_ids):])
                    want = ["\u0120"] + list(ans)
                    n += 1; bad += (g_ids[:len(p_ids)] != p_ids) or (got != want)
                    text = pre + " " + ans + "\n\n"
        print(f" answer tokens == ['Ġ', digit, ...] and prefix-stable in {n - bad}/{n} (shots + gold, all files)")


if __name__ == "__main__":
    main()
