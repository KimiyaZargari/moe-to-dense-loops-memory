"""Reasoning-depth experiment: ONE definition of the example formats, packing, floors and per-step T sampling,
shared by the data builder, the trainer, the evaluator and the tests.

An example is (question, answer).  Text form: "{question} {answer}"; examples are separated by a blank line.
Zero-shot prompt = the question; few-shot prompt = shots in the text form, then the question.
Loss mask / scored tokens = the answer tokens WITHOUT a leading space token (chains: the digit; ProofWriter:
" True" / " False" are single tokens).  The evaluator appends the space token itself, as in run_reasoning_eval.py.
"""
import random

from .reasoning import SPACE as SPACE_ID  # one definition of the space token (id 225)

SEP = "\n\n"
CHAIN_TRAIN_DEPTHS, CHAIN_EVAL_DEPTHS = (1, 2, 3, 4), (1, 2, 3, 4, 5, 6, 7, 8)
PW_TRAIN_DEPTHS, PW_EVAL_DEPTHS = (0, 1, 2), (0, 1, 2, 3, 4, 5)
CHAIN_FLOOR = 0.25  # best surface heuristic at depth >= 1 (scripts/check_reasoning_data.py)
CLUTRR_RELATIONS = ("aunt", "brother", "daughter", "daughter-in-law", "father", "father-in-law", "granddaughter",
                    "grandfather", "grandmother", "grandson", "mother", "mother-in-law", "nephew", "niece", "sister",
                    "son", "son-in-law", "uncle")
# the pre-registered levels (results/depth_loops/PREREG.md)
DEEPEST = {"chains": 4, "proofwriter": 2}
OOD = {"chains": (5, 6, 7, 8), "proofwriter": (3, 4, 5)}


def pw_question(theory, statement):
    return f"{theory}\nStatement: {statement}\nTrue or false?"


def clutrr_question(story, query):
    return f"{story}\nQuestion: {query}\nAnswer:"


def example_text(question, answer):
    return f"{question} {answer}"


def prompt_text(question, shots=()):
    """shots: [{"question","answer"}, ...]"""
    return SEP.join([example_text(s["question"], s["answer"]) for s in shots] + [question])


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False)


def sep_ids(tok):
    """The blank line as it tokenises INSIDE running text (encoding "\\n\\n" alone gives a different, merged token)."""
    full, x, y = encode(tok, "x" + SEP + "y"), encode(tok, "x"), encode(tok, "y")
    assert full[:len(x)] == x and full[-len(y):] == y, full
    return full[len(x):-len(y)]


def encode_example(tok, question, answer):
    """(ids of "{question} {answer}", [bool] marking the scored answer tokens)."""
    q, full = encode(tok, question), encode(tok, example_text(question, answer))
    assert full[:len(q)] == q and len(full) > len(q), (question[-40:], answer)
    first = len(q) + (1 if full[len(q)] == SPACE_ID else 0)
    return full, [i >= first for i in range(len(full))]


def pack_sequence(next_example, seq_len, sep, pad_id):
    """Fill one sequence with WHOLE examples. `next_example()` returns (key, ids, mask) or None when the source is
    exhausted; it is given back to the caller (as `leftover`) if it does not fit.
    Returns (ids[seq_len], mask[seq_len], keys, leftover)."""
    ids, mask, keys = [], [], []
    while True:
        ex = next_example()
        if ex is None:
            leftover = None
            break
        key, e_ids, e_mask = ex
        gap = sep if ids else []
        if len(ids) + len(gap) + len(e_ids) > seq_len:
            leftover = ex
            break
        ids += gap + e_ids
        mask += [False] * len(gap) + e_mask
        keys.append(key)
    n_pad = seq_len - len(ids)
    return ids + [pad_id] * n_pad, mask + [False] * n_pad, keys, leftover


def task_slots(n_total, n_task):
    """Deterministic, evenly spread positions of the task sequences among n_total (exactly n_task of them)."""
    return [(i + 1) * n_task // n_total > i * n_task // n_total for i in range(n_total)]


def T_for_step(seed, step, choices):
    """T of optimizer step `step` (0-based) for the L-rand arm: a pure function, so a resumed run repeats it."""
    return choices[random.Random(f"Tsample/{seed}/{step}").randrange(len(choices))]


def pw_surface(theory, statement):
    """(statement is negated, theory negates the statement's last word): the two features the shortcuts use."""
    last = statement.rstrip(". ").split()[-1]
    return " not " in f" {statement} ", f"not {last}" in theory


def pw_heuristics(theory, statement):
    """Surface rules that use no reasoning: {name: predicted answer}."""
    neg, theory_neg = pw_surface(theory, statement)
    tf = lambda b: "True" if b else "False"
    return {"always_true": "True", "negation_false": tf(not neg), "negation_true": tf(neg),
            "verbatim_in_theory": tf(statement in theory), "polarity_match": tf(theory_neg == neg)}


def pw_floor(items):
    """Best surface heuristic on these items (never below chance 0.5). items: [{"theory","statement","answer"}]."""
    acc = {}
    for it in items:
        for k, v in pw_heuristics(it["theory"], it["statement"]).items():
            acc[k] = acc.get(k, 0) + (v == it["answer"])
    acc = {k: v / len(items) for k, v in acc.items()}
    best = max(acc, key=acc.get)
    return max(0.5, acc[best]), best, acc
