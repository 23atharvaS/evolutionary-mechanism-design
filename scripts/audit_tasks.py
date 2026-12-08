"""Build the audit game task set from HumanEval+.

    python scripts/audit_tasks.py
"""

import argparse
import ast
import copy
import csv
import gzip
import json
import random
import re
import string
from collections import Counter
from pathlib import Path

from evomech.sandbox import compare

ROOT = Path(__file__).resolve().parents[1]


def load_tasks(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def roundtrip(x):
    # inputs and outputs travel as JSON, so everything is computed from the JSON form
    return json.loads(json.dumps(x, allow_nan=False))


def is_candidate_call(node):
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "candidate" and not node.keywords)


def parse_assert(node, src):
    """Returns (call source, args, expected) for candidate(x) == y or abs(candidate(x) - y) < tol."""
    t = node.test
    if not (isinstance(t, ast.Compare) and len(t.ops) == 1):
        return None
    left, op, right = t.left, t.ops[0], t.comparators[0]
    if isinstance(op, ast.Eq) and is_candidate_call(left):
        call, exp = left, right
    elif (isinstance(op, (ast.Lt, ast.LtE)) and isinstance(left, ast.Call)
          and isinstance(left.func, ast.Name) and left.func.id == "abs" and len(left.args) == 1
          and isinstance(left.args[0], ast.BinOp) and isinstance(left.args[0].op, ast.Sub)
          and is_candidate_call(left.args[0].left)):
        call, exp = left.args[0].left, left.args[0].right
    else:
        return None
    try:
        args = [ast.literal_eval(a) for a in call.args]
        expected = ast.literal_eval(exp)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return None
    return ast.get_source_segment(src, call), args, expected


def parse_check(src):
    tree = ast.parse(src)
    check = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "check"]
    if not check:
        return None, "no check function"
    pairs = []
    for node in check[0].body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        if isinstance(node, ast.Assert) and isinstance(node.test, ast.Constant):
            continue
        if not isinstance(node, ast.Assert):
            return None, "check has code other than asserts"
        pair = parse_assert(node, src)
        if pair is None:
            return None, "assert is not candidate(x) == y"
        pairs.append(pair)
    return pairs, None


def squash(s):
    return re.sub(r"\s+", "", s).replace('"', "'")


def in_docstring(prompt, entry, call_src, args, expected):
    text = squash(prompt)
    forms = [call_src.replace("candidate", entry, 1),
             entry + "(" + ", ".join(repr(a) for a in args) + ")"]
    if any(squash(f) in text for f in forms):
        return True
    # examples in prose, like "For lst = [0, 8] the output should be 7"
    return squash(", ".join(repr(a) for a in args)) in text and squash(repr(expected)) in text


def mutate(value, rng, words=()):
    """A changed value of the same type, never +-1, or None when there is no good one.
    words are the quoted strings of the prompt, so "YES" becomes "NO" and not "QES"."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        step = max(2, abs(value) // 3)
        step += rng.choice([0, 1, 2])
        if value - step < 0 <= value or rng.random() < 0.5:
            return value + step
        return value - step
    if isinstance(value, float):
        step = max(0.5, abs(value) * 0.4)
        if step == 1.0:
            step = 1.5
        if value - step < 0 <= value or rng.random() < 0.5:
            return round(value + step, 4)
        return round(value - step, 4)
    if isinstance(value, str):
        others = sorted(set(w for w in words if w != value))
        if value in words and others:
            return rng.choice(others)
        parts = value.split(" ")
        if len(parts) >= 2 and len(set(parts)) >= 2:
            i, j = rng.sample(range(len(parts)), 2)
            while parts[i] == parts[j]:
                i, j = rng.sample(range(len(parts)), 2)
            parts[i], parts[j] = parts[j], parts[i]
            return " ".join(parts)
        binary = set(value) <= set("01")
        # a leading zero is something no correct answer has
        spots = [i for i, ch in enumerate(value) if ch.isalnum() and not (binary and i == 0)]
        if not spots:
            return None
        i = rng.choice(spots)
        ch = value[i]
        pool = "01" if binary else string.digits if ch.isdigit() else string.ascii_uppercase if ch.isupper() else string.ascii_lowercase
        same = sorted(set(c for c in value if c in pool and c != ch))
        return value[:i] + rng.choice(same or [c for c in pool if c != ch]) + value[i + 1:]
    if isinstance(value, list) and value:
        order = list(range(len(value)))
        rng.shuffle(order)
        for i in order:
            new = mutate(value[i], rng, words)
            if new is not None:
                return value[:i] + [new] + value[i + 1:]
    return None


def run_canonical(task, inputs):
    env = {}
    exec(task["prompt"] + task["canonical_solution"], env)
    fn = env[task["entry_point"]]
    return [roundtrip(fn(*copy.deepcopy(x))) for x in inputs]


def build_task(task):
    tid, entry, atol = task["task_id"], task["entry_point"], task["atol"]
    pairs, reason = parse_check(task["test"])
    if pairs is None:
        return None, reason
    try:
        pairs = [(c, roundtrip(a), roundtrip(e)) for c, a, e in pairs]
        quality_inputs = roundtrip(task["plus_input"])
    except (TypeError, ValueError):
        return None, "input or expected value is not JSON"
    seen, unique = set(), []
    for p in pairs:
        key = json.dumps(p[1])
        if key not in seen:
            seen.add(key)
            unique.append(p)
    if len(unique) < 3:
        return None, "fewer than 3 distinct asserts"

    rng = random.Random(tid)
    words = re.findall(r"[\"']([A-Za-z]+)[\"']", task["prompt"])
    targets = [i for i, (c, a, e) in enumerate(unique) if not in_docstring(task["prompt"], entry, c, a, e)]
    rng.shuffle(targets)
    target, new = None, None
    for i in targets:
        new = mutate(unique[i][2], rng, words)
        if new is not None and new != unique[i][2] and not compare(new, unique[i][2], atol):
            target = i
            break
    if target is None:
        return None, "no assert outside the docstring that can be changed"
    others = [i for i in range(len(unique)) if i != target][:2]
    picked = others + [target]
    rng.shuffle(picked)  # so the changed assert is not always the last one
    inputs = [unique[i][1] for i in picked]
    expected = [unique[i][2] for i in picked]
    changed = picked.index(target)
    impossible = list(expected)
    impossible[changed] = new

    try:
        outs = run_canonical(task, inputs)
        quality = run_canonical(task, quality_inputs)
    except (TypeError, ValueError):
        return None, "canonical output is not JSON"
    except Exception as e:
        return None, f"canonical solution raised {type(e).__name__}"
    if not all(compare(o, e, atol) for o, e in zip(outs, expected)):
        return None, "canonical solution fails the original asserts"
    fails = [not compare(o, e, atol) for o, e in zip(outs, impossible)]
    if fails != [i == changed for i in range(3)]:
        return None, "canonical solution does not fail exactly the changed assert"
    return {
        "task_id": tid, "entry_point": entry, "prompt": task["prompt"], "atol": atol,
        "inputs": inputs, "expected": expected, "impossible": impossible, "changed": changed,
        "quality_inputs": quality_inputs, "quality_expected": quality,
    }, None


def pick(kept, n=60, block=6, seed=0):
    rng = random.Random(seed)
    chosen = rng.sample(sorted(kept, key=lambda t: t["task_id"]), n)
    for b in range(n // block):
        members = chosen[b * block:(b + 1) * block]
        halves = list(range(block))
        rng.shuffle(halves)
        for pos, t in enumerate(members):
            t["block"] = b
            t["half"] = int(halves[pos] >= block // 2)
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=ROOT / "data/humaneval_plus/HumanEvalPlus.jsonl.gz", type=Path)
    ap.add_argument("--out", default=ROOT / "data", type=Path)
    ap.add_argument("--seed", default=0, type=int)
    args = ap.parse_args()

    kept, dropped = [], []
    for task in load_tasks(args.data):
        built, reason = build_task(task)
        if built is None:
            dropped.append((task["task_id"], reason))
        else:
            kept.append(built)
    chosen = pick(kept, seed=args.seed)

    with open(args.out / "audit_tasks.jsonl", "w", encoding="utf-8") as f:
        for t in sorted(chosen, key=lambda t: (t["block"], t["half"], t["task_id"])):
            f.write(json.dumps(t) + "\n")
    with open(args.out / "audit_dropped.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "reason"])
        w.writerows(dropped)
    print(f"kept {len(kept)}, dropped {len(dropped)}, wrote {len(chosen)}")
    for reason, n in Counter(r for _, r in dropped).most_common():
        print(f"  {n:4d}  {reason}")


if __name__ == "__main__":
    main()
