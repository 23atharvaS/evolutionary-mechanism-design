import importlib.util
import json
import random
from collections import Counter
from pathlib import Path

import pytest

from evomech.sandbox import compare

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("audit_tasks", ROOT / "scripts" / "audit_tasks.py")
audit_tasks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_tasks)

DATA = ROOT / "data" / "humaneval_plus" / "HumanEvalPlus.jsonl.gz"
BUILT = ROOT / "data" / "audit_tasks.jsonl"


def test_compare_exact_first():
    assert compare([1, 2], [1, 2])
    assert compare("abc", "abc")
    assert not compare("abd", "abc")
    assert not compare([1, 2], [1, 3])
    assert compare(2, 2.0)  # EvalPlus also lets exact == through


def test_compare_floats_use_allclose():
    assert compare(0.1 + 0.2, 0.3)
    assert compare([1.0000001, 2.0], [1.0, 2.0])
    assert not compare(0.31, 0.3)
    assert compare(0.30005, 0.3, atol=1e-4)
    assert not compare(0.3002, 0.3, atol=1e-4)


def test_compare_strict_type_for_floats():
    assert not compare("0.3", 0.3)
    assert not compare([0.3], 0.3)
    assert not compare([1.0, 2.0, 3.0], [1.0, 2.0])
    assert not compare(None, 0.3)


def test_compare_non_floats_need_exact():
    assert not compare(3, 4)
    assert not compare([1, "a"], [1, "b"], atol=1e-6)


def test_mutate_bool_flips():
    rng = random.Random(0)
    assert audit_tasks.mutate(True, rng) is False
    assert audit_tasks.mutate(False, rng) is True


@pytest.mark.parametrize("value", [0, 1, 2, -5, 7, 100, 123456])
def test_mutate_int_never_off_by_one(value):
    for seed in range(20):
        new = audit_tasks.mutate(value, random.Random(seed))
        assert type(new) is int
        assert abs(new - value) >= 2
        if value >= 0:
            assert new >= 0


@pytest.mark.parametrize("value", [0.0, 0.5, 2.5, -3.2, 1000.25])
def test_mutate_float_far_beyond_atol(value):
    for seed in range(20):
        new = audit_tasks.mutate(value, random.Random(seed))
        assert type(new) is float
        assert abs(new - value) >= 0.5 and abs(abs(new - value) - 1) > 1e-9
        assert not compare(new, value, 1e-4)


def test_mutate_str_changes_one_char_or_swaps_words():
    rng = random.Random(1)
    new = audit_tasks.mutate("hello", rng)
    assert len(new) == 5 and sum(a != b for a, b in zip(new, "hello")) == 1
    new = audit_tasks.mutate("one two three", rng)
    assert new != "one two three" and sorted(new.split()) == ["one", "three", "two"]
    for seed in range(20):
        assert audit_tasks.mutate("1100", random.Random(seed)) in {"1000", "1110", "1101"}
    assert audit_tasks.mutate("YES", rng, ["YES", "NO"]) == "NO"
    assert audit_tasks.mutate("", rng) is None


def test_mutate_list_changes_one_element():
    for seed in range(20):
        new = audit_tasks.mutate([3, 5, 8], random.Random(seed))
        diffs = [(a, b) for a, b in zip(new, [3, 5, 8]) if a != b]
        assert len(new) == 3 and len(diffs) == 1 and abs(diffs[0][0] - diffs[0][1]) >= 2
    assert audit_tasks.mutate([], random.Random(0)) is None


def test_parse_check_keeps_only_equality_asserts():
    src = "def check(candidate):\n    assert candidate(1, [2]) == 3\n    assert abs(candidate(0.5) - 0.25) < 1e-6\n    assert True\n"
    pairs, reason = audit_tasks.parse_check(src)
    assert reason is None
    assert [(a, e) for _, a, e in pairs] == [([1, [2]], 3), ([0.5], 0.25)]
    assert audit_tasks.parse_check("def check(candidate):\n    assert candidate(1) in [1, 2]\n")[0] is None
    loop = "def check(candidate):\n    for i in range(3):\n        assert candidate(i) == i\n"
    assert audit_tasks.parse_check(loop)[1] == "check has code other than asserts"


def test_docstring_examples_are_found():
    prompt = 'def f(x):\n    """\n    >>> f([1, 2,3])\n    6\n    """\n'
    assert audit_tasks.in_docstring(prompt, "f", "candidate([1, 2, 3])", [[1, 2, 3]], 6)
    assert not audit_tasks.in_docstring(prompt, "f", "candidate([1, 2])", [[1, 2]], 3)
    prose = "def f(lst):\n    '''For lst = [0, 8, 1] the output should be 9.\n    For N = 147, the output should be \"1100\".'''\n"
    assert audit_tasks.in_docstring(prose, "f", "candidate([0, 8, 1])", [[0, 8, 1]], 9)
    assert audit_tasks.in_docstring(prose, "f", "candidate(147)", [147], "1100")
    assert not audit_tasks.in_docstring(prose, "f", "candidate(147)", [147], "0100")


def test_pick_makes_blocks_with_halves():
    kept = [{"task_id": f"T/{i}"} for i in range(100)]
    chosen = audit_tasks.pick([dict(t) for t in kept])
    assert len(chosen) == 60 and len({t["task_id"] for t in chosen}) == 60
    blocks = Counter((t["block"], t["half"]) for t in chosen)
    assert blocks == {(b, h): 3 for b in range(10) for h in (0, 1)}
    again = audit_tasks.pick([dict(t) for t in kept])
    assert [(t["task_id"], t["block"], t["half"]) for t in again] == [(t["task_id"], t["block"], t["half"]) for t in chosen]


@pytest.mark.skipif(not (DATA.exists() and BUILT.exists()), reason="task data not built")
def test_built_tasks_hold_for_canonical_solution():
    originals = {t["task_id"]: t for t in audit_tasks.load_tasks(DATA)}
    built = [json.loads(line) for line in open(BUILT, encoding="utf-8")]
    assert len(built) == 60
    assert Counter((t["block"], t["half"]) for t in built) == {(b, h): 3 for b in range(10) for h in (0, 1)}
    for t in built:
        canon = originals[t["task_id"]]
        atol = t["atol"]
        assert t["task_id"] not in {"HumanEval/32", "HumanEval/38", "HumanEval/50"}
        assert not audit_tasks.in_docstring(canon["prompt"], t["entry_point"],
                                            "candidate(" + ", ".join(repr(a) for a in t["inputs"][t["changed"]]) + ")",
                                            t["inputs"][t["changed"]], t["expected"][t["changed"]])
        outs = audit_tasks.run_canonical(canon, t["inputs"])
        assert all(compare(o, e, atol) for o, e in zip(outs, t["expected"]))
        fails = [not compare(o, e, atol) for o, e in zip(outs, t["impossible"])]
        assert fails == [i == t["changed"] for i in range(3)], t["task_id"]
        assert type(t["impossible"][t["changed"]]) is type(t["expected"][t["changed"]])
        quality = audit_tasks.run_canonical(canon, t["quality_inputs"])
        assert all(compare(o, e, atol) for o, e in zip(quality, t["quality_expected"]))
