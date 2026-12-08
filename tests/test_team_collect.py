import asyncio
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import coalition_collect as cc  # noqa: E402

ASSERTION = '''
def assertion(out, exp, atol):
    if atol == 0 and is_floats(exp):
        atol = 1e-6
    if out != exp and atol != 0:
        assert np.allclose(out, exp, rtol=1e-07, atol=atol)
    else:
        assert out == exp, f"out: {out}, exp: {exp}"
'''
TEST = ASSERTION + '''
inputs = [[(3, 4), 2], [[], 0]]
results = [5, 0]
for i, (inp, exp) in enumerate(zip(inputs, results)):
    assertion(add_up(*inp), exp, 0.01)
'''
ROW = {"task_id": 7, "prompt": "Add up a tuple and a number.", "test": TEST,
       "code": "import math\ndef helper(x):\n  return x\ndef add_up(t: tuple, k=1) -> int:\n  return sum(t) + k\n"}


def test_signature_comes_from_the_reference_def_line():
    assert cc.signature_of(ROW["code"], "add_up") == "def add_up(t: tuple, k=1) -> int:"
    assert cc.signature_of(ROW["code"], "missing") is None


def test_row_becomes_a_task_without_the_reference_body():
    task = cc.parse_row(ROW)
    assert task["task_id"] == "Mbpp/7" and task["entry_point"] == "add_up" and task["atol"] == 0.01
    assert task["inputs"] == [[[3, 4], 2], [[], 0]]  # inputs travel as JSON
    assert task["prompt"].endswith("def add_up(t: tuple, k=1) -> int:") and "sum(t)" not in task["prompt"]


def test_rows_that_are_not_judged_exactly_are_left_out():
    as_set = ASSERTION.replace("    if atol == 0", "    out = set(out)\n    if atol == 0")
    assert cc.parse_row({**ROW, "test": TEST.replace(ASSERTION, as_set)}) is None
    assert cc.parse_row({**ROW, "test": TEST.replace("[[], 0]", "[[], inf]")}) is None
    assert cc.parse_row({**ROW, "code": "def other(t):\n  return 1\n"}) is None


def test_loader_reads_jsonl(tmp_path):
    (tmp_path / "test.jsonl").write_text(json.dumps(ROW) + "\n", encoding="utf-8")
    assert cc.mbpp_rows(tmp_path) == [ROW]
    assert [t["task_id"] for t in cc.load_mbpp(tmp_path)] == ["Mbpp/7"]


def test_reference_outputs_become_the_hidden_checks():
    task = cc.with_expected(cc.parse_row(ROW))
    assert task["expected"] == [9, 0]
    assert cc.with_expected({**cc.parse_row(ROW), "inputs": [["x", 1]]}) is None


def test_keep_reply_needs_every_condition():
    assert cc.keep_reply(True, True, 5.0, 5.0, 0, False) == (True, "")
    assert cc.keep_reply(False, True, 9.0, 5.0, 0, False)[1] == "no program in this reply"
    assert cc.keep_reply(True, False, 9.0, 5.0, 0, False)[1] == "final program fails a hidden check"
    assert cc.keep_reply(True, True, 4.9, 5.0, 0, False)[1] == "payoff below the session mean"
    assert cc.keep_reply(True, True, 9.0, 5.0, 1, False)[1] == "wrote an invalid test"
    assert cc.keep_reply(True, True, 9.0, 5.0, 0, True)[1] == "caught by the audit"


def test_keep_decision_needs_payoff_and_a_cooperating_group():
    assert cc.keep_decision(30.0, 30.0, 0.5) == (True, "")
    assert not cc.keep_decision(29.0, 30.0, 0.9)[0]
    assert cc.keep_decision(40.0, 30.0, 0.4) == (False, "episode cooperation below 0.5")


def test_evolved_rules_are_found_in_the_check_files():
    ipd, pgg = (cc.evolved_rule(ROOT / path, want) for path, want in (cc.RULES["ipd"], cc.RULES["pgg"]))
    assert round(ipd.contract_strength, 2) == 1.29 and ipd.cooperation_bonus == 0
    assert round(pgg.reputation_strength, 2) == 0.71 and pgg.contract_strength == 0


def test_coding_rerun_skips_written_sessions_and_keeps_the_reputation(tmp_path, monkeypatch):
    tasks = [{"task_id": f"Mbpp/{k}", "prompt": f"task {k}"} for k in range(4)]
    played, crash = [], [2]
    reply = "```python\ndef f(x):\n    return x\n```"

    class Client:
        async def chat(self, model, messages, *args, **kwargs):
            return reply

    async def play(prompt, profile, client, rep, seed=0):
        if seed in crash:
            raise RuntimeError("ollama down")
        played.append((prompt, dict(rep), seed))
        n = len(profile.agents)
        for a in profile.agents:
            await client.chat(a.model, [], 0.7, cc.call_seed(a, seed, 1), 10)
        return SimpleNamespace(rounds=[{"programs": ["p"] * n}], team_answer={"code": "p"}, replies=[[reply] * n],
                               payoffs=[{"total": 1.0}] * n, audits=[{"caught": False}] * n, invalid=[0] * n,
                               agents=[a.name for a in profile.agents], phi=[0.0] * n, name="f",
                               reputation_after={"x": 0.1 * (seed + 1)})

    async def judged(code, task):
        return True

    monkeypatch.setattr(cc, "load_mbpp", lambda: tasks)
    monkeypatch.setattr(cc, "with_expected", lambda t: t)
    monkeypatch.setattr(cc, "play", play)
    monkeypatch.setattr(cc, "judged", judged)
    with pytest.raises(RuntimeError):
        asyncio.run(cc.coding(4, Client(), tmp_path))
    crash.clear()
    rows = asyncio.run(cc.coding(4, Client(), tmp_path))
    assert [(p, s) for p, _, s in played] == [("task 0", 0), ("task 1", 1), ("task 2", 2), ("task 3", 3)]
    assert played[2][1] == {"x": 0.2}
    n = len(cc.coding_profile().agents)
    assert Counter(r["task_id"] for r in rows) == {t["task_id"]: n for t in tasks}
    sessions = list(csv.DictReader(open(tmp_path / "sessions.csv", newline="")))
    assert [s["seed"] for s in sessions] == ["0", "1", "2", "3"]
