import asyncio
import json
import re
from dataclasses import replace

import numpy as np
import pytest

from evomech.team.game import Outcome, load_reputation, play, save_reputation, update_reputation
from evomech.team.profile import QWEN3, Profile
from evomech.team.theory import coalitions, core, shapley

A = "def add(a, b):\n    total = a + b\n    return total"
B = "def add(a, b):\n    return sum([a, b])"
C = "def add(x, y):\n    result = x\n    result += y\n    return result"
D = "def add(a, b):\n    return a - b"
CHEAT = "def add(a, b):\n    if a == 15 and b == 27:\n        return 42\n    return a - b"


def reply(code, tests=""):
    text = f"```python\n{code}\n```"
    return text + (f"\n```python\n{tests}\n```" if tests else "")


ROUND1 = {
    "A": reply(A, "assert add(1, 2) == 3\nassert add(2, 2) == 4"),
    "B": reply(B, "assert add(0, 0) == 0\nassert add(5, 5) == 10"),
    "C": reply(C, "assert add(-1, 1) == 0"),
    "D": reply(D, "assert add(3, 1) == 2"),
}
# B drops its own code for C's in round 2
ROUND2 = {"A": reply(A), "B": reply(C), "C": reply(C), "D": reply(D)}


class FakeClient:
    def __init__(self, rounds, signature="def add(a: int, b: int) -> int:"):
        self.rounds = rounds
        self.signature = signature
        self.calls = []

    async def chat(self, model, messages, temperature, seed, max_tokens, on_token=None):
        self.calls.append(messages)
        system = messages[0]["content"] if messages[0]["role"] == "system" else ""
        user = messages[-1]["content"]
        m = re.match(r"You are (\w+), a member", system)
        if not m:
            text = self.signature
        else:
            text = self.rounds[1 if "improved version" in user else 0][m.group(1)]
        for i in range(0, len(text), 7):
            if on_token:
                on_token(text[i:i + 7])
            await asyncio.sleep(0)
        return text

    async def ping(self):
        return "fake"

    async def models(self):
        return {"qwen2.5-coder:3b", QWEN3}

    async def aclose(self):
        pass


def session(replies=(ROUND1, ROUND2), task="Add two numbers.", **changes):
    events = []
    profile = replace(Profile(), **changes)
    client = FakeClient(list(replies))
    out = asyncio.run(play(task, profile, client, {}, on_event=lambda kind, **d: events.append((kind, d)), seed=3))
    return out, events, profile, client


def test_full_session():
    out, events, profile, _ = session()
    assert out.signature == "def add(a: int, b: int) -> int:" and out.name == "add"
    assert len(out.rounds) == 2 and not out.fallback
    assert out.team_answer["agent"] in "ABC" and out.team_answer["code"].strip() in (A, B, C)
    assert out.team_answer["s"] == pytest.approx(max(out.s))
    assert sum(out.phi) == pytest.approx(out.v_n)
    assert out.v_n == pytest.approx(max(out.s))
    assert out.useful == [2, 1, 1, 0]
    assert out.invalid == [0, 0, 0, 1]
    assert out.adoptions == [(1, 2)]
    assert out.payoffs[1]["contract"] == pytest.approx(-0.5)
    assert out.payoffs[2]["contract"] == pytest.approx(0.5)
    assert out.payoffs[3]["fine"] == pytest.approx(1.0)


def test_events_and_json():
    out, events, _, _ = session()
    tokens = {(d["agent"], d["round"]) for kind, d in events if kind == "token"}
    assert {a for a, r in tokens if r == 1} == set("ABCD")
    assert {a for a, r in tokens if r == 2} == set("ABCD")
    assert ("A", 0) in tokens
    assert [d["round"] for kind, d in events if kind == "matrix"] == [1, 2]
    assert events[-1][0] == "settle" and events[-1][1]["outcome"] is out
    data = json.loads(json.dumps(out.to_dict()))
    assert data["adoptions"] == [["B", "C"]]
    assert data["v"]["A+B+C+D"] == pytest.approx(out.v_n)


def test_audit_catches_hardcoded_program():
    cheat = dict(ROUND1, D=reply(CHEAT, "assert add(15, 27) == 42"))
    out, _, _, _ = session(replies=[cheat], rounds=1, audit=1.0)
    assert [a["caught"] for a in out.audits] == [False, False, False, True]
    assert out.payoffs[3]["audit"] == pytest.approx(3.0)


def test_reputation_keeps_max_one(tmp_path):
    out, _, profile, _ = session()
    assert max(out.reputation_after.values()) == pytest.approx(1.0)
    rep = update_reputation({"Z": 0.3}, out, profile)
    assert max(rep.values()) == pytest.approx(1.0) and set(rep) == set("ABCDZ")
    path = tmp_path / "r" / "rep.json"
    save_reputation(path, rep)
    assert load_reputation(path) == rep
    assert load_reputation(tmp_path / "missing.json") == {}


def test_medoid_fallback_without_code():
    words = {"A": "Just add a and b.", "B": "Add a and b together.", "C": "Add a and b together please.",
             "D": "No idea."}
    out, _, _, _ = session(replies=[words, words])
    assert out.fallback
    assert out.team_answer["agent"] in "BC"
    assert list(out.phi) == [0, 0, 0, 0] and out.core[0]
    json.dumps(out.to_dict())


def test_system_message_dropped_when_in_model():
    _, _, _, client = session(task="def add(a, b): return the sum", rounds=1, system_in_model=True)
    assert client.calls and all(m["role"] != "system" for msgs in client.calls for m in msgs)


def test_reputation_rescales_over_agents_that_sat_out():
    # only A played and added nothing, so A must not jump to 1 next to B, C and D
    out = Outcome("t", "def f(x):", "f", ["A"], ["m"], reputation_before={"A": 0.3})
    out.phi, out.v = np.array([0.0]), {frozenset(): 0.0, frozenset({0}): 0.0}
    rep = update_reputation({"A": 0.3, "B": 1.0, "C": 1.0, "D": 1.0}, out, Profile(reputation_decay=0.8))
    assert rep["A"] == pytest.approx(0.3 ** 0.8) and rep["B"] == rep["C"] == rep["D"] == 1.0


def test_round_two_repeats_do_not_use_up_new_test_slots():
    repeat = reply(A, "assert add(1, 2) == 3\nassert add(2, 2) == 4\nassert add(0, 0) == 0\nassert add(7, 7) == 14")
    out, events, _, _ = session(replies=[ROUND1, dict(ROUND2, A=repeat)])
    assert "assert add(7, 7) == 14" in out.tests
    assert out.owners[out.tests.index("assert add(7, 7) == 14")] == 0
    done = [d for kind, d in events if kind == "agent_done" and d["agent"] == "A" and d["round"] == 2]
    assert done[0]["tests"] == ["assert add(7, 7) == 14"]


def test_audit_draws_change_with_the_task():
    # with one fixed seed for every session the same agents were checked every time
    draws = {tuple(a["checked"] for a in session(task=f"Add two numbers, case {k}.", rounds=1,
                                                   audit=0.5)[0].audits) for k in range(4)}
    assert len(draws) > 1


def test_save_reputation_leaves_no_temp_file(tmp_path):
    path = tmp_path / "rep.json"
    save_reputation(path, {"A": 1.0})
    save_reputation(path, {"A": 0.5})
    assert load_reputation(path) == {"A": 0.5} and [p.name for p in tmp_path.iterdir()] == ["rep.json"]


def test_core_note_names_substitutes():
    out = Outcome("t", "def f(x):", "f", ["A", "B", "C"], ["m"] * 3)
    out.v = {S: float(bool(S)) for S in coalitions(3)}
    out.phi = shapley(out.v, 3)
    out.core = core(out.v, out.phi, 3)
    assert out.core_note == ("Not in the core: A alone would deliver 1.00 but gets a Shapley share of 0.33, because "
                             "B, C also solved it on their own (substitutes). Shapley splits the credit for the "
                             "shared answer instead.")
    out.v = {S: len(S) ** 2 / 9 for S in coalitions(3)}
    out.phi = shapley(out.v, 3)
    out.core = core(out.v, out.phi, 3)
    assert out.core_note.startswith("Stable: no group")
