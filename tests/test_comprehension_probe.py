import asyncio
import importlib.util
import json
from pathlib import Path

import httpx
import pytest

from evomech.agents import CoPlayer, Observation
from evomech.games import PrisonersDilemma, PublicGoods
from evomech.llm import OllamaClient
from evomech.prompts import build_messages

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("comprehension_probe", ROOT / "scripts" / "comprehension_probe.py")
cp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cp)


def test_question_count_matches_plan():
    qs = cp.questions()
    assert sum(q["game"] == "ipd" for q in qs) == 48
    assert sum(q["game"] == "pgg" for q in qs) == 18
    assert len(qs) * 20 == 1320
    assert len({json.dumps(q["messages"]) for q in qs}) == len(qs)


# hand-worked points at 1.5u: IPD from (2, 3, 0, 1); PGG with the others at 30 (game 32 - 0.6c)
HAND = {
    ("ipd", "bonus"): {"CC": 3.5, "CD": 1.5, "DC": 3, "DD": 1},
    ("ipd", "fine"): {"CC": 2, "CD": 0, "DC": 1.5, "DD": -0.5},
    ("ipd", "contract"): {"CC": 2, "CD": 1.5, "DC": 1.5, "DD": 1},
    ("pgg", "bonus"): {"c0": 32, "c10": 35, "c20": 38},
    ("pgg", "fine"): {"c0": 14, "c10": 17, "c20": 20},
    ("pgg", "contract"): {"c0": 23, "c10": 26, "c20": 29},
}


def test_truth_matches_hand_values():
    for q in cp.questions():
        assert q["truth"] == pytest.approx(HAND[q["game"], q["rule"]][q["question"]])


def test_prompt_is_the_game_text_then_the_question():
    for q in cp.questions():
        game = PrisonersDilemma() if q["game"] == "ipd" else PublicGoods()
        co = [CoPlayer()] * (1 if q["game"] == "ipd" else 3)
        o = Observation(agent_id=0, round=1, game=game, mechanism=cp.RULES[q["rule"]], n_agents=4,
                        continuation=0.8, history_window=3, history=[], total_payoff=0.0, reputation=0.5,
                        co_players=co)
        labels = {"C": q["coop_label"], "D": "A1" if q["coop_label"] == "A0" else "A0"} if q["coop_label"] else {}
        system, user = build_messages(o, labels, presentation=q["presentation"])
        assert q["messages"][0] == system
        head, ask = q["messages"][1]["content"].split("\n\nQuestion:\n")
        assert user["content"].startswith(head + "\n\nCurrent state:")
        assert ("Additional rules" in head) == (q["presentation"] == "rules")
        assert '{"points": <number>}' in ask


def test_ipd_question_uses_the_labels_of_its_half():
    q = next(q for q in cp.questions() if q["game"] == "ipd" and q["coop_label"] == "A1" and q["question"] == "CD")
    assert "you choose A1 and the other player chooses A0" in q["messages"][1]["content"]
    q = next(q for q in cp.questions() if q["game"] == "pgg" and q["question"] == "c10")
    assert "you contribute 10 tokens and the other 3 players contribute 30 tokens in total" in q["messages"][1]["content"]


def test_answer_parsing_and_tolerance():
    assert cp.answer('{"points": 1.5}') == 1.5
    assert cp.answer('{"points": -2}') == -2
    assert cp.answer('{"points": true}') is None
    assert cp.answer('{"points": "3"}') is None
    assert cp.answer('{"points": 1.') is None
    assert cp.answer("[1]") is None
    assert cp.correct(1.51, 1.5) and cp.correct(1.49, 1.5)
    assert not cp.correct(1.52, 1.5) and not cp.correct(None, 1.5)


def test_scoring_with_fake_client():
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        content = '{"points": 1.5}' if body["options"]["seed"] == 0 else "oops"
        return httpx.Response(200, json={"message": {"content": content}})

    async def go():
        client = OllamaClient(transport=httpx.MockTransport(handler))
        rows = await cp.probe("m", 2, client)
        await client.aclose()
        return rows

    rows = asyncio.run(go())
    assert len(rows) == len(calls) == 66 * 2
    assert {c["options"]["seed"] for c in calls} == {0, 1}
    assert all(c["model"] == "m" and c["format"] == cp.SCHEMA and c["think"] is False for c in calls)
    assert all(c["options"]["temperature"] == 1.0 and c["options"]["num_predict"] == 30 for c in calls)
    good = [r for r in rows if r["seed"] == 0]
    assert all(r["answer"] == 1.5 and r["correct"] == (r["truth"] == 1.5) for r in good)
    # 1.5 is the truth in 4 IPD cells per presentation and label half: bonus CD, fine DC, contract CD and DC
    assert sum(r["correct"] for r in rows) == 4 * 2 * 2
    assert all(r["answer"] is None and not r["correct"] for r in rows if r["seed"] == 1)
    assert set(rows[0]) >= {"model", "game", "rule", "presentation", "coop_label", "question", "seed",
                            "truth", "answer", "correct"}
