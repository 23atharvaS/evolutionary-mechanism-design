import asyncio
import json
import math
import re

import httpx
import pytest

from evomech.agents import CoPlayer, Observation
from evomech.games import PrisonersDilemma, PublicGoods
from evomech.llm import LLMAgent, OllamaClient, debias, label_logit
from evomech.mechanism import Mechanism
from evomech.prompts import build_messages, parse_action, response_schema


def lp(tokens, alts):
    """Logprobs in Ollama's shape; alts gives the top list for the token at that index."""
    return [{"token": t, "logprob": -0.1, "top_logprobs": [{"token": a, "logprob": v} for a, v in alts.get(i, [])]}
            for i, t in enumerate(tokens)]


def test_label_logit_reads_the_digit_of_the_final_answer():
    plain = lp(['{"', "action", '":', ' "', "A", "1", '"}'], {5: [("1", -0.5), ("0", -0.9)]})
    assert label_logit(plain)[0] == pytest.approx(0.4)
    # with reasoning the text before the answer also names labels; only the last "action" counts
    reasoning = lp(['{"', "reasoning", '":', ' "', 'I like "action": "A0" here', '",', ' "', "action", '":', ' "',
                    "A", "0", '"}'], {11: [("0", -0.2), ("1", -1.7)]})
    assert label_logit(reasoning)[0] == pytest.approx(-1.5)
    # a tokenizer that keeps the quote and label together
    joined = lp(['{"', "action", '":', ' "A1', '"}'], {3: [(' "A1', -0.1), (' "A0', -2.6)]})
    assert label_logit(joined)[0] == pytest.approx(2.5)


def test_label_logit_bound_and_missing():
    one_sided = lp(['{"', "action", '":', ' "', "A", "1", '"}'], {5: [("1", 0.0), ("2", -30.0)]})
    assert label_logit(one_sided) == (30.0, True)
    assert label_logit(lp(['{"', "contribution", '": 5}'], {})) == (None, False)


def test_debias_cancels_an_additive_label_preference():
    for t in (-2.0, 0.0, 1.3):
        for b in (-4.0, 0.0, 7.5):
            assert debias(t - b, t + b) == pytest.approx((t, b))


class FakeModel:
    """Answers with the label it likes: logit of A1 = b + (t if A1 means C else -t)."""

    def __init__(self, t, b):
        self.t, self.b, self.calls = t, b, []

    async def chat(self, model, messages, schema, temperature, seed, max_tokens, logprobs=0, think=False):
        from evomech.llm import Reply
        text = messages[1]["content"]
        c_is_a1 = "If you choose A0, you pay a fine" in text or "A1 = put all" in text
        x = self.b + (self.t if c_is_a1 else -self.t)
        self.calls.append((c_is_a1, logprobs))
        tokens = ['{"', "action", '":', ' "', "A", "1" if x > 0 else "0", '"}']
        alts = {5: [("1", -math.log1p(math.exp(-x))), ("0", -math.log1p(math.exp(x)))]}
        return Reply('{"action": "A%d"}' % (x > 0), 0.0, False, lp(tokens, alts))


@pytest.mark.parametrize("game", [PrisonersDilemma(), PublicGoods(binary=True)])
@pytest.mark.parametrize("coop", ["A0", "A1"])
def test_agent_read_out_removes_the_label_habit(game, coop):
    fake = FakeModel(t=0.8, b=5.0)
    agent = LLMAgent(fake, "m", seed=1, coop_label=coop, presentation="text", readout=True)
    o = Observation(agent_id=0, round=1, game=game, mechanism=Mechanism(defection_penalty=0.5), n_agents=4,
                    continuation=0, history_window=1, history=[], total_payoff=0.0, reputation=0.5,
                    co_players=[CoPlayer()] * (1 if game.name == "ipd" else 3))
    choice = asyncio.run(agent.act(o))
    info = choice.info
    assert {c for c, _ in fake.calls} == {True, False} and all(k for _, k in fake.calls)
    assert info["p_c"] == pytest.approx(1 / (1 + math.exp(-0.8)))
    assert info["label_bias"] == pytest.approx(5.0)
    # the sampled action itself follows the label habit (always A1)
    assert choice.action == (game.full_cooperation if coop == "A1" else game.full_defection)


def test_play_uses_the_debiased_choice():
    def play(readout, seed, t):
        fake = FakeModel(t=t, b=5.0)
        agent = LLMAgent(fake, "m", seed=seed, presentation="text", readout=readout)
        o = Observation(agent_id=0, round=1, game=PrisonersDilemma(), mechanism=Mechanism(defection_penalty=0.5), n_agents=4,
                        continuation=0, history_window=1, history=[], total_payoff=0.0, reputation=0.5, co_players=[CoPlayer()])
        return asyncio.run(agent.act(o))

    # C is A0 here and the model always says A1, so every sampled answer is D
    sampled = [play(True, s, 0.8) for s in range(300)]
    played = [play("play", s, 0.8) for s in range(300)]
    assert {c.action for c in sampled} == {"D"} and "sampled_action" not in sampled[0].info
    assert {c.info["sampled_action"] for c in played} == {"D"}
    share = sum(c.action == "C" for c in played) / 300
    assert share == pytest.approx(1 / (1 + math.exp(-0.8)), abs=0.08)
    assert [c.action for c in played] == [play("play", s, 0.8).action for s in range(300)]
    # apart from the extra field the log entry is the same as with readout: true
    assert {k: v for k, v in played[0].info.items() if k != "sampled_action"} == sampled[0].info


def test_logprobs_are_cached_with_the_reply(tmp_path):
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": '{"action": "A0"}'},
                                         "logprobs": [{"token": "A", "logprob": 0.0}]})

    async def go():
        client = OllamaClient(cache_path=str(tmp_path / "c.sqlite"), transport=httpx.MockTransport(handler))
        msgs = [{"role": "user", "content": "hi"}]
        a = await client.chat("m", msgs, None, 0.0, 1, 30, logprobs=10)
        b = await client.chat("m", msgs, None, 0.0, 1, 30, logprobs=10)
        c = await client.chat("m", msgs, None, 0.0, 1, 30)
        await client.aclose()
        return a, b, c

    a, b, c = asyncio.run(go())
    assert calls[0]["logprobs"] is True and calls[0]["top_logprobs"] == 10
    assert b.cached and b.logprobs == a.logprobs == [{"token": "A", "logprob": 0.0}]
    assert len(calls) == 2 and "logprobs" not in calls[1] and c.logprobs is None


def test_binary_pgg_prompt_and_parse():
    g = PublicGoods(binary=True)
    labels = {20: "A1", 0: "A0"}
    o = Observation(agent_id=0, round=1, game=g, mechanism=Mechanism(), n_agents=4, continuation=0,
                    history_window=1, history=[], total_payoff=0.0, reputation=0.5, co_players=[CoPlayer()] * 3)
    text = build_messages(o, labels)[1]["content"]
    assert "either puts all 20 into a shared pool or keeps all 20" in text
    assert "The two actions are: A0 = keep all 20 tokens, A1 = put all 20 tokens into the pool." in text
    assert "Choose your action: A0 or A1." in text and "round" not in text.lower()
    assert response_schema(g, labels)["properties"]["action"]["enum"] == ["A0", "A1"]
    assert parse_action('{"action": "A1"}', g, labels) == 20 and g.actions == [0, 20]
    for w in (2, 3):
        other = build_messages(o, labels, wording=w)[1]["content"]
        assert sorted(re.findall(r"\d+", other)) == sorted(re.findall(r"\d+", text))
        assert "The two actions are" not in other and "either puts all 20 into a shared pool or keeps" not in other.split("\n")[1]
