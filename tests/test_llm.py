import asyncio
import json

import httpx
import pytest

from evomech.agents import AlwaysDefect
from evomech.games import PrisonersDilemma, PublicGoods
from evomech.llm import LLMAgent, OllamaClient
from evomech.mechanism import Mechanism
from evomech.metrics import summarize
from evomech.simulation import run_episode


def fake_ollama(answer):
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        content = answer(body) if callable(answer) else answer
        return httpx.Response(200, json={"message": {"content": content}, "eval_count": 5})

    return httpx.MockTransport(handler), calls


def test_request_shape_and_cache(tmp_path):
    transport, calls = fake_ollama('{"contribution": 20}')

    async def go():
        client = OllamaClient(cache_path=str(tmp_path / "c.sqlite"), transport=transport)
        schema = {"type": "object"}
        msgs = [{"role": "user", "content": "hi"}]
        first = await client.chat("m", msgs, schema, 1.0, 42, 30)
        second = await client.chat("m", msgs, schema, 1.0, 42, 30)
        other_seed = await client.chat("m", msgs, schema, 1.0, 43, 30)
        await client.aclose()
        return first, second, other_seed

    first, second, _ = asyncio.run(go())
    assert not first.cached and second.cached and second.content == first.content
    assert len(calls) == 2
    assert calls[0]["think"] is False and calls[0]["options"]["seed"] == 42


def test_bad_reply_retries_then_falls_back():
    transport, calls = fake_ollama("oops")

    async def go():
        client = OllamaClient(transport=transport)
        agents = [LLMAgent(client, "m", seed=i, retries=1) for i in range(2)]
        ep = await run_episode(PrisonersDilemma(), Mechanism(), agents, rounds=2)
        await client.aclose()
        return ep

    ep = asyncio.run(go())
    assert len(calls) == 2 * 2 * 2
    assert all(r["fallback"] and r["attempts"] == 2 for r in ep.rows)
    assert all(r["action"] in ("C", "D") for r in ep.rows)


def test_labels_are_mapped_back():
    def answer(body):
        # always pick whichever label means cooperate for this agent
        prompt = body["messages"][1]["content"]
        line = next(l for l in prompt.splitlines() if "you get 2, they get 2" in l)
        return json.dumps({"action": line.split("You choose ")[1][:2]})

    transport, _ = fake_ollama(answer)

    async def go():
        client = OllamaClient(transport=transport)
        agents = [LLMAgent(client, "m", seed=i, coop_label=lab) for i, lab in enumerate(["A0", "A1", "A1", "A0"])]
        ep = await run_episode(PrisonersDilemma(), Mechanism(), agents, rounds=3)
        await client.aclose()
        return ep

    ep = asyncio.run(go())
    assert all(r["action"] == "C" for r in ep.rows)
    assert [r["coop_label"] for r in ep.rows[:4]] == ["A0", "A1", "A1", "A0"]


def test_identical_requests_in_flight_are_sent_once(tmp_path):
    transport, calls = fake_ollama('{"action": "A0"}')

    async def go():
        client = OllamaClient(cache_path=str(tmp_path / "c.sqlite"), transport=transport)
        msgs = [{"role": "user", "content": "same"}]
        replies = await asyncio.gather(*(client.chat("m", msgs, {}, 1.0, 1, 30) for _ in range(3)))
        await client.aclose()
        return replies

    replies = asyncio.run(go())
    assert len(calls) == 1
    assert [r.cached for r in replies].count(False) == 1


def test_transport_errors_are_retried(monkeypatch):
    async def no_wait(seconds):
        return None

    monkeypatch.setattr(asyncio, "sleep", no_wait)
    attempts = []

    def handler(request):
        attempts.append(1)
        if len(attempts) < 3:
            raise httpx.ConnectError("server not ready")
        return httpx.Response(200, json={"message": {"content": '{"contribution": 3}'}})

    async def go():
        client = OllamaClient(transport=httpx.MockTransport(handler))
        reply = await client.chat("m", [], {}, 1.0, 1, 30)
        await client.aclose()
        return reply

    assert asyncio.run(go()).content == '{"contribution": 3}'
    assert len(attempts) == 3


def test_mixed_population_with_probe():
    transport, _ = fake_ollama('{"contribution": 20}')

    async def go():
        client = OllamaClient(transport=transport)
        agents = [LLMAgent(client, "m", seed=i) for i in range(3)] + [AlwaysDefect(role="probe")]
        ep = await run_episode(PublicGoods(), Mechanism(), agents, rounds=3)
        await client.aclose()
        return ep

    s = summarize(asyncio.run(go()))
    assert s["llm_decisions"] == 9 and s["fallback_rate"] == 0
    assert s["cooperation_players"] == pytest.approx(1) and s["exploitability"] > 0


def test_format_sent_only_with_a_schema():
    transport, calls = fake_ollama("```python\npass\n```")

    async def go():
        client = OllamaClient(transport=transport)
        await client.chat("m", [{"role": "user", "content": "a"}], None, 0.8, 1, 512)
        await client.chat("m", [{"role": "user", "content": "b"}], {"type": "object"}, 0.8, 1, 512)
        await client.aclose()

    asyncio.run(go())
    assert "format" not in calls[0] and calls[1]["format"] == {"type": "object"}
