import asyncio
import json

import httpx
import pytest

from evomech.team.agents import (OllamaStream, interface_messages, parse_signature_reply, propose_messages,
                                 revise_messages)

MSGS = [{"role": "user", "content": "hi"}]


def stream_body(pieces):
    lines = [{"message": {"role": "assistant", "content": p}, "done": False} for p in pieces]
    lines.append({"message": {"role": "assistant", "content": ""}, "done": True, "eval_count": len(pieces)})
    return "\n".join(json.dumps(line) for line in lines).encode() + b"\n"


def fake_ollama(pieces):
    calls = []

    def handler(request):
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.34.4"})
        calls.append(json.loads(request.content))
        return httpx.Response(200, content=stream_body(pieces))

    return httpx.MockTransport(handler), calls


def run(coro_fn):
    return asyncio.run(coro_fn())


def test_pieces_reach_on_token_in_order():
    pieces = ["```python\n", "def f(x):\n", "    return x", "\n```"]
    transport, calls = fake_ollama(pieces)
    seen = []

    async def go():
        client = OllamaStream(num_ctx=2048, transport=transport)
        text = await client.chat("qwen3:4b", MSGS, 0.7, 5, 300, on_token=seen.append)
        await client.aclose()
        return text

    assert run(go) == "".join(pieces)
    assert seen == pieces
    body = calls[0]
    assert body["stream"] is True and body["think"] is False and body["model"] == "qwen3:4b"
    assert body["options"] == {"temperature": 0.7, "seed": 5, "num_predict": 300, "num_ctx": 2048}


def test_cache_replays_without_a_second_request(tmp_path):
    pieces = ["x" * 15, "y" * 30, "z"]
    transport, calls = fake_ollama(pieces)
    first, second = [], []

    async def go():
        client = OllamaStream(cache_path=str(tmp_path / "c.sqlite"), transport=transport)
        a = await client.chat("m", MSGS, 0.7, 1, 100, on_token=first.append)
        b = await client.chat("m", MSGS, 0.7, 1, 100, on_token=second.append)
        await client.chat("m", MSGS, 0.7, 2, 100)
        await client.aclose()
        return a, b

    a, b = run(go)
    assert a == b == "".join(pieces)
    assert len(calls) == 2
    assert "".join(second) == a and all(len(c) <= 20 for c in second) and len(second) == 3


def test_transport_errors_are_retried(monkeypatch):
    async def no_wait(seconds):
        return None

    monkeypatch.setattr(asyncio, "sleep", no_wait)
    attempts = []

    def handler(request):
        attempts.append(1)
        if len(attempts) < 3:
            raise httpx.ConnectError("server not ready")
        return httpx.Response(200, content=stream_body(["ok"]))

    async def go():
        client = OllamaStream(transport=httpx.MockTransport(handler))
        text = await client.chat("m", MSGS, 0.7, 1, 10)
        await client.aclose()
        return text

    assert run(go) == "ok" and len(attempts) == 3


def test_gives_up_after_three_attempts(monkeypatch):
    async def no_wait(seconds):
        return None

    monkeypatch.setattr(asyncio, "sleep", no_wait)

    def handler(request):
        raise httpx.ConnectError("down")

    async def go():
        client = OllamaStream(transport=httpx.MockTransport(handler))
        try:
            await client.chat("m", MSGS, 0.7, 1, 10)
        finally:
            await client.aclose()

    with pytest.raises(httpx.ConnectError):
        run(go)


def test_missing_model_is_not_retried_and_models_lists_tags():
    calls = []

    def handler(request):
        calls.append(request.url.path)
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "coalition-a:latest"}, {"name": "qwen3:4b"}]})
        return httpx.Response(404, json={"error": "model not found"})

    async def go():
        client = OllamaStream(transport=httpx.MockTransport(handler))
        try:
            names = await client.models()
            with pytest.raises(httpx.HTTPStatusError):
                await client.chat("m", MSGS, 0.7, 1, 10)
            return names
        finally:
            await client.aclose()

    assert {"coalition-a", "coalition-a:latest", "qwen3:4b"} <= run(go)
    assert calls.count("/api/chat") == 1


def test_error_line_raises():
    transport = httpx.MockTransport(lambda r: httpx.Response(200, content=b'{"error": "model not loaded"}\n'))

    async def go():
        client = OllamaStream(transport=transport)
        try:
            await client.chat("m", MSGS, 0.7, 1, 10)
        finally:
            await client.aclose()

    with pytest.raises(RuntimeError, match="model not loaded"):
        run(go)


def test_abort_mid_reply_keeps_the_text_and_is_cached(tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        lines = [{"message": {"content": "def f(x):\n"}, "done": False},
                 {"message": {"content": "    return x"}, "done": False},
                 {"error": "prediction aborted, token repeat limit reached"}]
        return httpx.Response(200, content="\n".join(json.dumps(x) for x in lines).encode() + b"\n")

    async def go():
        client = OllamaStream(cache_path=str(tmp_path / "c.sqlite"), transport=httpx.MockTransport(handler))
        try:
            return [await client.chat("m", MSGS, 0.7, 1, 100) for _ in range(2)]
        finally:
            await client.aclose()

    assert run(go) == ["def f(x):\n    return x"] * 2
    assert len(calls) == 1


def test_repeat_limit_before_any_text_is_an_empty_reply():
    body = b'{"error": "prediction aborted, token repeat limit reached"}\n'
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, content=body)

    async def go():
        client = OllamaStream(transport=httpx.MockTransport(handler))
        try:
            return await client.chat("m", MSGS, 0.7, 1, 10)
        finally:
            await client.aclose()

    assert run(go) == "" and len(calls) == 1


def test_ping():
    transport, _ = fake_ollama([])

    def down(request):
        raise httpx.ConnectError("refused")

    async def go():
        up = OllamaStream(transport=transport)
        off = OllamaStream(transport=httpx.MockTransport(down))
        versions = await up.ping(), await off.ping()
        await up.aclose()
        await off.aclose()
        return versions

    assert run(go) == ("0.34.4", None)


def test_parse_signature_reply():
    assert parse_signature_reply("```python\ndef add(a: int, b: int) -> int:\n```") == (
        "def add(a: int, b: int) -> int:", "add")
    assert parse_signature_reply("Sure.\n  def count_vowels(text)") == ("def count_vowels(text):", "count_vowels")
    assert parse_signature_reply("no code here") is None


def test_interface_messages():
    msgs = interface_messages("Write a function that reverses a string.")
    assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
    assert "reverses a string" in msgs[1]["content"] and "signature line" in msgs[1]["content"]


def test_propose_messages():
    msgs = propose_messages("B", "Reverse a string.", "def rev(s: str) -> str:", "rev",
                            ["Rule one.", "Rule two."], 6)
    system, user = msgs[0]["content"], msgs[1]["content"]
    assert "You are B," in system and "small team of programmers" in system
    for part in ("Reverse a string.", "def rev(s: str) -> str:", "Rule one.\nRule two.",
                 "3 to 6 tests that call rev", "assert rev(...) == expected", "code blocks only"):
        assert part in user


def test_revise_messages():
    failing = [("assert rev('ab') == 'ba'", "returned 'ab'"), ("assert rev('') == ''", "TypeError: bad")]
    msgs = revise_messages("C", "Reverse a string.", "def rev(s):", "rev", ["Rule one."],
                           "def rev(s):\n    return s", failing, ("A", "def rev(s):\n    return s[::-1]"),
                           ["Your points so far: 2."])
    user = msgs[1]["content"]
    assert "You are C," in msgs[0]["content"]
    for part in ("def rev(s):", "Rule one.", "Your points so far: 2.", "```python\ndef rev(s):\n    return s\n```",
                 "- assert rev('ab') == 'ba'   (returned 'ab')", "(TypeError: bad)",
                 "A shared this code with the team", "return s[::-1]", "up to 3 new tests that call rev"):
        assert part in user


def test_revise_messages_without_code_or_failures():
    user = revise_messages("D", "Task.", "def f(x):", "f", [], None, [], None, [], max_new_tests=2)[1]["content"]
    # an agent with no code must not be told its code passes
    assert "You have no working code yet." in user and "passes every test" not in user
    assert "shared this code" not in user and "Points so far" not in user and "up to 2 new tests" in user
    user = revise_messages("D", "Task.", "def f(x):", "f", ["Rule."], None, [], None, [])[1]["content"]
    assert "How points are given (not part of the task, do not code this):\nRule." in user
