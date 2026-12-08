"""Streaming Ollama client and the chat prompts for each phase of a team session."""

import asyncio
import hashlib
import json
import re
from dataclasses import dataclass

import httpx

from ..llm import ResponseCache

CHUNK = 20
SYSTEM = "You are {name}, a member of a small team of programmers solving a coding task together."
INTERFACE_SYSTEM = "You are a careful Python programmer."
# small models copied rule sentences into their code when the section was just called "Rules"
RULES = "How points are given (not part of the task, do not code this)"
SIGNATURE = re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(.*\)[^:]*:?\s*$")


@dataclass
class TeamAgent:
    name: str
    model: str
    seed: int = 0


class OllamaStream:
    def __init__(self, host="http://127.0.0.1:11434", num_ctx=4096, cache_path=None, timeout=300.0, transport=None):
        self.http = httpx.AsyncClient(base_url=host, timeout=timeout, transport=transport)
        self.cache = ResponseCache(cache_path) if cache_path else None
        self.num_ctx = num_ctx
        self.requests = 0

    async def chat(self, model, messages, temperature, seed, max_tokens, on_token=None):
        options = {"temperature": temperature, "seed": seed, "num_predict": max_tokens, "num_ctx": self.num_ctx}
        key = hashlib.sha256(json.dumps([model, messages, options], sort_keys=True).encode()).hexdigest()
        emit = on_token or (lambda piece: None)
        hit = self.cache.get(key) if self.cache else None
        if hit is not None:
            for i in range(0, len(hit), CHUNK):
                emit(hit[i:i + CHUNK])
            return hit
        payload = {"model": model, "messages": messages, "stream": True, "think": False, "options": options}
        text = await self._stream(payload, emit)
        self.requests += 1
        if self.cache:
            self.cache.put(key, text)
        return text

    async def _stream(self, payload, emit, attempts=3):
        # shortcut: pieces shown before a failed attempt stay on screen, the returned text is the last attempt only
        for attempt in range(attempts):
            pieces = []
            try:
                async with self.http.stream("POST", "/api/chat", json=payload) as r:
                    r.raise_for_status()
                    async for line in r.aiter_lines():
                        if not line.strip():
                            continue
                        data = json.loads(line)
                        if "error" in data:
                            # an abort mid reply (token repeat limit) ends it like num_predict does, the text so far
                            # is the reply and gets cached, an error before any text (missing model) is real
                            if pieces or "repeat limit" in data["error"]:
                                break
                            raise RuntimeError(f"ollama: {data['error']}")
                        piece = data.get("message", {}).get("content", "")
                        if piece:
                            pieces.append(piece)
                            emit(piece)
                        if data.get("done"):
                            break
                return "".join(pieces)
            except (httpx.TransportError, httpx.HTTPStatusError) as e:
                # a 4xx (for example a model that is not pulled) will not get better on a retry
                client_error = isinstance(e, httpx.HTTPStatusError) and e.response.status_code < 500
                if client_error or attempt == attempts - 1:
                    raise
                await asyncio.sleep(2 ** attempt)

    async def ping(self):
        try:
            r = await self.http.get("/api/version", timeout=3.0)
            r.raise_for_status()
            return r.json().get("version")
        except (httpx.HTTPError, ValueError):
            return None

    async def models(self):
        """Names of the pulled models, with and without the default :latest tag."""
        r = await self.http.get("/api/tags", timeout=10.0)
        r.raise_for_status()
        names = {m["name"] for m in r.json().get("models", [])}
        return names | {n.removesuffix(":latest") for n in names}

    async def aclose(self):
        await self.http.aclose()
        if self.cache:
            self.cache.close()


def body(sections):
    return "\n\n".join(f"{title}:\n" + "\n".join(lines) for title, lines in sections if lines)


def code_block(code):
    return f"```python\n{code.strip()}\n```"


def interface_messages(task):
    sections = [
        ("Task", [task.strip()]),
        ("Your reply", [
            "Give only the Python signature line of the function that solves this task.",
            "For example, for a task about adding two numbers: def add(a: int, b: int) -> int:",
            "Do not write the body or any explanation.",
        ]),
    ]
    return [{"role": "system", "content": INTERFACE_SYSTEM}, {"role": "user", "content": body(sections)}]


def propose_messages(agent, task, signature, name, rules, max_tests):
    sections = [
        ("Task", [task.strip()]),
        (RULES, rules),
        ("Your reply", [
            "Write the Python function with exactly this signature:",
            signature,
            "Reply with code blocks only, no explanation.",
            "First a ```python block with the function. Put any imports and helper functions in the same block.",
            f"Then a second ```python block with {min(3, max_tests)} to {max_tests} tests that call {name}.",
            f"Write each test on one line in the form: assert {name}(...) == expected",
        ]),
    ]
    return [{"role": "system", "content": SYSTEM.format(name=agent)}, {"role": "user", "content": body(sections)}]


def revise_messages(agent, task, signature, name, rules, own_program, failing, shared_best, ledger_lines,
                    max_new_tests=3):
    own = [code_block(own_program)] if own_program else ["You have no working code yet."]
    if failing:
        fails = ["Your code fails these tests that the team trusts:"] + [f"- {t}   ({note})" for t, note in failing]
    elif own_program:
        fails = ["Your code passes every test that the team trusts."]
    else:
        fails = []
    shared = []
    if shared_best:
        author, code = shared_best
        shared = [f"{author} shared this code with the team. It has the best score so far. You may build on it.",
                  code_block(code)]
    sections = [
        ("Task", [task.strip()]),
        (RULES, rules),
        ("Points so far", ledger_lines),
        ("Your code", own),
        ("Test results", fails),
        ("Shared code", shared),
        ("Your reply", [
            "Write an improved version of the function with exactly this signature:",
            signature,
            "Reply with code blocks only, no explanation.",
            "First a ```python block with the full function. Put any imports and helper functions in the same block.",
            f"Then, if you want, a second ```python block with up to {max_new_tests} new tests that call {name}.",
            f"Write each test on one line in the form: assert {name}(...) == expected",
        ]),
    ]
    return [{"role": "system", "content": SYSTEM.format(name=agent)}, {"role": "user", "content": body(sections)}]


def drop_system(messages):
    return [m for m in messages if m["role"] != "system"]


def parse_signature_reply(text):
    """First `def name(...):` line of a reply, as (signature line, name), or None."""
    for line in text.splitlines():
        m = SIGNATURE.match(line)
        if m:
            sig = line.strip()
            return (sig if sig.endswith(":") else sig + ":"), m.group(1)
    return None
