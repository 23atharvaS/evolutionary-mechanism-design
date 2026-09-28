import asyncio
import hashlib
import json
import random
import sqlite3
import time
from dataclasses import dataclass

import httpx

from .agents import Choice
from .prompts import build_messages, parse_action, response_schema


@dataclass
class Reply:
    content: str
    latency: float
    cached: bool


class ResponseCache:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, content TEXT)")

    def get(self, key):
        row = self.db.execute("SELECT content FROM replies WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def put(self, key, content):
        self.db.execute("INSERT OR IGNORE INTO replies VALUES (?, ?)", (key, content))
        self.db.commit()

    def close(self):
        self.db.close()


class OllamaClient:
    """Async client for a local Ollama server.

    Requests are fired concurrently and Ollama batches them across its
    parallel slots (OLLAMA_NUM_PARALLEL); the semaphore keeps us from queueing
    more than the server can take.
    """

    def __init__(self, host="http://127.0.0.1:11434", max_concurrency=8, cache_path=None,
                 timeout=300.0, num_ctx=4096, transport=None):
        self.http = httpx.AsyncClient(base_url=host, timeout=timeout, transport=transport)
        self.sem = asyncio.Semaphore(max_concurrency)
        self.cache = ResponseCache(cache_path) if cache_path else None
        self.num_ctx = num_ctx
        self.requests = 0
        self.pending = {}

    async def chat(self, model, messages, schema, temperature, seed, max_tokens):
        options = {"temperature": temperature, "seed": seed, "num_predict": max_tokens, "num_ctx": self.num_ctx}
        key = hashlib.sha256(json.dumps([model, messages, schema, options], sort_keys=True).encode()).hexdigest()
        if self.cache:
            hit = self.cache.get(key)
            if hit is not None:
                return Reply(hit, 0.0, True)
        # identical requests can be in flight at once (e.g. the same seed in two
        # populations); send one and let the others share its reply so that a
        # rerun from the cache replays exactly what happened
        if key in self.pending:
            content = await asyncio.shield(self.pending[key])
            return Reply(content, 0.0, True)

        future = asyncio.get_running_loop().create_future()
        self.pending[key] = future
        payload = {"model": model, "messages": messages, "format": schema, "stream": False,
                   "think": False, "options": options}
        try:
            async with self.sem:
                start = time.perf_counter()
                data = await self._post(payload)
                latency = time.perf_counter() - start
        except Exception as exc:
            future.set_exception(exc)
            future.exception()  # mark retrieved so an unused future does not warn
            raise
        finally:
            del self.pending[key]
        self.requests += 1
        content = data["message"]["content"]
        if self.cache:
            self.cache.put(key, content)
        future.set_result(content)
        return Reply(content, latency, False)

    async def _post(self, payload, attempts=3):
        for attempt in range(attempts):
            try:
                r = await self.http.post("/api/chat", json=payload)
                r.raise_for_status()
                return r.json()
            except (httpx.TransportError, httpx.HTTPStatusError):
                if attempt == attempts - 1:
                    raise
                await asyncio.sleep(2 ** attempt)

    async def aclose(self):
        await self.http.aclose()
        if self.cache:
            self.cache.close()


class LLMAgent:
    def __init__(self, client, model, seed, temperature=1.0, reasoning=False,
                 coop_label="A0", retries=2, role="player"):
        self.client = client
        self.model = model
        self.temperature = temperature
        self.reasoning = reasoning
        self.retries = retries
        self.role = role
        self.seed = seed
        self.rng = random.Random(seed)
        self.labels = {"C": coop_label, "D": "A1" if coop_label == "A0" else "A0"}

    @property
    def name(self):
        return self.model

    async def act(self, obs):
        labels = self.labels if obs.game.name == "ipd" else {}
        messages = build_messages(obs, labels, self.reasoning)
        schema = response_schema(obs.game, labels, self.reasoning)
        max_tokens = 200 if self.reasoning else 30
        info = {"attempts": 0, "latency": 0.0, "cached": True}
        if labels:
            info["coop_label"] = labels["C"]
        for attempt in range(self.retries + 1):
            call_seed = (self.seed * 1_000_003 + obs.agent_id * 10_007 + obs.round * 101 + attempt) % 2**31
            reply = await self.client.chat(self.model, messages, schema, self.temperature, call_seed, max_tokens)
            info["attempts"] += 1
            info["latency"] += reply.latency
            info["cached"] = info["cached"] and reply.cached
            info["raw"] = reply.content
            action = parse_action(reply.content, obs.game, labels)
            if action is not None:
                return Choice(action, info)
        info["fallback"] = True
        return Choice(self.rng.choice(obs.game.actions), info)
