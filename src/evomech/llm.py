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
    eval_tokens: int = 0


class ResponseCache:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, content TEXT, eval_tokens INTEGER)")

    def get(self, key):
        row = self.db.execute("SELECT content, eval_tokens FROM replies WHERE key = ?", (key,)).fetchone()
        return row

    def put(self, key, content, eval_tokens):
        self.db.execute("INSERT OR REPLACE INTO replies VALUES (?, ?, ?)", (key, content, eval_tokens))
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

    async def chat(self, model, messages, schema, temperature, seed, max_tokens):
        options = {"temperature": temperature, "seed": seed, "num_predict": max_tokens, "num_ctx": self.num_ctx}
        key = hashlib.sha256(json.dumps([model, messages, schema, options], sort_keys=True).encode()).hexdigest()
        if self.cache:
            hit = self.cache.get(key)
            if hit:
                return Reply(hit[0], 0.0, True, hit[1] or 0)

        payload = {"model": model, "messages": messages, "format": schema, "stream": False,
                   "think": False, "options": options}
        async with self.sem:
            start = time.perf_counter()
            data = await self._post(payload)
            latency = time.perf_counter() - start
        self.requests += 1
        content = data["message"]["content"]
        tokens = data.get("eval_count", 0)
        if self.cache:
            self.cache.put(key, content, tokens)
        return Reply(content, latency, False, tokens)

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
    kind = "llm"

    def __init__(self, client, model, seed, temperature=1.0, reasoning=False,
                 shuffle_labels=True, retries=2, role="player"):
        self.client = client
        self.model = model
        self.temperature = temperature
        self.reasoning = reasoning
        self.retries = retries
        self.role = role
        self.seed = seed
        self.rng = random.Random(seed)
        names = ["A0", "A1"]
        if shuffle_labels:
            self.rng.shuffle(names)
        # which neutral label means cooperate is randomised per agent to avoid position bias
        self.labels = {"C": names[0], "D": names[1]}

    @property
    def name(self):
        return self.model

    async def act(self, obs):
        labels = self.labels if obs.game.name == "ipd" else {}
        messages = build_messages(obs, labels, self.reasoning)
        schema = response_schema(obs.game, labels, self.reasoning)
        max_tokens = 200 if self.reasoning else 30
        info = {"attempts": 0, "latency": 0.0, "cached": True}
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
