import asyncio
import hashlib
import json
import math
import random
import re
import sqlite3
import time
from dataclasses import dataclass

import httpx

from .agents import Choice
from .prompts import build_messages, labeled, parse_action, response_schema

TOP_LOGPROBS = 10


@dataclass
class Reply:
    content: str
    latency: float
    cached: bool
    logprobs: list | None = None


def label_logit(logprobs, field="action"):
    """Log-odds of label A1 over A0 at the digit of the last "field": "A0"/"A1" in a reply.

    The reply is rebuilt from its tokens, so with reasoning (or thinking) text before the
    answer only the final label counts. Both options are read from the top alternatives at
    that token; one missing there gets the lowest listed log-probability, so the value is then
    a bound (second value True). Returns (None, False) when the reply has no label.
    """
    tokens = [t["token"] for t in logprobs]
    found = list(re.finditer(rf'"{field}"\s*:\s*"A([01])"', "".join(tokens)))
    if not found:
        return None, False
    pos, start = found[-1].start(1), 0
    for token, item in zip(tokens, logprobs):
        if start + len(token) > pos:
            break
        start += len(token)
    rel = pos - start
    alt = {d: token[:rel] + d + token[rel + 1:] for d in "01"}
    top = {a["token"]: a["logprob"] for a in item.get("top_logprobs") or []}
    top.setdefault(token, item["logprob"])
    floor = min(top.values())
    return top.get(alt["1"], floor) - top.get(alt["0"], floor), any(alt[d] not in top for d in "01")


def debias(c_logit_a0, c_logit_a1):
    """C-logits read with C shown as A0 and as A1: the debiased C-logit and the preference for label A1.

    If the model adds b to the logit of A1 whatever it means, the two reads are t - b and t + b,
    so their mean is t and half their difference is b (Zhao et al. 2021; Zheng et al. 2024).
    """
    return (c_logit_a0 + c_logit_a1) / 2, (c_logit_a1 - c_logit_a0) / 2


def action_labels(game, mapping):
    """{action: label} for games chosen by label; mapping is {"C": label, "D": label}."""
    return {game.full_cooperation: mapping["C"], game.full_defection: mapping["D"]} if labeled(game) else {}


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

    async def chat(self, model, messages, schema, temperature, seed, max_tokens, logprobs=0, think=False):
        options = {"temperature": temperature, "seed": seed, "num_predict": max_tokens, "num_ctx": self.num_ctx}
        extra = {k: v for k, v in (("logprobs", logprobs), ("think", think)) if v}
        # old requests keep their old keys; with logprobs the cache stores content and logprobs as JSON
        key = hashlib.sha256(json.dumps([model, messages, schema, options] + ([extra] if extra else []),
                                        sort_keys=True).encode()).hexdigest()

        def unpack(value):
            if not logprobs:
                return Reply(value, 0.0, True)
            d = json.loads(value)
            return Reply(d["content"], 0.0, True, d["logprobs"])

        if self.cache:
            hit = self.cache.get(key)
            if hit is not None:
                return unpack(hit)
        # identical requests can be in flight at once (e.g. the same seed in two
        # populations); send one and let the others share its reply so that a
        # rerun from the cache replays exactly what happened
        if key in self.pending:
            return unpack(await asyncio.shield(self.pending[key]))

        future = asyncio.get_running_loop().create_future()
        self.pending[key] = future
        payload = {"model": model, "messages": messages, "stream": False, "think": think, "options": options}
        if schema is not None:
            payload["format"] = schema
        if logprobs:
            payload.update(logprobs=True, top_logprobs=logprobs)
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
        value = json.dumps({"content": content, "logprobs": data.get("logprobs") or []}) if logprobs else content
        if self.cache:
            self.cache.put(key, value)
        future.set_result(value)
        reply = unpack(value)
        return Reply(reply.content, latency, False, reply.logprobs)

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
                 coop_label="A0", retries=2, role="player", presentation="rules", wording=1, readout=False,
                 think=False, max_tokens=None):
        self.client = client
        self.model = model
        self.temperature = temperature
        self.reasoning = reasoning
        self.retries = retries
        self.role = role
        self.presentation = presentation
        self.wording = wording
        self.readout = readout
        self.think = think
        self.max_tokens = max_tokens
        self.seed = seed
        self.rng = random.Random(seed)
        self.labels = {"C": coop_label, "D": "A1" if coop_label == "A0" else "A0"}

    @property
    def name(self):
        return self.model

    async def act(self, obs):
        labels = action_labels(obs.game, self.labels)
        messages = build_messages(obs, labels, self.reasoning, self.presentation, self.wording)
        schema = response_schema(obs.game, labels, self.reasoning)
        max_tokens = self.max_tokens or (200 if self.reasoning else 30)
        top = TOP_LOGPROBS if self.readout else 0
        info = {"attempts": 0, "latency": 0.0, "cached": True}
        if labels:
            info["coop_label"] = self.labels["C"]
        if self.wording != 1:
            info["wording"] = self.wording
        for attempt in range(self.retries + 1):
            call_seed = (self.seed * 1_000_003 + obs.agent_id * 10_007 + obs.round * 101 + attempt) % 2**31
            reply = await self.client.chat(self.model, messages, schema, self.temperature, call_seed, max_tokens,
                                           logprobs=top, think=self.think)
            info["attempts"] += 1
            info["latency"] += reply.latency
            info["cached"] = info["cached"] and reply.cached
            info["raw"] = reply.content
            action = parse_action(reply.content, obs.game, labels)
            if action is not None:
                if self.readout and labels:
                    info.update(await self.read_out(obs, reply, call_seed, max_tokens))
                if self.readout == "play" and "p_c" in info:
                    # play the debiased choice; the draw depends only on seed, agent, round and attempt
                    info["sampled_action"] = action
                    coop = random.Random(call_seed).random() < info["p_c"]
                    action = obs.game.full_cooperation if coop else obs.game.full_defection
                return Choice(action, info)
        info["fallback"] = True
        return Choice(self.rng.choice(obs.game.actions), info)

    async def read_out(self, obs, reply, call_seed, max_tokens):
        """Ask the same prompt with the labels swapped and combine the two label log-odds."""
        swap = {"C": self.labels["D"], "D": self.labels["C"]}
        labels = action_labels(obs.game, swap)
        other = await self.client.chat(
            self.model, build_messages(obs, labels, self.reasoning, self.presentation, self.wording),
            response_schema(obs.game, labels, self.reasoning), self.temperature, call_seed, max_tokens,
            logprobs=TOP_LOGPROBS, think=self.think)
        out = {"swap_raw": other.content}
        for mapping, r in ((self.labels, reply), (swap, other)):
            x, bound = label_logit(r.logprobs or [])
            out[f"c_logit_{mapping['C']}"] = None if x is None else (x if mapping["C"] == "A1" else -x)
            out[f"bound_{mapping['C']}"] = bound
        if out["c_logit_A0"] is not None and out["c_logit_A1"] is not None:
            t, b = debias(out["c_logit_A0"], out["c_logit_A1"])
            out.update(p_c=1 / (1 + math.exp(-t)), label_bias=b)
        return out
