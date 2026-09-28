"""Measure decisions per second from the local Ollama server.

Sends realistic game prompts (round 6 of a PGG / IPD episode with a mechanism
active) at several concurrency levels. The cache is off so every call is real.

    python scripts/benchmark_throughput.py

The defaults reproduce results/benchmark/throughput.csv.
"""

import argparse
import asyncio
import csv
import statistics
import time
from pathlib import Path

from evomech.agents import Reciprocator, ScriptedAgent
from evomech.games import PrisonersDilemma, PublicGoods
from evomech.llm import OllamaClient
from evomech.mechanism import Mechanism
from evomech.prompts import build_messages, response_schema
from evomech.simulation import run_episode


class Recorder(ScriptedAgent):
    def __init__(self):
        super().__init__()
        self.seen = []
        self.inner = Reciprocator()

    def decide(self, obs):
        self.seen.append(obs)
        return self.inner.decide(obs)


def sample_prompts():
    mech = Mechanism(cooperation_bonus=0.5, reputation_strength=1.0, reputation_decay=0.5, information_visibility=2)
    prompts = []
    for game, labels in ((PublicGoods(), {}), (PrisonersDilemma(), {"C": "A0", "D": "A1"})):
        agents = [Recorder() for _ in range(4)]
        asyncio.run(run_episode(game, mech, agents, rounds=6, seed=1))
        for a in agents:
            obs = a.seen[-1]
            prompts.append((build_messages(obs, labels), response_schema(game, labels)))
    return prompts


async def measure(client, model, prompts, n_calls, seed_offset):
    async def one(k):
        messages, schema = prompts[k % len(prompts)]
        reply = await client.chat(model, messages, schema, 1.0, seed_offset + k, 30)
        return reply.latency

    start = time.perf_counter()
    latencies = await asyncio.gather(*(one(k) for k in range(n_calls)))
    elapsed = time.perf_counter() - start
    return n_calls / elapsed, statistics.mean(latencies)


async def main(args, prompts):
    rows = []
    for model in args.models:
        warm = OllamaClient(max_concurrency=1)
        await measure(warm, model, prompts, 2, 0)
        await warm.aclose()
        for c in args.concurrency:
            client = OllamaClient(max_concurrency=c)
            rate, latency = await measure(client, model, prompts, args.calls, 1000 * c)
            await client.aclose()
            rows.append({"model": model, "concurrency": c, "calls": args.calls,
                         "calls_per_sec": round(rate, 2), "mean_latency_s": round(latency, 3)})
            print(rows[-1], flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["llama3.2:3b", "qwen3:4b", "qwen3.5:4b", "gemma3:4b"])
    p.add_argument("--concurrency", nargs="+", type=int, default=[1, 4, 8])
    p.add_argument("--calls", type=int, default=96)
    p.add_argument("--out", default="results/benchmark/throughput.csv")
    args = p.parse_args()
    asyncio.run(main(args, sample_prompts()))
