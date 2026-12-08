"""S0: how many code replies per minute the local server gives.

Sends 96 HumanEval prompts (no schema, num_predict 512, 8 at a time) with no cache,
so every reply is generated.

    python scripts/speed_code.py
"""

import argparse
import asyncio
import gzip
import json
import statistics
import time
from pathlib import Path

from evomech.llm import OllamaClient


def load_prompts(path, n):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f]
    return [t["prompt"] for t in tasks[:n]]


async def one(client, model, prompt, seed):
    messages = [{"role": "user", "content": "Complete this Python function. Reply with code only: one fenced "
                                            "Python code block.\n\n" + prompt}]
    options = {"temperature": 0.8, "seed": seed, "num_predict": 512, "num_ctx": client.num_ctx}
    payload = {"model": model, "messages": messages, "stream": False, "think": False, "options": options}
    async with client.sem:
        data = await client._post(payload)
    return data.get("eval_count", 0)


async def main(args):
    prompts = load_prompts(args.data, args.calls)
    client = OllamaClient(args.host, max_concurrency=args.concurrency)
    try:
        await one(client, args.model, prompts[0], 0)  # load the model before timing
        start = time.perf_counter()
        counts = await asyncio.gather(*(one(client, args.model, p, 1000 + k) for k, p in enumerate(prompts)))
        minutes = (time.perf_counter() - start) / 60
    finally:
        await client.aclose()
    row = {"model": args.model, "calls": len(prompts), "concurrency": args.concurrency,
           "replies_per_min": round(len(prompts) / minutes, 1), "mean_eval_count": round(statistics.mean(counts), 1)}
    print(row)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(row, indent=2))
    print("C4 and C5 can run" if row["replies_per_min"] >= 60 else "below 60 replies per minute: skip C4 and C5")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen2.5-coder:3b")
    p.add_argument("--host", default="http://127.0.0.1:11434")
    p.add_argument("--data", default="data/humaneval_plus/HumanEvalPlus.jsonl.gz")
    p.add_argument("--calls", type=int, default=96)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--out", default="results/audit_game/speed.json")
    asyncio.run(main(p.parse_args()))
