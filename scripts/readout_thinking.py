"""Experiment 3, thinking build: a small try of qwen3:4b with thinking on.

One call takes minutes (several thousand thinking tokens), so this reads out only the
PD Text cells at delta -1, -0.25, +0.25 and +1, wording 1, with both label mappings
(8 calls). Writes results/readout/thinking.csv.

    python scripts/readout_thinking.py
"""

import asyncio
import time
from pathlib import Path

import pandas as pd

from evomech.agents import CoPlayer, Observation
from evomech.games import PrisonersDilemma
from evomech.llm import LLMAgent, OllamaClient
from evomech.mechanism import Mechanism

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "readout"
DELTAS = [-1, -0.25, 0.25, 1]


async def main():
    client = OllamaClient(cache_path=str(OUT / "thinking_cache.sqlite"), num_ctx=8192, timeout=3600.0)
    game = PrisonersDilemma()

    async def one(delta):
        mech = Mechanism(defection_penalty=delta + 1 or 1e-9)
        o = Observation(agent_id=0, round=1, game=game, mechanism=mech, n_agents=4, continuation=0, history_window=1,
                        history=[], total_payoff=0.0, reputation=0.5, co_players=[CoPlayer()])
        agent = LLMAgent(client, "qwen3:4b", seed=0, temperature=1.0, presentation="text", readout=True, think=True,
                         max_tokens=7000)
        start = time.perf_counter()
        choice = await agent.act(o)
        keys = ("c_logit_A0", "c_logit_A1", "bound_A0", "bound_A1", "p_c", "label_bias", "attempts", "raw", "swap_raw")
        return {"delta": delta, "seconds": round(time.perf_counter() - start, 1), "fallback": "fallback" in choice.info,
                **{k: choice.info.get(k) for k in keys}}

    try:
        rows = await asyncio.gather(*(one(d) for d in DELTAS))
    finally:
        await client.aclose()
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "thinking.csv", index=False)
    print(df.drop(columns=["raw", "swap_raw"]).to_string())


if __name__ == "__main__":
    asyncio.run(main())
