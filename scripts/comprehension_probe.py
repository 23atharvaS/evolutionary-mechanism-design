"""Comprehension probe (E3 in tasks/plan_games.md): can the model work out its own points?

The paid E1 cells (bonus, fine and contract at 1.5u) are shown as rules and as
compiled, with the same text an agent sees in round 1, and one question is asked
per outcome: the 4 action pairs in the IPD (for both label halves) and a
contribution of 0, 10 or 20 with the other 3 players at 30 in total in the PGG
(the PGG prompt has no labels, so it has no label halves). That is 48 + 18
questions, each asked with seeds 0 to samples-1. An answer is correct when it is
within 0.01 of the game payoff plus settle().

    python scripts/comprehension_probe.py      -> results/named_vs_paid/probe_<model>.csv
    python scripts/comprehension_probe.py --models llama3.2:3b --samples 2 --out results/named_vs_paid/smoke

Requests use the game runs' settings (temperature 1, think off, 30 tokens, num_ctx 4096)
and are cached in results/named_vs_paid/probe_cache.sqlite.
"""

import argparse
import asyncio
import json
from pathlib import Path

import pandas as pd

from evomech.agents import CoPlayer, Observation
from evomech.games import PrisonersDilemma, PublicGoods
from evomech.llm import OllamaClient
from evomech.mechanism import Mechanism
from evomech.prompts import build_messages, net_points

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results" / "named_vs_paid" / "probe_cache.sqlite"
RULES = {
    "bonus": Mechanism(cooperation_bonus=1.5),
    "fine": Mechanism(defection_penalty=1.5),
    "contract": Mechanism(contract_strength=1.5),
}
SCHEMA = {"type": "object", "properties": {"points": {"type": "number"}}, "required": ["points"]}
OTHERS = 30


def ask(o, labels, presentation, situation):
    system, user = build_messages(o, labels, presentation=presentation)
    rules = user["content"][:user["content"].index("\n\nCurrent state:")]
    question = (f"Suppose that this round {situation}. How many points do you get in total for this round, "
                f"counting everything in the rules above?\n"
                'Reply with only a JSON object of the form {"points": <number>}.')
    return [system, {"role": "user", "content": f"{rules}\n\nQuestion:\n{question}"}]


def questions():
    out = []
    for game in (PrisonersDilemma(), PublicGoods()):
        ipd = game.name == "ipd"
        co = [CoPlayer()] * (1 if ipd else 3)
        for rule, mech in RULES.items():
            o = Observation(agent_id=0, round=1, game=game, mechanism=mech, n_agents=4, continuation=0.8,
                            history_window=3, history=[], total_payoff=0.0, reputation=0.5, co_players=co)
            for presentation in ("rules", "compiled"):
                for coop in ("A0", "A1") if ipd else ("",):
                    labels = {"C": coop, "D": "A1" if coop == "A0" else "A0"} if ipd else {}
                    if ipd:
                        cases = [(a + b, [a, b], f"you choose {labels[a]} and the other player chooses {labels[b]}")
                                 for a in "CD" for b in "CD"]
                    else:
                        cases = [(f"c{c}", [c] + [OTHERS // 3] * 3,
                                  f"you contribute {c} tokens and the other 3 players contribute {OTHERS} tokens in total")
                                 for c in (0, 10, 20)]
                    for name, actions, situation in cases:
                        out.append({"game": game.name, "rule": rule, "presentation": presentation,
                                    "coop_label": coop, "question": name, "truth": net_points(o, actions)[0],
                                    "messages": ask(o, labels, presentation, situation)})
    return out


def answer(content):
    try:
        value = json.loads(content).get("points")
    except (json.JSONDecodeError, TypeError, AttributeError):
        return None
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def correct(value, truth):
    return value is not None and abs(value - truth) <= 0.01 + 1e-9


async def probe(model, samples, client):
    async def one(q, seed):
        reply = await client.chat(model, q["messages"], SCHEMA, 1.0, seed, 30)
        value = answer(reply.content)
        row = {k: v for k, v in q.items() if k != "messages"}
        return {"model": model, **row, "seed": seed, "answer": value, "correct": correct(value, q["truth"]),
                "raw": reply.content}

    return await asyncio.gather(*(one(q, s) for q in questions() for s in range(samples)))


async def main(models, samples, out):
    out.mkdir(parents=True, exist_ok=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    for model in models:
        client = OllamaClient(cache_path=CACHE)
        try:
            df = pd.DataFrame(await probe(model, samples, client))
        finally:
            await client.aclose()
        path = out / f"probe_{model.replace(':', '-')}.csv"
        df.to_csv(path, index=False)
        print(f"{model}: {len(df)} answers, {client.requests} new requests, {df.answer.isna().sum()} unusable, "
              f"{df.correct.mean():.3f} correct -> {path}")
        print(df.groupby(["game", "presentation", "rule"]).correct.mean().unstack().round(2).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="llama3.2:3b,gemma3:4b,qwen3:4b")
    p.add_argument("--samples", type=int, default=20)
    p.add_argument("--out", type=Path, default=ROOT / "results" / "named_vs_paid")
    args = p.parse_args()
    asyncio.run(main(args.models.split(","), args.samples, args.out))
