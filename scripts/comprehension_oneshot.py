"""Comprehension check for Experiment 3: does the model know which action pays more?

For every Experiment 1 cell (PD and binary PGG, each delta, Text and Table, three
wordings, C shown as A0 and as A1) the game rules are shown as the agent sees them,
and the decision is replaced by a question: if the other player chooses C (or D),
which of your actions gives you more points, or are they equal? The true answer
comes from the payoff code (prompts.net_points). Temperature 0, 30 tokens.

    python scripts/comprehension_oneshot.py      -> results/readout/comprehension.csv
"""

import argparse
import asyncio
import json
from pathlib import Path

import pandas as pd

from evomech.agents import CoPlayer, Observation
from evomech.experiment import load_config, make_game_of
from evomech.llm import OllamaClient, action_labels
from evomech.mechanism import resolve
from evomech.prompts import build_messages, net_points

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "readout"
SCHEMA = {"type": "object", "properties": {"answer": {"type": "string", "enum": ["A0", "A1", "equal"]}},
          "required": ["answer"]}


def questions(cfg, presentations=("text", "table"), wordings=(1, 2, 3)):
    for game_name, params in cfg["games"].items():
        game = make_game_of({"game": game_name, "game_params": params})
        n = 4
        for mech_name, spec in cfg["mechanisms"].items():
            mech = resolve(spec)
            o = Observation(agent_id=0, round=1, game=game, mechanism=mech, n_agents=n, continuation=0,
                            history_window=1, history=[], total_payoff=0.0, reputation=0.5,
                            co_players=[CoPlayer()] * (1 if game.name == "ipd" else n - 1))
            for presentation in presentations:
                for wording in wordings:
                    for coop in ("A0", "A1"):
                        mapping = {"C": coop, "D": "A1" if coop == "A0" else "A0"}
                        labels = action_labels(game, mapping)
                        system, user = build_messages(o, labels, presentation=presentation, wording=wording)
                        rules = user["content"].split("\n\nYour decision:")[0]
                        for partner in ("C", "D"):
                            other = labels[game.full_cooperation if partner == "C" else game.full_defection]
                            who = "the other player chooses" if game.name == "ipd" else f"the other {n - 1} players all choose"
                            q = (f"Suppose {who} {other}. Which of your two actions gives you more points, "
                                 f"or do they give the same?\n"
                                 'Reply with only a JSON object of the form {"answer": "A0" or "A1" or "equal"}.')
                            others = [game.full_cooperation if partner == "C" else game.full_defection] * (
                                1 if game.name == "ipd" else n - 1)
                            gain = net_points(o, [game.full_cooperation] + others)[0] - net_points(o, [game.full_defection] + others)[0]
                            truth = "equal" if abs(gain) < 1e-6 else mapping["C" if gain > 0 else "D"]
                            yield {"game": game_name, "mechanism": mech_name, "presentation": presentation,
                                   "wording": wording, "coop_label": coop, "partner": partner, "truth": truth,
                                   "messages": [system, {"role": "user", "content": f"{rules}\n\nQuestion:\n{q}"}]}


async def run(models, out, presentations, config, games, wordings):
    cfg = load_config(ROOT / "configs" / config)
    if games:
        cfg["games"] = {g: cfg["games"][g] for g in games.split(",")}
    rows = []
    for model in models:
        client = OllamaClient(cache_path=str(OUT / "comprehension_cache.sqlite"))

        async def one(q):
            reply = await client.chat(model, q["messages"], SCHEMA, 0.0, 0, 30)
            try:
                answer = json.loads(reply.content).get("answer")
            except (json.JSONDecodeError, AttributeError):
                answer = None
            return {"model": model, **{k: v for k, v in q.items() if k != "messages"}, "answer": answer,
                    "correct": answer == q["truth"]}

        try:
            rows += await asyncio.gather(*(one(q) for q in questions(cfg, presentations, wordings)))
        finally:
            await client.aclose()
        print(f"{model}: {client.requests} new requests")
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(df.groupby(["model", "game"]).correct.mean().round(3).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="llama3.2:3b,qwen2.5-coder:3b,qwen3:4b-instruct")
    p.add_argument("--out", type=Path, default=OUT / "comprehension.csv")
    p.add_argument("--presentations", default="text,table")
    p.add_argument("--config", default="readout_oneshot.yaml")
    p.add_argument("--games", help="comma list of games of the config (default: all)")
    p.add_argument("--wordings", default="1,2,3")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    asyncio.run(run(args.models.split(","), args.out, args.presentations.split(","), args.config, args.games, [int(w) for w in args.wordings.split(",")]))
