"""Live demo: the same group of local models plays the same game twice, first
with no mechanism and then with one, printing every round as it happens.
Every decision is a fresh model call (no response cache).

    python scripts/live_demo.py
    python scripts/live_demo.py --mechanism contract
    python scripts/live_demo.py --game pgg --model gemma3:4b --mechanism penalty
"""

import argparse
import asyncio
import os
import sys
import time

import httpx

from evomech.experiment import build_agents
from evomech.games import make_game
from evomech.llm import OllamaClient
from evomech.mechanism import BASELINES
from evomech.prompts import build_messages, fmt
from evomech.simulation import run_episode

HOST = "http://127.0.0.1:11434"
COLOR = sys.stdout.isatty()
if COLOR and os.name == "nt":
    os.system("")  # turns on ANSI colours in the Windows console


def paint(text, code):
    return f"\033[{code}m{text}\033[0m" if COLOR else text


def points(x):
    return f"{fmt(x)} point" + ("" if fmt(x) == "1" else "s")


def describe(name, game):
    m = BASELINES[name]
    u = game.unit()
    ipd = game.name == "ipd"
    per_token = "" if ipd else " per token"
    scale = 1 if ipd else game.endowment
    if name == "none":
        return "no mechanism"
    if name == "penalty":
        what = "defecting" if ipd else "keeping tokens"
        return f"fine for {what}: {points(m.defection_penalty * u / scale)}{per_token}"
    if name == "bonus":
        what = "cooperating" if ipd else "contributing"
        return f"bonus for {what}: {points(m.cooperation_bonus * u / scale)}{per_token}"
    if name == "contract":
        return (f"contract: a cooperator receives {points(m.contract_strength * u / scale)}{per_token}, "
                "paid by the other player(s)")
    if name == "history":
        return "players see their co-players' last 3 choices"
    return "reputation score with payments, visible to co-players"


def show_round(game, pause):
    def show(t, groups, rows):
        by_id = {r["agent_id"]: r for r in rows}
        coop = sum(r["level"] for r in rows) / len(rows)
        if game.name == "ipd":
            parts = []
            for a, b in groups:
                cells = []
                for i in (a, b):
                    r = by_id[i]
                    act = paint("C", "32") if r["action"] == "C" else paint("D", "31")
                    cells.append(f"P{i + 1} {act} {fmt(r['payoff']):>5}")
                parts.append("  vs  ".join(cells))
            body = "   |   ".join(parts)
        else:
            gives = "  ".join(f"P{i + 1} {by_id[i]['action']:>2}" for i in sorted(by_id))
            points = "  ".join(f"{fmt(by_id[i]['payoff']):>5}" for i in sorted(by_id))
            body = f"gave {gives}    points {points}"
        print(f"  round {t:>2}   {body}    cooperation {coop:4.0%}", flush=True)
        time.sleep(pause)
    return show


class PrintFirstPrompt:
    def __init__(self, agent):
        self.agent = agent
        self.name, self.role = agent.name, agent.role

    async def act(self, obs):
        if obs.round == 1:
            labels = self.agent.labels if obs.game.name == "ipd" else {}
            print(paint(build_messages(obs, labels)[1]["content"], "2") + "\n")
        return await self.agent.act(obs)


async def play(game, mech_name, args, client):
    agents = build_agents([{"type": "llm", "model": args.model, "count": 4}], args.seed, client,
                          {"temperature": args.temperature})
    if args.show_prompt:
        agents[0] = PrintFirstPrompt(agents[0])
    print(paint(f"\n{describe(mech_name, game)}", "1"))
    ep = await run_episode(game, BASELINES[mech_name], agents, rounds=args.rounds, seed=args.seed,
                           on_round=show_round(game, args.pause))
    n = len(ep.rows)
    result = {
        "cooperation": sum(r["level"] for r in ep.rows) / n,
        "game points": sum(r["base"] for r in ep.rows) / n,
        "points after rules": sum(r["payoff"] for r in ep.rows) / n,
    }
    print(f"  -> cooperation {result['cooperation']:.0%}, "
          f"average points per player per round {fmt(result['points after rules'])}")
    return result


async def main(args):
    try:
        tags = httpx.get(f"{HOST}/api/tags", timeout=5).json()
    except httpx.HTTPError:
        sys.exit("Ollama is not running. Start it first (see README).")
    if not any(m["name"] == args.model for m in tags.get("models", [])):
        sys.exit(f"Model {args.model} is not installed. Run: ollama pull {args.model}")

    game = make_game(args.game)
    client = OllamaClient(host=HOST)
    print(f"Loading {args.model} ...", end=" ", flush=True)
    await client.chat(args.model, [{"role": "user", "content": "ready?"}], {"type": "object"}, 0.0, 0, 1)
    print("ready")

    title = "Prisoner's Dilemma (random pairs each round)" if game.name == "ipd" else "Public Goods Game (20 tokens each)"
    print(paint(f"\n{title}: 4 x {args.model}, {args.rounds} rounds", "1"))
    if game.name == "ipd":
        print("  C = cooperate, D = defect; number = points that round")

    runs = {}
    for name in ("none", args.mechanism):
        runs[name] = await play(game, name, args, client)
    await client.aclose()

    a, b = runs["none"], runs[args.mechanism]
    print(paint(f"\n{'':22}{'no mechanism':>15}{args.mechanism:>15}", "1"))
    print(f"{'cooperation':22}{a['cooperation']:>15.0%}{b['cooperation']:>15.0%}")
    print(f"{'game points / round':22}{fmt(a['game points']):>15}{fmt(b['game points']):>15}")
    print(f"{'points after rules':22}{fmt(a['points after rules']):>15}{fmt(b['points after rules']):>15}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--game", choices=["ipd", "pgg"], default="ipd")
    p.add_argument("--model", default="llama3.2:3b")
    p.add_argument("--mechanism", choices=[m for m in BASELINES if m != "none"], default="penalty")
    p.add_argument("--rounds", type=int, default=15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--pause", type=float, default=0.5, help="seconds between printed rounds")
    p.add_argument("--show-prompt", action="store_true", help="print what player 1 is told in round 1")
    asyncio.run(main(p.parse_args()))
