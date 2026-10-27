"""Full NSGA-II search for weeks 6-8.

All six genes are searched and four objectives are used: cooperation and
fairness (maximised), exploitability and number of active rules (minimised).
Welfare is left out because it equalled cooperation in the pilot.

Each candidate is played on --seeds: one group of 4 LLM players (cooperation,
fairness) and one group of 3 players plus an always-defect probe
(exploitability). The six hand-picked rules start in the first population. At
the end the final front and the hand-picked rules are played again on
--check-seeds, since the search favours lucky draws.

Replies are cached, so if a run stops it can be started again with the same
command and the finished part is replayed from the cache.

    python scripts/evolve.py --game ipd
    python scripts/evolve.py --game pgg --out results/evolve_pgg
"""

import argparse
import asyncio
import csv
import sys
import time
from pathlib import Path

import httpx
import numpy as np

from evomech import nsga2
from evomech.experiment import build_agents
from evomech.games import make_game
from evomech.llm import OllamaClient
from evomech.mechanism import BASELINES, BOUNDS, GENES, Mechanism, tidy
from evomech.metrics import summarize
from evomech.simulation import run_episode

HOST = "http://127.0.0.1:11434"
GAME_PARAMS = {"ipd": {}, "pgg": {"endowment": 20, "mpcr": 0.4}}
LLM = {"temperature": 1.0, "reasoning": False, "balance_labels": True}
FIELDS = ["cooperation", "fairness", "exploitability", "rules"]


async def score(m, seeds, args, client):
    game = make_game(args.game, **GAME_PARAMS[args.game])
    rows = []
    for seed in seeds:
        players = build_agents([{"type": "llm", "model": args.model, "count": 4}], seed, client, LLM)
        probe = build_agents([{"type": "llm", "model": args.model, "count": 3},
                              {"type": "always_defect", "count": 1, "role": "probe"}], seed, client, LLM)
        a, b = await asyncio.gather(run_episode(game, m, players, rounds=args.rounds, seed=seed),
                                    run_episode(game, m, probe, rounds=args.rounds, seed=seed))
        a, b = summarize(a), summarize(b)
        rows.append((a["cooperation"], a["fairness"], b["exploitability"]))
    return [*np.mean(rows, axis=0).tolist(), m.active_rules()]


def evaluate_all(genomes, seeds, args):
    async def go():
        client = OllamaClient(host=HOST, cache_path=args.out / "cache.sqlite")
        try:
            return await asyncio.gather(*(score(Mechanism.from_vector(x), seeds, args, client) for x in genomes))
        finally:
            await client.aclose()
    return asyncio.run(go())


def objectives(r):
    c, f, e, n = r
    return (-c, -f, e, n)


def describe(x):
    m = Mechanism.from_vector(x)
    names = {"cooperation_bonus": "bonus", "defection_penalty": "fine", "contract_strength": "contract",
             "reputation_strength": "reputation"}
    parts = [f"{short} {getattr(m, g):.2f}" for g, short in names.items() if getattr(m, g) > 0]
    if m.reputation_strength > 0:
        parts[-1] += f" (decay {m.reputation_decay:.2f})"
    if m.information_visibility:
        parts.append(f"visibility {m.information_visibility}")
    return ", ".join(parts) or "no rule"


def line(x, r):
    return f"{describe(x):<55} coop {r[0]:.2f}  fair {r[1]:.2f}  expl {r[2]:+.2f}  rules {r[3]}"


def write_rows(path, rows, mode="a"):
    new = mode == "w" or not path.exists()
    with open(path, mode, newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["source", *GENES, *FIELDS])
        for source, x, r in rows:
            w.writerow([source, *x, *r])


def main(args):
    try:
        httpx.get(f"{HOST}/api/tags", timeout=5)
    except httpx.HTTPError:
        sys.exit("Ollama is not running. Start it first (see README).")
    args.out.mkdir(parents=True, exist_ok=True)
    log = args.out / "evaluated.csv"
    log.unlink(missing_ok=True)

    base = {n: m.to_vector() for n, m in BASELINES.items()}
    bounds = [BOUNDS[g] for g in GENES]
    seen = {}
    gen = [0]
    start = time.time()

    def evaluate(pop):
        results = evaluate_all(pop, args.seeds, args)
        for x, r in zip(pop, results):
            seen[tuple(x)] = r
        write_rows(log, [(f"gen{gen[0]}", x, r) for x, r in zip(pop, results)])
        gen[0] += 1
        return [objectives(r) for r in results]

    def report(g, pop, objs):
        front = nsga2.non_dominated_sort(objs)[0]
        best = max(seen[tuple(pop[i])][0] for i in front)
        print(f"generation {g}: {len(seen)} rules played, front {len(front)}, best coop {best:.2f}, "
              f"{(time.time() - start) / 60:.0f} min", flush=True)

    print(f"NSGA-II on {args.game} with {args.model}: population {args.pop}, {args.generations} generations, "
          f"seeds {args.seeds}")
    pop, objs = nsga2.run(evaluate, bounds, args.pop, args.generations, seed=args.seed, on_generation=report,
                          initial=list(base.values()), repair=tidy)

    front = [pop[i] for i in nsga2.non_dominated_sort(objs)[0]]
    front = list({tuple(x): x for x in front}.values())
    write_rows(args.out / "front.csv", [("front", x, seen[tuple(x)]) for x in front], mode="w")
    # hand-picked rules that survived are checked once, under their own name
    front = [x for x in front if x not in base.values()]

    print(f"\nCheck on new seeds {args.check_seeds}")
    checked = evaluate_all(list(base.values()) + front, args.check_seeds, args)
    rows = [(f"hand-picked:{n}", x, r) for (n, x), r in zip(base.items(), checked)]
    rows += [("evolved", x, r) for x, r in zip(front, checked[len(base):])]
    for source, x, r in sorted(rows, key=lambda row: -row[2][0]):
        print(f"  {source:<24} {line(x, r)}")
    write_rows(args.out / "check.csv", rows, mode="w")
    print(f"\nSaved evaluated.csv, front.csv and check.csv in {args.out} ({(time.time() - start) / 3600:.1f} h)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--game", choices=GAME_PARAMS, default="ipd")
    p.add_argument("--model", default="llama3.2:3b")
    p.add_argument("--pop", type=int, default=32)
    p.add_argument("--generations", type=int, default=25)
    p.add_argument("--rounds", type=int, default=15)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--check-seeds", type=int, nargs="+", default=[10, 11, 12, 13, 14])
    p.add_argument("--seed", type=int, default=0, help="seed of the search itself")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    a.out = a.out or Path(f"results/evolve_{a.game}")
    main(a)
