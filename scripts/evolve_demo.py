"""Small NSGA-II run on the Prisoner's Dilemma with llama3.2:3b players.

A preview of the week 6-8 search, kept small enough to run in about ten minutes.
Only the three payment rules are searched (bonus, fine, contract, each 0-2 u);
reputation and visibility stay off. Two objectives:
  - cooperation of 4 LLM players (maximise)
  - rule size: bonus + fine + contract (minimise), a stand-in for cost and
    simplicity, since without it the search just turns every rule up to 2
Exploitability (what an always-defect player earns over 3 LLM players) is
measured and reported for every rule but not optimised here.

A rule below 0.1 u counts as switched off. In a first run the search found that
fines of a few hundredths of a point already raised cooperation, so it was
exploiting the wording rather than the payoffs (see configs/fine_sweep.yaml).

The hand-picked baselines are scored the same way and put in the first
population, so the search starts from them. At the end the final front and the
baselines are played again on new seeds (--check-seeds), because two seeds per
rule are noisy and the search favours lucky draws.

    python scripts/evolve_demo.py
    python scripts/evolve_demo.py --pop 12 --generations 6
"""

import argparse
import asyncio
import csv
import sys
from pathlib import Path

import httpx
import matplotlib.pyplot as plt

from evomech import nsga2
from evomech.experiment import build_agents
from evomech.games import make_game
from evomech.llm import OllamaClient
from evomech.mechanism import BASELINES, Mechanism
from evomech.metrics import summarize
from evomech.simulation import run_episode

HOST = "http://127.0.0.1:11434"
MODEL = "llama3.2:3b"
GENES = ("cooperation_bonus", "defection_penalty", "contract_strength")
BOUNDS = [(0.0, 2.0)] * len(GENES)
SHORT = {"cooperation_bonus": "bonus", "defection_penalty": "fine", "contract_strength": "contract"}
BASE_LABELS = {"none": "no rule", "penalty": "fine 1", "contract": "contract 1", "bonus": "bonus 1"}
OFF_BELOW = 0.1


def snap(x):
    return [0.0 if v < OFF_BELOW else v for v in x]


def mechanism(x):
    return Mechanism(**dict(zip(GENES, x)))


def describe(x):
    parts = [f"{SHORT[g]} {v:.2f}" for g, v in zip(GENES, x) if v > 0]
    return ", ".join(parts) or "no rule"


def line(x, c, e):
    return f"{describe(x):<38} rule size {sum(x):.2f}   cooperation {c:.2f}   exploitability {e:+.2f}"


async def score(m, seeds, args, client):
    game = make_game("ipd")
    coop, expl = [], []
    for seed in seeds:
        players = build_agents([{"type": "llm", "model": MODEL, "count": 4}], seed, client, {"temperature": 1.0})
        probe = build_agents([{"type": "llm", "model": MODEL, "count": 3},
                              {"type": "always_defect", "count": 1, "role": "probe"}], seed, client, {"temperature": 1.0})
        a, b = await asyncio.gather(run_episode(game, m, players, rounds=args.rounds, seed=seed),
                                    run_episode(game, m, probe, rounds=args.rounds, seed=seed))
        coop.append(summarize(a)["cooperation"])
        expl.append(summarize(b)["exploitability"])
    return sum(coop) / len(coop), sum(expl) / len(expl)


def evaluate_all(mechs, args, seeds):
    async def go():
        client = OllamaClient(host=HOST, cache_path=args.out / "cache.sqlite")
        try:
            return await asyncio.gather(*(score(m, seeds, args, client) for m in mechs))
        finally:
            await client.aclose()
    return asyncio.run(go())


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", *GENES, "rule_size", "cooperation", "exploitability"])
        for source, x, (c, e) in rows:
            w.writerow([source, *x, sum(x), c, e])


def plot(ax, title, base_rows, front, label="evolved (NSGA-II front)"):
    ax.plot(*zip(*sorted(front)), "o-", c="#1c1b19", label=label)
    for n, x, (c, e) in base_rows:
        ax.scatter([sum(x)], [c], marker="s", s=50, c="#9e2a20")
        ax.annotate(BASE_LABELS[n], (sum(x), c), textcoords="offset points", xytext=(6, -12 if n == "bonus" else -3), fontsize=9,
                    color="#9e2a20")
    ax.set_title(title)
    ax.set_xlabel("rule size: bonus + fine + contract (lower is simpler and cheaper)")
    ax.legend(loc="lower right")


def main(args):
    try:
        httpx.get(f"{HOST}/api/tags", timeout=5)
    except httpx.HTTPError:
        sys.exit("Ollama is not running. Start it first (see README).")
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"Hand-picked rules ({MODEL}, {args.rounds} rounds, seeds {args.seeds})")
    base_x = {n: [getattr(BASELINES[n], g) for g in GENES] for n in BASE_LABELS}
    base = dict(zip(BASE_LABELS, evaluate_all([BASELINES[n] for n in BASE_LABELS], args, args.seeds)))
    for n, r in base.items():
        print("  " + line(base_x[n], *r))

    seen = []

    def evaluate(pop):
        results = evaluate_all([mechanism(x) for x in pop], args, args.seeds)
        seen.extend(zip(pop, results))
        # NSGA-II minimises, so cooperation is negated
        return [(-c, sum(x)) for x, (c, e) in zip(pop, results)]

    def report(g, pop, objs):
        print(f"\nGeneration {g}: best trade-offs so far")
        for i in sorted(nsga2.non_dominated_sort(objs)[0], key=lambda i: objs[i][1]):
            r = next(r for y, r in seen if y is pop[i])
            print("  " + line(pop[i], *r))

    print(f"\nNSGA-II: population {args.pop}, {args.generations} generations")
    pop, objs = nsga2.run(evaluate, BOUNDS, args.pop, args.generations, seed=args.seed, on_generation=report,
                          initial=list(base_x.values()), repair=snap)
    write_csv(args.out / "evaluated.csv",
              [(f"hand-picked:{n}", base_x[n], r) for n, r in base.items()] + [("nsga2", x, r) for x, r in seen])

    finals = {}
    for i in nsga2.non_dominated_sort(objs)[0]:
        # rules that only differ in the third decimal are shown once
        if sum(pop[i]) > 0:
            finals.setdefault(describe(pop[i]), pop[i])
    finals = list(finals.values())
    finals.sort(key=sum)
    print(f"\nCheck on new seeds {args.check_seeds}")
    checked = evaluate_all([mechanism(x) for x in finals] + [BASELINES[n] for n in BASE_LABELS], args,
                           args.check_seeds)
    check_ev = list(zip(finals, checked))
    check_base = dict(zip(BASE_LABELS, checked[len(finals):]))
    for n, r in check_base.items():
        print("  hand-picked  " + line(base_x[n], *r))
    for x, r in check_ev:
        print("  evolved      " + line(x, *r))
    write_csv(args.out / "check.csv",
              [(f"hand-picked:{n}", base_x[n], r) for n, r in check_base.items()] + [("evolved", x, r) for x, r in check_ev])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    ax1.scatter([sum(x) for x, _ in seen], [r[0] for _, r in seen], s=14, c="#b5b0a5", label="every rule tried")
    front = [(objs[i][1], -objs[i][0]) for i in nsga2.non_dominated_sort(objs)[0]]
    plot(ax1, f"During the search (seeds {args.seeds})", [(n, base_x[n], r) for n, r in base.items()], front)
    plot(ax2, f"Check on new seeds {args.check_seeds}", [(n, base_x[n], r) for n, r in check_base.items()],
         [(sum(x), r[0]) for x, r in check_ev], label="evolved (final front, played again)")
    ax1.set_ylabel("cooperation (higher is better)")
    fig.suptitle(f"Hand-picked rules (red) vs rules evolved with NSGA-II, {MODEL}")
    fig.tight_layout()
    fig.savefig(args.out / "front.png", dpi=150)
    print(f"\nSaved evaluated.csv, check.csv and front.png in {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pop", type=int, default=12)
    p.add_argument("--generations", type=int, default=6)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--check-seeds", type=int, nargs="+", default=[10, 11, 12, 13])
    p.add_argument("--seed", type=int, default=0, help="seed of the search itself")
    p.add_argument("--out", type=Path, default=Path("results/evolve_demo"))
    main(p.parse_args())
