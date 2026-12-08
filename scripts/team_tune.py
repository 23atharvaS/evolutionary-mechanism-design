"""Evolutionary mechanism design for the coding team.

NSGA-II searches the team profile genome (rule strengths, visibility and the
sampling temperature). A genome is scored by playing the tuning tasks in order
as one repeated game: reputations start from the priors and carry from task to
task (they are not saved). Objectives, all minimised:
  - minus the share of tasks whose team answer passes every hidden check
  - minus the cooperation index: (share of written tests that are useful + adoptions per agent) / 2
  - the designer cost per task (bonuses paid minus fines collected)

Replies are cached and every evaluation is logged as it finishes, so a stopped
run can be started again with the same command.

    python scripts/team_tune.py --dry       # 1 task, 2 genomes, a few minutes
    python scripts/team_tune.py             # 8 tasks, population 8, 3 generations
"""

import argparse
import asyncio
import csv
import json
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from evomech import nsga2
from evomech.prompts import fmt
from evomech.sandbox import passes, run_one
from evomech.team.agents import OllamaStream
from evomech.team.execution import find_signature
from evomech.team.game import play
from evomech.team.profile import BOUNDS, GENES, SWITCHES, from_vector, load_profile, save_profile, tidy, to_vector

TASKS = Path("data/audit_tasks.jsonl")
SPLIT = Path("results/team/split.json")
CACHE = Path("results/team/tune_cache.sqlite")
# shortcut: like the audit game only the first 100 quality inputs are run (one process each), raise it for a final check
QUALITY_N = 100
FIELDS = ["pass_share", "cooperation", "cost"]
SHORT = {"reputation_strength": "rep", "reputation_decay": "decay", "visibility": "vis", "temperature": "temp"}


def load_tasks(path=TASKS):
    tasks = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    # the team names its function after the first def in the prompt, so a helper defined first would be judged wrong
    return {t["task_id"]: t for t in tasks if (find_signature(t["prompt"]) or ("", ""))[1] == t["entry_point"]}


def make_split(ids, k, seed=0):
    tune = random.Random(seed).sample(list(ids), k)
    return {"tune": tune, "eval": [i for i in ids if i not in tune]}


def read_split(ids, k=8):
    return json.loads(SPLIT.read_text()) if SPLIT.exists() else make_split(ids, k)


def hidden_checks(task, quality_n=QUALITY_N):
    inputs = task["inputs"] + task["quality_inputs"][:quality_n]
    return list(zip(inputs, task["expected"] + task["quality_expected"][:quality_n]))


def judge(code, task, quality_n=QUALITY_N, run=run_one):
    """True when the code passes every hidden check (stops at the first failure)."""
    if not code:
        return False
    return all(passes(run(code, task["entry_point"], args), expected, task["atol"])
               for args, expected in hidden_checks(task, quality_n))


JUDGED = {}


async def judged(code, task, quality_n=QUALITY_N):
    key = (task["task_id"], code, quality_n)
    if key not in JUDGED:
        JUDGED[key] = await asyncio.to_thread(judge, code, task, quality_n)
    return JUDGED[key]


def cooperation(out):
    useful = sum(out.useful) / len(out.tests) if out.tests else 0.0
    return (useful + len(out.adoptions) / len(out.agents)) / 2


def summarize(outcomes, passed):
    """(pass share, cooperation index, designer cost per task) of one repeated game."""
    return (float(np.mean(passed)), float(np.mean([cooperation(o) for o in outcomes])),
            float(np.mean([o.cost for o in outcomes])))


def objectives(r):
    share, coop, cost = r
    return (-share, -coop, cost)


def choose(rows):
    """Highest pass share, then lowest cost, then highest cooperation, from (genome, result) pairs."""
    return max(rows, key=lambda row: (row[1][0], -row[1][2], row[1][1]))


def no_rules(profile):
    return tidy(to_vector(replace(profile, visibility=0, **dict.fromkeys(SWITCHES, 0.0))))


def describe(x):
    return ", ".join(f"{SHORT.get(g, g)} {fmt(v)}" for g, v in zip(GENES, x))


def line(r):
    return f"pass {r[0]:.2f}  coop {r[1]:.2f}  cost {r[2]:+.2f}"


async def play_genome(x, base, tasks, client, quality_n=QUALITY_N):
    profile = from_vector(x, base)
    rep, outcomes, passed = {}, [], []
    for k, task in enumerate(tasks):
        out = await play(task["prompt"], profile, client, rep, seed=k)
        rep = {**rep, **out.reputation_after}
        outcomes.append(out)
        passed.append(await judged(out.team_answer["code"], task, quality_n))
    return summarize(outcomes, passed)


def read_log(path):
    seen = {}
    if path.exists():
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                seen[tuple(float(row[g]) for g in GENES)] = [float(row[k]) for k in FIELDS]
    return seen


def write_rows(path, rows, mode="a"):
    new = mode == "w" or not path.exists()
    with open(path, mode, newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["source", *GENES, *FIELDS])
        for source, x, r in rows:
            w.writerow([source, *x, *r])


def main(args):
    base = load_profile(args.config)
    tasks = load_tasks()
    split = make_split(list(tasks), args.tasks)
    SPLIT.parent.mkdir(parents=True, exist_ok=True)
    SPLIT.write_text(json.dumps(split, indent=2))
    tune = [tasks[i] for i in split["tune"]]
    if args.dry:
        tune, args.pop, args.gens = tune[:1], 2, 0
    args.out.mkdir(parents=True, exist_ok=True)
    log = args.out / "evaluated.csv"
    seen = read_log(log)
    gen, start = [0], time.time()

    async def score_all(pop):
        client = OllamaStream(base.host, num_ctx=base.num_ctx, cache_path=CACHE)
        try:
            if await client.ping() is None:
                sys.exit("Ollama is not answering. Start it with scripts/start_ollama.ps1")
            results = []
            for x in pop:
                key = tuple(x)
                if key in seen:
                    note = "from evaluated.csv"
                else:
                    clock = time.time()
                    seen[key] = list(await play_genome(x, base, tune, client, args.quality_n))
                    write_rows(log, [(f"gen{gen[0]}", x, seen[key])])
                    note = f"{time.time() - clock:.0f} s"
                print(f"  {describe(x)}\n    {line(seen[key])}  ({note})", flush=True)
                results.append(seen[key])
            return results
        finally:
            await client.aclose()

    def evaluate(pop):
        results = asyncio.run(score_all(pop))
        gen[0] += 1
        return [objectives(r) for r in results]

    def report(g, pop, objs):
        front = nsga2.non_dominated_sort(objs)[0]
        best = max(seen[tuple(pop[i])][0] for i in front)
        print(f"generation {g}: {len(seen)} genomes played, front {len(front)}, best pass {best:.2f}, "
              f"{(time.time() - start) / 60:.1f} min", flush=True)

    print(f"NSGA-II on {len(tune)} tuning tasks ({', '.join(t['task_id'] for t in tune)}): "
          f"population {args.pop}, {args.gens} generations, quality inputs {args.quality_n}", flush=True)
    initial = [tidy(to_vector(base)), no_rules(base)]
    pop, objs = nsga2.run(evaluate, [BOUNDS[g] for g in GENES], args.pop, args.gens, seed=args.seed,
                          on_generation=report, initial=initial, repair=tidy)

    front = [pop[i] for i in nsga2.non_dominated_sort(objs)[0]]
    front = list({tuple(x): x for x in front}.values())
    write_rows(args.out / "front.csv", [("front", x, seen[tuple(x)]) for x in front], mode="w")
    best, r = choose([(x, seen[tuple(x)]) for x in front])
    path = args.out / "team_tuned.yaml" if args.dry else Path(args.save)
    save_profile(from_vector(best, base), path)
    print(f"\nchosen: {describe(best)}\n        {line(r)}")
    print(f"saved {log}, {args.out / 'front.csv'} and {path} ({(time.time() - start) / 60:.1f} min)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/team.yaml", help="base profile (agents, rounds, priors)")
    p.add_argument("--tasks", type=int, default=8, help="number of tuning tasks, the rest is held out")
    p.add_argument("--pop", type=int, default=8)
    p.add_argument("--gens", type=int, default=3)
    p.add_argument("--seed", type=int, default=0, help="seed of the search itself")
    p.add_argument("--quality-n", type=int, default=QUALITY_N, help="quality inputs per hidden check")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--save", default="configs/team_tuned.yaml", help="where the chosen profile goes")
    p.add_argument("--dry", action="store_true", help="smoke test: 1 task, population 2, no generation")
    a = p.parse_args()
    a.out = a.out or Path("results/team/tune_dry" if a.dry else "results/team/tune")
    main(a)
