"""Held-out test: does the coalition beat its best member, a team with no rules and the plain models?

Five conditions on the same eval tasks, in the same order every time:
  - solo-base: every base agent alone, propose prompt with no rules and no team, one round
  - solo-tuned: the same solo prompt with the fine-tuned base models
  - team-no-rules: the base team with every rule switched off (same agents, rounds, temperature)
  - team-rules: the base team with configs/team_tuned.yaml (or --profile)
  - coalition: the full system as the CLI runs it, configs/team_models.yaml (or --coalition)
Each team plays the tasks as one repeated game per seed (reputations start from
the priors and are not saved). A task counts when the answer passes every hidden
check; the oracle counts it when any final program of the team passes. Seed 0
replays the earlier run, so its replies come from the cache.

    python scripts/team_eval.py --dry --seeds 0                 # 2 tasks
    python scripts/team_eval.py --tasks all --seeds 0,1         # 51 held-out tasks, two seeds
    python scripts/team_eval.py --conditions solo-base,coalition
    python scripts/team_eval.py --conditions solo-base,solo-tuned --out results/team/eval_gentle --tuned qwen3:4b-instruct=coalition-qwen3-4b-gentle
    python scripts/team_eval.py --legacy --n 30                 # the first three-condition eval

per_task.csv is written as runs finish, so a stopped run goes on with the same command.
"""

import argparse
import asyncio
import csv
import json
import sys
import time
from collections import defaultdict
from dataclasses import replace
from math import comb
from pathlib import Path

import numpy as np

from evomech.team.agents import INTERFACE_SYSTEM, OllamaStream, propose_messages
from evomech.team.execution import find_signature, split_reply
from evomech.team.game import call_seed, play
from evomech.team.profile import QWEN3, from_vector, load_profile
from team_build_models import parse_bases
from team_tune import CACHE, QUALITY_N, judged, load_tasks, no_rules, read_split

CONDITIONS = ("solo-base", "solo-tuned", "team-no-rules", "team-rules", "coalition")
TUNED_BASE = {"qwen2.5-coder:3b": "coalition-coder-3b", QWEN3: "coalition-qwen3-4b"}
FIELDS = ["condition", "agent", "task_id", "seed", "passed", "oracle", "wall_s", "fresh_calls", "reputation"]
# how the team cooperated in the session, empty on solo rows
BEHAVIOUR = ["useful", "invalid", "tests", "adoptions", "caught", "cost"]
FIELDS += BEHAVIOUR
# agent seeds are 1000 apart inside call_seed, so a step of 10000 keeps every call seed distinct
SEED_STEP = 10000
BOOT_N = 2000


def sign_test(wins, losses):
    """Exact two-sided sign test p value (ties dropped), the same as an exact McNemar test."""
    n = wins + losses
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n)


def paired(a, b):
    """(wins, losses) of a over b on the same tasks."""
    return sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))


def bootstrap_ci(groups, n=BOOT_N, seed=0):
    """95 percent CI of the overall mean, resampling whole groups (one group per task) with replacement."""
    sums = np.array([sum(g) for g in groups], float)
    counts = np.array([len(g) for g in groups], float)
    idx = np.random.default_rng(seed).integers(0, len(groups), (n, len(groups)))
    lo, hi = np.percentile(sums[idx].sum(1) / counts[idx].sum(1), [2.5, 97.5])
    return float(lo), float(hi)


def by_task(pairs):
    groups = defaultdict(list)
    for task, value in pairs:
        groups[task].append(value)
    return list(groups.values())


def solo_messages(agent, task, signature, name, max_tests):
    messages = propose_messages(agent, task, signature, name, [], max_tests)
    return [{"role": "system", "content": INTERFACE_SYSTEM}, *messages[1:]]


async def solo(task, profile, client, seed):
    signature, name = find_signature(task)

    async def one(agent):
        text = await client.chat(agent.model, solo_messages(agent.name, task, signature, name, profile.max_tests),
                                 profile.temperature, call_seed(agent, seed, 1), profile.max_tokens)
        return split_reply(text.split("</think>")[-1], name)[0]
    return await asyncio.gather(*(one(a) for a in profile.agents))


async def team(task, profile, client, rep, seed, quality_n):
    out = await play(task["prompt"], profile, client, rep[0], seed=seed)
    rep[0] = {**rep[0], **out.reputation_after}
    finals = {p for p in out.rounds[-1]["programs"] if p}
    answer, *finals = await asyncio.gather(*(judged(p, task, quality_n) for p in [out.team_answer["code"], *finals]))
    return answer, any(finals), behaviour(out)


def behaviour(out):
    return {"useful": sum(out.useful), "invalid": sum(out.invalid), "tests": len(out.tests),
            "adoptions": len(out.adoptions), "caught": sum(int(a["caught"]) for a in out.audits),
            "cost": float(out.cost)}


async def evaluate(tasks, tuned, client, quality_n, start):
    plain = from_vector(no_rules(tuned), tuned)
    names = [a.name for a in tuned.agents]
    reps = {"no_rules": [{}], "tuned": [{}]}
    rows = []
    for k, task in enumerate(tasks):
        programs = await solo(task["prompt"], tuned, client, k)
        row = {"task_id": task["task_id"]}
        passed = await asyncio.gather(*(judged(p, task, quality_n) for p in programs))
        row.update({f"solo_{n}": int(ok) for n, ok in zip(names, passed)})
        for cond, profile in (("no_rules", plain), ("tuned", tuned)):
            answer, oracle, _ = await team(task, profile, client, reps[cond], k, quality_n)
            row[f"team_{cond}"], row[f"team_{cond}_oracle"] = int(answer), int(oracle)
        rows.append(row)
        solos = " ".join(f"{n}{row[f'solo_{n}']}" for n in names)
        print(f"{k + 1}/{len(tasks)} {task['task_id']:<14} solo {solos}  no-rules {row['team_no_rules']} "
              f"(oracle {row['team_no_rules_oracle']})  tuned {row['team_tuned']} "
              f"(oracle {row['team_tuned_oracle']})  {time.time() - start:.0f} s", flush=True)
    return rows


def summary(rows, names):
    share = {c: float(np.mean([r[c] for r in rows])) for c in rows[0] if c != "task_id"}
    best = max(names, key=lambda n: (share[f"solo_{n}"], -names.index(n)))
    table = [{"condition": f"solo {n}", "pass_share": share[f"solo_{n}"]} for n in names]
    table += [{"condition": f"team-{c.replace('_', '-')}", "pass_share": share[f"team_{c}"],
               "oracle_share": share[f"team_{c}_oracle"]} for c in ("no_rules", "tuned")]
    tuned = [r["team_tuned"] for r in rows]
    for label, other in ((f"best solo ({best})", f"solo_{best}"), ("team-no-rules", "team_no_rules")):
        wins, losses = paired(tuned, [r[other] for r in rows])
        table.append({"condition": f"team-tuned vs {label}", "wins": wins, "losses": losses,
                      "sign_p": sign_test(wins, losses)})
    return table


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def markdown(table, n):
    lines = [f"| condition ({n} tasks) | pass share | oracle |", "|---|---|---|"]
    lines += [f"| {r['condition']} | {r['pass_share']:.2f} | "
              f"{'' if 'oracle_share' not in r else format(r['oracle_share'], '.2f')} |"
              for r in table if "pass_share" in r]
    lines += ["", "| comparison | wins | losses | sign test p |", "|---|---|---|---|"]
    lines += [f"| {r['condition']} | {r['wins']} | {r['losses']} | {r['sign_p']:.3f} |" for r in table if "wins" in r]
    return "\n".join(lines)


def profiles(rules, coalition):
    tuned = [replace(a, model=TUNED_BASE.get(a.model, a.model)) for a in rules.agents]
    return {"solo-base": rules, "solo-tuned": replace(rules, agents=tuned),
            "team-no-rules": from_vector(no_rules(rules), rules), "team-rules": rules, "coalition": coalition}


def runnable(chosen, pulled):
    """The conditions whose models are all in ollama list; the others are skipped with a message."""
    keep = {}
    for name, profile in chosen.items():
        missing = sorted({a.model for a in profile.agents} - set(pulled))
        if missing:
            print(f"skipping {name}: {', '.join(missing)} not in ollama list", flush=True)
        else:
            keep[name] = profile
    return keep


def read_rows(path):
    if not path.exists():
        return []
    with open(path, newline="") as f:
        # files from before the behaviour columns read them as empty
        return [{**dict.fromkeys(FIELDS, ""), **r} for r in csv.DictReader(f)]


def row_key(r):
    return r["condition"], r["agent"], r["task_id"], str(r["seed"])


def append_rows(path, rows):
    mode = "a"
    if path.exists():
        with open(path, newline="") as f:
            header = next(csv.reader(f), [])
        if header != FIELDS:
            # an older file gets the new header, so appended rows line up with it
            rows, mode = read_rows(path) + list(rows), "w"
    new = mode == "w" or not path.exists()
    with open(path, mode, newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


async def run_final(tasks, conds, seeds, client, quality_n, path):
    """Play every condition on every task once per seed; rows already in `path` are skipped."""
    done = {row_key(r): r for r in read_rows(path)}
    start = time.time()
    for seed in seeds:
        for cond, profile in conds.items():
            rep = [{}]
            for k, task in enumerate(tasks):
                tid, s = task["task_id"], k + SEED_STEP * seed
                fresh, t0 = client.requests, time.perf_counter()
                if cond.startswith("solo"):
                    todo = [a for a in profile.agents if (cond, a.name, tid, str(seed)) not in done]
                    if not todo:
                        continue
                    programs = await solo(task["prompt"], replace(profile, agents=todo), client, s)
                    passed = await asyncio.gather(*(judged(p, task, quality_n) for p in programs))
                    rows = [{"agent": a.name, "passed": int(ok), "oracle": ""} for a, ok in zip(todo, passed)]
                else:
                    old = done.get((cond, "", tid, str(seed)))
                    if old:
                        # the repeated game goes on from the reputations saved with the row
                        rep[0] = json.loads(old["reputation"])
                        continue
                    answer, oracle, acts = await team(task, profile, client, rep, s, quality_n)
                    rows = [{"agent": "", "passed": int(answer), "oracle": int(oracle),
                             "reputation": json.dumps(rep[0]), **acts}]
                common = {"condition": cond, "task_id": tid, "seed": seed,
                          "wall_s": round(time.perf_counter() - t0, 1), "fresh_calls": client.requests - fresh}
                rows = [{**common, **r} for r in rows]
                append_rows(path, rows)
                done.update((row_key(r), r) for r in rows)
                marks = " ".join(f"{r['agent'] or 'team'}{r['passed']}" for r in rows)
                print(f"seed {seed} {cond:<13} {k + 1}/{len(tasks)} {tid:<14} {marks}  "
                      f"{common['wall_s']:.0f} s  total {time.time() - start:.0f} s", flush=True)


def final_summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["condition"], r["agent"]].append(r)
    table = []
    for (cond, agent), rs in sorted(groups.items(), key=lambda g: (CONDITIONS.index(g[0][0]), g[0][1])):
        lo, hi = bootstrap_ci(by_task((r["task_id"], int(r["passed"])) for r in rs))
        # cached replays take no model time, so the wall time is the mean over runs that called Ollama
        walls = [float(r["wall_s"]) for r in rs if int(r["fresh_calls"]) > 0]
        table.append({"condition": cond, "agent": agent, "runs": len(rs),
                      "pass_share": float(np.mean([int(r["passed"]) for r in rs])), "ci_low": lo, "ci_high": hi,
                      "oracle_share": "" if agent else float(np.mean([int(r["oracle"]) for r in rs])),
                      "mean_wall_s": float(np.mean(walls)) if walls else ""})
    return table


def reading(a, b, wins, losses, diff, lo, hi, p):
    if wins == losses == 0:
        return f"{a} and {b} pass and fail exactly the same runs, so there is nothing to test."
    verb = "passes more runs than" if diff > 0 else "passes fewer runs than" if diff < 0 else "passes as many runs as"
    sure = "a real difference at the 5 percent level" if p < 0.05 else "this could be chance"
    return (f"{a} {verb} {b} ({wins} won, {losses} lost, {diff:+.2f} pass share, CI {lo:+.2f} to {hi:+.2f}); "
            f"{sure} (p = {p:.3f}).")


def compare(a, b, pairs):
    """pairs: (task_id, a passed, b passed) matched by task and seed."""
    wins, losses = paired([x for _, x, _ in pairs], [y for _, _, y in pairs])
    diff = float(np.mean([x - y for _, x, y in pairs]))
    lo, hi = bootstrap_ci(by_task((t, x - y) for t, x, y in pairs))
    p = sign_test(wins, losses)
    return {"comparison": f"{a} vs {b}", "pairs": len(pairs), "wins": wins, "losses": losses, "p": p,
            "diff": diff, "ci_low": lo, "ci_high": hi, "reading": reading(a, b, wins, losses, diff, lo, hi, p)}


def comparisons(rows, models):
    """`models` maps each base agent to its base model, for the best solo agent and the per family pairs."""
    idx = {row_key(r): int(r["passed"]) for r in rows}

    def matched(a, b):
        return [(task, x, idx[(*b, task, seed)]) for (cond, agent, task, seed), x in idx.items()
                if (cond, agent) == a and (*b, task, seed) in idx]

    def share(agent):
        return np.mean([x for (c, a, _, _), x in idx.items() if (c, a) == ("solo-base", agent)])

    tests = []
    solos = [a for a in models if any(k[:2] == ("solo-base", a) for k in idx)]
    if solos:
        best = max(solos, key=lambda a: (share(a), -solos.index(a)))
        tests.append(("coalition", f"best solo-base ({best})", matched(("coalition", ""), ("solo-base", best))))
    tests.append(("coalition", "team-rules", matched(("coalition", ""), ("team-rules", ""))))
    tests.append(("team-rules", "team-no-rules", matched(("team-rules", ""), ("team-no-rules", ""))))
    for model in dict.fromkeys(models.values()):
        pairs = [p for a, m in models.items() if m == model for p in matched(("solo-tuned", a), ("solo-base", a))]
        tests.append((f"solo-tuned {TUNED_BASE.get(model, model)}", f"solo-base {model}", pairs))
    return [compare(a, b, pairs) for a, b, pairs in tests if pairs]


def final_markdown(table, comps, n_tasks, n_seeds):
    def opt(v, f=".2f"):
        return "" if v == "" else format(v, f)
    lines = [f"| condition ({n_tasks} tasks x {n_seeds} seeds) | runs | pass share | 95% CI | oracle | wall s/task |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {r['condition']} {r['agent']} | {r['runs']} | {r['pass_share']:.2f} | "
              f"{r['ci_low']:.2f} to {r['ci_high']:.2f} | {opt(r['oracle_share'])} | {opt(r['mean_wall_s'], '.0f')} |"
              for r in table]
    lines += ["", "| comparison | pairs | wins | losses | p | diff | 95% CI |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {c['comparison']} | {c['pairs']} | {c['wins']} | {c['losses']} | {c['p']:.3f} | "
              f"{c['diff']:+.2f} | {c['ci_low']:+.2f} to {c['ci_high']:+.2f} |" for c in comps]
    lines += [""] + [f"- {c['reading']}" for c in comps]
    return "\n".join(lines)


async def main(args):
    rules, coalition = load_profile(args.profile), load_profile(args.coalition)
    tasks = load_tasks()
    ids = read_split(list(tasks))["eval"]
    ids = ids[:2] if args.dry else ids if args.tasks == "all" else ids[:int(args.tasks)]
    seeds = [int(s) for s in args.seeds.split(",")]
    path = args.out / "per_task.csv"
    client = OllamaStream(rules.host, num_ctx=rules.num_ctx, cache_path=CACHE)
    try:
        if await client.ping() is None:
            sys.exit("Ollama is not answering. Start it with scripts/start_ollama.ps1")
        chosen = {c: p for c, p in profiles(rules, coalition).items() if c in args.conditions}
        conds = runnable(chosen, await client.models())
        args.out.mkdir(parents=True, exist_ok=True)
        print(f"rules {args.profile}, coalition {args.coalition}, {len(ids)} held-out tasks, seeds {seeds}, "
              f"conditions {', '.join(conds) or 'none'}, quality inputs {args.quality_n}", flush=True)
        await run_final([tasks[i] for i in ids], conds, seeds, client, args.quality_n, path)
    finally:
        await client.aclose()
    rows = [r for r in read_rows(path) if r["condition"] in conds and r["task_id"] in ids and int(r["seed"]) in seeds]
    table, comps = final_summary(rows), comparisons(rows, {a.name: a.model for a in rules.agents})
    write_csv(args.out / "summary.csv", table)
    write_csv(args.out / "comparisons.csv", comps)
    print("\n" + final_markdown(table, comps, len(ids), len(seeds)))
    print(f"\nsaved per_task.csv, summary.csv and comparisons.csv in {args.out}")


async def main_legacy(args):
    tuned = load_profile(args.profile)
    tasks = load_tasks()
    ids = read_split(list(tasks))["eval"][:2 if args.dry else args.n]
    client = OllamaStream(tuned.host, num_ctx=tuned.num_ctx, cache_path=CACHE)
    try:
        if await client.ping() is None:
            sys.exit("Ollama is not answering. Start it with scripts/start_ollama.ps1")
        print(f"profile {args.profile}, {len(ids)} held-out tasks, quality inputs {args.quality_n}", flush=True)
        rows = await evaluate([tasks[i] for i in ids], tuned, client, args.quality_n, time.time())
    finally:
        await client.aclose()
    table = summary(rows, [a.name for a in tuned.agents])
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "per_task.csv", rows)
    write_csv(args.out / "summary.csv", table)
    print("\n" + markdown(table, len(rows)))
    print(f"\nsaved per_task.csv and summary.csv in {args.out}")


def set_tuned(text):
    """--tuned 'base=model,...' swaps in other fine-tuned models for solo-tuned and its comparisons."""
    TUNED_BASE.update(parse_bases(text))


def conditions_arg(text):
    names = [c.strip() for c in text.split(",") if c.strip()]
    unknown = [c for c in names if c not in CONDITIONS]
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown conditions {unknown}, pick from {', '.join(CONDITIONS)}")
    return names


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", default="all", help="'all' held-out tasks or the first N")
    p.add_argument("--seeds", default="0,1", help="comma separated seeds, seed 0 replays the earlier run")
    p.add_argument("--conditions", type=conditions_arg, default=list(CONDITIONS),
                   help=f"comma separated, from {', '.join(CONDITIONS)}")
    p.add_argument("--profile", default=None, help="team-rules profile (default configs/team_tuned.yaml)")
    p.add_argument("--coalition", default="configs/team_models.yaml", help="coalition profile")
    p.add_argument("--tuned", default="", help="base=fine-tuned model pairs for solo-tuned, e.g. "
                   "qwen3:4b-instruct=coalition-qwen3-4b-gentle")
    p.add_argument("--quality-n", type=int, default=QUALITY_N, help="quality inputs per hidden check")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--dry", action="store_true", help="smoke test on 2 tasks")
    p.add_argument("--legacy", action="store_true", help="the first eval: solo, team-no-rules, team-tuned")
    p.add_argument("--n", type=int, default=30, help="held-out tasks to play with --legacy")
    a = p.parse_args()
    if a.tuned and a.out is None:
        p.error("--tuned needs its own --out, or the old solo-tuned rows in per_task.csv are reused")
    set_tuned(a.tuned)
    if a.profile is None:
        a.profile = "configs/team_tuned.yaml" if Path("configs/team_tuned.yaml").exists() else "configs/team.yaml"
    if a.legacy:
        a.out = a.out or Path("results/team/eval_dry" if a.dry else "results/team/eval")
        asyncio.run(main_legacy(a))
    else:
        a.out = a.out or Path("results/team/eval_final_dry" if a.dry else "results/team/eval_final")
        asyncio.run(main(a))
