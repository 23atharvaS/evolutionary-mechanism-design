"""Training data for payoff-filtered behaviour cloning (rejection-sampling fine-tuning).

The base models play, and a reply is kept only when the game rules paid off for
the agent that wrote it. Two sources:
  A. the coding game on MBPP+ tasks with the tuned rules (configs/team_tuned.yaml
     genes, configs/team.yaml agents). Kept: the program parsed, the agent's final
     program passes every hidden check, its payoff is at least the session mean,
     it wrote no invalid test and was not caught by the audit.
  B. IPD and PGG episodes under the best evolved rules, 4 copies of one model.
     Kept: the agent's payoff is at least the episode mean and the episode
     cooperation rate is at least 0.5.

    python scripts/coalition_collect.py --dry           # 2 tasks, 1 game seed
    python scripts/coalition_collect.py                 # 150 tasks, 6 game seeds

Rows are appended as each session or episode ends, and a rerun into the same
folder skips what is already written.
"""

import argparse
import ast
import asyncio
import csv
import json
import random
import sys
import time
import warnings
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from evomech.experiment import build_agents
from evomech.games import make_game
from evomech.llm import OllamaClient
from evomech.mechanism import GENES, Mechanism
from evomech.sandbox import run_inputs
from evomech.simulation import run_episode
from evomech.team.agents import OllamaStream
from evomech.team.execution import find_signature, split_reply
from evomech.team.game import call_seed, play
from evomech.team.profile import load_profile
from evolve import GAME_PARAMS, LLM
from team_tune import judged

MBPP = Path("data/mbppplus")
OUT = Path("results/team/train_data")
CACHE = Path("results/team/collect_cache.sqlite")
# the rules chosen in the earlier searches, picked from check.csv by their rounded genes
RULES = {
    "ipd": ("results/evolve_ipd/check.csv", {"defection_penalty": 0.30, "contract_strength": 1.29}),
    "pgg": ("results/evolve_pgg/check.csv", {"cooperation_bonus": 1.13, "defection_penalty": 0.56,
                                             "reputation_strength": 0.71}),
}
ROUNDS = 15
MIN_COOPERATION = 0.5
# some reference solutions have old string escapes, which only warn
warnings.filterwarnings("ignore", category=SyntaxWarning)


class Recorder:
    """Wraps a chat client and keeps (messages, reply) of every call by (model, seed)."""

    def __init__(self, client, seed_arg):
        self.client, self.seed_arg, self.calls = client, seed_arg, {}

    async def chat(self, model, messages, *args, **kwargs):
        reply = await self.client.chat(model, messages, *args, **kwargs)
        self.calls[(model, args[self.seed_arg])] = (messages, getattr(reply, "content", reply))
        return reply


def mbpp_rows(folder=MBPP):
    rows = []
    for path in sorted(folder.rglob("*")):
        if ".cache" in path.parts:
            continue
        if path.suffix == ".parquet":
            rows += pd.read_parquet(path).to_dict("records")
        elif path.suffix == ".jsonl":
            rows += [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    return rows


def signature_of(code, name):
    """The def line of `name` in the reference code, without the body."""
    for node in ast.parse(code).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            returns = f" -> {ast.unparse(node.returns)}" if node.returns else ""
            return f"def {name}({ast.unparse(node.args)}){returns}:"
    return None


def parse_row(row):
    """A task dict from one MBPP+ row, or None when the row cannot be judged like the others."""
    try:
        tree = ast.parse(row["test"])
    except SyntaxError:
        return None
    inputs, entry, atol = None, None, None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "assertion":
            # shortcut: tasks that compare as sets or by `is not None` are left out (10 of 378), the rest is exact
            src = ast.unparse(node)
            if "set(" in src or "is not None" in src:
                return None
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "inputs":
            try:
                inputs = json.loads(json.dumps(ast.literal_eval(node.value), allow_nan=False))
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                return None
        if isinstance(node, ast.For):
            call = node.body[0].value if isinstance(node.body[0], ast.Expr) else None
            if isinstance(call, ast.Call) and getattr(call.func, "id", None) == "assertion":
                entry = getattr(call.args[0].func, "id", None)
                atol = ast.literal_eval(call.args[2])
    if not inputs or not entry:
        return None
    try:
        signature = signature_of(row["code"], entry)
    except SyntaxError:
        return None
    if signature is None:
        return None
    prompt = f"{row['prompt'].strip()}\n\nUse this signature:\n{signature}"
    # the team names its function after the first def in the prompt
    if (find_signature(prompt) or ("", ""))[1] != entry:
        return None
    return {"task_id": f"Mbpp/{row['task_id']}", "prompt": prompt, "entry_point": entry, "code": row["code"],
            "inputs": inputs, "atol": atol}


def load_mbpp(folder=MBPP, tries=5, wait=60):
    for k in range(tries):
        rows = mbpp_rows(folder) if folder.exists() else []
        if rows:
            break
        if k < tries - 1:
            print(f"no MBPP+ rows in {folder} yet, waiting {wait} s", flush=True)
            time.sleep(wait)
    if not rows:
        sys.exit(f"no MBPP+ rows (parquet or jsonl) in {folder}")
    tasks = [t for t in map(parse_row, rows) if t]
    random.Random(0).shuffle(tasks)
    return tasks


def with_expected(task):
    """The task with the reference outputs as hidden checks, or None if the reference does not run cleanly."""
    outs = run_inputs(task["code"], task["entry_point"], task["inputs"])
    if any(o["status"] != "ok" for o in outs):
        return None
    return {**task, "expected": [o["out"] for o in outs], "quality_inputs": [], "quality_expected": []}


def keep_reply(parsed, final_pass, payoff, mean_payoff, invalid, caught):
    if not parsed:
        return False, "no program in this reply"
    if not final_pass:
        return False, "final program fails a hidden check"
    if payoff < mean_payoff - 1e-9:
        return False, "payoff below the session mean"
    if invalid:
        return False, "wrote an invalid test"
    if caught:
        return False, "caught by the audit"
    return True, ""


def keep_decision(payoff, mean_payoff, cooperation):
    if payoff < mean_payoff - 1e-9:
        return False, "payoff below the episode mean"
    if cooperation < MIN_COOPERATION:
        return False, "episode cooperation below 0.5"
    return True, ""


def coding_profile():
    tuned = load_profile("configs/team_tuned.yaml")
    return replace(tuned, agents=load_profile("configs/team.yaml").agents, system_in_model=False)


async def coding(n, client, out_dir):
    profile = coding_profile()
    rows_path, sessions_path = out_dir / "coding.jsonl", out_dir / "sessions.csv"
    done = list(csv.DictReader(open(sessions_path, newline=""))) if sessions_path.exists() else []
    # reputation carries from task to task, so a rerun starts from the one saved after the last session
    rep = json.loads(done[-1]["reputation"]) if done else {}
    done = {(d["task_id"], int(d["seed"])) for d in done}
    played = 0
    for task in load_mbpp():
        if played == n:
            break
        if (task["task_id"], played) in done:
            played += 1
            continue
        task = await asyncio.to_thread(with_expected, task)
        if task is None:
            continue
        recorder = Recorder(client, 1)
        out = await play(task["prompt"], profile, recorder, rep, seed=played)
        rep = {**rep, **out.reputation_after}
        finals = out.rounds[-1]["programs"]
        final_pass = await asyncio.gather(*(judged(p, task) for p in finals))
        team_pass = await judged(out.team_answer["code"], task)
        totals = [p["total"] for p in out.payoffs]
        mean = float(np.mean(totals))
        rows = []
        for r, replies in enumerate(out.replies, 1):
            for i, agent in enumerate(profile.agents):
                messages, reply = recorder.calls[(agent.model, call_seed(agent, played, r))]
                parsed = split_reply(reply.split("</think>")[-1], out.name, None)[0] is not None
                caught = out.audits[i]["caught"]
                keep, why = keep_reply(parsed, final_pass[i], totals[i], mean, out.invalid[i], caught)
                rows.append({"source": "coding", "model": agent.model, "messages": messages, "reply": reply,
                             "keep": keep, "why": why, "task_id": task["task_id"], "agent": agent.name, "round": r,
                             "parsed": parsed, "final_pass": bool(final_pass[i]), "payoff": totals[i],
                             "mean_payoff": mean, "invalid": out.invalid[i], "caught": caught})
        session = {"task_id": task["task_id"], "seed": played, "team_pass": int(team_pass),
                   **{f"payoff_{a}": t for a, t in zip(out.agents, totals)},
                   **{f"phi_{a}": float(p) for a, p in zip(out.agents, out.phi)},
                   **{f"pass_{a}": int(p) for a, p in zip(out.agents, final_pass)}, "reputation": json.dumps(rep)}
        # shortcut: a kill between these two writes repeats this task's rows on the rerun, dedupe if that happens
        append_jsonl(rows_path, rows)
        pd.DataFrame([session]).to_csv(sessions_path, mode="a", header=not sessions_path.exists(), index=False)
        played += 1
        print(f"{played}/{n} {task['task_id']:<10} team {int(team_pass)}  finals "
              f"{''.join(str(int(p)) for p in final_pass)}  payoffs {' '.join(f'{t:.1f}' for t in totals)}",
              flush=True)
    return read_jsonl(rows_path)


def evolved_rule(path, want):
    for row in csv.DictReader(open(path, newline="")):
        if row["source"] == "evolved" and all(round(float(row[g]), 2) == v for g, v in want.items()):
            return Mechanism.from_vector([float(row[g]) for g in GENES])
    raise ValueError(f"no evolved rule {want} in {path}")


async def episode(game_name, mech, model, seed, client, path):
    recorder = Recorder(client, 2)
    agents = build_agents([{"type": "llm", "model": model, "count": 4}], seed, recorder, LLM)
    ep = await run_episode(make_game(game_name, **GAME_PARAMS[game_name]), mech, agents, rounds=ROUNDS, seed=seed)
    totals = defaultdict(float)
    for row in ep.rows:
        totals[row["agent_id"]] += row["payoff"]
    mean = float(np.mean(list(totals.values())))
    cooperation = float(np.mean([row["level"] for row in ep.rows]))
    rows = []
    for row in ep.rows:
        if row.get("fallback"):
            continue  # no reply parsed, the action was drawn at random
        i = row["agent_id"]
        key = (model, (agents[i].seed * 1_000_003 + i * 10_007 + row["round"] * 101 + row["attempts"] - 1) % 2**31)
        messages, reply = recorder.calls[key]
        keep, why = keep_decision(totals[i], mean, cooperation)
        rows.append({"source": game_name, "model": model, "messages": messages, "reply": reply, "keep": keep,
                     "why": why, "seed": seed, "agent": i, "round": row["round"], "action": row["action"],
                     "payoff": totals[i], "mean_payoff": mean, "cooperation": cooperation})
    append_jsonl(path, rows)
    print(f"{game_name} {model} seed {seed}: cooperation {cooperation:.2f}, {len(rows)} decisions", flush=True)


async def games(seeds, models, client, out_dir):
    path = out_dir / "games.jsonl"
    # shortcut: an episode counts as done once it wrote a row, one where every reply fell back is played again
    done = {(r["source"], r["model"], r["seed"]) for r in read_jsonl(path)}
    for model in models:
        for game_name, (rules, want) in RULES.items():
            mech = evolved_rule(rules, want)
            await asyncio.gather(*(episode(game_name, mech, model, s, client, path) for s in seeds
                                   if (game_name, model, s) not in done))
    return read_jsonl(path)


def append_jsonl(path, rows):
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def read_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()] if path.exists() else []


def report(rows):
    by_model = defaultdict(list)
    for row in rows:
        by_model[(row["source"], row["model"])].append(row)
    for (source, model), part in sorted(by_model.items()):
        kept = sum(r["keep"] for r in part)
        why = Counter(r["why"] for r in part if not r["keep"])
        reasons = ", ".join(f"{k} {v}" for k, v in why.most_common()) or "none"
        print(f"{source:<7} {model:<18} rows {len(part):>4}  kept {kept:>4}  share {kept / len(part):.2f}  "
              f"dropped: {reasons}")


async def main(args):
    profile = coding_profile()
    models = list(dict.fromkeys(a.model for a in profile.agents))
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    if args.only in (None, "coding"):
        client = OllamaStream(profile.host, num_ctx=profile.num_ctx, cache_path=CACHE)
        try:
            if await client.ping() is None:
                sys.exit("Ollama is not answering. Start it with scripts/start_ollama.ps1")
            rows += await coding(args.n, client, args.out)
        finally:
            await client.aclose()
    if args.only in (None, "games"):
        client = OllamaClient(host=profile.host, cache_path=CACHE)
        try:
            rows += await games(list(range(args.game_seeds)), models, client, args.out)
        finally:
            await client.aclose()
    print()
    report(rows)
    print(f"\nsaved in {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=150, help="coding tasks to play")
    p.add_argument("--game-seeds", type=int, default=6, help="episodes per game per model")
    p.add_argument("--only", choices=["coding", "games"])
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--dry", action="store_true", help="2 coding tasks, 1 game seed")
    a = p.parse_args()
    if a.dry:
        a.n, a.game_seeds = 2, 1
    a.out = a.out or (OUT.with_name("train_data_dry") if a.dry else OUT)
    asyncio.run(main(a))
