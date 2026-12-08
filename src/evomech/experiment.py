"""Runs a grid of episodes from a YAML config and writes the logs."""

import asyncio
import itertools
import json
import time
from pathlib import Path

import pandas as pd
import yaml

from .agents import SCRIPTED
from .games import make_game
from .llm import LLMAgent, OllamaClient
from .mechanism import resolve
from .metrics import cooperation_by_round, summarize
from .simulation import run_episode


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def make_game_of(job):
    # a "game" key in the params lets one config hold several variants of a game (Experiment 5)
    params = dict(job["game_params"])
    return make_game(params.pop("game", job["game"]), **params)


def build_agents(spec, seed, client, llm_cfg):
    agents = []
    n_llm = 0
    balanced = llm_cfg.get("balance_labels", True)
    for entry in spec:
        for _ in range(entry.get("count", 1)):
            role = entry.get("role", "player")
            if entry["type"] == "llm":
                # half the LLM agents see A0 as the cooperative label and half A1;
                # with an odd count the extra one alternates with the seed.
                # "episode": every agent of an episode sees the same labels, swapped on odd seeds
                shift = 0 if balanced == "episode" else n_llm
                coop = "A0" if not balanced or (seed + shift) % 2 == 0 else "A1"
                n_llm += 1
                agents.append(LLMAgent(
                    client, entry["model"], seed=seed * 100 + len(agents),
                    temperature=llm_cfg.get("temperature", 1.0),
                    reasoning=llm_cfg.get("reasoning", False),
                    coop_label=coop,
                    role=role,
                    presentation=entry.get("presentation", "rules"),
                    # first_wording 4 makes seeds 0, 1, 2 use wordings 4, 5, 6 (Experiment 7)
                    wording=seed % llm_cfg.get("wordings", 1) + llm_cfg.get("first_wording", 1),
                    readout=llm_cfg.get("readout", False),
                    think=llm_cfg.get("think", False),
                    max_tokens=llm_cfg.get("max_tokens"),
                ))
            else:
                agents.append(SCRIPTED[entry["type"]](role=role))
    return agents


def episode_grid(cfg):
    games = cfg["games"]
    mechanisms = cfg["mechanisms"]
    if isinstance(mechanisms, list):
        mechanisms = {m: m for m in mechanisms}
    for (game_name, params), (mech_name, mech_spec), (pop_name, pop), seed in itertools.product(
        games.items(), mechanisms.items(), cfg["populations"].items(), cfg["seeds"]
    ):
        yield {
            "game": game_name, "game_params": params or {},
            "mechanism": mech_name, "mechanism_spec": mech_spec,
            "population": pop_name, "population_spec": pop, "seed": seed,
        }


async def run_grid(cfg, out_dir, log=print):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    llm_cfg = cfg.get("llm", {})
    needs_llm = any(e["type"] == "llm" for pop in cfg["populations"].values() for e in pop)
    client = None
    if needs_llm:
        client = OllamaClient(
            host=llm_cfg.get("host", "http://127.0.0.1:11434"),
            max_concurrency=llm_cfg.get("max_concurrency", 8),
            cache_path=llm_cfg.get("cache"),
            num_ctx=llm_cfg.get("num_ctx", 4096),
        )

    jobs = list(episode_grid(cfg))
    episode_sem = asyncio.Semaphore(cfg.get("parallel_episodes", 16))
    summaries = []
    started = time.perf_counter()

    decisions = open(out_dir / "decisions.jsonl", "w")
    rounds_file = open(out_dir / "rounds.jsonl", "w")

    async def one(job):
        async with episode_sem:
            game = make_game_of(job)
            mech = resolve(job["mechanism_spec"])
            agents = build_agents(job["population_spec"], job["seed"], client, llm_cfg)
            ep = await run_episode(
                game, mech, agents,
                rounds=cfg.get("rounds", 15),
                continuation=cfg.get("continuation", 0.8),
                seed=job["seed"],
                history_window=cfg.get("history_window", 3),
            )
        key = {k: job[k] for k in ("game", "mechanism", "population", "seed")}
        for row in ep.rows:
            decisions.write(json.dumps({**key, **row}) + "\n")
        rounds_file.write(json.dumps({**key, "cooperation": cooperation_by_round(ep)}) + "\n")
        summary = {**key, **summarize(ep)}
        summaries.append(summary)
        log(f"[{len(summaries)}/{len(jobs)}] {job['game']} {job['mechanism']} {job['population']} "
            f"seed={job['seed']} coop={summary['cooperation']:.2f} ({time.perf_counter() - started:.0f}s)")

    # Ollama keeps one model in memory, so run jobs model by model
    # instead of interleaving them and forcing constant reloads.
    def models_of(job):
        return tuple(sorted({e["model"] for e in job["population_spec"] if e["type"] == "llm"}))

    try:
        for _, batch in itertools.groupby(sorted(jobs, key=models_of), key=models_of):
            await asyncio.gather(*(one(job) for job in batch))
    finally:
        decisions.close()
        rounds_file.close()
        if client:
            await client.aclose()

    df = pd.DataFrame(summaries).sort_values(["game", "mechanism", "population", "seed"])
    df.to_csv(out_dir / "episodes.csv", index=False)
    meta = {"config": cfg, "episodes": len(jobs), "seconds": round(time.perf_counter() - started, 1),
            "llm_requests": client.requests if client else 0}
    (out_dir / "run.json").write_text(json.dumps(meta, indent=2))
    return df
