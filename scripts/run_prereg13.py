"""Plays the runs of Experiment 13 one after the other (configs/readout_prereg13.yaml).

    python scripts/run_prereg13.py                              -> results/prereg13/<model>_<arm>/
    python scripts/run_prereg13.py --smoke results/scratch/p13   one throwaway seed (900), its own folder and cache

Replies are cached, so a run that stops can be started again with the same command.
"""

import argparse
import asyncio
from pathlib import Path

from evomech.experiment import load_config, run_grid
from evomech.mechanism import SWITCHES

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "readout_prereg13.yaml"
PAYOFFS = {"reward": 2, "temptation": 3, "sucker": 0, "punishment": 1}


def grids(cfg):
    """(folder name, run_grid config) for every run in the config."""
    for run in cfg["runs"]:
        k, model = run["scale"], cfg["models"][run["model"]]
        rules = {n: cfg["rules"][n] for n in run["rules"]}
        if run.get("same_points"):
            rules = {n: {g: v / k if g in SWITCHES else v for g, v in r.items()} for n, r in rules.items()}
        first, last = model["seeds"]
        yield f"{run['model']}_{run['arm']}", {
            **{key: cfg[key] for key in ("rounds", "continuation", "history_window", "parallel_episodes")},
            "seeds": list(range(first, last + 1)),
            "games": {f"ipd_k{k}": {"game": "ipd", **{name: v * k for name, v in PAYOFFS.items()}}},
            "mechanisms": rules,
            "populations": {run["model"]: [{"type": "llm", "model": model["model"], "count": 4}]},
            "llm": {**cfg["llm"], "readout": run["readout"]},
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", type=Path)
    args = parser.parse_args()
    cfg = load_config(CONFIG)
    out = ROOT / cfg["output"]
    if args.smoke:
        out = args.smoke
        out.mkdir(parents=True, exist_ok=True)
        cfg["llm"]["cache"] = str(out / "cache.sqlite")
        for model in cfg["models"].values():
            model["seeds"] = [900, 900]
    for name, grid in grids(cfg):
        print(f"== {name}", flush=True)
        asyncio.run(run_grid(grid, out / name, log=lambda line: print(line, flush=True)))


if __name__ == "__main__":
    main()
