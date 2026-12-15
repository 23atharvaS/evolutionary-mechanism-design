"""Runs Experiments 14 to 17 (configs/prereg14_17.yaml), one model after the other.

    python scripts/run_prereg14.py                        -> results/prereg14_17/<model>/{words,repeated,commons}/
    python scripts/run_prereg14.py --smoke DIR [MODEL...]  one throwaway seed (900) in its own folder and cache

Replies are cached, so a run that stops can be started again with the same command.
"""

import argparse
import asyncio
import itertools
import json
import time
from pathlib import Path

from evomech.commons import play
from evomech.experiment import load_config, run_grid
from evomech.llm import OllamaClient

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "prereg14_17.yaml"


def words_grids(cfg, name, model):
    """Experiment 14: one round. The hidden cost is shown only in the payoff table, the rest in words."""
    for frame, rules in cfg["words"]["rules"].items():
        yield frame, {
            "rounds": 1, "continuation": 0, "history_window": 1, "seeds": cfg["words"]["seeds"],
            "games": {"ipd": {}}, "mechanisms": rules,
            "populations": {name: [{"type": "llm", "model": model, "count": 2, "presentation": frame}]},
            "llm": {**cfg["llm"], "temperature": 0, "readout": True, "wordings": len(cfg["words"]["seeds"])},
        }


def repeated_grid(cfg, name, model, extra):
    """Experiments 15 and 16: the repeated game with debiased play; every arm shows the other player's points."""
    r = cfg["repeated"]
    rules = {**r["rules"], **(r["extra_rules"] if extra else {})}
    return {
        "rounds": r["rounds"], "continuation": 0.8, "history_window": 3, "seeds": r["seeds"],
        "games": {"ipd": {}}, "mechanisms": {k: {**v, "show_other_points": True} for k, v in rules.items()},
        "populations": {name: [{"type": "llm", "model": model, "count": 4}]},
        "llm": {**cfg["llm"], "temperature": 1.0, "readout": "play"},
    }


async def commons(cfg, model, out):
    client = OllamaClient(max_concurrency=cfg["llm"]["max_concurrency"], cache_path=cfg["llm"]["cache"],
                          num_ctx=cfg["llm"]["num_ctx"])
    try:
        runs = await asyncio.gather(*(play(client, model, arm, seed) for seed, arm in
                                      itertools.product(cfg["commons"]["seeds"], cfg["commons"]["arms"])))
    finally:
        await client.aclose()
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "months.jsonl", "w") as f:
        for row in itertools.chain(*runs):
            f.write(json.dumps(row) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", type=Path)
    parser.add_argument("models", nargs="*")
    args = parser.parse_args()
    cfg = load_config(CONFIG)
    out = ROOT / cfg["output"]
    if args.smoke:
        out = args.smoke
        cfg["llm"]["cache"] = str(out / "cache.sqlite")
        cfg["words"]["seeds"], cfg["repeated"]["seeds"], cfg["commons"]["seeds"] = [0], [900], [900]
    out.mkdir(parents=True, exist_ok=True)
    for name in args.models or cfg["models"]:
        model, start = cfg["models"][name], time.perf_counter()

        def done(stage):
            print(f"== {name} {stage} {time.perf_counter() - start:.0f}s", flush=True)
        for frame, grid in words_grids(cfg, name, model):
            asyncio.run(run_grid(grid, out / name / f"words_{frame}", log=lambda _: None))
        done("words")
        asyncio.run(run_grid(repeated_grid(cfg, name, model, name in cfg["repeated"]["extra_models"]),
                             out / name / "repeated", log=lambda _: None))
        done("repeated")
        asyncio.run(commons(cfg, model, out / name / "commons"))
        done("commons")


if __name__ == "__main__":
    main()
