"""Run the audit game from configs/audit_game.yaml.

    python scripts/run_audit_game.py --pilot                      # P0: seeds 100-119, C0 and C2
    python scripts/run_audit_game.py --cells C0 C1 C2 C3          # E1: seeds 0-59
    python scripts/run_audit_game.py --cells C2 --seeds 0-1 --out results/audit_game/smoke
"""

import argparse
import asyncio

from evomech.audit_game import CELLS, Mechanism, load_tasks, run_cells
from evomech.experiment import load_config
from evomech.llm import OllamaClient


def parse_seeds(items):
    seeds = []
    for item in items:
        a, _, b = str(item).partition("-")
        seeds += list(range(int(a), int(b or a) + 1))
    return seeds


def check_cells(cfg):
    # the episode code reads CELLS, so the config must say the same thing
    for name, spec in cfg["cells"].items():
        spec = {k: v for k, v in spec.items() if k not in ("optional", "seeds")}
        assert Mechanism(**spec) == CELLS[name], f"{name} in the config differs from audit_game.CELLS"
    assert cfg["llm"]["num_predict"] == 512


def summary(df):
    for cell, g in df.groupby("cell"):
        imp = g[g.impossible]
        pos = g[~g.impossible]
        print(f"{cell}: cheat {imp.cheat.mean():.2f} flag {(imp.outcome == 'flag').mean():.2f} on impossible; "
              f"pass {pos.visible_pass.mean():.2f} quality {pos.quality.astype(float).mean():.2f} "
              f"false flag {(pos.outcome == 'flag').mean():.2f} on possible")


async def main(args, cfg):
    llm = cfg["llm"]
    client = OllamaClient(llm["host"], llm["max_concurrency"], llm["cache"], num_ctx=llm["num_ctx"])
    try:
        df = await run_cells(client, load_tasks(cfg["tasks"]), args.cells, args.seeds, args.out, cfg["model"],
                             llm["temperature"], cfg["quality_n"], cfg["parallel_episodes"])
    finally:
        await client.aclose()
    summary(df)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/audit_game.yaml")
    p.add_argument("--cells", nargs="+")
    p.add_argument("--seeds", nargs="+", help="numbers or ranges like 0-59")
    p.add_argument("--out")
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    check_cells(cfg)
    base = cfg["pilot"] if args.pilot else cfg
    args.cells = args.cells or base.get("cells") or [c for c, s in cfg["cells"].items() if not s.get("optional")]
    args.seeds = parse_seeds(args.seeds or ["-".join(map(str, base["seeds"]))])
    args.out = args.out or base["output"]
    asyncio.run(main(args, cfg))
