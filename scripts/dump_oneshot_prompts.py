"""Write example prompts of Experiments 1 and 2 to results/oneshot/prompts_example.txt.

Prompts come from the real run path (build_agents + run_episode) with a stand-in
model and the first population of each config. Experiment 1: every cell at seed 0
(wording 1) for the agent that sees C as A0, the C = A1 prompt of one cell, and
seeds 1 and 2 (wordings 2 and 3) of three cells. Experiment 2: seeds 0-2 of the
one-shot configs and the first prompt of the repeated configs.

    python scripts/dump_oneshot_prompts.py
"""

import asyncio
from pathlib import Path

from dump_prompts import Stand, render
from evomech.experiment import build_agents, episode_grid, load_config
from evomech.games import make_game
from evomech.mechanism import resolve
from evomech.simulation import run_episode

ROOT = Path(__file__).resolve().parents[1]
REWORDED = ("no_fine", "delta_0", "delta_+0.25")


async def prompts(cfg, job):
    stand = Stand()
    game = make_game(job["game"], **job["game_params"])
    agents = build_agents(job["population_spec"], job["seed"], stand, cfg["llm"])
    await run_episode(game, resolve(job["mechanism_spec"]), agents, rounds=cfg["rounds"],
                      continuation=cfg["continuation"], seed=job["seed"], history_window=cfg["history_window"])
    return [(a, m) for a, m in zip(agents, stand.sent)]


def main():
    blocks = []
    for name in ("oneshot_pd", "oneshot_pgg", "pairs_pd_oneshot", "pairs_pgg_oneshot", "pairs_pd_repeated",
                 "pairs_pgg_repeated"):
        cfg = load_config(ROOT / "configs" / f"{name}.yaml")
        first = next(iter(cfg["populations"])).split("_")[0]
        for job in episode_grid(cfg):
            pairs = name.startswith("pairs")
            if not job["population"].startswith(first) or job["seed"] > 2:
                continue
            if job["seed"] > 0 and not (pairs or job["mechanism"] in REWORDED) or "repeated" in name and job["seed"]:
                continue
            sent = asyncio.run(prompts(cfg, job))
            if cfg["continuation"] == 0:
                for _, messages in sent:
                    text = render(messages).lower()
                    assert "round" not in text and "probability" not in text, text
            show = sent[:1]
            if job["mechanism"] == "delta_+0.25" and job["seed"] == 0:
                show += [s for s in sent if s[0].labels["C"] == "A1"][:1]
            for agent, messages in show:
                blocks.append(f"===== {name} | {job['mechanism']} | {job['population']} | seed {job['seed']} | "
                              f"wording {agent.wording} | C = {agent.labels['C']} =====\n" + render(messages))
    out = ROOT / "results" / "oneshot" / "prompts_example.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n\n\n".join(blocks) + "\n", encoding="utf-8")
    print(f"{len(blocks)} prompts saved to {out}")


if __name__ == "__main__":
    main()
