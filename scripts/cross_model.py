"""Cross-model check: are the rules evolved with Llama also good for Gemma and Qwen?

For each game, four rules from the full search (no rule, best hand-picked,
best evolved at the same or lower cost, best evolved) are played by each model
on the same 5 new runs used to recheck the search. Llama's games replay from
the search cache.

    python scripts/cross_model.py      -> results/cross_model/results.csv, docs/figures/progress_5_cross_model.png
"""

import argparse
import asyncio
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from evolve import score
from evomech.llm import OllamaClient
from evomech.mechanism import GENES, Mechanism
from progress_figures import GAMES, GROUPS, STYLE, pick

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "cross_model"
FIG = ROOT / "docs" / "figures" / "progress_5_cross_model.png"
MODELS = {"llama3.2:3b": "Llama 3.2 3B", "gemma3:4b": "Gemma 3 4B", "qwen3:4b": "Qwen3 4B"}
SEEDS = [10, 11, 12, 13, 14]


async def play(game, model, rules):
    args = argparse.Namespace(game=game, model=model, rounds=15)
    client = OllamaClient(cache_path=ROOT / "results" / f"evolve_{game}" / "cache.sqlite")
    try:
        return await asyncio.gather(*(score(Mechanism.from_vector([r[g] for g in GENES]), SEEDS, args, client)
                                      for r in rules))
    finally:
        await client.aclose()


def run():
    rows = []
    for model, mname in MODELS.items():
        for game in GAMES:
            rules = pick(game)
            for label, r, (c, f, e, n) in zip(GROUPS, rules, asyncio.run(play(game, model, rules))):
                rows.append(dict(model=mname, game=game, rule=label.replace("\n", " "), cooperation=c,
                                 fairness=f, exploitability=e, rules=n))
                print(f"{mname:<13} {game}  {rows[-1]['rule']:<28} coop {c:.2f}  gain {e:+.2f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)


def plot():
    df = pd.read_csv(OUT / "results.csv")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    width = 0.2
    for col, game in enumerate(GAMES):
        for row, (field, ylabel) in enumerate([("cooperation", "cooperation (5 new runs)"),
                                               ("exploitability", "selfish agent's gain (u per round)")]):
            ax = axes[row][col]
            for k, (label, st) in enumerate(zip(GROUPS, STYLE)):
                sub = df[(df.game == game) & (df.rule == label.replace("\n", " "))].set_index("model")
                vals = [sub.loc[m, field] for m in MODELS.values()]
                ax.bar([i + (k - 1.5) * width for i in range(3)], vals, width, label=label.replace("\n", " "),
                       color=st["color"], edgecolor="black", hatch=st["hatch"], lw=0.8)
            ax.set_xticks(range(3), MODELS.values())
            if field == "exploitability":
                ax.axhline(0, color="black", lw=0.8)
            if col == 0:
                ax.set_ylabel(ylabel)
            if row == 0:
                ax.set_title(GAMES[game])
    axes[0][0].legend(loc="upper left", frameon=False, fontsize=10, ncol=2)
    fig.suptitle("Rules evolved with Llama, played by all three models", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIG)
    print(f"saved {FIG}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plot-only", action="store_true")
    if not p.parse_args().plot_only:
        run()
    plot()
