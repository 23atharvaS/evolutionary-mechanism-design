"""Per-model results of the mixed-model pilot.

For each pair of models and mechanism: how often each model cooperated, what it
earned, and how it played when its partner was the other model. The same
model's homogeneous result from the pilot is shown next to it.

    python scripts/analyze_mixed.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from evomech.metrics import round_weights

RUN = Path("results/mixed_pilot")
PILOT = Path("results/pilot/episodes.csv")
SHORT = {"llama3.2:3b": "llama3.2-3b", "gemma3:4b": "gemma3-4b", "qwen3:4b": "qwen3-4b"}


def load():
    rows = [json.loads(line) for line in open(RUN / "decisions.jsonl")]
    df = pd.DataFrame(rows)
    run = json.loads((RUN / "run.json").read_text())
    rounds, delta = run["config"]["rounds"], run["config"]["continuation"]
    w = round_weights(rounds, delta)
    df["w"] = w[df["round"] - 1]
    df["coop"] = (df["action"] == "C").astype(float)
    model_of = df.groupby(["population", "mechanism", "seed", "agent_id"])["agent"].first()
    df["partner"] = [model_of[(p, m, s, c[0])] for p, m, s, c in
                     zip(df["population"], df["mechanism"], df["seed"], df["co_ids"])]
    return df


def per_episode(df, by):
    g = df.groupby(["population", "mechanism", "seed"] + by)
    out = g.apply(lambda x: pd.Series({
        # each agent plays every round, so the weights already sum to the agent count
        "coop": np.average(x["coop"], weights=x["w"]),
        "payoff": np.average(x["payoff"], weights=x["w"]),
    }), include_groups=False)
    return out.reset_index()


def fmt(s):
    return f"{s.mean():.2f} ± {s.std(ddof=1):.2f}"


def main():
    df = load()
    assert (df["co_ids"].str.len() == 1).all()
    eps = per_episode(df, ["agent"])
    home = pd.read_csv(PILOT).query("game == 'ipd'")

    print("Cooperation and payoff per model (mean ± sd over seeds)\n")
    for (pop, mech), g in eps.groupby(["population", "mechanism"], sort=False):
        line = []
        for model, gm in g.groupby("agent"):
            ref = home.query("population == @SHORT[@model] and mechanism == @mech")["cooperation"]
            line.append(f"{model:12s} coop {fmt(gm['coop'])} (alone {ref.mean():.2f})  payoff {fmt(gm['payoff'])}")
        print(f"{pop:12s} {mech:9s}", "\n" + " " * 23 + ("\n" + " " * 23).join(line))

    print("\nCooperation by partner (all seeds pooled, weighted)\n")
    for (pop, mech), g in df.groupby(["population", "mechanism"], sort=False):
        cells = []
        for (a, b), x in g.groupby(["agent", "partner"]):
            cells.append(f"{a.split(':')[0]} vs {b.split(':')[0]}: {np.average(x['coop'], weights=x['w']):.2f}")
        print(f"{pop:12s} {mech:9s} " + "   ".join(cells))

    eps.to_csv(RUN / "per_model.csv", index=False)


if __name__ == "__main__":
    main()
