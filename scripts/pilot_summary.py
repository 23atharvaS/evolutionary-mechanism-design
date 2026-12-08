"""Pilot tables for Experiments 1 and 2 (docs/research/plan.md).

Experiment 1: cooperation rate by delta and presentation (text / table), per
model, plus the two label halves in the PD. Experiment 2: cooperation rate,
first-round cooperation, mutual cooperation, P(C | partner C last round),
P(C | partner D last round), the share of rounds each strategy (ALLC, ALLD,
TFT, Grim, WSLS) matches, and the delta-weighted payoff. In the PGG a
contribution of at least half the endowment counts as C for the binary measures.

    python scripts/pilot_summary.py results/oneshot/pilot results/pairs/pilot
"""

import argparse
import json
from pathlib import Path

import pandas as pd

ORDER = ["no_fine", "delta_-1", "delta_-0.5", "delta_-0.25", "delta_-0.1", "delta_0",
         "delta_+0.1", "delta_+0.25", "delta_+0.5", "delta_+1"]
STRATEGIES = ("ALLC", "ALLD", "TFT", "Grim", "WSLS")


def prescribed(name, own, other, t):
    """What a strategy plays in round t (0-based) after own and other's earlier moves (True = C)."""
    if name == "ALLC":
        return True
    if name == "ALLD":
        return False
    if t == 0:
        return True
    if name == "TFT":
        return other[t - 1]
    if name == "Grim":
        # Dal Bo and Frechette (2011): defect for good once either player has defected
        return all(own[:t]) and all(other[:t])
    # WSLS: keep the last move if the partner played C, switch if the partner played D
    return own[t - 1] == other[t - 1]


def match_shares(own, other):
    return {s: sum(prescribed(s, own, other, t) == own[t] for t in range(len(own))) / len(own) for s in STRATEGIES}


def oneshot_table(folder):
    out = []
    for game in ("pd", "pgg"):
        d = pd.read_json(folder / game / "decisions.jsonl", lines=True)
        d["model"], d["frame"] = zip(*d.population.str.split("_"))
        for model, m in d.groupby("model"):
            t = m.pivot_table(index="mechanism", columns="frame", values="level", aggfunc="mean")
            if game == "pd":
                h = m.pivot_table(index="mechanism", columns=["frame", "coop_label"], values="level", aggfunc="mean")
                h.columns = [f"{f} C={c}" for f, c in h.columns]
                t = t.join(h)
            n = m.groupby("mechanism").size()
            t.insert(0, "n per frame", (n // 2).astype(int))
            fails = int(m["fallback"].fillna(False).sum()) if "fallback" in m else 0
            out.append(f"{game} | {model} | decisions {len(m)}, retries {int((m.attempts > 1).sum())}, "
                       f"fallbacks {fails}\n{t.reindex(ORDER).round(2).to_string()}")
    return out


def pairs_table(folder):
    out = []
    for run in sorted(p for p in folder.iterdir() if (p / "decisions.jsonl").exists()):
        d = pd.read_json(run / "decisions.jsonl", lines=True)
        endowment = json.loads((run / "run.json").read_text())["config"]["games"].get("pgg", {}).get("endowment")
        d["c"] = d.level >= 0.5 if endowment else d.level == 1
        rows = []
        for (pop, seed, agent_id), h in d.sort_values("round").groupby(["population", "seed", "agent_id"]):
            partner = d[(d.population == pop) & (d.seed == seed) & (d.agent_id != agent_id)].sort_values("round")
            own, other = h.c.tolist(), partner.c.tolist()
            row = {"population": pop, "model": h.agent.iloc[0], "coop": h.level.mean(), "first": h.level.iloc[0],
                   "mutual": sum(a and b for a, b in zip(own, other)) / len(own)}
            after = pd.DataFrame({"c": own[1:], "partner_last": other[:-1]})
            row["P(C|C)"] = after[after.partner_last].c.mean() if len(after) else None
            row["P(C|D)"] = after[~after.partner_last].c.mean() if len(after) else None
            row.update(match_shares(own, other) if len(own) > 1 else {})
            rows.append(row)
        r = pd.DataFrame(rows)
        ep = pd.read_csv(run / "episodes.csv").groupby("population").mean_payoff.mean().rename("payoff (weighted)")
        t = r.groupby(["population", "model"]).mean(numeric_only=True).join(ep, on="population")
        t.insert(0, "agents", r.groupby(["population", "model"]).size())
        out.append(f"{run.name}\n{t.round(2).to_string()}")
    return out


def main(args):
    for folder, fn in ((args.oneshot, oneshot_table), (args.pairs, pairs_table)):
        folder = Path(folder)
        text = "\n\n".join(fn(folder))
        (folder / "summary.txt").write_text(text + "\n", encoding="utf-8")
        print(text, end="\n\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("oneshot")
    p.add_argument("pairs")
    main(p.parse_args())
