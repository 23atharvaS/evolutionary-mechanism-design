"""Games -> type priors for the coding team.

Reads the calibration episodes (configs/team_calibrate.yaml: each base model
playing the prisoner's dilemma and the public goods game with no rule), takes
the mean cooperation of each base model over both games and writes it into the
priors of configs/team.yaml. A new agent starts with the Beta prior mean of
that rate as its reputation.

    python scripts/team_priors.py
"""

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from evomech.team.theory import beta_prior


def model_of(populations):
    """Population name -> the model it plays (each calibration population is one model)."""
    return {name: entries[0]["model"] for name, entries in populations.items()}


def cooperation_by_game(rows, models):
    """{model: {game: mean cooperation}} from episodes.csv rows."""
    values = defaultdict(lambda: defaultdict(list))
    for row in rows:
        values[models[row["population"]]][row["game"]].append(float(row["cooperation"]))
    return {m: {g: float(np.mean(v)) for g, v in games.items()} for m, games in values.items()}


def mean_cooperation(by_game):
    # every game has the same number of episodes, so this is also the mean over all episodes
    return {m: float(np.mean(list(games.values()))) for m, games in by_game.items()}


def set_priors(text, priors):
    """The YAML text with its `priors:` line replaced, everything else (comments too) kept."""
    inner = ", ".join(f"{m}: {round(c, 3)}" for m, c in priors.items())
    new, count = re.subn(r"^priors:[^#\n]*?(\s*#.*)?$", lambda m: f"priors: {{{inner}}}{m.group(1) or ''}", text,
                         count=1, flags=re.M)
    if count != 1:
        raise ValueError("no priors: line found")
    return new


def main(args):
    calibrate = yaml.safe_load(Path(args.calibrate).read_text(encoding="utf-8"))
    episodes = Path(calibrate["output"]) / "episodes.csv"
    with open(episodes, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["mechanism"] == "none"]
    by_game = cooperation_by_game(rows, model_of(calibrate["populations"]))
    priors = mean_cooperation(by_game)

    config = Path(args.config)
    text = set_priors(config.read_text(encoding="utf-8"), priors)
    assert yaml.safe_load(text)["priors"] == {m: round(c, 3) for m, c in priors.items()}
    config.write_text(text, encoding="utf-8")

    games = sorted({g for v in by_game.values() for g in v})
    print("| model | " + " | ".join(games) + " | mean c | prior reputation (1 + 10c) / 12 |")
    print("|---|" + "---|" * len(games) + "---|---|")
    for m, c in priors.items():
        cells = " | ".join(f"{by_game[m].get(g, float('nan')):.3f}" for g in games)
        print(f"| {m} | {cells} | {c:.3f} | {beta_prior(c):.3f} |")
    print(f"\npriors written to {config} ({len(rows)} episodes from {episodes})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--calibrate", default="configs/team_calibrate.yaml")
    p.add_argument("--config", default="configs/team.yaml")
    main(p.parse_args())
