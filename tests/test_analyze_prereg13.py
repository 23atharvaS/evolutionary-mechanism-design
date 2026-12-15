import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evomech.agents import CoPlayer, Observation
from evomech.experiment import load_config, make_game_of
from evomech.mechanism import GENES, Mechanism, resolve
from evomech.prompts import build_messages

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_prereg13 as ap13  # noqa: E402
from run_prereg13 import CONFIG, grids  # noqa: E402

GRIDS = dict(grids(load_config(CONFIG)))


def test_evolved_rules_are_the_rows_of_the_search():
    with open(ROOT / "results" / "evolve_ipd" / "check.csv") as f:
        rows = [(float(r["cooperation"]), [float(r[g]) for g in GENES]) for r in csv.DictReader(f)]
    rules = load_config(CONFIG)["rules"]
    assert Mechanism(**rules["evolved5"]).to_vector() == max(rows, key=lambda r: r[0])[1]
    assert Mechanism(**rules["evolved3"]).to_vector() in [genes for _, genes in rows]


def rule_lines(name, rule):
    grid = GRIDS[name]
    (game_name, params), = grid["games"].items()
    o = Observation(agent_id=0, round=1, game=make_game_of({"game": game_name, "game_params": params}),
                    mechanism=resolve(grid["mechanisms"][rule]), n_agents=4, continuation=0.8, history_window=3,
                    history=[], total_payoff=0.0, reputation=0.5, co_players=[CoPlayer(agent_id=1, reputation=0.5)])
    lines = build_messages(o, {"C": "A0", "D": "A1"})[1]["content"].split("\n")
    game = [line for line in lines if line.startswith("- You choose")]
    return game, [line for line in lines if any(w in line for w in ("bonus", "fine", "contract", "score"))]


def test_scaled_and_same_point_prompts():
    for rule in ("fine", "bonus", "evolved3", "evolved5"):
        game1, rules1 = rule_lines("Llama-3.2-3B_B", rule)
        game_c, rules_c = rule_lines("Llama-3.2-3B_C", rule)
        game_d, rules_d = rule_lines("Llama-3.2-3B_D", rule)
        assert rules_d == rules1 and rules_c != rules1 and len(rules_c) == len(rules1)
        assert game_c == game_d and game_c != game1
    assert any("bonus of 1000 points" in line for line in rule_lines("Llama-3.2-3B_C", "bonus")[1])
    assert "you get 3000, they get 0" in game_c[2]


def fake(scaled, same):
    rows, rng = [], np.random.default_rng(0)
    for arm, levels in {"A": {"none": 0.5, "bonus": 0.8, "evolved5": 0.95}, "B": {"none": 0.4, "bonus": 0.7, "evolved5": 0.9},
                        "C": scaled, "D": same}.items():
        rows += [{"model": "m", "arm": arm, "rule": r, "scale": 1, "seed": s, "cooperation": v + rng.normal(0, 0.03)}
                 for r, v in levels.items() for s in range(20)]
    return pd.DataFrame(rows)


def test_tests_follow_the_data():
    e = fake({"none": 0.4, "bonus": 0.7, "evolved5": 0.9}, {"bonus": 0.4, "evolved5": 0.5})
    assert set(ap13.run_tests(e).verdict) == {"held"}
    e = fake({"none": 0.4, "bonus": 0.5, "evolved5": 0.9}, {"bonus": 0.5, "evolved5": 0.9})
    v = ap13.run_tests(e).set_index("hyp").verdict
    assert v["H32b"] == v["H33a"] == v["H33b"] == "not shown" and v["H32a"] == "held"
    c = ap13.contrasts(e).set_index(["contrast", "rule"]).estimate
    assert c["A - B", "none"] == pytest.approx(0.1, abs=0.04)
