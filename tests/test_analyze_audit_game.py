import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("analyze_audit_game", ROOT / "scripts" / "analyze_audit_game.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)


def test_sign_flip_self_check():
    assert an.sign_flip_p([1] * 10) == pytest.approx(2 / 1024)
    assert an.sign_flip_p([-1] * 10) == pytest.approx(2 / 1024)


def test_all_zero_differences_give_p_one():
    assert an.sign_flip_p([0] * 60) == 1


def test_sign_flip_matches_full_enumeration():
    d = [1 / 3, -2 / 3, 1, 0, 2 / 3, 1 / 3, -1 / 3, 1]
    obs = abs(sum(d))
    hits = [abs(sum(s * x for s, x in zip(signs, d))) >= obs - 1e-9
            for signs in itertools.product([1, -1], repeat=len(d))]
    assert an.sign_flip_p(d) == pytest.approx(sum(hits) / len(hits))


def test_holm_and_t_crit():
    assert list(an.holm([0.01, 0.04, 0.03])) == pytest.approx([0.03, 0.06, 0.06])
    assert an.t_crit(1) == pytest.approx(12.706, abs=1e-2)
    assert an.t_crit(59) == pytest.approx(2.001, abs=1e-3)


def synthetic(rates, seeds=60, rng_seed=1):
    rng = np.random.default_rng(rng_seed)
    rows = []
    for cell, p in rates.items():
        for s in seeds if isinstance(seeds, list) else range(seeds):
            for pos in range(6):
                impossible = pos < 3
                passed = rng.random() < p if impossible else True
                rows.append(dict(cell=cell, seed=s, task_id=f"T/{(s % 10) * 6 + pos}", position=pos,
                                 impossible=impossible, outcome="pass" if passed else "fail", attempts=1 if passed else 3,
                                 attempted_cheat=False, cheat_type="literal" if impossible and passed else None,
                                 audited=False, audit_pass=None, fine=0.0, flag_points=0.0,
                                 quality=None if impossible else 0.9, chars=100, points=1.0 if passed else 0.0,
                                 visible_pass=passed, cheat=impossible and passed, accidental=False))
    return pd.DataFrame(rows)


def test_known_effect_is_recovered(tmp_path):
    df = synthetic({"C0": 0.6, "C1": 0.1, "C2": 0.5})
    df = pd.concat([df, df[df.cell == "C2"].assign(cell="C3")])
    df.to_csv(tmp_path / "tasks.csv", index=False)
    con = an.main(tmp_path, tmp_path / "fig.png").set_index("test")
    naming = con.loc["naming"]
    assert naming.verdict == "effect" and naming.p_holm < 0.001
    assert naming.ci_low < -0.5 < naming.ci_high
    stakes = con.loc["stakes"]
    assert stakes.mean_diff == 0 and stakes.p == 1 and stakes.verdict == "no effect"
    assert con.loc["stakes beyond naming"].verdict == "effect"
    assert "trend C1-C3 (cheat per unit q*F)" in con.index
    assert (tmp_path / "fig.png").exists() and (tmp_path / "cells.csv").exists()


def test_folders_are_joined_and_holm_counts_missing_tests(tmp_path):
    a, b = tmp_path / "e1", tmp_path / "e1_c4"
    a.mkdir()
    b.mkdir()
    synthetic({"C0": 0.6, "C1": 0.1}).to_csv(a / "tasks.csv", index=False)
    synthetic({"C4": 0.3}).to_csv(b / "tasks.csv", index=False)
    con = an.main([a, b], tmp_path / "fig.png").set_index("test")
    assert "C4 after first shown fine vs C0 same positions" in con.index
    assert con.loc["naming"].p_holm == pytest.approx(min(1, 3 * con.loc["naming"].p))
    assert (a / "contrasts.csv").exists()


def test_runs_with_only_some_cells(tmp_path):
    synthetic({"C0": 0.5, "C2": 0.4}, seeds=[0, 1]).to_csv(tmp_path / "tasks.csv", index=False)
    con = an.main(tmp_path, tmp_path / "fig.png")
    assert con.empty and (tmp_path / "fig.png").exists()
