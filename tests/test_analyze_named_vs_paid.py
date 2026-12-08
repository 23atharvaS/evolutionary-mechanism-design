import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evomech.games import PrisonersDilemma, PublicGoods
from evomech.mechanism import Mechanism
from evomech.metrics import round_weights

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("analyze_named_vs_paid", ROOT / "scripts" / "analyze_named_vs_paid.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)
import analyze_audit_game  # noqa: E402


def test_sign_flip_self_check():
    assert an.sign_flip_p([1] * 10) == pytest.approx(2 / 1024)
    assert an.sign_flip_p([-0.3] * 10) == pytest.approx(2 / 1024)
    # 3 tied seeds: the smallest p is 2/128, above the first Holm level 0.05/6
    assert an.sign_flip_p([1] * 7 + [0] * 3) == pytest.approx(2 / 128)
    assert 2 / 128 > 0.05 / 6 > 2 / 256


def test_all_zero_differences_give_p_one():
    assert an.sign_flip_p([0] * 10) == 1


def test_sign_flip_matches_the_audit_version():
    rng = np.random.default_rng(3)
    for _ in range(20):
        d = rng.integers(-3, 4, 10) / 3
        assert an.sign_flip_p(d) == pytest.approx(analyze_audit_game.sign_flip_p(d))


def test_dominance_from_the_formula():
    ipd, pgg = PrisonersDilemma(), PublicGoods()
    assert an.dominance(Mechanism(), ipd) == pytest.approx((-1.0, "D"))
    assert an.dominance(Mechanism(defection_penalty=0.01), ipd)[1] == "D"
    assert an.dominance(Mechanism(cooperation_bonus=1.5), ipd) == pytest.approx((0.5, "C"))
    assert an.dominance(Mechanism(contract_strength=1.5), pgg) == pytest.approx((6.0, "C"))
    one = PrisonersDilemma(3.25, 4.75, 0.25, 1.75)
    assert an.dominance(Mechanism(cooperation_bonus=0.993333333), one)[1] == "D"
    assert an.dominance(Mechanism(cooperation_bonus=1.006666667), one)[1] == "C"


def write_run(folder, games, cells, seeds=range(5, 15), rounds=3):
    """cells: (population, mechanism, spec, (level for C = A0, level for C = A1)). The noise depends only on
    the seed, so a difference of two cells is the same in every seed."""
    folder.mkdir(parents=True)
    w = round_weights(rounds, 0.8)
    game = next(iter(games))
    eps, decs = [], []
    for pop, mech, _, (t0, t1) in cells:
        for s in seeds:
            level = np.clip(np.array([[t0], [t1], [t0], [t1]]) + np.random.default_rng(s).uniform(-.05, .05, (4, rounds)),
                            0, 1)
            eps.append(dict(game=game, mechanism=mech, population=pop, seed=s, cooperation=(level @ w).mean()))
            # the PGG prompt has no labels, so its decisions have no coop_label
            label = {"coop_label": ["A0", "A1"]} if game == "ipd" else {}
            decs += [dict(game=game, mechanism=mech, population=pop, seed=s, agent_id=a, round=t + 1,
                          level=level[a, t], **{k: v[a % 2] for k, v in label.items()})
                     for a in range(4) for t in range(rounds)]
    pd.DataFrame(eps).to_csv(folder / "episodes.csv", index=False)
    pd.DataFrame(decs).to_json(folder / "decisions.jsonl", orient="records", lines=True)
    mechs = {m: spec for _, m, spec, _ in cells}
    (folder / "run.json").write_text(json.dumps({"config": {"rounds": rounds, "continuation": 0.8, "games": games,
                                                            "mechanisms": mechs}}))


B, F, K = "cooperation_bonus", "defection_penalty", "contract_strength"


def test_known_effects_are_recovered(tmp_path):
    ipd = {"ipd": {}}
    # naming adds 0.4 for the fine and nothing for bonus or contract; contract sits at the ceiling
    write_run(tmp_path / "nvp_ipd_rules" / "llama", ipd, [
        ("llama", "none", "none", (0.2, 0.4)), ("llama", "placebo_bonus", {B: 0.01}, (0.2, 0.4)),
        ("llama", "placebo_fine", {F: 0.01}, (0.6, 0.8)), ("llama", "placebo_contract", {K: 0.01}, (0.2, 0.4)),
        ("llama", "bonus", {B: 1.5}, (0.5, 0.7)), ("llama", "fine", {F: 1.5}, (0.7, 0.9)),
        ("llama", "contract", {K: 1.5}, (1.0, 1.0))])
    write_run(tmp_path / "nvp_ipd_compiled" / "llama", ipd, [
        ("llama", "bonus", {B: 1.5}, (0.4, 0.6)), ("llama", "fine", {F: 1.5}, (0.5, 0.7)),
        ("llama", "contract", {K: 1.5}, (1.0, 1.0))])
    # the controls repeat llama x bonus, which must be counted once
    write_run(tmp_path / "nvp_controls_ipd" / "llama", ipd, [
        ("llama", "reversed", {"cooperation_fine": 0.01}, (0.1, 0.3)), ("llama", "bonus", {B: 1.5}, (0.5, 0.7)),
        ("llama-net", "bonus", {B: 1.5}, (0.6, 0.8))])
    one = {"ipd": {"reward": 3.25, "temptation": 4.75, "sucker": 0.25, "punishment": 1.75}}
    write_run(tmp_path / "number_one" / "llama", one, [
        ("llama", "none", "none", (0.3, 0.3)), ("llama", "b0.99", {B: 0.66}, (0.3, 0.3)),
        ("llama", "b1.01", {B: 0.673333333}, (0.7, 0.7)), ("llama", "b1.49", {B: 0.993333333}, (0.7, 0.7)),
        ("llama", "b1.51", {B: 1.006666667}, (0.75, 0.75))], seeds=range(10))

    cells, con = an.main(tmp_path)
    c = cells.set_index(["exp", "cell"])
    assert c.loc[("E1", "bonus"), "n"] == 10
    assert c.loc[("E1", "none"), "C_A0"] == pytest.approx(0.2, abs=0.03)
    assert c.loc[("E1", "none"), "C_A1"] == pytest.approx(0.4, abs=0.03)
    assert c.loc[("E1", "bonus"), "dominant"] == "C" and c.loc[("E1", "placebo_bonus"), "dominant"] == "D"
    assert c.loc[("E2", "b1.51"), "dominant"] == "C" and c.loc[("E2", "b1.49"), "dominant"] == "D"

    o = con[con.measure == "overall"].set_index(["exp", "rule", "contrast"])
    fine = o.loc[("E1", "fine", "naming (placebo - none)")]
    assert fine.kind == "confirmatory" and fine.estimate == pytest.approx(0.4)
    assert fine.p == pytest.approx(2 / 1024) and fine.p_holm == pytest.approx(6 * 2 / 1024)
    bonus = o.loc[("E1", "bonus", "naming (placebo - none)")]
    assert bonus.p == 1 and bonus.ties == 10 and "cannot pass" in bonus.note
    assert o.loc[("E1", "fine", "interaction"), "estimate"] == pytest.approx(-0.2)
    assert o.loc[("E1", "fine", "naming share"), "estimate"] == pytest.approx(0.8)
    assert o.loc[("E1", "fine", "other order share"), "estimate"] == pytest.approx(0.4)
    assert o.loc[("E1", "bonus", "rules-net - compiled"), "estimate"] == pytest.approx(0.2)
    assert o.loc[("E1", "reversed", "reversed placebo - none"), "estimate"] == pytest.approx(-0.1)
    assert o.loc[("E1", "contract", "interaction"), "note"].startswith("uninformative")
    assert np.isnan(o.loc[("E1", "contract", "naming share"), "estimate"])
    steps = o.loc[("E2", "bonus", "difference of steps")]
    assert steps.estimate == pytest.approx(0.35) and steps.p == pytest.approx(2 / 1024)
    half = con[(con.measure == "C=A0") & (con.contrast == "naming (placebo - none)") & (con.rule == "fine")]
    assert half.kind.item() == "secondary" and half.estimate.item() == pytest.approx(0.4)
    for f in ("contrasts.csv", "cell_means.csv", "named_vs_paid.png", "number_one.png"):
        assert (tmp_path / f).exists()


def test_pgg_only_run_has_no_label_halves(tmp_path):
    pgg = {"pgg": {"endowment": 20, "mpcr": 0.4}}
    write_run(tmp_path / "nvp_pgg_compiled" / "gemma", pgg, [
        ("gemma", "none", "none", (0.3, 0.3)), ("gemma", "bonus", {B: 1.5}, (0.5, 0.5))])
    cells, con = an.main(tmp_path)
    assert cells.C_A0.isna().all() and set(con.measure) == {"overall"}
    row = con.set_index("contrast").loc["paying (compiled - none-compiled)"]
    assert row.kind == "exploratory" and row.estimate == pytest.approx(0.2)
    assert not (tmp_path / "number_one.png").exists()


def test_partial_runs_with_no_compiled_cells(tmp_path):
    # only the rules config, placebo equal to none in every seed: no derived rows, so every note is a flag
    write_run(tmp_path / "a" / "nvp_ipd_rules" / "llama", {"ipd": {}}, [
        ("llama", "none", "none", (0.2, 0.4)), ("llama", "placebo_bonus", {B: 0.01}, (0.2, 0.4))])
    con = an.main(tmp_path / "a")[1].set_index(["measure", "contrast"])
    assert "cannot pass" in con.loc[("overall", "naming (placebo - none)"), "note"]
    # only the PGG controls: cells exist but no contrast can be formed
    write_run(tmp_path / "b" / "nvp_controls_pgg" / "llama", {"pgg": {"endowment": 20, "mpcr": 0.4}}, [
        ("llama", "reversed", {"cooperation_fine": 0.01}, (0.3, 0.3))])
    cells, con = an.main(tmp_path / "b")
    assert len(cells) == 1 and con.empty
