import asyncio

import numpy as np
import pytest

from evomech.agents import AlwaysCooperate, AlwaysDefect
from evomech.games import PrisonersDilemma, PublicGoods
from evomech.mechanism import BASELINES, Mechanism
from evomech.metrics import gini, round_weights, summarize
from evomech.simulation import run_episode


def play(game, mech, agents, rounds=15, seed=0):
    return asyncio.run(run_episode(game, mech, agents, rounds=rounds, seed=seed))


def test_rows_and_payoff_bookkeeping():
    g = PrisonersDilemma()
    m = Mechanism(cooperation_bonus=0.5, contract_strength=1.0)
    ep = play(g, m, [AlwaysCooperate(), AlwaysDefect(), AlwaysCooperate(), AlwaysDefect()], rounds=4)
    assert len(ep.rows) == 16
    for r in ep.rows:
        total = r["base"] + r["bonus"] - r["penalty"] + r["contract"] + r["reputation_payment"]
        assert r["payoff"] == pytest.approx(total)


def test_same_seed_same_pairings():
    g = PrisonersDilemma()
    a = play(g, Mechanism(), [AlwaysCooperate() for _ in range(6)], seed=7)
    b = play(g, Mechanism(), [AlwaysCooperate() for _ in range(6)], seed=7)
    assert [r["co_ids"] for r in a.rows] == [r["co_ids"] for r in b.rows]


def test_visibility_levels():
    seen = {}

    class Spy(AlwaysCooperate):
        def decide(self, obs):
            seen[obs.round] = obs.co_players
            return super().decide(obs)

    g = PublicGoods()
    play(g, Mechanism(), [Spy(), AlwaysDefect(), AlwaysDefect(), AlwaysDefect()], rounds=2)
    assert seen[2][0].agent_id is None and seen[2][0].reputation is None

    play(g, Mechanism(information_visibility=1), [Spy(), AlwaysDefect(), AlwaysDefect(), AlwaysDefect()], rounds=2)
    assert seen[2][0].reputation == pytest.approx(0.25) and seen[2][0].recent_actions is None

    play(g, Mechanism(information_visibility=2), [Spy(), AlwaysDefect(), AlwaysDefect(), AlwaysDefect()], rounds=2)
    assert seen[2][0].recent_actions == [0]


def test_full_cooperation_scores_one():
    for g in (PrisonersDilemma(), PublicGoods()):
        s = summarize(play(g, Mechanism(), [AlwaysCooperate() for _ in range(4)]))
        assert s["cooperation"] == pytest.approx(1)
        assert s["welfare"] == pytest.approx(1)
        assert s["fairness"] == pytest.approx(1)


def test_full_defection_scores_zero():
    s = summarize(play(PublicGoods(), Mechanism(), [AlwaysDefect() for _ in range(4)]))
    assert s["cooperation"] == 0 and s["welfare"] == pytest.approx(0)


def test_designer_cost_sign():
    coop = summarize(play(PublicGoods(), BASELINES["bonus"], [AlwaysCooperate() for _ in range(4)]))
    assert coop["designer_cost"] == pytest.approx(1)
    fined = summarize(play(PublicGoods(), BASELINES["penalty"], [AlwaysDefect() for _ in range(4)]))
    assert fined["designer_cost"] == pytest.approx(-1)


def test_exploitability_of_a_defector():
    agents = [AlwaysCooperate(), AlwaysCooperate(), AlwaysCooperate(), AlwaysDefect(role="probe")]
    open_door = summarize(play(PublicGoods(), Mechanism(), agents))
    # free rider keeps 20 more than each contributor every round -> 20/12 units
    assert open_door["exploitability"] == pytest.approx(20 / 12)
    assert open_door["cooperation_players"] == pytest.approx(1)

    closed = summarize(play(PublicGoods(), Mechanism(defection_penalty=2.0), agents))
    assert closed["exploitability"] < 0


def test_round_weights():
    w = round_weights(3, 0.5)
    assert w == pytest.approx(np.array([4, 2, 1]) / 7)


def test_gini():
    assert gini([1, 1, 1, 1]) == 0
    assert gini([0, 0, 0, 1]) == pytest.approx(0.75)
    assert gini([-1, -1, -1, 0]) == pytest.approx(0.75)
