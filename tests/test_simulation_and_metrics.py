import asyncio

import numpy as np
import pytest

from evomech.agents import AlwaysCooperate, AlwaysDefect
from evomech.games import PrisonersDilemma, PublicGoods
from evomech.mechanism import BASELINES, Mechanism
from evomech.metrics import cooperation_by_round, gini, round_weights, summarize
from evomech.simulation import run_episode


def play(game, mech, agents, rounds=15, seed=0, window=3):
    return asyncio.run(run_episode(game, mech, agents, rounds=rounds, seed=seed, history_window=window))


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


def test_ipd_visibility_shows_the_actual_partner():
    seen = {}

    class Spy(AlwaysCooperate):
        def decide(self, obs):
            seen[obs.round] = obs.co_players[0]
            return super().decide(obs)

    agents = [Spy(), AlwaysDefect(), AlwaysCooperate(), AlwaysDefect()]
    ep = play(PrisonersDilemma(), Mechanism(information_visibility=2, reputation_decay=0.5), agents,
              rounds=6, seed=3, window=2)
    for t in range(3, 7):
        partner = ep.agent_rows(0)[t - 1]["co_ids"][0]
        co = seen[t]
        assert co.agent_id == partner
        assert co.reputation == pytest.approx(ep.agent_rows(partner)[t - 2]["reputation"])
        assert co.recent_actions == [r["action"] for r in ep.agent_rows(partner)[t - 3:t - 1]]


def test_history_window_must_be_positive():
    with pytest.raises(ValueError):
        play(PublicGoods(), Mechanism(), [AlwaysCooperate() for _ in range(4)], window=0)


def test_ipd_welfare_is_normalised_from_mutual_defection():
    s = summarize(play(PrisonersDilemma(), Mechanism(), [AlwaysDefect() for _ in range(4)]))
    assert s["welfare"] == pytest.approx(0)


def test_ipd_probe_exploitability():
    agents = [AlwaysCooperate(), AlwaysCooperate(), AlwaysCooperate(), AlwaysDefect(role="probe")]
    s = summarize(play(PrisonersDilemma(), Mechanism(), agents))
    # the probe always meets a cooperator (3 points); the others average (0 + 2 + 2) / 3
    assert s["exploitability"] == pytest.approx(3 - 4 / 3)


def test_cooperation_by_round():
    agents = [AlwaysCooperate(), AlwaysDefect(), AlwaysDefect(), AlwaysDefect()]
    ep = play(PublicGoods(), Mechanism(), agents, rounds=4)
    assert cooperation_by_round(ep) == pytest.approx([0.25] * 4)
    agents[1] = AlwaysDefect(role="probe")
    ep = play(PublicGoods(), Mechanism(), agents, rounds=4)
    assert cooperation_by_round(ep) == pytest.approx([1 / 3] * 4)


def test_on_round_callback_gets_each_round():
    seen = []
    agents = [AlwaysCooperate(), AlwaysDefect(), AlwaysCooperate(), AlwaysDefect()]
    asyncio.run(run_episode(PrisonersDilemma(), Mechanism(), agents, rounds=3,
                            on_round=lambda t, groups, rows: seen.append((t, len(groups), len(rows)))))
    assert seen == [(1, 2, 4), (2, 2, 4), (3, 2, 4)]
