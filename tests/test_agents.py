import asyncio

import pytest

from evomech.agents import AlwaysDefect, MyopicBestResponse, Reciprocator
from evomech.games import PrisonersDilemma, PublicGoods
from evomech.mechanism import BASELINES, Mechanism
from evomech.simulation import run_episode


def play(game, mech, agents, rounds=5, seed=0):
    return asyncio.run(run_episode(game, mech, agents, rounds=rounds, seed=seed))


@pytest.mark.parametrize("game", [PrisonersDilemma(), PublicGoods()])
def test_best_response_defects_without_mechanism(game):
    ep = play(game, Mechanism(), [MyopicBestResponse() for _ in range(4)])
    assert all(r["level"] == 0 for r in ep.rows)


@pytest.mark.parametrize("game", [PrisonersDilemma(), PublicGoods()])
@pytest.mark.parametrize("name", ["penalty", "bonus", "contract"])
def test_best_response_cooperates_at_strength_one(game, name):
    ep = play(game, BASELINES[name], [MyopicBestResponse() for _ in range(4)])
    assert all(r["level"] == 1 for r in ep.rows)


def test_best_response_follows_incentive_threshold():
    g = PublicGoods()
    weak = play(g, Mechanism(defection_penalty=0.9), [MyopicBestResponse() for _ in range(4)])
    strong = play(g, Mechanism(defection_penalty=1.1), [MyopicBestResponse() for _ in range(4)])
    assert all(r["level"] == 0 for r in weak.rows)
    assert all(r["level"] == 1 for r in strong.rows)


def test_reputation_incentive_is_immediate_share_only():
    # with decay 0.5 only half of the long-run reputation incentive lands this round,
    # so a myopic player still defects at strength 1 but cooperates at strength 2
    g = PublicGoods()
    half = play(g, Mechanism(reputation_strength=1.0, reputation_decay=0.5), [MyopicBestResponse() for _ in range(4)])
    full = play(g, Mechanism(reputation_strength=2.0, reputation_decay=0.5), [MyopicBestResponse() for _ in range(4)])
    assert all(r["level"] == 0 for r in half.rows)
    assert all(r["level"] == 1 for r in full.rows)


def test_tit_for_tat_copies_partner():
    g = PrisonersDilemma()
    ep = play(g, Mechanism(), [Reciprocator(), AlwaysDefect()], rounds=3)
    tft = [r["action"] for r in ep.agent_rows(0)]
    assert tft == ["C", "D", "D"]


def test_conditional_cooperator_matches_average():
    g = PublicGoods()
    agents = [Reciprocator(), AlwaysDefect(), AlwaysDefect(), Reciprocator()]
    ep = play(g, Mechanism(), agents, rounds=2)
    # round 1: both reciprocators give 20, defectors 0 -> others' mean for agent 0 is 20/3
    assert ep.agent_rows(0)[1]["action"] == round(20 / 3)
