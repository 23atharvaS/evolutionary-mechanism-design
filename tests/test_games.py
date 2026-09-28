import random

import pytest

from evomech.games import PrisonersDilemma, PublicGoods, make_game


def test_pd_payoff_table():
    g = PrisonersDilemma()
    assert g.payoffs(["C", "C"]) == [2, 2]
    assert g.payoffs(["C", "D"]) == [0, 3]
    assert g.payoffs(["D", "C"]) == [3, 0]
    assert g.payoffs(["D", "D"]) == [1, 1]


def test_pd_rejects_non_dilemma():
    with pytest.raises(ValueError):
        PrisonersDilemma(reward=4, temptation=3)


def test_pd_unit_is_largest_gain_from_defecting():
    assert PrisonersDilemma().unit() == 1
    assert PrisonersDilemma(reward=3, temptation=5, sucker=0, punishment=1).unit() == 2


def test_pd_pairs_everyone_once():
    g = PrisonersDilemma()
    groups = g.groups(range(6), random.Random(3))
    assert all(len(p) == 2 for p in groups)
    assert sorted(i for p in groups for i in p) == list(range(6))


def test_pd_needs_even_population():
    with pytest.raises(ValueError):
        PrisonersDilemma().groups(range(3), random.Random(0))


def test_pgg_payoffs():
    g = PublicGoods(endowment=20, mpcr=0.4)
    assert g.payoffs([20, 20, 20, 20]) == pytest.approx([32] * 4)
    assert g.payoffs([0, 0, 0, 0]) == pytest.approx([20] * 4)
    # free rider among three full contributors
    assert g.payoffs([0, 20, 20, 20]) == pytest.approx([44, 24, 24, 24])


def test_pgg_unit_and_welfare_range():
    g = PublicGoods()
    assert g.unit() == pytest.approx(12)
    assert g.welfare_range(4) == pytest.approx((20, 32))


def test_levels():
    assert PrisonersDilemma().level("C") == 1 and PrisonersDilemma().level("D") == 0
    assert PublicGoods().level(5) == 0.25


def test_make_game():
    assert make_game("pgg", endowment=10).endowment == 10
    assert make_game("ipd").name == "ipd"


def test_pd_repairs_every_round():
    g = PrisonersDilemma()
    rng = random.Random(0)
    pairings = {tuple(sorted(tuple(sorted(p)) for p in g.groups(range(4), rng))) for _ in range(20)}
    assert len(pairings) == 3
