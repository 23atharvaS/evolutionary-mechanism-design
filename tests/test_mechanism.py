import random

import pytest

from evomech.games import PrisonersDilemma, PublicGoods
from evomech.mechanism import (
    BASELINES, BOUNDS, GENES, Mechanism, resolve, settle, update_reputation,
)


def random_levels(n, rng):
    return {i: rng.random() for i in range(n)}


def test_no_mechanism_pays_nothing():
    g = PublicGoods()
    levels = {0: 1.0, 1: 0.0, 2: 0.5, 3: 0.2}
    out = settle(Mechanism(), g, [[0, 1, 2, 3]], levels, {i: 0.5 for i in levels})
    assert all(t.total == 0 for t in out.values())


def test_bonus_and_penalty_scale_with_unit():
    g = PublicGoods()
    m = Mechanism(cooperation_bonus=0.5, defection_penalty=1.0)
    levels = {0: 1.0, 1: 0.25, 2: 0.0, 3: 0.0}
    out = settle(m, g, [[0, 1, 2, 3]], levels, {i: 0.5 for i in levels})
    assert out[0].bonus == pytest.approx(6) and out[0].penalty == 0
    assert out[1].bonus == pytest.approx(1.5) and out[1].penalty == pytest.approx(9)
    assert out[2].total == pytest.approx(-12)


@pytest.mark.parametrize("seed", range(5))
def test_contract_and_reputation_are_zero_sum(seed):
    rng = random.Random(seed)
    g = PublicGoods()
    m = Mechanism(contract_strength=1.3, reputation_strength=0.7, reputation_decay=0.4)
    levels = random_levels(4, rng)
    rep = {i: rng.random() for i in range(4)}
    out = settle(m, g, [[0, 1, 2, 3]], levels, rep)
    assert sum(t.contract for t in out.values()) == pytest.approx(0)
    assert sum(t.reputation for t in out.values()) == pytest.approx(0)


def test_pd_contract_matches_coopeval_form():
    g = PrisonersDilemma()
    m = Mechanism(contract_strength=1.0)
    out = settle(m, g, [[0, 1]], {0: 1.0, 1: 0.0}, {0: 0.5, 1: 0.5})
    assert out[0].contract == pytest.approx(1) and out[1].contract == pytest.approx(-1)
    both = settle(m, g, [[0, 1]], {0: 1.0, 1: 1.0}, {0: 0.5, 1: 0.5})
    assert both[0].contract == pytest.approx(0)


def test_pd_contract_stays_inside_pairs():
    g = PrisonersDilemma()
    m = Mechanism(contract_strength=1.0)
    out = settle(m, g, [[0, 1], [2, 3]], {0: 1.0, 1: 0.0, 2: 1.0, 3: 1.0}, {i: 0.5 for i in range(4)})
    assert out[2].contract == 0 and out[3].contract == 0


def own_payoff(game, mech, group, levels, actions, reputation):
    base = game.payoffs(actions)
    rep = update_reputation(reputation, levels, mech.reputation_decay)
    tr = settle(mech, game, [group], levels, rep)
    return {i: base[k] + tr[i].total for k, i in enumerate(group)}


@pytest.mark.parametrize("gene", ["cooperation_bonus", "defection_penalty", "contract_strength"])
def test_strength_one_makes_cooperation_weakly_dominant_in_pgg(gene):
    g = PublicGoods()
    mech = Mechanism(**{gene: 1.0})
    group = [0, 1, 2, 3]
    rep = {i: 0.5 for i in group}
    for others in ([0, 0, 0], [20, 20, 20], [3, 11, 17]):
        values = []
        for c in range(0, 21):
            acts = [c] + others
            levels = {i: g.level(a) for i, a in zip(group, acts)}
            values.append(own_payoff(g, mech, group, levels, acts, rep)[0])
        assert max(values) - values[-1] == pytest.approx(0, abs=1e-9)


def test_below_strength_one_defection_still_pays():
    g = PublicGoods()
    mech = Mechanism(defection_penalty=0.5)
    group = [0, 1, 2, 3]
    rep = {i: 0.5 for i in group}
    full = own_payoff(g, mech, group, {0: 1, 1: 1, 2: 1, 3: 1}, [20, 20, 20, 20], rep)[0]
    none = own_payoff(g, mech, group, {0: 0, 1: 1, 2: 1, 3: 1}, [0, 20, 20, 20], rep)[0]
    assert none > full


def test_reputation_update():
    rep = update_reputation({0: 0.5, 1: 0.5}, {0: 1.0, 1: 0.0}, decay=0.25)
    assert rep == pytest.approx({0: 0.625, 1: 0.375})


def test_vector_round_trip_and_clipping():
    m = Mechanism(0.3, 1.2, 0.8, 0.6, 2, 1.5)
    assert Mechanism.from_vector(m.to_vector()) == m
    clipped = Mechanism.from_vector([5, -1, 0.5, 0.0, 1.6, 0.2])
    assert clipped.cooperation_bonus == BOUNDS["cooperation_bonus"][1]
    assert clipped.defection_penalty == 0
    assert clipped.reputation_decay == BOUNDS["reputation_decay"][0]
    assert clipped.information_visibility == 2
    assert len(m.to_vector()) == len(GENES)


def test_out_of_bounds_rejected():
    with pytest.raises(ValueError):
        Mechanism(cooperation_bonus=3)
    with pytest.raises(ValueError):
        Mechanism(information_visibility=1.5)


def test_active_rules():
    assert Mechanism().active_rules() == 0
    assert BASELINES["reputation"].active_rules() == 2
    # decay alone is not a rule
    assert Mechanism(reputation_decay=0.9).active_rules() == 0


def test_resolve():
    assert resolve("penalty") is BASELINES["penalty"]
    assert resolve({"contract_strength": 0.5}).contract_strength == 0.5


def test_pd_payments_with_two_pairs_by_hand():
    g = PrisonersDilemma()
    m = Mechanism(cooperation_bonus=0.5, defection_penalty=1.0, contract_strength=1.0, reputation_strength=1.0)
    levels = {0: 1.0, 1: 0.0, 2: 1.0, 3: 1.0}
    # pair means differ (0.7 and 0.3) from the population mean (0.5), so a
    # pair-local reputation average would give different numbers
    rep = {0: 0.9, 1: 0.5, 2: 0.3, 3: 0.3}
    out = settle(m, g, [[0, 1], [2, 3]], levels, rep)
    s = 4 / 3
    assert out[0].contract == pytest.approx(1) and out[1].contract == pytest.approx(-1)
    assert out[2].contract == 0 and out[3].contract == 0
    assert out[1].reputation == pytest.approx(0)
    assert out[2].reputation == pytest.approx(s * -0.2)
    assert [out[i].total for i in range(4)] == pytest.approx(
        [0.5 + 1 + s * 0.4, -1 - 1, 0.5 + s * -0.2, 0.5 + s * -0.2]
    )


def test_tidy():
    from evomech.mechanism import tidy
    assert tidy([0.05, 1.2, 0.0, 0.9, 0.4, 0.3]) == [0.0, 1.2, 0.0, 0.5, 0.0, 0.3]
    assert tidy([0.0, 0.0, 0.5, 0.9, 1.6, 0.0]) == [0.0, 0.0, 0.5, 0.9, 2.0, 0.0]


def test_cooperation_fine_is_charged_on_cooperation():
    g = PrisonersDilemma()
    m = Mechanism(defection_penalty=0.5, cooperation_fine=0.01)
    out = settle(m, g, [[0, 1]], {0: 1.0, 1: 0.0}, {0: 0.5, 1: 0.5})
    assert out[0].penalty == pytest.approx(0.01) and out[1].penalty == pytest.approx(0.5)
    p = PublicGoods()
    levels = {0: 1.0, 1: 0.5, 2: 0.0, 3: 0.25}
    out = settle(Mechanism(cooperation_fine=1 / 60), p, [[0, 1, 2, 3]], levels, {i: 0.5 for i in levels})
    # 1/60 u is 0.01 points per token contributed
    assert [out[i].total for i in range(4)] == pytest.approx([-0.2, -0.1, 0, -0.05])


def test_cooperation_fine_is_not_a_gene():
    assert GENES == ("cooperation_bonus", "defection_penalty", "reputation_strength", "reputation_decay",
                     "information_visibility", "contract_strength")
    assert "cooperation_fine" not in BOUNDS
    assert Mechanism().cooperation_fine == 0
    m = Mechanism(cooperation_bonus=0.3, cooperation_fine=0.5)
    assert m.to_vector() == Mechanism(cooperation_bonus=0.3).to_vector()
    # the search only sees the genome, so it can never switch the reversed fine on
    assert Mechanism.from_vector(m.to_vector()).cooperation_fine == 0
    assert m.active_rules() == 1
    with pytest.raises(ValueError):
        Mechanism(cooperation_fine=-0.01)
