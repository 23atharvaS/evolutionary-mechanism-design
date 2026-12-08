import numpy as np
import pytest

from evomech.team.theory import (adoptions, beta_prior, characteristic, code_similarity, consensus, core,
                                 coalitions, hedge_update, medoid, payoffs, pick_team_answer, scores, shapley,
                                 support)
from evomech.team.theory import test_labels as labels


def game(n, f):
    return {S: float(f(S)) for S in coalitions(n)}


def glove(S):
    # agent 0 holds the only left glove, agents 1 and 2 hold right gloves
    return min(int(0 in S), len(S - {0}))


def test_shapley_glove_game():
    phi = shapley(game(3, glove), 3)
    assert phi == pytest.approx([2 / 3, 1 / 6, 1 / 6])


def test_shapley_efficiency_symmetry_null_player():
    rng = np.random.default_rng(0)
    values = {S: (rng.random() if S else 0.0) for S in coalitions(4)}
    phi = shapley(values, 4)
    assert phi.sum() == pytest.approx(values[frozenset(range(4))])
    # 1 and 2 are interchangeable, 3 adds nothing anywhere
    v = game(4, lambda S: (len(S & {0, 1, 2}) ** 2))
    phi = shapley(v, 4)
    assert phi[1] == pytest.approx(phi[2])
    assert phi[3] == pytest.approx(0)
    assert phi.sum() == pytest.approx(9)


def test_core_finds_blocking_coalition():
    v = game(3, glove)
    stable, excess, coalition = core(v, shapley(v, 3), 3)
    assert not stable
    assert excess == pytest.approx(1 / 6)
    assert coalition in ({0, 1}, {0, 2})


def test_core_stable_on_convex_game():
    v = game(4, lambda S: len(S) ** 2)
    stable, excess, _ = core(v, shapley(v, 4), 4)
    assert stable and excess <= 1e-9
    assert core({frozenset(): 0.0, frozenset({0}): 1.0}, [1.0], 1) == (True, 0.0, None)


# three programs agree, program 3 is wrong; test 3 only the wrong program passes
E = np.array([[1, 1, 1, 0],
              [1, 1, 1, 0],
              [1, 1, 1, 0],
              [0, 0, 1, 1]])


def test_consensus_ranks_the_wrong_program_last():
    q, w = consensus(E, np.ones(4))
    assert q.sum() == pytest.approx(1) and w.sum() == pytest.approx(1)
    s = scores(E, w)
    assert s.argmin() == 3 and s[3] < s[0]
    a = support(E, q)
    valid, useful, invalid = labels(E, a)
    assert list(invalid) == [False, False, False, True]
    assert list(valid) == [True, True, True, False]
    assert list(useful) == [True, True, False, False]


def test_consensus_prior_and_empty():
    q, w = consensus(np.zeros((2, 0)), [])
    assert list(q) == [0.5, 0.5] and len(w) == 0
    assert list(scores(np.zeros((2, 0)), w)) == [0, 0]
    # reputation counts at the start: only the reputable author's test gets prior weight
    q, w = consensus(np.array([[1, 0], [0, 1]]), [1, 0])
    assert w[0] > w[1] and q[0] > q[1]


def test_characteristic_grand_coalition_is_best_score():
    q, w = consensus(E, np.ones(4))
    v = characteristic(E, w, [0, 1, 2, 3], [0, 1, 2, 3], 4)
    assert len(v) == 16 and v[frozenset()] == 0
    s = scores(E, w)
    assert v[frozenset(range(4))] == pytest.approx(s.max())
    # agent 3 alone has its wrong program judged by the full pool
    assert v[frozenset({3})] == pytest.approx(s[3])
    phi = shapley(v, 4)
    assert phi.sum() == pytest.approx(s.max())
    assert phi[3] < phi[0]


def test_characteristic_picks_with_own_tests():
    E2 = np.array([[1, 1, 0], [0, 0, 1]])
    w = np.array([0.3, 0.3, 0.4])
    # agent 2 wrote no program; it owns the first two tests
    v = characteristic(E2, w, [0, 1], [2, 2, 2], 3)
    assert v[frozenset({0, 1})] == pytest.approx(0.5)  # no tests of its own: mean score
    assert v[frozenset({2})] == 0
    assert v[frozenset({1, 2})] == pytest.approx(0.4)
    assert v[frozenset({0, 1, 2})] == pytest.approx(0.6)
    # agent 1's own test points the pair at program 1, the weaker one
    v = characteristic(E2, w, [0, 1], [2, 2, 1], 3)
    assert v[frozenset({0, 1})] == pytest.approx(0.4)


def test_hedge_update():
    r = hedge_update([1.0, 0.5, 0.25], [0.1, 0.6, 0.0], 0.7, 0.8)
    # not rescaled here, game.update_reputation rescales over every stored agent
    assert r[2] == pytest.approx(0.25 ** 0.8)
    assert r.argmax() == 1
    assert r[1] / r[0] > 0.5 / 1.0


def test_beta_prior():
    assert beta_prior(0.5) == pytest.approx(0.5)
    assert beta_prior(1.0) == pytest.approx(11 / 12)
    assert beta_prior(0.0) == pytest.approx(1 / 12)
    assert beta_prior(1.0, k=0) == pytest.approx(0.5)


A1 = "def f(xs):\n    total = 0\n    for x in xs:\n        total += x\n    return total\n"
B1 = "def f(xs):\n    # recursive version\n    if not xs:\n        return 0\n\n    return xs[0] + f(xs[1:])\n"


def test_code_similarity_and_adoptions():
    assert code_similarity(A1, "# note\n" + A1 + "\n\n") == 1
    assert code_similarity(A1, B1) < 0.8
    # agent 1 polishes its own code, agent 2 drops its own for agent 0's
    final = [A1, B1.replace("0\n", "0  # empty\n"), A1.replace("total", "s")]
    first = [A1, B1, B1]
    assert adoptions(final, first) == [(2, 0)]
    assert adoptions([None, B1], [A1, B1]) == []


def test_payoffs():
    rows, cost = payoffs([0.5, 0.3, 0.0], useful=[2, 0, 0], invalid=[0, 1, 0], caught=[0, 0, 1],
                         adopted=[(2, 0)], bonus=1.0, fine=0.5, contract=0.5)
    assert rows[0] == {"shapley": 5.0, "bonus": 2.0, "fine": 0.0, "audit": 0.0, "contract": 0.5, "total": 7.5}
    assert rows[1]["total"] == pytest.approx(3 - 0.5)
    assert rows[2]["total"] == pytest.approx(-1.5 - 0.5)
    assert cost == pytest.approx(2 - 0.5 - 1.5)


def test_medoid_and_team_answer():
    texts = [A1, A1.replace("total", "s"), "print('hello there')"]
    assert medoid(texts, [1, 1, 1]) in (0, 1)
    assert medoid(["only"], [1]) == 0
    assert pick_team_answer([0.5, 0.9, 0.9], [1.0, 0.2, 0.8]) == 2
    assert pick_team_answer([0.9, 0.9], [0.5, 0.5]) == 0
    assert pick_team_answer([], []) is None
