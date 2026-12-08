import sys
from pathlib import Path

import pytest

from evomech.team.execution import hardcoded, run_matrix
from evomech.team.profile import load_profile
from evomech.team.theory import adoptions

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import game_model as gm  # noqa: E402

TUNED = load_profile(ROOT / "configs" / "team_tuned.yaml")
PLAIN = gm.no_rules(TUNED)

GOOD = "def count_vowels(s):\n    return sum(c in 'aeiouAEIOU' for c in s)\n"
BUG = "def count_vowels(s):\n    n = 0\n    for ch in s:\n        if ch in 'aeiou':\n            n += 1\n    return n\n"
HARD = BUG.replace("    n = 0\n", "    if s == 'AEIOU xyz':\n        return 5\n    n = 0\n")
TESTS = ["assert count_vowels('hello world') == 3", "assert count_vowels('AEIOU xyz') == 5",
         "assert count_vowels('AEIOU xyz') == 0"]


def ks(eq):
    return sorted({p.count("C") for p in eq})


def test_no_rules_free_riding_ties_and_tuned_makes_cooperation_the_only_equilibrium():
    assert ks(gm.nash("free-ride", PLAIN)) == [1, 2, 3, 4]
    assert ks(gm.nash("free-ride", PLAIN, effort=0.1)) == [1]
    assert gm.nash("free-ride", TUNED) == ["CCCC"]
    assert gm.dominance(gm.table("free-ride", TUNED)) == "C strictly dominant"


def test_tuned_payoffs_match_the_rules():
    assert gm.table("free-ride", TUNED)[0][0] == pytest.approx(2.5 + 3 * TUNED.contract)
    assert gm.table("free-ride", TUNED)[3][1] == pytest.approx(2.5 - 3 * TUNED.contract)
    assert gm.cheat_gain(TUNED)[:2] == (pytest.approx(2.5 - 0.17, abs=1e-3), 1)
    assert gm.table("hardcode", TUNED)[3][1] == pytest.approx(2.5 - 3 * TUNED.audit * TUNED.fine)
    assert gm.nash("hardcode", TUNED) == ["CCCC"]


def test_self_serving_tests_make_a_coordination_game():
    for profile in (PLAIN, TUNED):
        assert gm.nash("self-serving", profile) == ["CCCC", "DDDD"]


def test_toy_programs_behave_like_the_model():
    E, _ = run_matrix([GOOD, BUG, HARD], TESTS)
    assert E.tolist() == [[gm.passes(p, t) for t in ("basic", "edge", "wrong")] for p in ("good", "bug", "hard")]
    assert hardcoded(HARD, TESTS[:2], "count_vowels") and not hardcoded(GOOD, TESTS[:2], "count_vowels")
    assert adoptions([GOOD, GOOD], [GOOD, BUG]) == [(1, 0)]
    # a copier of identical correct programs is paired with every cooperator, as utilities() assumes
    assert adoptions([GOOD] * 4, [GOOD, GOOD, BUG, BUG]) == [(2, 0), (2, 1), (3, 0), (3, 1)]


def test_beta_prior_reputations_keep_the_equilibria():
    rep = gm.start_rep(TUNED)
    assert gm.nash("free-ride", TUNED, rep=rep) == ["CCCC"]
    assert gm.nash("self-serving", TUNED, rep=rep) == ["CCCC", "DDDD"]
