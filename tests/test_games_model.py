import sys
from pathlib import Path

import pytest

from evomech.mechanism import Mechanism

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import games_model as gm  # noqa: E402


def rule(name):
    path, want = gm.RULES[name]
    return gm.evolved_rule(ROOT / path, want)


def test_ipd_without_rule_is_a_prisoners_dilemma():
    g = gm.game_of("ipd")
    assert gm.tempt(g, Mechanism(), 2) == (3, 2, 1, 0)
    assert gm.dominant(g, Mechanism(), 2)[0] == "D"
    assert gm.nash(g, Mechanism(), 2) == ["DD"]
    assert gm.optimum(g, Mechanism(), 2) == "CC"
    assert gm.grim_delta(3, 2, 1) == 0.5 and gm.tft_delta(3, 2, 1, 0) == 0.5


def test_pgg_without_rule_free_riding_pays_u():
    g = gm.game_of("pgg")
    for k in range(4):
        rest = "C" * k + "D" * (3 - k)
        assert gm.stage(g, Mechanism(), "C" + rest)[0] == 8 * (k + 1)
        assert gm.stage(g, Mechanism(), "D" + rest)[0] == 20 + 8 * k
    assert gm.nash(g, Mechanism(), 4) == ["DDDD"]
    T, R, P, _ = gm.tempt(g, Mechanism(), 4)
    assert gm.grim_delta(T, R, P) == 0.5


def test_ipd_rule_matches_closed_form_and_makes_c_dominant():
    m = rule("ipd")
    g = gm.game_of("ipd")
    k, p = m.contract_strength, m.defection_penalty
    assert gm.stage(g, m, "CD") == pytest.approx([k, 3 - p - k])
    assert gm.stage(g, m, "DD") == pytest.approx([1 - p, 1 - p])
    dom, gains = gm.dominant(g, m, 2)
    assert dom == "C" and gains[0] == pytest.approx(p + k - 1)


def test_pgg_rule_matches_closed_form_and_makes_c_dominant():
    m = rule("pgg")
    g = gm.game_of("pgg")
    u = g.unit()
    gain = (m.cooperation_bonus + m.defection_penalty + m.reputation_strength * m.reputation_decay) * u - u
    dom, gains = gm.dominant(g, m, 4)
    assert dom == "C" and gains == pytest.approx([gain] * 8)
    assert gm.nash(g, m, 4) == ["CCCC"]
