from dataclasses import replace
from pathlib import Path

import pytest

from evomech.team.agents import TeamAgent
from evomech.team.profile import (GENES, QWEN3, Profile, from_vector, load_profile, rule_lines, save_profile, tidy,
                                  to_vector, with_agents)

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "team.yaml"


def test_config_is_the_default_profile():
    p = load_profile(CONFIG)
    # priors come from the calibration games (scripts/team_priors.py), everything else is the default
    assert p == replace(Profile(), priors=p.priors)
    assert [a.name for a in p.agents] == ["A", "B", "C", "D"]
    assert p.agents[2] == TeamAgent("C", QWEN3, 3)
    assert set(p.priors) == {"qwen2.5-coder:3b", QWEN3} and all(0 <= c <= 1 for c in p.priors.values())


def test_save_load_round_trip(tmp_path):
    p = replace(load_profile(CONFIG), bonus=0.35, visibility=2, priors={"qwen3:4b": 0.62})
    path = tmp_path / "sub" / "team.yaml"
    save_profile(p, path)
    assert load_profile(path) == p
    assert "mechanism:" in path.read_text()


def test_vector_round_trip_and_clamp():
    v = [0.5, 1.5, 0.2, 2.0, 0.3, 2.0, 0.9, 0.4]
    p = from_vector(v)
    assert to_vector(p) == v and isinstance(p.visibility, int)
    assert p.agents == Profile().agents
    clamped = from_vector([3, -1, 0, 0, 0, 1.6, 2, 0])
    assert to_vector(clamped) == [2.0, 0.0, 0.0, 0.0, 0.1, 2.0, 1.0, 0.2]
    with pytest.raises(ValueError):
        from_vector([1.0] * (len(GENES) - 1))


def test_from_vector_keeps_the_base():
    base = with_agents(Profile(), ["A", "C"])
    p = from_vector([1, 1, 1, 1, 0.5, 0, 0.5, 0.5], base)
    assert [a.name for a in p.agents] == ["A", "C"] and p.max_tests == base.max_tests


def test_tidy_switches_off_weak_rules():
    v = tidy([0.05, 0.09, 0.5, 0.01, 0.12, 1.4, 0.08, 0.25])
    assert v == [0.0, 0.0, 0.5, 0.0, 0.12, 1.0, 0.0, 0.25]
    assert tidy([0.1, 2, 2, 2, 1, 2.6, 1, 1]) == [0.1, 2.0, 2.0, 2.0, 1.0, 2.0, 1.0, 1.0]


def test_bad_genes_are_rejected():
    with pytest.raises(ValueError):
        Profile(audit=1.5)
    with pytest.raises(ValueError):
        Profile(visibility=1.5)


def test_with_agents_keeps_profile_order():
    p = with_agents(Profile(), ["C", "A"])
    assert [a.name for a in p.agents] == ["A", "C"]
    with pytest.raises(ValueError):
        with_agents(Profile(), ["A", "Z"])


def joined(profile, **kw):
    return "\n".join(rule_lines(profile, "A", **kw))


def test_rule_lines_default_profile():
    lines = rule_lines(Profile(), "A", reputation=0.734, ledger=2.5)
    text = "\n".join(lines)
    assert lines[0].startswith("The team gets 10 points") and "(Shapley value)" in lines[0]
    assert "earns you 1 points" in text
    assert "costs you 1 points" in text
    assert "30% of final answers are spot-checked" in text and "If caught, you pay 3 points." in text
    assert "you pay them 0.5 points" in text
    assert "Your reputation (0.73) carries over" in text
    assert lines[-1] == "Your points so far: 2.5."
    assert len(lines) == 7


def test_rule_lines_switch_off_by_gene():
    base = Profile()
    assert "earns you" not in joined(replace(base, bonus=0))
    assert "If caught, it is reported." in joined(replace(base, fine=0))
    assert "contradicts" not in joined(replace(base, fine=0))
    assert "spot-checked" not in joined(replace(base, audit=0))
    assert "teammate's code" not in joined(replace(base, contract=0))
    assert "reputation" not in joined(replace(base, reputation_strength=0), reputation=0.5)
    assert "Your reputation carries over" in joined(base)
    off = replace(base, bonus=0, fine=0, audit=0, contract=0, reputation_strength=0, visibility=0)
    assert len(rule_lines(off, "A", ledger=4, everyone={"A": (4, 1)})) == 1


def test_rule_lines_visibility():
    everyone = {"A": (2.5, 1.0), "B": (-1, 0.42)}
    assert "points so far" not in joined(replace(Profile(), visibility=0), ledger=2.5).lower()
    one = joined(Profile(), ledger=2.5, everyone=everyone)
    assert "Your points so far: 2.5." in one and "- B" not in one
    two = rule_lines(replace(Profile(), visibility=2), "A", ledger=2.5, everyone=everyone)
    assert two[-3:] == ["Points so far and reputation of every member:",
                        "- A (you): 2.5 points, reputation 1.",
                        "- B: -1 points, reputation 0.42."]
    assert "Your points so far" not in "\n".join(two)
