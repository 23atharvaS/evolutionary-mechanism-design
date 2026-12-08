import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("analyze_label_artifact", ROOT / "scripts" / "analyze_label_artifact.py")
la = importlib.util.module_from_spec(spec)
spec.loader.exec_module(la)


def test_s_without_bias_is_the_logistic():
    x = np.linspace(-6, 6, 13)
    assert np.allclose(la.s_balanced(x, 0), la.sigmoid(x))


def test_s_is_half_at_x_zero_and_goes_to_half_for_large_bias():
    assert np.allclose(la.s_balanced(0, np.array([0.5, 3, 20])), 0.5)
    assert abs(la.s_balanced(3, 40) - 0.5) < 1e-9
    assert np.isclose(la.s_balanced(1.2, 2.5), la.s_balanced(1.2, -2.5))


def test_s_is_the_mean_of_the_two_mapping_probabilities():
    # C-logit is x + b when C is shown as A1 and x - b when C is shown as A0
    c_a0, c_a1 = -1.6, 1.4
    x, b = (c_a0 + c_a1) / 2, (c_a1 - c_a0) / 2
    assert np.isclose(la.s_balanced(x, b), (la.sigmoid(c_a0) + la.sigmoid(c_a1)) / 2)


def test_slope_matches_the_derivative_and_shrinks_with_bias():
    x, h = 0.7, 1e-5
    for b in (0, 1, 2.5, 5):
        num = (la.s_balanced(x + h, b) - la.s_balanced(x - h, b)) / (2 * h)
        assert np.isclose(la.slope_balanced(x, b), num, atol=1e-8)
    slopes = [la.slope_balanced(0, b) for b in (0, 1, 2.5, 5, 15)]
    assert all(a > b for a, b in zip(slopes, slopes[1:]))


def test_incentive_effect_is_attenuated_by_the_bias():
    # two cells, delta -1 with x = -1 and delta +1 with x = +1, both with b = 3
    t = pd.DataFrame({"delta": [-1.0, 1.0], "x": [-1.0, 1.0]})
    t["sx"], t["S"] = la.sigmoid(t.x), la.s_balanced(t.x, 3)
    debiased, sampled = la.effect(t, "sx"), la.effect(t, "S")
    assert np.isclose(debiased, la.sigmoid(1) - la.sigmoid(-1))
    assert np.isclose(sampled, la.s_balanced(1, 3) - la.s_balanced(-1, 3))
    assert 0 < sampled / debiased < 0.5


def test_fit_stats():
    obs = np.array([0.1, 0.4, 0.8])
    s = la.fit_stats(obs, obs)
    assert np.isclose(s["r"], 1) and s["mae"] == 0 and np.isclose(s["slope"], 1)
    s = la.fit_stats(obs, np.full(3, 0.5))
    assert np.isnan(s["r"]) and np.isnan(s["slope"]) and np.isclose(s["mae"], 0.8 / 3)


def test_truncate_keeps_only_the_leading_label_past_top_p():
    assert np.allclose(la.truncate([0.95, 0.5, 0.05, 0.85], 0.9), [1.0, 0.5, 0.0, 0.85])
