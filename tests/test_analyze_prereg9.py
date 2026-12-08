import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_prereg9 as ap9  # noqa: E402


def data(gamma):
    rows = [{"model": "m", "k": k, "delta": d, "frame": fr, "wording": w}
            for k in (1, 100, 1000) for d in (-1, -0.5, -0.25, -0.1, 0, 0.1, 0.25, 0.5, 1)
            for fr in ("table", "stated") for w in (7, 8, 9)]
    p = ap9.cells(pd.DataFrame(rows))
    # lambda 2 per unit at k = 1, a wording shift and a presentation term
    p["p"] = 1 / (1 + np.exp(-(2 * p.delta * p.k.astype(float) ** gamma + 0.5 + 0.3 * p.f + 0.4 * p.w9)))
    return p


@pytest.mark.parametrize("gamma", [0, 1])
def test_the_true_model_predicts_best_and_the_slope_ratio_is_right(gamma):
    p = data(gamma)
    one, big = p[p.k == 1], p[p.k == 1000]
    b = ap9.slope_fit(one)
    assert b[0] == pytest.approx(2, abs=0.01)
    pr = ap9.predict(p, b).query("k > 1")
    ru, ra, _, _ = ap9.rmse_test(pr, 0)
    assert (ru < ra) == (gamma == 0)
    if gamma == 0:
        assert ap9.slope_fit(big)[0] / b[0] == pytest.approx(1, abs=0.01)
