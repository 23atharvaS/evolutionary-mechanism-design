import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_prereg10 as ap10  # noqa: E402


def data(gamma, words=(10, 11, 12)):
    rows = [{"model": "m", "k": k, "delta": d, "frame": fr, "wording": w}
            for k in (1, 10, 1000) for d in (-1, -0.5, -0.25, -0.1, 0, 0.1, 0.25, 0.5, 1)
            for fr in ("table", "stated") for w in words]
    p = pd.DataFrame(rows)
    p["f"] = np.where(p.frame == "table", 0.5, -0.5)
    # slope 2 per unit u at k = 1000 either way: fixed per unit (gamma 0) or fixed per point (gamma 1)
    slope = 2.0 if gamma == 0 else 2.0 / 1000 * p.k
    p["p"] = 1 / (1 + np.exp(-(slope * p.delta + 0.5 + 0.3 * p.f + 0.4 * (p.wording == words[-1]))))
    return p


@pytest.mark.parametrize("gamma", [0, 1])
def test_the_true_model_predicts_best_and_the_slope_ratio_is_right(gamma):
    p = data(gamma)
    words = (10, 11, 12)
    b = ap10.slope_fit(p[p.k == 1000], words)
    assert b[0] == pytest.approx(2, abs=0.01)
    ru, ra, _, _ = ap10.rmse_test(ap10.predict(p, b, words).query("k < 1000"), 0)
    assert (ru < ra) == (gamma == 0)
    ratio = b[0] / ap10.slope_fit(p[p.k == 1], words)[0]
    assert ratio == pytest.approx(1 if gamma == 0 else 1000, rel=0.02)


def test_pooled_ratio_is_one_when_the_slope_is_per_unit():
    out = ap10.pooled_ratio(data(0), data(0, (7, 8, 9)))
    assert out.cells_k1.item() == 108 and out.ratio.item() == pytest.approx(1, abs=0.01)
