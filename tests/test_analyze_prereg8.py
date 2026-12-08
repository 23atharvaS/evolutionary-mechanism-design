import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_prereg8 as ap8  # noqa: E402


def cells(gamma, lam=3.0):
    rows = [{"base": "ipd", "model": "m", "k": k, "delta": d, "frame": fr, "f": f, "wording": w}
            for k in (1, 10, 100, 1000) for d in (-1, -0.5, -0.25, -0.1, 0, 0.1, 0.25, 0.5, 1)
            for fr, f in (("table", 0.5), ("stated", -0.5)) for w in (4, 5, 6)]
    p = pd.DataFrame(rows)
    p["p"] = 1 / (1 + np.exp(-(lam * p.delta * p.k.astype(float) ** gamma + 0.4 * p.wording - 1.5 + 0.2 * p.f)))
    return p


PAR = pd.DataFrame([{"game": "ipd", "model": "m", "lambda_u": 3.0, "b0_u": 0.0, "bf_u": 0.2,
                     "lambda_abs": 3.0, "b0_abs": 0.0, "bf_abs": 0.2}]).set_index(["game", "model"])


@pytest.mark.parametrize("gamma", [0, 1])
def test_anchored_predictions_pick_the_true_model(gamma):
    pred = ap8.predict(cells(gamma), PAR)
    ru, ra, p, _ = ap8.rmse_test(pred[pred.k > 1], 0)
    # the anchors absorb the wording shifts, so the true model predicts (almost) exactly
    assert (ru < ra) == (gamma == 0) and min(ru, ra) < 1e-6


def test_largest_rise_cell():
    g = pd.DataFrame({"delta": [-1, -0.5, 0, 0.5], "p": [0.1, 0.2, 0.8, 0.9]})
    assert ap8.largest_rise(g) == 0
