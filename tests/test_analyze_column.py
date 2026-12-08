import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_column as col  # noqa: E402

GAMES = ["ipd_k1", "ipd_k10", "ipd_k1000", "ipd_c100", "ipd_a2", "ipd_a6", "ipd_a18", "ipd_b-2"]


def test_payoffs_k_and_range():
    p = col.add_payoffs(pd.DataFrame({"game": GAMES}))
    assert p.u.tolist() == [1, 10, 1000, 1, 1, 1, 1, 1]
    assert p["range"].tolist() == [3, 30, 3000, 3, 5, 9, 21, 5]
    assert p.K.tolist() == pytest.approx([1 / 3, 1 / 3, 1 / 3, 1 / 3, 0.6, 7 / 9, 19 / 21, 0.6])


@pytest.mark.parametrize("truth", ["range", "per u"])
def test_compare_picks_the_model_that_made_the_data(truth):
    rows = [{"game": g, "delta": d, "f": f} for g in GAMES for d in (-1, -0.5, -0.25, -0.1, 0, 0.1, 0.25, 0.5, 1)
            for f in (-0.5, 0.5)]
    p = col.add_payoffs(pd.DataFrame(rows))
    p["p"] = 1 / (1 + np.exp(-(6 * col.XS[truth](p)[0] + 0.8 + 0.3 * p.f)))
    out = col.compare(p)
    assert (out["d_aic_u"] > 0) == (truth == "range")
    assert out["d_aic_abs"] > 0 if truth == "range" else True


def test_k_bias_model_recovers_beta_k():
    rows = [{"game": g, "delta": d, "f": f} for g in GAMES for d in (-1, -0.5, -0.25, -0.1, 0, 0.1, 0.25, 0.5, 1)
            for f in (-0.5, 0.5)]
    p = col.add_payoffs(pd.DataFrame(rows))
    p["p"] = 1 / (1 + np.exp(-(3 * p.delta + 2 * p.K + 0.2 + 0.3 * p.f)))
    out = col.compare(p)
    assert out["beta_K"] == pytest.approx(2, abs=0.05)
    assert min(out[f"d_aic_K_{n}"] for n in ("absolute", "per u", "range")) > 0
