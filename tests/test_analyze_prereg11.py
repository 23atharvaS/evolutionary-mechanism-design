import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_prereg11 as ap11  # noqa: E402


def data(gamma):
    rows = [{"model": "Gemma-3-4B", "k": k, "delta": d, "frame": fr, "wording": w}
            for k in (1, 10, 100, 1000) for d in (-1, -0.5, -0.25, -0.1, 0, 0.1, 0.25, 0.5, 1)
            for fr in ("table", "stated") for w in ap11.WORDS]
    p = pd.DataFrame(rows)
    p["f"] = np.where(p.frame == "table", 0.5, -0.5)
    slope = 2.0 * p.k.astype(float) ** gamma  # 2 per unit u at k = 1
    p["p"] = 1 / (1 + np.exp(-(slope * p.delta + 0.5 + 0.3 * p.f + 0.4 * (p.wording == 12))))
    return p


def test_scale_free_data_pass_every_test_and_the_exploratory_fits_are_right():
    p = data(0)
    tests, rmse, _, fits, up, down = ap11.analyse(p, [])
    assert list(tests.verdict) == ["held"] * 3
    assert tests.set_index("hyp").estimate["H27"] == pytest.approx(1, abs=0.01)
    assert up[0] == pytest.approx(2, abs=0.01) and fits.switch.iloc[0] == pytest.approx(-(0.5 + 0.4 / 6) / 2, abs=0.01)
    d = p.assign(excluded=False, label_bias=3.0)
    ex = ap11.exploratory(p, d, []).set_index("what").estimate
    assert ex["gamma (all cells)"] == 0 and ex["switch at k = 1 (units of u)"] < 0 and ex["label bias b (logits), all decisions"] == 3


def test_absolute_data_favour_the_absolute_model_upward():
    tests, *_ = ap11.analyse(data(1), [])
    t = tests.set_index("hyp")
    assert t.estimate["H25"] > 0 and t.verdict["H25"] == "not shown"
