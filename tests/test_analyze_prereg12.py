import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_prereg12 as ap12  # noqa: E402


def data():
    rows = [{"model": m, "k": k, "delta": d, "frame": fr, "wording": w}
            for m in ("sloped", "flat") for k in (1, 10, 100, 1000)
            for d in (-1, -0.5, -0.25, -0.1, 0, 0.1, 0.25, 0.5, 1) for fr in ("table", "stated") for w in ap12.WORDS]
    p = pd.DataFrame(rows)
    p["f"] = np.where(p.frame == "table", 0.5, -0.5)
    slope = np.where(p.model == "sloped", 2.0, 0.0)  # per unit u, the same at every k
    p["p"] = 1 / (1 + np.exp(-(slope * p.delta + 0.5 + 0.3 * p.f + 0.4 * (p.wording == 12))))
    return p


def test_sloped_model_holds_and_flat_model_is_not_testable():
    p = data()
    tests, rmse, pooled, fits, preds, ups = ap12.analyse(p, [])
    t = tests.set_index(["hyp", "unit"])
    for h in ("H28", "H29", "H30"):
        assert t.verdict[h, "sloped"] == "held"
        assert t.verdict[h, "flat"] == "not testable" and np.isnan(t.p_holm[h, "flat"])
    assert set(pooled[pooled["pooled over"] == "testable models"].models) == {1}
    ex = ap12.exploratory(p, []).set_index("model")
    assert ex.gamma["sloped"] == 0 and abs(ex.shift_k1000_minus_k1["sloped"]) < 1e-9
