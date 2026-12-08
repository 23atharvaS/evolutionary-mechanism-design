import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_scale as sc  # noqa: E402


def cells(gamma):
    rows = [{"delta": d, "k": k, "f": f, "frame": "table" if f > 0 else "stated"}
            for d in (-1, -0.5, -0.25, -0.1, 0, 0.1, 0.25, 0.5, 1) for k in sc.KS for f in (-0.5, 0.5)]
    p = pd.DataFrame(rows)
    # lambda 2 per unit at k = 1 and a bias toward C of 0.5 logits
    p["p"] = 1 / (1 + np.exp(-(2 * p.delta * p.k.astype(float) ** gamma + 0.5 + 0.3 * p.f)))
    return p


@pytest.mark.parametrize("gamma", [0, 1])
def test_profile_recovers_absolute_and_proportional(gamma):
    out = sc.profile(cells(gamma))
    assert out["gamma"] == pytest.approx(gamma, abs=0.1)
    # positive d_aic means the proportional model fits better
    assert (out["d_aic"] > 0) == (gamma == 0)


def test_switch_in_units_of_u():
    s = sc.switch(cells(0))
    assert s["switch"] == pytest.approx(-0.25, abs=0.01)
