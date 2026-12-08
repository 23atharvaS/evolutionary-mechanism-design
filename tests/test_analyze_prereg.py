import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_prereg as ap  # noqa: E402


def test_anchor_recovers_the_intercept():
    offset = np.linspace(-2, 2, 18)
    assert ap.anchor(offset, ap.sigma(offset + 0.7)) == pytest.approx(0.7, abs=1e-6)


def test_column_shift_k_values():
    assert ap.K == pytest.approx({"a0": 1 / 3, "a4": 5 / 7, "a12": 13 / 15})
