import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("analyze_experiments", ROOT / "scripts" / "analyze_experiments.py")
ae = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ae)


@pytest.mark.parametrize("game", ["pd", "pgg"])
def test_fit_recovers_lambda_and_beta(game):
    rng = np.random.default_rng(1)
    u, lam, beta = ae.U[game], 2.0 / ae.U[game], 0.3 * ae.U[game]
    du = rng.choice([-1, -0.5, 0, 0.5, 1], 20000) * u
    eta = lam * (du + beta)
    support = ae.SUPPORT[game]
    z = eta[:, None] * support
    p = np.exp(z - z.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    t = np.array([rng.choice(support, p=row) for row in p])
    b, _ = ae.fit(np.column_stack([du, np.ones(len(du))]), t, support)
    assert b[0] == pytest.approx(lam, rel=0.1)
    assert b[1] / b[0] == pytest.approx(beta, rel=0.15)


def test_exact_tests():
    assert ae.sign_test([1, 1, 1, 0, -1]) == (3, 4, 5 / 16)
    assert ae.sign_test([0, 0])[2] == 1.0
    assert ae.chi2_sf(3.841459, 1) == pytest.approx(0.05, abs=1e-5)
    assert ae.chi2_sf(5.991465, 2) == pytest.approx(0.05, abs=1e-5)
    assert ae.boot_p([1, 2, -1, np.nan], lambda x: x <= 0) == pytest.approx(3 / 5)
