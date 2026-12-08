import importlib.util
from pathlib import Path

import numpy as np
import pytest

from evomech.games import PrisonersDilemma, PublicGoods
from evomech.mechanism import Mechanism

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_saved", ROOT / "scripts" / "check_saved.py")
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)


def test_t_p_matches_table():
    assert cs.t_p(2.776445, 4) == pytest.approx(0.05, abs=1e-5)
    assert cs.t_p(12.7062, 1) == pytest.approx(0.05, abs=1e-4)
    assert cs.t_p(0, 4) == 1


@pytest.mark.parametrize("game", [PrisonersDilemma(), PublicGoods()])
def test_strictly_better_is_bonus_fine_contract_and_reputation_above_one(game):
    assert not cs.strictly_better(Mechanism(), game)
    assert not cs.strictly_better(Mechanism(cooperation_bonus=1.0), game)
    assert cs.strictly_better(Mechanism(cooperation_bonus=1.01), game)
    rng = np.random.default_rng(0)
    for _ in range(300):
        b, p, k, r = rng.uniform(0, 0.8, 4)
        d = rng.uniform(0.1, 1)
        s = b + p + k + r * d
        if abs(s - 1) < 1e-6:
            continue
        m = Mechanism(cooperation_bonus=b, defection_penalty=p, contract_strength=k, reputation_strength=r,
                      reputation_decay=d, information_visibility=int(rng.integers(3)))
        assert cs.strictly_better(m, game) == (s > 1)
