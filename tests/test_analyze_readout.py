import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("analyze_readout", ROOT / "scripts" / "analyze_readout.py")
ar = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ar)


def test_histories_split_p_by_the_partners_last_move():
    # agent 0 has P(C) 0.9 after the partner played C and 0.2 after D
    partner = [1, 0, 1, 0]
    rows = []
    for r in range(1, 5):
        rows.append({"game": "ipd", "population": "x+x", "seed": 0, "agent_id": 1, "round": r, "level": partner[r - 1],
                     "p_c": 0.5, "model": "x"})
        p = 0.5 if r == 1 else (0.9 if partner[r - 2] == 1 else 0.2)
        rows.append({"game": "ipd", "population": "x+x", "seed": 0, "agent_id": 0, "round": r, "level": 1, "p_c": p,
                     "model": "x"})
    h = ar.histories(pd.DataFrame(rows))
    a0 = h.iloc[0]
    assert len(h) == 2
    assert a0.after_c == pytest.approx(0.9) and a0.after_d == pytest.approx(0.2) and a0["first"] == 0.5
