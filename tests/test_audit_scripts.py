import importlib.util
from pathlib import Path

from evomech.experiment import load_config

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_audit_game", ROOT / "scripts" / "run_audit_game.py")
run_audit_game = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_audit_game)


def test_seed_ranges():
    assert run_audit_game.parse_seeds(["0-59"]) == list(range(60))
    assert run_audit_game.parse_seeds(["100-119"]) == list(range(100, 120))
    assert run_audit_game.parse_seeds(["3", "7-8"]) == [3, 7, 8]


def test_config_cells_match_the_code():
    cfg = load_config(ROOT / "configs" / "audit_game.yaml")
    run_audit_game.check_cells(cfg)
    assert [c for c, s in cfg["cells"].items() if s.get("optional")] == ["C4", "C5"]
