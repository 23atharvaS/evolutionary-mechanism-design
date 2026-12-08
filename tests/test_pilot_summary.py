import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pilot_summary", ROOT / "scripts" / "pilot_summary.py")
ps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ps)

C, D = True, False


def test_strategies_follow_their_rules():
    other = [C, D, C, C, C]
    tft = [C, C, D, C, C]
    grim = [C, C, D, D, D]
    assert ps.match_shares(tft, other)["TFT"] == 1
    assert ps.match_shares(grim, other)["Grim"] == 1
    assert ps.match_shares(grim, other)["TFT"] == 0.6
    assert ps.match_shares([C] * 5, other)["ALLC"] == 1
    assert ps.match_shares([D] * 5, other)["ALLD"] == 1


def test_wsls_and_grim_use_both_players():
    # WSLS: CC stay C, CD switch to D, DC stay D, DD switch to C
    own, other = [C, C, D, D, C], [C, D, C, D, C]
    assert ps.match_shares(own, other)["WSLS"] == 1
    # Grim also stops cooperating after its own defection
    assert not ps.prescribed("Grim", [D], [C], 1)
