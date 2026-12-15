import asyncio
import random
import sys
from pathlib import Path

from evomech import commons
from evomech.agents import CoPlayer, Observation
from evomech.games import make_game
from evomech.mechanism import INITIAL_REPUTATION, Mechanism, settle
from evomech.prompts import build_messages, history_lines

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_prereg14 as analysis  # noqa: E402

GAME, LABELS = make_game("ipd"), {"C": "A0", "D": "A1"}


def prompt(mechanism, wording=1):
    obs = Observation(agent_id=0, round=1, game=GAME, mechanism=mechanism, n_agents=4, continuation=0, history_window=1,
                      history=[], total_payoff=0.0, reputation=0.5, co_players=[CoPlayer()])
    return build_messages(obs, LABELS, False, "text", wording)[1]["content"]


def test_unenforced_fine_is_stated_the_same_but_never_taken():
    taken, stated = (Mechanism(defection_penalty=0.01, enforced=e) for e in (True, False))
    assert prompt(taken) == prompt(stated)
    args = (GAME, [[0, 1]], {0: 0.0, 1: 1.0}, {0: INITIAL_REPUTATION, 1: INITIAL_REPUTATION})
    assert settle(taken, *args)[0].penalty == 0.01 and settle(stated, *args)[0].penalty == 0


def test_fee_changes_only_the_word():
    for w in range(1, 7):
        fine = prompt(Mechanism(defection_penalty=0.01), w)
        fee = prompt(Mechanism(defection_penalty=0.01, payment_word="fee"), w)
        assert "fine" not in fee and "0.01" in fee
        assert fee == fine.replace("are fined 0.01 points", "pay a fee of 0.01 points").replace("fine", "fee")


def test_history_shows_what_the_defector_kept():
    h = [{"round": 1, "action": "C", "co_actions": ["D"], "base": 0, "penalty": 0.0, "payoff": 0.0, "co_payoffs": [2.99]}]
    m = Mechanism(defection_penalty=0.01, show_other_points=True)
    obs = Observation(agent_id=0, round=2, game=GAME, mechanism=m, n_agents=4, continuation=0.8, history_window=3,
                      history=h, total_payoff=0.0, reputation=0.5, co_players=[CoPlayer()])
    assert history_lines(obs, LABELS)[1].endswith("The other player's total: 2.99.")


def test_stock_arithmetic():
    rng = random.Random(0)
    assert commons.settle(100, [10] * 5, "none", rng) == ([10] * 5, [0.0] * 5, 100)
    assert commons.settle(100, [10, 14, 10, 10, 10], "share_fine", rng) == ([10, 14, 10, 10, 10], [0, 0.4, 0, 0, 0], 92)
    takes, _, after = commons.settle(60, [30] * 5, "none", rng)
    assert sum(takes) == 60 and after == 0


def test_a_run_ends_when_the_stock_is_gone():
    class Client:
        def __init__(self, take):
            self.take = take

        async def chat(self, *args):
            return type("R", (), {"content": f'{{"take": {self.take}}}'})()
    assert len(asyncio.run(commons.play(Client(10), "m", "none", 1))) == 12
    assert len(asyncio.run(commons.play(Client(20), "m", "none", 1))) == 1


def test_bootstrap_p_values():
    up = analysis.effect([[0.3, 0.4, 0.35], [0.2, 0.25, 0.3]])
    flat = analysis.effect([[0.01, -0.01, 0.0], [0.0, 0.02, -0.02]])
    assert analysis.p_above(up[3]) < 0.01 < 0.2 < analysis.p_above(flat[3])
    assert analysis.p_equal(flat[3]) < 0.01 and analysis.p_equal(up[3]) > 0.9


def test_survival_statistics():
    lo, hi = analysis.wilson(0, 30)
    assert abs(lo) < 1e-9 and abs(hi - 0.1135) < 1e-3
    d, lo, hi = analysis.newcombe(25, 30, 0, 30)
    assert lo < d < hi < 1 and hi - lo > 0.1
    # one model, 5 of 5 against 0 of 5: 1 of the 252 ways to split the ten runs
    assert abs(analysis.exact_p([[1] * 5], [[0] * 5]) - 1 / 252) < 1e-12
    assert analysis.exact_p([[0] * 5], [[0] * 5]) == 1
