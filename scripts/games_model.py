"""Formal game models of the two social dilemmas (IPD and PGG), with and without the evolved rules.

Every payoff is computed by the project's own code (games.py payoffs, mechanism.py
update_reputation and settle) for one round that starts from the initial
reputation, the same steps run_episode in simulation.py takes. Actions are
reduced to Cooperate / Defect; for the PGG that is contribute 20 / contribute 0.

    python scripts/games_model.py
"""

import itertools
import sys
from pathlib import Path

import pandas as pd
import yaml

from evomech.games import make_game
from evomech.mechanism import INITIAL_REPUTATION, Mechanism, settle, update_reputation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from coalition_collect import RULES, evolved_rule  # noqa: E402
from evolve import GAME_PARAMS  # noqa: E402

CONFIG = yaml.safe_load(open(ROOT / "configs/team_calibrate.yaml"))
DELTA = CONFIG["continuation"]
N_PGG = CONFIG["populations"]["qwen2.5-coder-3b"][0]["count"]  # 4 players, the whole population is one group


def game_of(name):
    return make_game(name, **GAME_PARAMS[name])


def stage(game, mech, moves):
    """Payoff of each player for one round, moves is a string like 'CD'."""
    # the IPD pair is passed as the whole population (n = 2, run_episode uses 4), which only matters for the
    # reputation term, so this is exact while reputation_strength is 0 (both IPD rules here)
    actions = [game.full_cooperation if a == "C" else game.full_defection for a in moves]
    ids = list(range(len(moves)))
    levels = {i: game.level(actions[i]) for i in ids}
    base = game.payoffs(actions)
    rep = update_reputation({i: INITIAL_REPUTATION for i in ids}, levels, mech.reputation_decay)
    tr = settle(mech, game, [ids], levels, rep)
    return [base[i] + tr[i].total for i in ids]


def profiles(n):
    return ["".join(p) for p in itertools.product("CD", repeat=n)]


def nash(game, mech, n):
    out = []
    for p in profiles(n):
        pay = stage(game, mech, p)
        ok = True
        for i in range(n):
            q = p[:i] + ("D" if p[i] == "C" else "C") + p[i + 1:]
            if stage(game, mech, q)[i] > pay[i] + 1e-9:
                ok = False
        if ok:
            out.append(p)
    return out


def dominant(game, mech, n):
    # player 0's gain from C over D against every profile of the others
    gains = [stage(game, mech, "C" + rest)[0] - stage(game, mech, "D" + rest)[0] for rest in profiles(n - 1)]
    if min(gains) > 0:
        return "C", gains
    if max(gains) < 0:
        return "D", gains
    return None, gains


def optimum(game, mech, n):
    return max(profiles(n), key=lambda p: sum(stage(game, mech, p)))


def tempt(game, mech, n):
    """T, R, P, S of the symmetric game: lone defector, all C, all D, lone cooperator."""
    T = stage(game, mech, "D" + "C" * (n - 1))[0]
    R = stage(game, mech, "C" * n)[0]
    P = stage(game, mech, "D" * n)[0]
    S = stage(game, mech, "C" + "D" * (n - 1))[0]
    return T, R, P, S


def grim_delta(T, R, P):
    # cooperate forever vs defect once then all-D forever: R/(1-d) >= T + d P/(1-d)
    return max(0.0, (T - R) / (T - P))


def tft_delta(T, R, P, S):
    # Axelrod: neither always-D nor alternating D, C beats TFT against TFT
    return max(0.0, (T - R) / (T - P), (T - R) / (R - S))


def show_ipd(game, mech):
    for a in "CD":
        cells = []
        for b in "CD":
            x, y = stage(game, mech, a + b)
            cells.append(f"({x:7.4f}, {y:7.4f})")
        print(f"    {a}   " + "  ".join(cells))


def show_pgg(game, mech, n):
    print(f"    k others C   payoff if C   payoff if D   D - C")
    for k in range(n):
        rest = "C" * k + "D" * (n - 1 - k)
        c, d = stage(game, mech, "C" + rest)[0], stage(game, mech, "D" + rest)[0]
        print(f"    {k:>10}   {c:11.4f}   {d:11.4f}   {d - c:6.4f}")
    print("    reduced matrix, me vs the other 3 moving together (my payoff, each other's payoff):")
    for a in "CD":
        cells = []
        for b in "CD":
            p = stage(game, mech, a + b * (n - 1))
            cells.append(f"({p[0]:7.4f}, {p[1]:7.4f})")
        print(f"    {a}   " + "  ".join(cells))


def report(name, game, mech, n, label):
    print(f"  [{label}]")
    show_ipd(game, mech) if name == "ipd" else show_pgg(game, mech, n)
    dom, gains = dominant(game, mech, n)
    T, R, P, S = tempt(game, mech, n)
    print(f"    gain from C over D vs each profile of the others: {[round(g, 4) for g in gains]}")
    print(f"    dominant strategy: {dom}   one-shot Nash: {nash(game, mech, n)}   social optimum: {optimum(game, mech, n)}")
    print(f"    T={T:.4f} R={R:.4f} P={P:.4f} S={S:.4f}")
    if dom == "C":
        print(f"    C is dominant, so all-C in every round is a SPE for any delta")
    else:
        g = grim_delta(T, R, P)
        print(f"    grim trigger SPE needs delta >= (T-R)/(T-P) = {g:.4f}; delta={DELTA} -> {DELTA >= g}")
        if name == "ipd":
            t = tft_delta(T, R, P, S)
            print(f"    TFT vs TFT is a NE if delta >= max((T-R)/(T-P), (T-R)/(R-S)) = {t:.4f}; delta={DELTA} -> {DELTA >= t}")


def measured():
    out = []
    cal = pd.read_csv(ROOT / "results/team/calibrate/episodes.csv")
    for (g, pop), part in cal.groupby(["game", "population"]):
        out.append(("results/team/calibrate/episodes.csv", g, pop, "none", part["cooperation"].mean(), len(part)))
    for name, (path, want) in RULES.items():
        check = pd.read_csv(ROOT / path)
        none = check[check["source"] == "hand-picked:none"]["cooperation"].iloc[0]
        chosen = check[(check["source"] == "evolved")
                       & check.apply(lambda r: all(round(r[k], 2) == v for k, v in want.items()), axis=1)]
        out.append((path, name, "llama3.2:3b", "none", none, 5))
        out.append((path, name, "llama3.2:3b", "evolved", chosen["cooperation"].iloc[0], 5))
    return out


def main():
    print(f"continuation delta = {DELTA} (configs/team_calibrate.yaml, told to agents in prompts.py state_lines)")
    for name in ["ipd", "pgg"]:
        game = game_of(name)
        n = 2 if name == "ipd" else N_PGG
        path, want = RULES[name]
        mech = evolved_rule(ROOT / path, want)
        print(f"\n== {name}: {game}, n={n}, incentive unit u={game.unit()}")
        print(f"  evolved rule from {path}: {mech}")
        report(name, game, Mechanism(), n, "no rule")
        report(name, game, mech, n, "evolved rule")
    print("\nmeasured cooperation (discounted mean level, metrics.summarize):")
    for path, g, pop, rule, c, k in measured():
        print(f"  {g}  {pop:<18} {rule:<8} {c:.3f}  ({k} seeds, {path})")


if __name__ == "__main__":
    main()
