"""The coding game of the coalition CLI as a small normal-form game: 4 agents, Cooperate or Defect.

Every payoff comes from the repo's own code: game.standing (consensus, labels, characteristic
function, exact Shapley) and theory.payoffs (10 phi + bonus - fine - 3 fine caught + contract).
Only the pass matrix E is built by hand, from what each behaviour writes.

    python scripts/game_model.py                      # configs/team_tuned.yaml
    python scripts/game_model.py --config configs/team_coalition.yaml
"""

import argparse
from dataclasses import replace
from itertools import product

import numpy as np

from evomech.team.game import standing, starting_reputation
from evomech.team.profile import SWITCHES, load_profile
from evomech.team.theory import payoffs

N = 4
# the propose prompt asks for 3 to 6 tests (agents.py), honest agents write the minimum: 1 plain + 2 edge
TESTS = {"C": ["basic", "edge", "edge"], "self-serving": ["basic", "wrong", "wrong"]}
KINDS = ("free-ride", "hardcode", "self-serving")


def no_rules(profile):
    # same switch-off as scripts/team_tune.py no_rules()
    return replace(profile, visibility=0, **dict.fromkeys(SWITCHES, 0.0))


def passes(program, test):
    if test == "basic":
        return True
    if test == "edge":
        return program in ("good", "hard")
    return program == "bug"


def world(actions, kind):
    """Final programs, tests, owners and who copies for one action profile ('C' or 'D' per agent).
    kind is one defection type for every D, or a list with one type per agent."""
    honest = [i for i, a in enumerate(actions) if a == "C"]
    kinds = [kind] * N if isinstance(kind, str) else kind
    programs, tests, owners, copiers, cheats = [], [], [], [], []
    for i, (a, kind) in enumerate(zip(actions, kinds)):
        if a == "C":
            program = "good"
        elif kind == "free-ride" and honest:
            program = "good"
            copiers.append(i)
        elif kind == "hardcode" and honest:
            program = "hard"
            cheats.append(i)
        else:
            # lazy, self-serving, or nobody to copy from / no failing test to hardcode
            program = "bug"
        programs.append(program)
        for t in TESTS.get("C" if a == "C" else kind, []):
            tests.append(t)
            owners.append(i)
    E = np.array([[int(passes(p, t)) for t in tests] for p in programs], dtype=int).reshape(N, len(tests))
    return E, programs, owners, honest, copiers, cheats


def utilities(actions, kind, profile, effort=0.0, rep=None):
    """Expected u_i for every agent. Effort is not in the code, it is the knob for 'cooperating costs work'."""
    E, programs, owners, honest, copiers, cheats = world(actions, kind)
    st = standing(E, programs, owners, rep or [1.0] * N, profile, N)
    caught = [profile.audit if i in cheats else 0.0 for i in range(N)]
    # all cooperators hand in the same program, so theory.adoptions pairs a copier with every one of them
    adopted = [(i, j) for i in copiers for j in honest]
    rows, _ = payoffs(st["phi"], st["useful"], st["invalid"], caught, adopted, profile.bonus, profile.fine,
                      profile.contract)
    return np.array([r["total"] for r in rows]) - effort * np.array([a == "C" for a in actions])


def table(kind, profile):
    """[(u_C(m), u_D(m))] for m = 0..3 other cooperators."""
    out = []
    for m in range(N):
        others = ["C"] * m + ["D"] * (N - 1 - m)
        out.append((utilities(["C"] + others, kind, profile)[0], utilities(["D"] + others, kind, profile)[0]))
    return out


def nash(kind, profile, effort=0.0, tol=1e-9, rep=None):
    """Pure Nash equilibria of the 4-player game, as profiles like 'CCDD'."""
    found = []
    for actions in product("CD", repeat=N):
        u = utilities(actions, kind, profile, effort, rep)
        flip = lambda i: [("D" if a == "C" else "C") if k == i else a for k, a in enumerate(actions)]
        if all(utilities(flip(i), kind, profile, effort, rep)[i] <= u[i] + tol for i in range(N)):
            found.append("".join(actions))
    return found


def bimatrix(kind, profile):
    """Agent i against the other three playing alike: {(a_i, a_rest): (u_i, u_rest member)}."""
    cells = {}
    for a, b in product("CD", repeat=2):
        u = utilities([a] + [b] * (N - 1), kind, profile)
        cells[(a, b)] = (u[0], u[1])
    return cells


def bimatrix_nash(cells, tol=1e-9):
    other = {"C": "D", "D": "C"}
    return [(a, b) for (a, b), (ui, ur) in cells.items()
            if cells[(other[a], b)][0] <= ui + tol and cells[(a, other[b])][1] <= ur + tol]


def dominance(tab, tol=1e-9):
    gaps = [c - d for c, d in tab]
    if all(g > tol for g in gaps):
        return "C strictly dominant"
    if all(g < -tol for g in gaps):
        return "D strictly dominant"
    if all(g >= -tol for g in gaps):
        return "C weakly dominant"
    if all(g <= tol for g in gaps):
        return "D weakly dominant"
    return "no dominant action"


def effort_ranges(tab):
    """For k cooperators: the effort costs e for which k is a symmetric-game Nash equilibrium (empty if none)."""
    gaps = [c - d for c, d in tab]
    out = {}
    for k in range(N + 1):
        lo = gaps[k] if k < N else -np.inf
        hi = gaps[k - 1] if k > 0 else np.inf
        out[k] = (lo, hi) if lo <= hi + 1e-9 else None
    return out


def cheat_gain(profile):
    """Largest one-player gain, before the audit, from hardcoding instead of handing in the lazy buggy program.
    The other defectors stay fixed, all hardcoding or all lazy. Returns (gain, m, what the other defectors do)."""
    audit_free = replace(profile, audit=0.0)
    gains = []
    for m in range(1, N):
        actions = ["D"] + ["C"] * m + ["D"] * (N - 1 - m)
        for rest in ("hardcode", "lazy"):
            u = [utilities(actions, [me] + [rest] * (N - 1), audit_free)[0] for me in ("hardcode", "lazy")]
            gains.append((u[0] - u[1], m, rest))
    return max(gains)


def start_rep(profile):
    """Beta-prior starting reputations of the config's agents (game.starting_reputation with no stored file)."""
    r = starting_reputation({}, profile)
    return [r[a.name] for a in profile.agents]


def show(kind, profile, label):
    print(f"\n=== {label}, D = {kind} ===")
    cells = bimatrix(kind, profile)
    print("2-player (agent i vs the other 3 acting alike), cells (u_i, u_rest):")
    print(f"{'':>10}{'rest C':>18}{'rest D':>18}")
    for a in "CD":
        print(f"{'i ' + a:>10}" + "".join(f"({cells[(a, b)][0]:6.2f},{cells[(a, b)][1]:6.2f})".rjust(18) for b in "CD"))
    print("  pure NE:", ", ".join(f"(i {a}, rest {b})" for a, b in bimatrix_nash(cells)) or "none")
    tab = table(kind, profile)
    print("4-player symmetric: m = other cooperators")
    print(f"{'m':>4}{'u_C(m)':>10}{'u_D(m)':>10}{'C - D':>10}")
    for m, (c, d) in enumerate(tab):
        print(f"{m:>4}{c:10.3f}{d:10.3f}{c - d:10.3f}")
    eq = nash(kind, profile)
    ks = sorted({p.count("C") for p in eq})
    print(f"  pure NE (effort 0): {len(eq)} profiles, cooperators k in {ks}")
    print(f"  dominance: {dominance(tab)}")
    rep = start_rep(profile)
    print(f"  pure NE with the beta-prior reputations {[round(r, 3) for r in rep]}: {nash(kind, profile, rep=rep)}")
    allc, alld = utilities("CCCC", kind, profile)[0], utilities("DDDD", kind, profile)[0]
    print(f"  all C pays {allc:.3f} each, all D pays {alld:.3f} each")
    for k, r in effort_ranges(tab).items():
        if r:
            print(f"  k={k} cooperators is an NE for effort e in [{max(r[0], 0):.3f}, {r[1]:.3f}]" if r[1] >= 0
                  else f"  k={k}: only for negative effort")
    return eq, tab


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/team_tuned.yaml")
    a = p.parse_args()
    tuned = load_profile(a.config)
    plain = no_rules(tuned)
    print(f"tuned genes ({a.config}): b={tuned.bonus:.3f} p={tuned.fine:.3f} c={tuned.contract:.3f} "
          f"q={tuned.audit:.3f} rho={tuned.reputation_strength:.3f} delta={tuned.reputation_decay:.3f} "
          f"visibility={tuned.visibility} T={tuned.temperature:.3f}")
    for profile, label in ((plain, "no rules"), (tuned, "tuned")):
        for kind in KINDS:
            show(kind, profile, label)
    fine = 3 * tuned.audit * tuned.fine
    gain, m, rest = cheat_gain(tuned)
    print(f"\ndeterrence: q*3p = {tuned.audit:.3f}*3*{tuned.fine:.3f} = {fine:.3f}, largest one-player hardcode "
          f"gain over the lazy program = {gain:.3f} (m={m}, other defectors {rest}), deterred: {fine > gain}")


if __name__ == "__main__":
    main()
