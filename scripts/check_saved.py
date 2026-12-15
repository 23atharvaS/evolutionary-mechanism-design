"""Recomputes the planning numbers of the named vs paid experiment from saved data, with no new runs.

- fine sweep (Llama IPD, 4 agents): none, fine 0.01 and fine 1, overall and per label half
- the bonus step at the shown "1" in the IPD search
- PGG cooperation of the search rules where contributing is strictly better in one round
- R^2 of the always-defect agent's gain on the genome

    python scripts/check_saved.py

Only reads results/. Cooperation is the 0.8^(t-1) weighted measure from metrics.py.
"""

import json
from math import lgamma, pi, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from evomech.games import PrisonersDilemma, PublicGoods
from evomech.mechanism import GENES, INITIAL_REPUTATION, Mechanism, settle, update_reputation
from evomech.metrics import round_weights
from evomech.prompts import fmt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FINES = ["none", "p0.01", "p1"]


def t_p(t, df):
    """Two-sided p of Student's t (numpy has no t distribution, so the density is integrated)."""
    x = np.linspace(0, abs(t), 200001)
    pdf = np.exp(lgamma((df + 1) / 2) - lgamma(df / 2)) / sqrt(df * pi) * (1 + x * x / df) ** (-(df + 1) / 2)
    return max(0.0, 1 - 2 * np.trapezoid(pdf, x))


def paired_p(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    t = d.mean() / (d.std(ddof=1) / sqrt(len(d)))
    return t, t_p(t, len(d) - 1)


def own_points(m, game, mine, other, n=4):
    """Points of player 0 in one round when the other players all play `other`, as simulation.py pays them."""
    acts = [mine] + [other] * (n - 1)
    levels = {i: game.level(a) for i, a in enumerate(acts)}
    rep = update_reputation({i: INITIAL_REPUTATION for i in levels}, levels, m.reputation_decay)
    group = [0, 1] if game.name == "ipd" else list(range(n))
    base = game.payoffs([acts[i] for i in group])[0]
    return base + settle(m, game, [group], levels, rep)[0].total


def strictly_better(m, game):
    # points are linear in every player's level, so checking the two extreme profiles of the others is enough
    full, zero = game.full_cooperation, game.full_defection
    return min(own_points(m, game, full, o) - own_points(m, game, zero, o) for o in (full, zero)) > 1e-9


def weighted(d, keys):
    g = d.assign(wl=d.level * d.w).groupby(keys)[["wl", "w"]].sum()
    return (g.wl / g.w).unstack()


def fine_sweep():
    run = RES / "fine_sweep"
    cfg = json.loads((run / "run.json").read_text())["config"]
    ep = pd.read_csv(run / "episodes.csv").query("population == 'llama3.2-3b'")
    coop = ep.pivot(index="seed", columns="mechanism", values="cooperation")
    print(f"Fine sweep, Llama IPD, 4 agents, seeds {list(coop.index)} (plan: 0.492 / 0.656 / 0.761, p 0.002)")
    print("  cooperation: " + "  ".join(f"{m} {coop[m].mean():.3f}" for m in FINES))
    t, p = paired_p(coop["p0.01"], coop["none"])
    print(f"  p0.01 - none: {(coop['p0.01'] - coop['none']).mean():+.3f}, paired t = {t:.2f}, df {len(coop) - 1}, p = {p:.4f}")

    d = pd.read_json(run / "decisions.jsonl", lines=True).query("population == 'llama3.2-3b'")
    d["w"] = round_weights(cfg["rounds"], cfg["continuation"])[d["round"] - 1]
    assert np.allclose(weighted(d, ["seed", "mechanism"])[coop.columns], coop), "decisions do not match episodes.csv"

    print("  by label half (coop_label in decisions.jsonl = the label that means C; plan, weighted: A0 0.09 -> 0.39, A1 0.90 to 0.93)")
    for label, half in d.groupby("coop_label"):
        w = weighted(half, ["seed", "mechanism"])
        raw = half.groupby(["seed", "mechanism"])["level"].mean().unstack()
        t, p = paired_p(w["p0.01"], w["none"])
        print(f"    C = {label}, weighted:   " + "  ".join(f"{m} {w[m].mean():.3f}" for m in FINES) +
              f"   p0.01 vs none t = {t:.2f}, p = {p:.4f}")
        print(f"    C = {label}, unweighted: " + "  ".join(f"{m} {raw[m].mean():.3f}" for m in FINES))


def bonus_step():
    ev = pd.read_csv(RES / "evolve_ipd" / "evaluated.csv")
    u = PrisonersDilemma().unit()
    only = ev[(ev.rules == 1) & (ev.cooperation_bonus > 0)].copy()
    # the prompt says "a bonus of {fmt(b * u)} points", so this is the number the model reads
    only["shown"] = [float(fmt(b * u)) for b in only.cooperation_bonus]
    print(f"\nIPD search, bonus as the only rule ({len(only)} of {len(ev)} rows; shown = fmt(bonus x u), u = {fmt(u)})")
    print(f"  no rule: {ev[ev.rules == 0].cooperation.mean():.3f} (plan: 0.46)")
    for name, part in (("shown below 1", only[only.shown < 1]), ('shown "1"', only[only.shown == 1]),
                       ("shown above 1", only[only.shown > 1])):
        print(f"  {name:<14} {len(part):>2} rows, bonus {part.cooperation_bonus.min():.4f} to "
              f"{part.cooperation_bonus.max():.4f}: cooperation {part.cooperation.min():.3f} to "
              f"{part.cooperation.max():.3f}, mean {part.cooperation.mean():.3f}")
    print("  (plan: below 1 about 0.40-0.45, shown 1 about 0.77)")
    near = only[only.shown.between(0.97, 1.03)].groupby("shown").cooperation.agg(["size", "min", "max"])
    print("  near 1: " + " | ".join(f"{fmt(s)}: n {int(r['size'])}, {r['min']:.3f}-{r['max']:.3f}" for s, r in near.iterrows()))


def pgg_dominance():
    game = PublicGoods()
    ev = pd.read_csv(RES / "evolve_pgg" / "evaluated.csv")
    ev["strict"] = [strictly_better(Mechanism.from_vector(x), game) for x in ev[list(GENES)].to_numpy()]
    dom = ev[ev.strict]
    no_rep = ev[ev.cooperation_bonus + ev.defection_penalty + ev.contract_strength > 1]
    print(f"\nPGG search, contributing strictly better in one round, from settle ({len(ev)} rows, "
          f"{len(ev.drop_duplicates(list(GENES)))} different rules)")
    print(f"  {len(dom)} rows ({len(dom.drop_duplicates(list(GENES)))} different rules): mean cooperation "
          f"{dom.cooperation.mean():.3f} (plan: 708 rules, 0.57)")
    print(f"  without the same-round reputation payment (b + p + k > 1): {len(no_rep)} rows, mean {no_rep.cooperation.mean():.3f}")
    print(f"  all other rows: {len(ev) - len(dom)}, mean {ev[~ev.strict].cooperation.mean():.3f}")


def gain_r2():
    print("\nR^2 of a linear fit of the always-defect agent's gain (exploitability, u per round) on the rule genes")
    for game, plan in (("ipd", 0.992), ("pgg", 0.995)):
        ev = pd.read_csv(RES / f"evolve_{game}" / "evaluated.csv")
        y = ev.exploitability.to_numpy()
        out = []
        for cols in (list(GENES), ["cooperation_bonus", "defection_penalty", "contract_strength", "reputation_strength"]):
            X = np.column_stack([np.ones(len(ev)), ev[cols].to_numpy()])
            res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
            out.append(1 - res @ res / ((y - y.mean()) @ (y - y.mean())))
        print(f"  {game}: all 6 genes {out[0]:.4f}, the 4 strengths only {out[1]:.4f}, {len(ev)} rows (plan: {plan})")


if __name__ == "__main__":
    fine_sweep()
    bonus_step()
    pgg_dominance()
    gain_r2()
