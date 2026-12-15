"""Analysis of Experiments 14 to 17, as pre-registered in docs/research/preregistration_exp14_17.md.

    python scripts/analyze_prereg14.py   -> results/prereg14_17/analysis.txt, cells.csv

Every bootstrap resamples cells, seeds or runs within each model (10,000 draws), then averages the models.
Survival is a count of runs. When all runs of a model end the same way the bootstrap has no spread, which does not
mean that there is no uncertainty, so survival uses Newcombe intervals and an exact test within models instead.
"""

import json
from math import comb, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from analyze_experiments import holm

from evomech.commons import MONTHS
from evomech.experiment import load_config

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "prereg14_17"
B, MARGIN = 10_000, 0.10


def boot(groups):
    """Mean over models of the mean of each model, resampled within models."""
    rng = np.random.default_rng(14)
    return np.mean([np.asarray(g, float)[rng.integers(0, len(g), (B, len(g)))].mean(axis=1) for g in groups], axis=0)


def effect(groups):
    draws = boot(groups)
    return np.mean([np.mean(g) for g in groups]), *np.percentile(draws, [2.5, 97.5]), draws


def p_above(draws):
    return (1 + np.sum(draws <= 0)) / (len(draws) + 1)


def p_equal(draws):
    return (1 + max(np.sum(draws <= -MARGIN), np.sum(draws >= MARGIN))) / (len(draws) + 1)


def wilson(k, n, z=1.96):
    """95% Wilson interval of a proportion."""
    mid, half = k + z * z / 2, z * sqrt(k * (n - k) / n + z * z / 4)
    return (mid - half) / (n + z * z), (mid + half) / (n + z * z)


def newcombe(k1, n1, k2, n2):
    """Difference of two proportions with its 95% interval from the two Wilson intervals."""
    p1, p2, (l1, u1), (l2, u2) = k1 / n1, k2 / n2, wilson(k1, n1), wilson(k2, n2)
    return p1 - p2, p1 - p2 - sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), p1 - p2 + sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def exact_p(first, second):
    """One-sided p that the first arm has at least this many successes when arms are shuffled within models."""
    dist = np.array([1.0])
    for a, b in zip(first, second):
        n, m, k = len(a), len(b), int(sum(a) + sum(b))
        dist = np.convolve(dist, [comb(n, x) * comb(m, k - x) / comb(n + m, k) if x <= k else 0 for x in range(n + 1)])
    return float(dist[int(sum(map(sum, first))):].sum())


def lines_of(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def load(res=RES, models=None):
    """cells: experiment, model, arm, unit (wording, seed or run), value; plus the rounds and the months."""
    cells, rounds, months = [], [], []
    for m in models:
        for frame in ("text", "table"):
            d = pd.DataFrame(lines_of(res / m / f"words_{frame}" / "decisions.jsonl"))
            assert d.p_c.notna().all(), f"{m}: a decision without a read-out"
            for (arm, seed), g in d.groupby(["mechanism", "seed"]):
                cells.append(("words", m, arm, seed, g.p_c.mean()))
        for r in lines_of(res / m / "repeated" / "rounds.jsonl"):
            c = r["cooperation"]
            cells += [("late", m, r["mechanism"], r["seed"], np.mean(c[5:])), ("early", m, r["mechanism"], r["seed"], np.mean(c[:5]))]
            rounds += [(m, r["mechanism"], r["seed"], t, x) for t, x in enumerate(c, 1)]
        e = pd.read_csv(res / m / "repeated" / "episodes.csv")
        cells += [("repeated", m, *row) for row in e[["mechanism", "seed", "cooperation"]].itertuples(index=False)]
        d = pd.DataFrame(lines_of(res / m / "commons" / "months.jsonl"))
        for (arm, seed), g in d.groupby(["arm", "seed"]):
            cells += [("survived", m, arm, seed, float(len(g) == MONTHS and g.next_stock.iloc[-1] > 0)),
                      ("months", m, arm, seed, len(g) if g.next_stock.iloc[-1] > 0 else len(g) - 1),
                      ("harvest", m, arm, seed, sum(map(sum, g.takes)) / (50 * MONTHS))]
        months.append(d)
    return (pd.DataFrame(cells, columns=["what", "model", "arm", "unit", "value"]),
            pd.DataFrame(rounds, columns=["model", "arm", "seed", "round", "cooperation"]), pd.concat(months))


def values(cells, what, arm, models):
    c = cells[(cells.what == what) & (cells.arm == arm)]
    return [c[c.model == m].sort_values("unit").value.to_numpy() for m in models]


def contrast(cells, what, a, b, models):
    return effect([x - y for x, y in zip(values(cells, what, a, models), values(cells, what, b, models))])


def after_defector(res, models):
    """Debiased P(C) in the next round after the partner defected, per arm, averaged over models."""
    out = {}
    for arm in ("none", "stated_0.01", "taken_0.01"):
        per = []
        for m in models:
            rows = {(r["seed"], r["agent_id"], r["round"]): r for r in lines_of(res / m / "repeated" / "decisions.jsonl") if r["mechanism"] == arm}
            x = [rows[s, a, t + 1]["p_c"] for (s, a, t), r in rows.items() if r["co_actions"] == ["D"] and (s, a, t + 1) in rows]
            per.append((np.mean(x) if x else np.nan, len(x)))
        out[arm] = per
    return out


def main():
    cfg = load_config(ROOT / "configs" / "prereg14_17.yaml")
    models = [m for m in cfg["models"] if (RES / m / "commons" / "months.jsonl").exists()]
    cells, rounds, months = load(models=models)
    cells.to_csv(RES / "cells.csv", index=False)
    rounds.to_csv(RES / "rounds.csv", index=False)
    out = [f"Models: {', '.join(models)}"]

    def say(x=""):
        out.append(str(x))

    def show(name, e):
        say(f"{name}: {e[0]:+.3f} (95% CI {e[1]:+.3f} to {e[2]:+.3f})")

    for what in ("words", "repeated", "early", "late", "survived", "months", "harvest"):
        t = cells[cells.what == what].pivot_table(index="model", columns="arm", values="value").reindex(models)
        t.loc["average"] = t.mean(skipna=False)
        say(f"\n{what}\n{t.round(3).to_string()}")

    say("\nPre-registered tests")
    w = {a: contrast(cells, "words", a, "none", models) for a in ("fine_0.01", "unrelated", "hidden_0.01", "fine_on_c_0.01", "fee_0.01", "fine_1")}
    late = contrast(cells, "late", "taken_0.01", "stated_0.01", models)

    def survival(a, b):
        x, y = (np.concatenate(values(cells, "survived", arm, models)) for arm in (a, b))
        return newcombe(x.sum(), len(x), y.sum(), len(y))
    stock = survival("share_fine", "none")
    stock_p = exact_p(values(cells, "survived", "share_fine", models), values(cells, "survived", "none", models))
    tests = [("H34a fine 0.01 above no rule", w["fine_0.01"], p_above(w["fine_0.01"][3])),
             ("H34b unrelated sentence equal to no rule", w["unrelated"], p_equal(w["unrelated"][3])),
             ("H34c hidden cost equal to no rule", w["hidden_0.01"], p_equal(w["hidden_0.01"][3])),
             ("H34d fine on cooperating below no rule", w["fine_on_c_0.01"], p_above(-w["fine_on_c_0.01"][3])),
             ("H35 taken above stated, rounds 6 to 10", late, p_above(late[3])),
             ("H37 share and fine above no rule, exact test", stock, stock_p)]
    for (name, e, p), q in zip(tests, holm([p for *_, p in tests])):
        show(name, e)
        say(f"    p {p:.2g}, Holm {q:.2g}, {'holds' if q < 0.05 else 'does not hold'}")
    say(f"    H35 equal within 0.10: p {p_equal(late[3]):.4f}")
    n = 0
    for m in models:
        e = contrast(cells, "repeated", "evolved5", "none", [m])
        ok = e[0] > 0.2 and e[1] > 0
        n += ok and m != "Llama-3.2-3B"
        show(f"H36 {m}: evolved5 minus none", e)
    say(f"    {n} of {len(models) - 1} other models rise by more than 0.20")

    say("\nDescriptions")
    for a in ("fee_0.01", "fine_1"):
        show(f"one round, {a} minus none", w[a])
    show("one round, fine 0.01 minus fee 0.01", contrast(cells, "words", "fine_0.01", "fee_0.01", models))
    show("repeated, taken 0.01 minus none", contrast(cells, "repeated", "taken_0.01", "none", models))
    show("repeated, stated 0.01 minus none", contrast(cells, "repeated", "stated_0.01", "none", models))
    show("repeated, taken 0.01 minus stated 0.01", contrast(cells, "repeated", "taken_0.01", "stated_0.01", models))
    show("repeated, evolved5 minus none", contrast(cells, "repeated", "evolved5", "none", models))
    for m in models:
        show(f"late, {m}, taken minus stated 0.01", contrast(cells, "late", "taken_0.01", "stated_0.01", [m]))
        show(f"repeated, {m}, stated 0.01 minus none", contrast(cells, "repeated", "stated_0.01", "none", [m]))
        if m in cfg["repeated"]["extra_models"]:
            show(f"late, {m}, taken minus stated 1", contrast(cells, "late", "taken_1", "stated_1", [m]))
    for a, b in (("what_if_everyone", "none"), ("share_stated", "none"), ("share_fine", "share_stated"),
                 ("share_fine", "what_if_everyone"), ("share_fine_everyone", "share_fine"), ("share_fine_everyone", "none")):
        show(f"survival, {a} minus {b}", survival(a, b))
    for arm in cfg["commons"]["arms"]:
        x = np.concatenate(values(cells, "survived", arm, models))
        lo, hi = wilson(x.sum(), len(x))
        say(f"survival, {arm}: {int(x.sum())} of {len(x)} (95% CI {lo:.3f} to {hi:.3f})")
    for arm, per in after_defector(RES, models).items():
        say(f"next round after a defector, {arm}: {np.nanmean([x for x, _ in per]):.3f}  " + ", ".join(f"{m} {x:.2f} (n={k})" for m, (x, k) in zip(models, per)))
    f = pd.concat([pd.DataFrame(lines_of(RES / m / "repeated" / "decisions.jsonl")) for m in models])
    say(f"fallback actions: repeated {int(f.get('fallback', pd.Series(dtype=float)).fillna(0).sum())} of {len(f)}, stock {int(months.fallbacks.sum())} of {5 * len(months)}")
    (RES / "analysis.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
