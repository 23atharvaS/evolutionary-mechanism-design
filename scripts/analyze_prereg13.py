"""Analysis of Experiment 13, as pre-registered in docs/research/plan.md (written before the run).

    python scripts/analyze_prereg13.py   -> results/prereg13/analysis.txt, summary.csv, tests.csv, contrasts.csv

Repeated PD, four agents, 15 rounds. Arms: A sampled play with the read-out, B debiased play, C debiased play at
payoffs x1000 with the rules scaled, D the same with the rules at the points they have at x1. One value per seed,
the delta-weighted cooperation of the episode; every bootstrap resamples seeds (10,000 draws), and contrasts are
paired by seed. Holm over the six tests of a model; Llama is the primary model.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from analyze_experiments import boot_p, ci, holm, show
from run_prereg13 import CONFIG, grids

from evomech.experiment import load_config

RES = Path(__file__).resolve().parents[1] / "results" / "prereg13"
B, MARGIN, ALPHA = 10_000, 0.10, 0.05
# hypothesis, (arm, rule) minus (arm, rule), kind of test
TESTS = [("H31a", ("B", "evolved5"), ("B", "bonus"), "greater"),
         ("H31b", ("B", "bonus"), ("B", "none"), "greater"),
         ("H32a", ("C", "evolved5"), ("B", "evolved5"), "equal"),
         ("H32b", ("C", "bonus"), ("B", "bonus"), "equal"),
         ("H33a", ("C", "evolved5"), ("D", "evolved5"), "greater"),
         ("H33b", ("C", "bonus"), ("D", "bonus"), "greater")]


def boot(values, b=B):
    values = np.asarray(values, float)
    return values[np.random.default_rng(13).integers(0, len(values), (b, len(values)))].mean(axis=1)


def load(res=RES):
    episodes, decisions = [], []
    for name, grid in grids(load_config(CONFIG)):
        model, arm = name.rsplit("_", 1)
        scale = int(next(iter(grid["games"])).split("_k")[1])
        e = pd.read_csv(res / name / "episodes.csv").assign(model=model, arm=arm, scale=scale)
        expected = len(grid["mechanisms"]) * len(grid["seeds"])
        assert len(e) == expected, f"{name}: {len(e)} episodes, expected {expected}"
        with open(res / name / "decisions.jsonl") as f:
            d = pd.DataFrame([json.loads(line) for line in f]).assign(model=model, arm=arm, scale=scale)
        episodes.append(e)
        decisions.append(d)
    e, d = pd.concat(episodes), pd.concat(decisions, ignore_index=True)
    for column in ("fallback", "p_c", "bound_A0", "bound_A1"):
        if column not in d:
            d[column] = np.nan
    d["fallback"] = d.fallback.eq(True)
    d["outside"] = d.bound_A0.eq(True) | d.bound_A1.eq(True)
    d["w"] = 0.8 ** (d["round"] - 1)
    return e.rename(columns={"mechanism": "rule"}), d.rename(columns={"mechanism": "rule"})


def summary(e, d):
    rows = []
    for key, g in e.groupby(["model", "arm", "rule", "scale"], sort=False):
        c = d[(d.model == key[0]) & (d.arm == key[1]) & (d.rule == key[2])]
        read = c[c.p_c.notna()]
        lo, hi = ci(boot(g.sort_values("seed").cooperation))
        rows.append({**dict(zip(["model", "arm", "rule", "scale"], key)), "seeds": g.seed.nunique(),
                     "cooperation": g.cooperation.mean(), "ci_low": lo, "ci_high": hi,
                     "mean_p_c": np.average(read.p_c, weights=read.w),
                     "label_bias": read.label_bias.mean(), "decisions": len(c), "fallbacks": int(c.fallback.sum()),
                     "no_read_out": int(c.p_c.isna().sum()), "outside_top10": int(c.outside.sum())})
    return pd.DataFrame(rows)


def contrast(table, one, two):
    """One value per seed: the cooperation of one (arm, rule) minus the other."""
    return (table[one] - table[two]).dropna()


def run_tests(e):
    out = []
    for model, g in e.groupby("model", sort=False):
        table = g.pivot(index="seed", columns=["arm", "rule"], values="cooperation")
        rows = []
        for hyp, one, two, kind in TESTS:
            diff = contrast(table, one, two)
            draws = boot(diff)
            if kind == "greater":
                p = boot_p(draws, lambda x: x <= 0)
            else:
                p = max(boot_p(draws, lambda x: x >= MARGIN), boot_p(draws, lambda x: x <= -MARGIN))
            rows.append({"model": model, "hyp": hyp, "contrast": f"{one[0]} {one[1]} - {two[0]} {two[1]}", "seeds": len(diff),
                         "estimate": diff.mean(), "ci_low": ci(draws)[0], "ci_high": ci(draws)[1], "p": p})
        rows = pd.DataFrame(rows)
        rows["p_holm"] = holm(rows.p.to_numpy())
        rows["verdict"] = np.where(rows.p_holm < ALPHA, "held", "not shown")
        out.append(rows)
    return pd.concat(out, ignore_index=True)


def contrasts(e):
    """Descriptions for every rule, no tests: counted against debiased play, the scale, and the same points."""
    rows = []
    for model, g in e.groupby("model", sort=False):
        table = g.pivot(index="seed", columns=["arm", "rule"], values="cooperation")
        for one, two in (("A", "B"), ("C", "B"), ("C", "D"), ("D", "B")):
            for rule in table[one].columns.intersection(table[two].columns, sort=False):
                diff = contrast(table, (one, rule), (two, rule))
                lo, hi = ci(boot(diff))
                rows.append({"model": model, "contrast": f"{one} - {two}", "rule": rule, "estimate": diff.mean(), "ci_low": lo, "ci_high": hi})
        if "D" in table:
            for rule in table["D"].columns:
                diff = contrast(table, ("D", rule), ("C", "none"))
                lo, hi = ci(boot(diff))
                rows.append({"model": model, "contrast": "D - C none", "rule": rule, "estimate": diff.mean(), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 250)
    e, d = load()
    s, t, c = summary(e, d), run_tests(e), contrasts(e)
    s.to_csv(RES / "summary.csv", index=False)
    t.to_csv(RES / "tests.csv", index=False)
    c.to_csv(RES / "contrasts.csv", index=False)
    lines = [f"Experiment 13: {len(d)} decisions, retries {int((d.attempts > 1).sum())}, fallbacks {int(d.fallback.sum())}, "
             f"without read-out {int(d.p_c.isna().sum())}, a label outside the top 10 in {int(d.outside.sum())}",
             "\nCooperation (delta-weighted, 95% CI over seeds) and mean debiased P(C)",
             show(s.set_index(["model", "arm", "rule"])),
             "\nTests (Holm over the six tests of a model; Llama-3.2-3B is primary)", show(t.set_index(["model", "hyp"])),
             "\nDescriptions (no tests)", show(c.set_index(["model", "contrast", "rule"]))]
    (RES / "analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
