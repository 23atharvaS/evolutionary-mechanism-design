"""Analysis of Experiment 12, as pre-registered in docs/research/preregistration_exp12.md (written before the run).

    python scripts/analyze_prereg12.py   -> results/prereg12/analysis.txt, tests.csv, rmse.csv, fits.csv,
                                            predictions.csv, pooled.csv, exploratory.csv, docs/figures/prereg12.png

Binary PGG, six models, k = 1, 10, 100, 1000, wordings 7 to 12. Per model, H28: a fit on k = 1 predicts k = 100 and
1000 (as Experiment 9); H29: a fit on k = 1000 predicts k = 1 and 10 (as Experiment 10); H30: slope ratio k = 1000 /
k = 1 inside [1/3, 3]. A test is "not testable" for a model if the slope CI of the fit it starts from includes 0
(H30: unless both slope CIs lie above 0). Holm within each hypothesis over the testable models; pooled over them.
"""

from pathlib import Path

import analyze_prereg10 as ap10
import analyze_prereg11 as ap11  # also adds Gemma to the model names
import analyze_scale as sc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze_experiments import B, boot_p, ci, holm, show
from analyze_prereg8 import rmse_test
from analyze_readout import MODELS, quality
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RES, FIGS = ROOT / "results" / "prereg12", ROOT / "docs" / "figures"
WORDS = ap11.WORDS


def slope_ci(g, seed, b=B):
    rng = np.random.default_rng(seed)
    g = g.reset_index(drop=True)
    return ci(pd.Series([ap10.slope_fit(g.iloc[rng.integers(0, len(g), len(g))], WORDS)[0] for _ in range(b)]))


def per_model(model, g, i):
    one, big = g[g.k == 1].reset_index(drop=True), g[g.k == 1000].reset_index(drop=True)
    up, down = ap10.slope_fit(one, WORDS), ap10.slope_fit(big, WORDS)
    (l1lo, l1hi), (lklo, lkhi) = slope_ci(one, 300 + i), slope_ci(big, 400 + i)
    t_up = g[g.k >= 100]
    t_up = ap11.predict(t_up, up, t_up.k.to_numpy(float))
    t_down = g[g.k <= 10]
    t_down = ap11.predict(t_down, down, t_down.k.to_numpy(float) / 1000)
    rows, rmse = [], []
    for hyp, t, testable, seed in (("H28", t_up, not l1lo <= 0 <= l1hi, 10 * i),
                                   ("H29", t_down, not lklo <= 0 <= lkhi, 10 * i + 1)):
        ru, ra, pv, (lo, hi) = rmse_test(t, seed)
        rmse.append({"hyp": hyp, "model": model, "cells": len(t), "rmse_per_unit": ru, "rmse_absolute": ra})
        rows.append({"hyp": hyp, "unit": model, "estimate": ru - ra, "ci_low": lo, "ci_high": hi, "p": pv, "testable": testable})
    r = ap10.ratio_draws(one, big, WORDS, 50 + i)
    rows.append({"hyp": "H30", "unit": model, "estimate": down[0] / up[0] if up[0] > 0 else np.nan, "ci_low": ci(r)[0],
                 "ci_high": ci(r)[1], "p": max(boot_p(r, lambda x: x <= 1 / 3), boot_p(r, lambda x: x >= 3)),
                 "testable": l1lo > 0 and lklo > 0})
    fit = {"model": model, "lambda_k1": up[0], "lambda_k1_lo": l1lo, "lambda_k1_hi": l1hi, "lambda_k1000": down[0],
           "lambda_k1000_lo": lklo, "lambda_k1000_hi": lkhi, "switch_k1": -ap11.mid(up) / up[0],
           "level_k1": 1 / (1 + np.exp(-ap11.mid(up))), "level_k1000": 1 / (1 + np.exp(-ap11.mid(down)))}
    preds = pd.concat([t_up.assign(direction="up"), t_down.assign(direction="down")])
    return rows, rmse, fit, preds, up


def finish(tests):
    """Holm within each hypothesis over the testable models only."""
    tests["p_holm"] = np.nan
    for hyp, g in tests[tests.testable].groupby("hyp"):
        tests.loc[g.index, "p_holm"] = holm(g.p.to_numpy())
    tests["verdict"] = np.where(~tests.testable, "not testable", np.where(tests.p_holm < 0.05, "held", "not shown"))
    return tests


def analyse(p, lines):
    rows, rmse, fits, preds, ups = [], [], [], [], {}
    for i, (model, g) in enumerate(p.groupby("model", sort=False)):
        r, m, f, pr, up = per_model(model, g, i)
        rows += r
        rmse += m
        fits.append(f)
        preds.append(pr)
        ups[model] = up
    tests, preds = finish(pd.DataFrame(rows)), pd.concat(preds)
    pooled = []
    for hyp, direction in (("H28", "up"), ("H29", "down")):
        ok = set(tests[(tests.hyp == hyp) & tests.testable].unit)
        for name, models in (("testable models", ok), ("all six (description)", set(p.model))):
            t = preds[(preds.direction == direction) & preds.model.isin(models)]
            if t.empty:
                continue
            ru, ra, pv, (lo, hi) = rmse_test(t, 99)
            pooled.append({"hyp": hyp, "pooled over": name, "models": len(models), "cells": len(t), "rmse_per_unit": ru,
                           "rmse_absolute": ra, "estimate": ru - ra, "ci_low": lo, "ci_high": hi, "p": pv})
    pooled, fits = pd.DataFrame(pooled), pd.DataFrame(fits)
    lines += ["\nFits per model (lambda per unit u with 95% CI from 2,000 draws; switch and levels averaged over wordings, f = 0)",
              show(fits.set_index("model")), "\nRMSE", show(pd.DataFrame(rmse).set_index(["hyp", "model"])),
              "\nTests (Holm within each hypothesis over the testable models)",
              show(tests.set_index(["hyp", "unit"])), "\nPooled (one test each)", show(pooled.set_index(["hyp", "pooled over"]))]
    return tests, pd.DataFrame(rmse), pooled, fits, preds, ups


def exploratory(p, lines):
    out = []
    for i, (model, g) in enumerate(p.groupby("model", sort=False)):
        point, draws = sc.profile(g), sc.boot(g, sc.profile, b=500, seed=500 + i)
        keys = ["delta", "frame", "wording"]
        pair = g[g.k == 1000].set_index(keys).p - g[g.k == 1].set_index(keys).p
        rng = np.random.default_rng(600 + i)
        diff = pd.Series([pair.iloc[rng.integers(0, len(pair), len(pair))].mean() for _ in range(B)])
        level = g.groupby("k").p.mean()
        out.append({"model": model, "gamma": point["gamma"], "gamma_lo": ci(draws.gamma)[0], "gamma_hi": ci(draws.gamma)[1],
                     **{f"mean_p_k{k}": v for k, v in level.items()}, "shift_k1000_minus_k1": pair.mean(),
                     "shift_lo": ci(diff)[0], "shift_hi": ci(diff)[1]})
    out = pd.DataFrame(out)
    lines += ["\nExploratory: gamma (500 draws) and the level shift of P(C) with k (k = 1000 minus k = 1, 2,000 draws)",
              show(out.set_index("model"))]
    return out


def figure(p, ups, path):
    models = [m for m in MODELS.values() if m in set(p.model)]
    fig, axes = plt.subplots(1, len(models), figsize=(3.2 * len(models), 3.8), squeeze=False, sharey=True)
    grid = np.linspace(-1.05, 1.05, 421)
    for ax, model in zip(axes[0], models):
        g, b = p[p.model == model], ups[model]
        m = ap11.mid(b)
        ax.plot([-1.1, 0, 0, 1.1], [0, 0, 1, 1], color="#9a9a9a", lw=0.8, ls=":")
        ax.plot(grid, 1 / (1 + np.exp(-(b[0] * grid + m))), color="#9a9a9a", lw=1.5)
        ax.plot(grid, 1 / (1 + np.exp(-np.clip(1000 * b[0] * grid + m, -50, 50))), color="black", lw=1)
        for k, mk, fc in ((1, "o", "black"), (1000, "^", "white")):
            o = g[g.k == k].groupby("delta").p.mean()
            ax.plot(o.index, o, color="black", marker=mk, mfc=fc, ms=5, lw=0)
        ax.set_ylim(-0.03, 1.05)
        ax.set_title(model, fontsize=11)
        ax.set_xlabel("Δ (units of u)")
    axes[0][0].set_ylabel("debiased P(C), binary PGG")
    handles = [Line2D([], [], color="black", marker="o", lw=0, label="observed, k = 1"),
               Line2D([], [], color="black", marker="^", mfc="white", lw=0, label="observed, k = 1000"),
               Line2D([], [], color="#9a9a9a", lw=1.5, label="k = 1 fit = per-unit prediction for k = 1000"),
               Line2D([], [], color="black", lw=1, label="absolute prediction for k = 1000")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10)
    fig.suptitle("Experiment 12 (pre-registered): binary public goods game, a precision fitted at k = 1 carried to k = 1000",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main():
    pd.set_option("display.width", 250)
    d, p = ap10.load(RES)
    ex = d.groupby("model").excluded.agg(["sum", "size"])
    lines = [quality(d, "Experiment 12"), "excluded decisions by model: " + ", ".join(f"{m} {int(r['sum'])} of {r['size']}" for m, r in ex.iterrows())]
    dropped = list(ex[ex["sum"] > ex["size"] / 2].index)
    if dropped:
        lines.append(f"More than half excluded, tests not run: {', '.join(dropped)}")
        p = p[~p.model.isin(dropped)]
    tests, rmse, pooled, fits, preds, ups = analyse(p, lines)
    ex_out = exploratory(p, lines)
    tests.to_csv(RES / "tests.csv", index=False)
    rmse.to_csv(RES / "rmse.csv", index=False)
    pooled.to_csv(RES / "pooled.csv", index=False)
    fits.to_csv(RES / "fits.csv", index=False)
    preds.to_csv(RES / "predictions.csv", index=False)
    ex_out.to_csv(RES / "exploratory.csv", index=False)
    figure(p, ups, FIGS / "prereg12.png")
    (RES / "analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
