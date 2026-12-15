"""Analysis of Experiment 9, as pre-registered in docs/research/preregistration_exp9.md (written before the run).

    python scripts/analyze_prereg9.py   -> results/prereg9/analysis.txt, tests.csv, rmse.csv, predictions.csv, fits.csv, docs/figures/prereg9.png

Per model, one logit fit on the k = 1 cells (delta, intercept, presentation, wordings 8 and 9 against 7) predicts the
k = 100 and 1000 cells, as the absolute model (slope times k) and as the per-unit model (same slope). H21 compares their
RMSE; H22 compares the per-unit slope fitted at k = 1000 with the one at k = 1.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze_experiments import B, boot_p, ci, expected, finish, fit, show
from analyze_prereg8 import rmse_test
from analyze_readout import MODELS, SUPPORT, quality
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RES, FIGS = ROOT / "results" / "prereg9", ROOT / "docs" / "figures"


def load():
    d = pd.read_json(RES / "decisions.jsonl", lines=True)
    d["model"] = d.agent.map(MODELS)
    for k in ("fallback", "bound_A0", "bound_A1"):
        d[k] = d[k].fillna(False).astype(bool) if k in d else False
    d["excluded"] = d.p_c.isna() | d.fallback | d.bound_A0 | d.bound_A1
    d["frame"] = d.population.str.split("_").str[1]
    d["delta"] = d.mechanism.str.split("_").str[1].astype(float)
    d["k"] = d.game.str.split("_").str[1].str[1:].astype(int)
    p = d[~d.excluded].groupby(["model", "k", "delta", "frame", "wording"]).p_c.mean().rename("p").reset_index()
    return d, cells(p)


def cells(p):
    return p.assign(f=np.where(p.frame == "table", 0.5, -0.5), w8=(p.wording == 8) * 1.0, w9=(p.wording == 9) * 1.0)


def X(g, scale=1.0):
    return np.column_stack([g.delta * scale, np.ones(len(g)), g.f, g.w8, g.w9])


def slope_fit(g):
    return fit(X(g), g.p.to_numpy(float), SUPPORT)[0]


def predict(g, b):
    """Both models' predictions for the cells g from the k = 1 fit b."""
    return g.assign(pred_abs=expected(X(g, g.k.to_numpy(float)) @ b, SUPPORT), pred_u=expected(X(g) @ b, SUPPORT))


def ratio_draws(one, big, seed, b=B):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(b):
        l1 = slope_fit(one.iloc[rng.integers(0, len(one), len(one))])[0]
        lk = slope_fit(big.iloc[rng.integers(0, len(big), len(big))])[0]
        out.append(lk / l1 if l1 > 0 else np.nan)
    return pd.Series(out)


def analyse(p, lines):
    rows, rmse, preds, fits = [], [], [], []
    for i, (model, g) in enumerate(p.groupby("model", sort=False)):
        one, big = g[g.k == 1].reset_index(drop=True), g[g.k == 1000].reset_index(drop=True)
        b = slope_fit(one)
        pr = predict(g, b)
        preds.append(pr)
        t = pr[pr.k > 1]
        ru, ra, pv, (lo, hi) = rmse_test(t, i)
        rmse.append({"model": model, "cells": len(t), "rmse_per_unit": ru, "rmse_absolute": ra})
        rows.append({"hyp": "H21", "unit": model, "estimate": ru - ra, "ci_low": lo, "ci_high": hi, "p": pv,
                     "test": "RMSE per unit - RMSE absolute < 0 on the k = 100, 1000 cells (paired bootstrap over cells)"})
        lk = slope_fit(big)[0]
        r = ratio_draws(one, big, 50 + i)
        rows.append({"hyp": "H22", "unit": model, "estimate": lk / b[0] if b[0] > 0 else np.nan, "ci_low": ci(r)[0],
                     "ci_high": ci(r)[1], "p": max(boot_p(r, lambda x: x <= 0.5), boot_p(r, lambda x: x >= 2)),
                     "test": "slope per unit u at k = 1000 / at k = 1 within [0.5, 2] (bootstrap, k = 1 and 1000 cells apart)"})
        mid = b[1] + (b[3] + b[4]) / 3  # intercept averaged over the three wordings, f = 0
        fits.append({"model": model, "lambda_k1": b[0], "b": b[1], "b_presentation": b[2], "b_w8": b[3], "b_w9": b[4],
                     "lambda_k1000": lk, "switch_k1": -mid / b[0], "absolute_switch_k1000": -mid / (1000 * b[0])})
    ru, ra, pv, (lo, hi) = rmse_test(pd.concat(preds).query("k > 1"), 99)
    rmse.append({"model": "pooled", "cells": 540, "rmse_per_unit": ru, "rmse_absolute": ra})
    rows.append({"hyp": "H21 pooled", "unit": "all five", "estimate": ru - ra, "ci_low": lo, "ci_high": hi, "p": pv,
                 "test": "as H21, all 540 cells, one test"})
    tests, rmse, preds, fits = finish(pd.DataFrame(rows)), pd.DataFrame(rmse), pd.concat(preds), pd.DataFrame(fits)
    lines += ["\nk = 1 fits (logit: lambda * delta + b + presentation + wording terms) and the absolute model's switch at k = 1000",
              show(fits.set_index("model")),
              "\nH21: RMSE on the k = 100 and k = 1000 cells", show(rmse.set_index("model")),
              "\nMean P(C) observed and predicted by k",
              show(preds.groupby(["model", "k"])[["p", "pred_u", "pred_abs"]].mean().unstack("k").round(3))]
    return tests, rmse, preds, fits


def figure(preds, fits, path):
    models = [m for m in MODELS.values() if m in set(preds.model)]
    fig, axes = plt.subplots(1, len(models), figsize=(3.4 * len(models), 3.8), squeeze=False, sharey=True)
    grid = np.linspace(-1.05, 1.05, 421)
    for ax, model in zip(axes[0], models):
        g, r = preds[preds.model == model], fits.set_index("model").loc[model]
        mid = r.b + (r.b_w8 + r.b_w9) / 3
        ax.plot([-1.1, 0, 0, 1.1], [0, 0, 1, 1], color="#9a9a9a", lw=0.8, ls=":")
        ax.plot(grid, 1 / (1 + np.exp(-(r.lambda_k1 * grid + mid))), color="#9a9a9a", lw=1.5)
        ax.plot(grid, 1 / (1 + np.exp(-np.clip(1000 * r.lambda_k1 * grid + mid, -50, 50))), color="black", lw=1)
        for k, mk, fc in ((1, "o", "black"), (1000, "^", "white")):
            m = g[g.k == k].groupby("delta").p.mean()
            ax.plot(m.index, m, color="black", marker=mk, mfc=fc, ms=5, lw=0)
        ax.set_ylim(-0.03, 1.05)
        ax.set_title(model, fontsize=11)
        ax.set_xlabel("Δ (units of u)")
    axes[0][0].set_ylabel("debiased P(C), PD")
    handles = [Line2D([], [], color="black", marker="o", lw=0, label="observed, k = 1"),
               Line2D([], [], color="black", marker="^", mfc="white", lw=0, label="observed, k = 1000"),
               Line2D([], [], color="#9a9a9a", lw=1.5, label="k = 1 fit = per-unit prediction for k = 1000"),
               Line2D([], [], color="black", lw=1, label="absolute prediction for k = 1000")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10)
    fig.suptitle("Experiment 9 (pre-registered): a precision fitted at k = 1 carried to k = 1000", fontsize=13)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main():
    pd.set_option("display.width", 250)
    d, p = load()
    ex = d.groupby("model").excluded.sum()
    lines = [quality(d, "Experiment 9"), "excluded decisions by model: " + ", ".join(f"{m} {int(v)}" for m, v in ex.items())]
    tests, rmse, preds, fits = analyse(p, lines)
    lines += ["\nTests (Holm within each hypothesis; H21 pooled is one test)", show(tests.set_index(["hyp", "unit"]))]
    tests.to_csv(RES / "tests.csv", index=False)
    rmse.to_csv(RES / "rmse.csv", index=False)
    preds.to_csv(RES / "predictions.csv", index=False)
    fits.to_csv(RES / "fits.csv", index=False)
    figure(preds, fits, FIGS / "prereg9.png")
    (RES / "analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
