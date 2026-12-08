"""Analysis of Experiment 10, as pre-registered in docs/research/preregistration_exp10.md (written before the run).

    python scripts/analyze_prereg10.py   -> results/prereg10/analysis.txt, tests.csv, rmse.csv, fits.csv,
                                            predictions.csv, pooled_ratio.csv, docs/figures/prereg10.png

Per model, one logit fit on the k = 1000 cells (delta, intercept, presentation, wordings 11 and 12 against 10) predicts
the k = 1 and 10 cells, as the absolute model (slope times k/1000) and as the per-unit model (same slope). H23 compares
their RMSE; H24 compares the per-unit slope fitted at k = 1000 with the one at k = 1. Exploratory: the slope ratio
pooled over Experiments 9 and 10.
"""

from pathlib import Path

import analyze_prereg9 as ap9
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze_experiments import B, boot_p, ci, expected, finish, fit, show
from analyze_prereg8 import rmse_test
from analyze_readout import MODELS, SUPPORT, quality
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RES, FIGS = ROOT / "results" / "prereg10", ROOT / "docs" / "figures"
BIG = 1000


def load(res=RES):
    d = pd.read_json(res / "decisions.jsonl", lines=True)
    d["model"] = d.agent.map(MODELS)
    for k in ("fallback", "bound_A0", "bound_A1"):
        d[k] = d[k].fillna(False).astype(bool) if k in d else False
    d["excluded"] = d.p_c.isna() | d.fallback | d.bound_A0 | d.bound_A1
    d["frame"] = d.population.str.split("_").str[1]
    d["delta"] = d.mechanism.str.split("_").str[1].astype(float)
    d["k"] = d.game.str.split("_").str[1].str[1:].astype(int)
    p = d[~d.excluded].groupby(["model", "k", "delta", "frame", "wording"]).p_c.mean().rename("p").reset_index()
    return d, p.assign(f=np.where(p.frame == "table", 0.5, -0.5))


def X(g, words, scale=1.0):
    """delta (times scale), intercept, presentation and a dummy for each wording but the first in words."""
    return np.column_stack([g.delta * scale, np.ones(len(g)), g.f] + [(g.wording == w) * 1.0 for w in words[1:]])


def slope_fit(g, words):
    return fit(X(g, words), g.p.to_numpy(float), SUPPORT)[0]


def predict(g, b, words):
    """Both models' predictions for the cells g from the k = 1000 fit b."""
    return g.assign(pred_abs=expected(X(g, words, g.k.to_numpy(float) / BIG) @ b, SUPPORT),
                    pred_u=expected(X(g, words) @ b, SUPPORT))


def ratio_draws(one, big, words, seed, b=B):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(b):
        l1 = slope_fit(one.iloc[rng.integers(0, len(one), len(one))], words)[0]
        lk = slope_fit(big.iloc[rng.integers(0, len(big), len(big))], words)[0]
        out.append(lk / l1 if l1 > 0 else np.nan)
    return pd.Series(out)


def ratio_row(one, big, words, seed):
    l1, lk = slope_fit(one, words)[0], slope_fit(big, words)[0]
    r = ratio_draws(one, big, words, seed)
    return l1, lk, (lk / l1 if l1 > 0 else np.nan), r


def analyse(p, lines, words=(10, 11, 12)):
    rows, rmse, preds, fits = [], [], [], []
    for i, (model, g) in enumerate(p.groupby("model", sort=False)):
        one, big = g[g.k == 1].reset_index(drop=True), g[g.k == BIG].reset_index(drop=True)
        b = slope_fit(big, words)
        pr = predict(g, b, words)
        preds.append(pr)
        t = pr[pr.k < BIG]
        ru, ra, pv, (lo, hi) = rmse_test(t, i)
        rmse.append({"model": model, "cells": len(t), "rmse_per_unit": ru, "rmse_absolute": ra})
        rows.append({"hyp": "H23", "unit": model, "estimate": ru - ra, "ci_low": lo, "ci_high": hi, "p": pv,
                     "test": "RMSE per unit - RMSE absolute < 0 on the k = 1, 10 cells (paired bootstrap over cells)"})
        l1, lk, est, r = ratio_row(one, big, words, 50 + i)
        rows.append({"hyp": "H24", "unit": model, "estimate": est, "ci_low": ci(r)[0], "ci_high": ci(r)[1],
                     "p": max(boot_p(r, lambda x: x <= 1 / 3), boot_p(r, lambda x: x >= 3)),
                     "test": "slope per unit u at k = 1000 / at k = 1 within [1/3, 3] (bootstrap, k = 1 and 1000 cells apart)"})
        mid = b[1] + b[3:].sum() / len(words)  # intercept averaged over the wordings, f = 0
        fits.append({"model": model, "lambda_k1000": b[0], "b": b[1], "b_presentation": b[2],
                     **{f"b_w{w}": v for w, v in zip(words[1:], b[3:])}, "lambda_k1": l1,
                     "switch_k1000": -mid / b[0], "absolute_level_k1": 1 / (1 + np.exp(-mid))})
    ru, ra, pv, (lo, hi) = rmse_test(pd.concat(preds).query(f"k < {BIG}"), 99)
    rmse.append({"model": "pooled", "cells": sum(r["cells"] for r in rmse), "rmse_per_unit": ru,
                 "rmse_absolute": ra})
    rows.append({"hyp": "H23 pooled", "unit": "all five", "estimate": ru - ra, "ci_low": lo, "ci_high": hi, "p": pv,
                 "test": "as H23, all cells, one test"})
    tests, rmse, preds, fits = finish(pd.DataFrame(rows)), pd.DataFrame(rmse), pd.concat(preds), pd.DataFrame(fits)
    lines += ["\nk = 1000 fits (logit: lambda * delta + b + presentation + wording terms), the k = 1 slope, and the"
              " absolute model's level at k = 1 (averaged over wordings, f = 0)", show(fits.set_index("model")),
              "\nH23: RMSE on the k = 1 and k = 10 cells", show(rmse.set_index("model")),
              "\nMean P(C) observed and predicted by k",
              show(preds.groupby(["model", "k"])[["p", "pred_u", "pred_abs"]].mean().unstack("k").round(3))]
    return tests, rmse, preds, fits


def pooled_ratio(p10, p9):
    """Exploratory: per-unit slope ratio k = 1000 / k = 1 on the cells of Experiments 9 and 10 together."""
    p = pd.concat([p9[["model", "k", "delta", "f", "wording", "p"]], p10[["model", "k", "delta", "f", "wording", "p"]]])
    words = tuple(sorted(p.wording.unique()))
    out = []
    for i, (model, g) in enumerate(p.groupby("model", sort=False)):
        one, big = g[g.k == 1].reset_index(drop=True), g[g.k == BIG].reset_index(drop=True)
        l1, lk, est, r = ratio_row(one, big, words, 200 + i)
        out.append({"model": model, "cells_k1": len(one), "cells_k1000": len(big), "lambda_k1": l1,
                    "lambda_k1000": lk, "ratio": est, "ci_low": ci(r)[0], "ci_high": ci(r)[1]})
    return pd.DataFrame(out)


def figure(preds, fits, path):
    models = [m for m in MODELS.values() if m in set(preds.model)]
    fig, axes = plt.subplots(1, len(models), figsize=(3.4 * len(models), 3.8), squeeze=False, sharey=True)
    grid = np.linspace(-1.05, 1.05, 421)
    for ax, model in zip(axes[0], models):
        g, r = preds[preds.model == model], fits.set_index("model").loc[model]
        mid = np.log(r.absolute_level_k1 / (1 - r.absolute_level_k1))
        ax.plot([-1.1, 0, 0, 1.1], [0, 0, 1, 1], color="#9a9a9a", lw=0.8, ls=":")
        ax.plot(grid, 1 / (1 + np.exp(-(r.lambda_k1000 * grid + mid))), color="#9a9a9a", lw=1.5)
        ax.plot(grid, 1 / (1 + np.exp(-(r.lambda_k1000 / BIG * grid + mid))), color="black", lw=1)
        for k, mk, fc in ((BIG, "^", "white"), (1, "o", "black")):
            m = g[g.k == k].groupby("delta").p.mean()
            ax.plot(m.index, m, color="black", marker=mk, mfc=fc, ms=5, lw=0)
        ax.set_ylim(-0.03, 1.05)
        ax.set_title(model, fontsize=11)
        ax.set_xlabel("Δ (units of u)")
    axes[0][0].set_ylabel("debiased P(C), PD")
    handles = [Line2D([], [], color="black", marker="^", mfc="white", lw=0, label="observed, k = 1000"),
               Line2D([], [], color="black", marker="o", lw=0, label="observed, k = 1"),
               Line2D([], [], color="#9a9a9a", lw=1.5, label="k = 1000 fit = per-unit prediction for k = 1"),
               Line2D([], [], color="black", lw=1, label="absolute prediction for k = 1")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10)
    fig.suptitle("Experiment 10 (pre-registered): a precision fitted at k = 1000 carried to k = 1", fontsize=13)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main():
    pd.set_option("display.width", 250)
    d, p = load()
    ex = d.groupby("model").excluded.sum()
    lines = [quality(d, "Experiment 10"), "excluded decisions by model: " + ", ".join(f"{m} {int(v)}" for m, v in ex.items())]
    tests, rmse, preds, fits = analyse(p, lines)
    lines += ["\nTests (Holm within each hypothesis; H23 pooled is one test)", show(tests.set_index(["hyp", "unit"]))]
    pr = pooled_ratio(p, ap9.load()[1])
    lines += ["\nExploratory: per-unit slope ratio k = 1000 / k = 1, Experiments 9 and 10 pooled (wordings 7 to 12)",
              show(pr.set_index("model"))]
    tests.to_csv(RES / "tests.csv", index=False)
    rmse.to_csv(RES / "rmse.csv", index=False)
    preds.to_csv(RES / "predictions.csv", index=False)
    fits.to_csv(RES / "fits.csv", index=False)
    pr.to_csv(RES / "pooled_ratio.csv", index=False)
    figure(preds, fits, FIGS / "prereg10.png")
    (RES / "analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
