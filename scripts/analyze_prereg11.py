"""Analysis of Experiment 11, as pre-registered in docs/research/preregistration_exp11.md (written before the run).

    python scripts/analyze_prereg11.py   -> results/prereg11/analysis.txt, tests.csv, rmse.csv, fits.csv,
                                            predictions.csv, exploratory.csv, docs/figures/prereg11.png

Gemma 3 4B, one-shot PD at k = 1, 10, 100, 1000, wordings 7 to 12. H25: a fit on k = 1 predicts k = 100 and 1000
(as Experiment 9); H26: a fit on k = 1000 predicts k = 1 and 10 (as Experiment 10); H27: slope ratio k = 1000 / k = 1
inside [1/3, 3]. Holm over the three. Exploratory: gamma, label bias, switch at k = 1.
"""

from pathlib import Path

import analyze_prereg10 as ap10
import analyze_scale as sc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze_experiments import boot_p, ci, expected, holm, show
from analyze_prereg8 import rmse_test
from analyze_readout import MODELS, SUPPORT, quality
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RES, FIGS = ROOT / "results" / "prereg11", ROOT / "docs" / "figures"
WORDS = (7, 8, 9, 10, 11, 12)
MODELS["gemma3:4b"] = "Gemma-3-4B"  # ap10.load maps agents through this same dict


def predict(g, b, scale):
    """Absolute (slope times scale) and per-unit (same slope) predictions for the cells g from the fit b."""
    return g.assign(pred_abs=expected(ap10.X(g, WORDS, scale) @ b, SUPPORT), pred_u=expected(ap10.X(g, WORDS) @ b, SUPPORT))


def mid(b):
    return b[1] + b[3:].sum() / len(WORDS)  # intercept averaged over the six wordings, f = 0


def analyse(p, lines):
    one, big = p[p.k == 1].reset_index(drop=True), p[p.k == 1000].reset_index(drop=True)
    up, down = ap10.slope_fit(one, WORDS), ap10.slope_fit(big, WORDS)
    t_up = p[p.k >= 100]
    t_up = predict(t_up, up, t_up.k.to_numpy(float))
    t_down = p[p.k <= 10]
    t_down = predict(t_down, down, t_down.k.to_numpy(float) / 1000)
    rows, rmse = [], []
    for hyp, t, seed, what in (("H25", t_up, 0, "k = 100, 1000 from the k = 1 fit"),
                               ("H26", t_down, 1, "k = 1, 10 from the k = 1000 fit")):
        ru, ra, pv, (lo, hi) = rmse_test(t, seed)
        rmse.append({"hyp": hyp, "cells": len(t), "rmse_per_unit": ru, "rmse_absolute": ra})
        rows.append({"hyp": hyp, "estimate": ru - ra, "ci_low": lo, "ci_high": hi, "p": pv,
                     "test": f"RMSE per unit - RMSE absolute < 0, {what} (paired bootstrap over cells)"})
    r = ap10.ratio_draws(one, big, WORDS, 50)
    rows.append({"hyp": "H27", "estimate": down[0] / up[0] if up[0] > 0 else np.nan, "ci_low": ci(r)[0],
                 "ci_high": ci(r)[1], "p": max(boot_p(r, lambda x: x <= 1 / 3), boot_p(r, lambda x: x >= 3)),
                 "test": "slope per unit u at k = 1000 / at k = 1 within [1/3, 3] (bootstrap, k = 1 and 1000 cells apart)"})
    tests = pd.DataFrame(rows)
    tests["p_holm"] = holm(tests.p.to_numpy())
    tests["verdict"] = np.where(tests.p_holm < 0.05, "held", "not shown")
    fits = pd.DataFrame([{"fit": name, "lambda": b[0], "b": b[1], "b_presentation": b[2],
                          **{f"b_w{w}": v for w, v in zip(WORDS[1:], b[3:])}, "switch": -mid(b) / b[0],
                          "absolute_switch_other_end": -mid(b) / (b[0] * s), "absolute_level_k1": 1 / (1 + np.exp(-mid(b)))}
                         for name, b, s in (("k = 1", up, 1000), ("k = 1000", down, 1 / 1000))])
    preds = pd.concat([t_up.assign(direction="up"), t_down.assign(direction="down")])
    lines += ["\nFits (logit: lambda * delta + b + presentation + wording terms); absolute_switch_other_end is the absolute"
              " model's switch at the other end of the scale", show(fits.set_index("fit")),
              "\nRMSE", show(pd.DataFrame(rmse).set_index("hyp")),
              "\nMean P(C) observed and predicted by k",
              show(preds.groupby(["direction", "k"])[["p", "pred_u", "pred_abs"]].mean().round(3)),
              "\nTests (Holm over H25 to H27)", show(tests.set_index("hyp"))]
    return tests, pd.DataFrame(rmse), preds, fits, up, down


def exploratory(p, d, lines):
    point, draws = sc.profile(p), sc.boot(p, sc.profile, b=500, seed=7)
    one = p[p.k == 1]
    s, sd = sc.switch(one), sc.boot(one, sc.switch, seed=8)
    kept = d[~d.excluded]
    out = pd.DataFrame([{"what": "gamma (all cells)", "estimate": point["gamma"], "ci_low": ci(draws.gamma)[0], "ci_high": ci(draws.gamma)[1]},
                        {"what": "switch at k = 1 (units of u)", "estimate": s["switch"],
                         "ci_low": ci(sd.switch.where(sd["lambda"] > 0))[0], "ci_high": ci(sd.switch.where(sd["lambda"] > 0))[1]},
                        {"what": "label bias b (logits), all decisions", "estimate": kept.label_bias.mean(),
                         "ci_low": kept.label_bias.min(), "ci_high": kept.label_bias.max()}]
                       + [{"what": f"label bias b, k = {k}", "estimate": g.label_bias.mean(), "ci_low": g.label_bias.min(),
                           "ci_high": g.label_bias.max()} for k, g in kept.groupby("k")])
    lines += ["\nExploratory (for the label bias, ci_low and ci_high are the smallest and largest value)",
              show(out.set_index("what")), f"gamma: d_aic (absolute minus per unit) {point['d_aic']:.1f}"]
    return out


def figure(p, up, down, path):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9), sharey=True)
    grid = np.linspace(-1.05, 1.05, 421)
    obs = p.groupby(["k", "delta"]).p.mean()
    for ax, b, other, title in ((axes[0], up, 1000, "fit at k = 1, predicting k = 1000"),
                                (axes[1], down, 1 / 1000, "fit at k = 1000, predicting k = 1")):
        m = mid(b)
        ax.plot([-1.1, 0, 0, 1.1], [0, 0, 1, 1], color="#9a9a9a", lw=0.8, ls=":")
        ax.plot(grid, 1 / (1 + np.exp(-(b[0] * grid + m))), color="#9a9a9a", lw=1.5)
        ax.plot(grid, 1 / (1 + np.exp(-np.clip(b[0] * other * grid + m, -50, 50))), color="black", lw=1)
        for k, mk, fc in ((1, "o", "black"), (10, "s", "#9a9a9a"), (100, "D", "white"), (1000, "^", "white")):
            ax.plot(obs[k].index, obs[k], color="black", marker=mk, mfc=fc, ms=5, lw=0)
        ax.set_ylim(-0.03, 1.05)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Δ (units of u)")
    axes[0].set_ylabel("debiased P(C), PD")
    handles = [Line2D([], [], color="black", marker=mk, mfc=fc, lw=0, label=f"observed, k = {k}")
               for k, mk, fc in ((1, "o", "black"), (10, "s", "#9a9a9a"), (100, "D", "white"), (1000, "^", "white"))]
    handles += [Line2D([], [], color="#9a9a9a", lw=1.5, label="fit = per-unit prediction"),
                Line2D([], [], color="black", lw=1, label="absolute prediction")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.suptitle("Experiment 11 (pre-registered): Gemma 3 4B", fontsize=13)
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main():
    pd.set_option("display.width", 250)
    d, p = ap10.load(RES)
    ex = int(d.excluded.sum())
    lines = [quality(d, "Experiment 11"), f"excluded decisions: {ex} of {len(d)}"]
    if ex > len(d) / 2:
        lines.append("More than half excluded: as pre-registered, the tests are not run.")
        (RES / "analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
        return
    tests, rmse, preds, fits, up, down = analyse(p, lines)
    ex_out = exploratory(p, d, lines)
    tests.to_csv(RES / "tests.csv", index=False)
    rmse.to_csv(RES / "rmse.csv", index=False)
    preds.to_csv(RES / "predictions.csv", index=False)
    fits.to_csv(RES / "fits.csv", index=False)
    ex_out.to_csv(RES / "exploratory.csv", index=False)
    figure(p, up, down, FIGS / "prereg11.png")
    (RES / "analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
