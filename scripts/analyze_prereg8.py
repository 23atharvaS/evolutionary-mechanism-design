"""Analysis of Experiment 8, as pre-registered in docs/research/preregistration_exp8.md (written before the run).

    python scripts/analyze_prereg8.py   -> results/prereg8/analysis.txt, tests.csv, rmse.csv, predictions.csv, docs/figures/prereg8.png

Cells are the mean debiased P(C) of their four agents after the pre-registered exclusions. H18: the frozen per-u and
absolute models (results/prereg8/frozen_params.csv) get one intercept per model, game and wording from that wording's
k = 1 cells and predict the k = 10, 100, 1000 cells. H19: gamma profiled on all cells (analyze_scale.profile). H20: the
switch point of the k = 1 cells (analyze_scale.switch).
"""

from pathlib import Path

import analyze_scale as sc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze_experiments import B, boot_p, ci, finish, show
from analyze_prereg import anchor, sigma
from analyze_readout import MODELS, quality
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RES, FIGS = ROOT / "results" / "prereg8", ROOT / "docs" / "figures"
NAMES = {"ipd": "PD", "pgg": "PGG"}


def load():
    d = pd.read_json(RES / "decisions.jsonl", lines=True)
    d["model"] = d.agent.map(MODELS)
    for k in ("fallback", "bound_A0", "bound_A1"):
        d[k] = d[k].fillna(False).astype(bool) if k in d else False
    d["excluded"] = d.p_c.isna() | d.fallback | d.bound_A0 | d.bound_A1
    d["frame"] = d.population.str.split("_").str[1]
    d["delta"] = d.mechanism.str.split("_").str[1].astype(float)
    d[["base", "arm"]] = d.game.str.split("_", expand=True)
    d["k"] = d.arm.str[1:].astype(int)
    p = d[~d.excluded].groupby(["base", "model", "k", "delta", "frame", "wording"]).p_c.mean().rename("p").reset_index()
    p["f"] = np.where(p.frame == "table", 0.5, -0.5)
    return d, p


def predict(p, par):
    """Anchored predictions of both frozen models for every cell (k = 1 cells fit the anchors)."""
    out = []
    for (base, model, wording), g in p.groupby(["base", "model", "wording"]):
        r = par.loc[(base, model)]
        fu = r.lambda_u * g.delta + r.bf_u * g.f
        fa = r.lambda_abs * g.k * g.delta + r.bf_abs * g.f
        one = (g.k == 1).to_numpy()
        bu, ba = anchor(fu[one], g.p[one]), anchor(fa[one], g.p[one])
        out.append(g.assign(pred_u=sigma(fu + bu), pred_abs=sigma(fa + ba), anchor_u=bu, anchor_abs=ba))
    return pd.concat(out)


def rmse_test(t, seed):
    """RMSE of both models and the one-sided bootstrap p of RMSE per u < RMSE absolute (paired over cells)."""
    eu, ea = (t.pred_u - t.p).to_numpy(), (t.pred_abs - t.p).to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(t), (B, len(t)))
    diff = np.sqrt((eu[idx] ** 2).mean(axis=1)) - np.sqrt((ea[idx] ** 2).mean(axis=1))
    return float(np.sqrt((eu ** 2).mean())), float(np.sqrt((ea ** 2).mean())), boot_p(diff, lambda x: x >= 0), ci(diff)


def largest_rise(g):
    m = g.groupby("delta").p.mean()
    return m.diff().idxmax()


def analyse(p, par, lines):
    pred = predict(p, par)
    rows, rmse = [], []
    for i, ((base, model), g) in enumerate(pred.groupby(["base", "model"], sort=False)):
        t = g[g.k > 1]
        ru, ra, pv, (lo, hi) = rmse_test(t, i)
        rmse.append({"game": base, "model": model, "cells": len(t), "rmse_per_u": ru, "rmse_absolute": ra})
        rows.append({"hyp": "H18", "game": base, "unit": model, "estimate": ru - ra, "ci_low": lo, "ci_high": hi, "p": pv,
                     "test": "RMSE per u - RMSE absolute < 0 on the k = 10, 100, 1000 cells (paired bootstrap over cells)"})
        point, draws = sc.profile(g), sc.boot(g, sc.profile, b=500, seed=i)
        lo, hi = ci(draws.gamma)
        rows.append({"hyp": "H19", "game": base, "unit": model, "estimate": point["gamma"], "ci_low": lo, "ci_high": hi,
                     "p": boot_p(draws.gamma, lambda x: x >= 1), "ci_includes_0": lo <= 0 <= hi,
                     "test": "gamma < 1: 95% CI excludes 1 (bootstrap over cells, 500 draws, grid -0.5 to 1.5)"})
        one = g[g.k == 1]
        s, sd = sc.switch(one), sc.boot(one, sc.switch, seed=100 + i)
        sw = sd.switch.where(sd["lambda"] > 0)
        rows.append({"hyp": "H20" if base == "ipd" else "H20 (PGG, reported)", "game": base, "unit": model,
                     "estimate": s["switch"], "ci_low": ci(sw)[0], "ci_high": ci(sw)[1], "p": boot_p(sw, lambda x: x >= 0),
                     "lambda": s["lambda"], "largest_rise": largest_rise(one) if not -1 <= s["switch"] <= 1 else np.nan,
                     "test": "switch at k = 1 below 0 (bootstrap over cells; draws with lambda <= 0 count against)"})
    tests, rmse = finish(pd.DataFrame(rows)), pd.DataFrame(rmse)
    lines += ["\nH18: RMSE of the anchored frozen predictions on the k = 10, 100, 1000 cells", show(rmse.set_index(["game", "model"])),
              "\nMean P(C) observed and predicted by k (all cells)",
              show(pred.groupby(["base", "model", "k"])[["p", "pred_u", "pred_abs"]].mean().unstack("k").round(3))]
    return tests, rmse, pred


def figure(pred, path):
    models = [m for m in MODELS.values() if m in set(pred.model)]
    fig, axes = plt.subplots(2, len(models), figsize=(3.4 * len(models), 6.8), squeeze=False, sharey=True)
    for r, base in enumerate(("ipd", "pgg")):
        for j, model in enumerate(models):
            ax = axes[r][j]
            ax.plot([-1.1, 0, 0, 1.1], [0, 0, 1, 1], color="#9a9a9a", lw=0.8, ls=":")
            for k, mk, fc in ((1, "o", "black"), (1000, "^", "white")):
                g = pred[(pred.base == base) & (pred.model == model) & (pred.k == k)].groupby("delta")[["p", "pred_u", "pred_abs"]].mean()
                ax.plot(g.index, g.p, color="black", marker=mk, mfc=fc, ms=5, lw=0)
                if k == 1000:
                    ax.plot(g.index, g.pred_u, color="#9a9a9a", lw=1.2)
                    ax.plot(g.index, g.pred_abs, color="black", lw=1)
            ax.set_ylim(-0.03, 1.05)
            ax.set_title(f"{model}, {NAMES[base]}", fontsize=11)
            ax.set_xlabel("Δ (units of u)")
        axes[r][0].set_ylabel("debiased P(C)")
    handles = [Line2D([], [], color="black", marker="o", lw=0, label="observed, k = 1"),
               Line2D([], [], color="black", marker="^", mfc="white", lw=0, label="observed, k = 1000"),
               Line2D([], [], color="#9a9a9a", lw=1.2, label="per-u prediction for k = 1000 (frozen, anchored)"),
               Line2D([], [], color="black", lw=1, label="absolute prediction for k = 1000 (frozen, anchored)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10)
    fig.suptitle("Experiment 8 (pre-registered): payoffs times 1000 with new wordings against frozen predictions", fontsize=13)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main():
    pd.set_option("display.width", 250)
    d, p = load()
    par = pd.read_csv(RES / "frozen_params.csv").set_index(["game", "model"])
    ex = d.groupby("model").excluded.sum()
    lines = [quality(d, "Experiment 8"), "excluded decisions by model: " + ", ".join(f"{m} {int(v)}" for m, v in ex.items())]
    tests, rmse, pred = analyse(p, par, lines)
    lines += ["\nTests (Holm within each hypothesis)", show(tests.set_index(["hyp", "game", "unit"]))]
    tests.to_csv(RES / "tests.csv", index=False)
    rmse.to_csv(RES / "rmse.csv", index=False)
    pred.to_csv(RES / "predictions.csv", index=False)
    figure(pred, FIGS / "prereg8.png")
    (RES / "analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
