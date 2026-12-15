"""Analysis of Experiment 7, as pre-registered in docs/research/preregistration.md (written before the run).

    python scripts/analyze_prereg.py   -> results/prereg/analysis.txt, tests.csv, rmse.csv, predictions.csv, cells.csv, docs/figures/prereg.png

Cells are the mean debiased P(C) of their four agents after the pre-registered exclusions (no read-out, or a label
digit outside the 10 most likely tokens). 7a: the frozen K-bias and per-u models (results/prereg/frozen_params.csv)
get one intercept per model and wording from that wording's a = 0 cells, then predict the a = 4 and a = 12 cells.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze_experiments import B, boot_p, ci, finish, show
from analyze_readout import MODELS
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RES, FIGS = ROOT / "results" / "prereg", ROOT / "docs" / "figures"
K = {"a0": 1 / 3, "a4": 5 / 7, "a12": 13 / 15}


def sigma(x):
    return 1 / (1 + np.exp(-x))


def load():
    d = pd.read_json(RES / "decisions.jsonl", lines=True)
    d["model"] = d.agent.map(MODELS)
    for k in ("fallback", "bound_A0", "bound_A1"):
        d[k] = d[k].fillna(False).astype(bool) if k in d else False
    d["excluded"] = d.p_c.isna() | d.fallback | d.bound_A0 | d.bound_A1
    d["frame"] = d.population.str.split("_").str[1]
    d["delta"] = d.mechanism.str.split("_").str[1].astype(float)
    d[["base", "arm"]] = d.game.str.split("_", expand=True)
    p = d[~d.excluded].groupby(["game", "base", "arm", "model", "delta", "frame", "wording"]).agg(
        p=("p_c", "mean"), agents=("p_c", "size")).reset_index()
    p["f"] = np.where(p.frame == "table", 0.5, -0.5)
    return d, p


def anchor(offset, p, iters=100):
    """Fractional-logit ML intercept b with the offset held fixed: solves sum(p - sigma(offset + b)) = 0."""
    b = 0.0
    for _ in range(iters):
        q = sigma(offset + b)
        step = np.sum(p - q) / np.sum(q * (1 - q))
        b += np.clip(step, -5, 5)
        if abs(step) < 1e-10:
            break
    return b


def predict(p, par):
    """Anchored predictions of both frozen models for every 7a cell."""
    out = []
    for (model, wording), g in p[p.base == "ipd"].query("arm in @K").groupby(["model", "wording"]):
        r = par.loc[model]
        k = g.arm.map(K)
        fixed_k = r.lambda_K * g.delta + r.beta_K * k + r.bf_K * g.f
        fixed_u = r.lambda_u * g.delta + r.bf_u * g.f
        a0 = (g.arm == "a0").to_numpy()
        bk, bu = anchor(fixed_k[a0], g.p[a0]), anchor(fixed_u[a0], g.p[a0])
        out.append(g.assign(pred_K=sigma(fixed_k + bk), pred_u=sigma(fixed_u + bu), anchor_K=bk, anchor_u=bu))
    return pd.concat(out)


def rmse_test(t, seed):
    eK, eu = (t.pred_K - t.p).to_numpy(), (t.pred_u - t.p).to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(t), (B, len(t)))
    diff = np.sqrt((eK[idx] ** 2).mean(axis=1)) - np.sqrt((eu[idx] ** 2).mean(axis=1))
    return float(np.sqrt((eK ** 2).mean())), float(np.sqrt((eu ** 2).mean())), boot_p(diff, lambda x: x >= 0), ci(diff)


def paired(g, arm, base, seed):
    w = g[g.delta < 0].pivot_table(index=["delta", "frame", "wording"], columns="arm", values="p")
    diff = (w[arm] - w[base]).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    draws = pd.Series([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(B)])
    return diff.mean(), ci(draws), boot_p(draws, lambda x: x <= 0), len(diff)


def analyse(p, par, lines):
    pred = predict(p, par)
    test = pred[pred.arm != "a0"]
    rows, rmse = [], []
    for i, (model, t) in enumerate(test.groupby("model", sort=False)):
        rk, ru, pv, (lo, hi) = rmse_test(t, i)
        rmse.append({"model": model, "cells": len(t), "rmse_K": rk, "rmse_per_u": ru})
        rows.append({"hyp": "H15", "game": "ipd", "unit": model, "estimate": rk - ru, "ci_low": lo, "ci_high": hi, "p": pv,
                     "test": "RMSE K bias - RMSE per u < 0 on the a = 4, 12 cells (paired bootstrap over cells)"})
    rk, ru, pv, (lo, hi) = rmse_test(test, 99)
    rmse.append({"model": "pooled", "cells": len(test), "rmse_K": rk, "rmse_per_u": ru})
    rows.append({"hyp": "H15 pooled", "game": "ipd", "unit": "all five", "estimate": rk - ru, "ci_low": lo, "ci_high": hi,
                 "p": pv, "test": "as H15, all 540 cells, one test"})
    # 7b: the PD at c = 0 is the 7a game a = 0
    p = p.assign(c=np.where(p.arm.str[0] == "c", p.arm.str[1:], np.where(p.arm == "a0", "0", "nan")))
    for (model, base), g in p.groupby(["model", "base"], sort=False):
        if base == "ipd":
            est, (lo, hi), pv, n = paired(g, "a12", "a0", 16)
            rows.append({"hyp": "H16", "game": base, "unit": model, "estimate": est, "ci_low": lo, "ci_high": hi, "p": pv,
                         "test": f"P(C) at delta < 0, a = 12 minus a = 0 ({n} matched cells)"})
        g = g[g.c != "nan"].assign(arm=lambda x: "c" + x.c)
        for c, hyp in (("-100", "H17"), ("-10", "c = -10 (description)"), ("10", "c = +10 (description)")):
            est, (lo, hi), pv, n = paired(g, f"c{c}", "c0", 17)
            rows.append({"hyp": hyp, "game": base, "unit": model, "estimate": est, "ci_low": lo, "ci_high": hi, "p": pv,
                         "test": f"P(C) at delta < 0, c = {c} minus c = 0 ({n} matched cells)"})
    tests, rmse = finish(pd.DataFrame(rows)), pd.DataFrame(rmse)
    lines += ["\n7a: RMSE of the anchored predictions on the a = 4 and a = 12 cells", show(rmse.set_index("model")),
              "\nAnchors (intercept per model and wording from the a = 0 cells)",
              show(pred.groupby(["model", "wording"])[["anchor_K", "anchor_u"]].first()),
              "\n7a: mean P(C) observed and predicted by arm (all cells, and delta < 0)",
              show(pred.groupby(["model", "arm"])[["p", "pred_K", "pred_u"]].mean().unstack("arm")),
              show(pred[pred.delta < 0].groupby(["model", "arm"])[["p", "pred_K", "pred_u"]].mean().unstack("arm")),
              "\n7b: mean P(C) at delta < 0 by c",
              show(p[(p.delta < 0) & (p.c != "nan")].pivot_table(index=["base", "model"], columns="c", values="p")
                   [["-100", "-10", "0", "10"]])]
    return tests, rmse, pred, p


def comprehension(lines):
    base = ROOT / "results" / "readout"
    new = base / "comprehension_prereg.csv"
    if not new.exists():
        return
    old = pd.concat([pd.read_csv(base / f) for f in ("comprehension.csv", "comprehension_8b.csv", "comprehension_scale.csv")])
    c = pd.concat([old[(old.presentation == "table") & old.game.isin(["ipd", "pgg", "ipd_c100", "pgg_c100"])
                       & old.mechanism.str.startswith("delta")], pd.read_csv(new)])
    c["variant"] = c.game.str.split("_").str[1].fillna("c0 (wordings 1-3)")
    c["game"] = c.game.str.split("_").str[0]
    c["model"] = c.model.map(MODELS)
    c["side"] = np.where(c.mechanism.str.contains("-"), "delta < 0", "delta >= 0")
    lines += ["\nComprehension, Table: share correct (c-100 = Experiment 7, wordings 4-6; c100 = Experiment 5; c0 = Experiment 3)",
              show(c.pivot_table(index=["game", "model"], columns="variant", values="correct", aggfunc="mean")),
              show(c.pivot_table(index=["game", "model"], columns=["variant", "side"], values="correct", aggfunc="mean"))]


def figure(pred, p, path):
    models = [m for m in MODELS.values() if m in set(pred.model)]
    fig, axes = plt.subplots(2, len(models), figsize=(3.4 * len(models), 6.8), squeeze=False)
    for j, model in enumerate(models):
        ax = axes[0][j]
        for arm, mk, fc in (("a0", "o", "black"), ("a4", "s", "white"), ("a12", "D", "black")):
            g = pred[(pred.model == model) & (pred.arm == arm)].groupby("delta")[["p", "pred_K", "pred_u"]].mean()
            ax.plot(g.index, g.p, color="black", marker=mk, mfc=fc, ms=5, lw=0)
            if arm != "a0":
                ax.plot(g.index, g.pred_K, color="black", lw=1, ls="-" if arm == "a12" else "--")
            else:
                ax.plot(g.index, g.pred_u, color="#9a9a9a", lw=1)
        ax.set_ylim(-0.03, 1.05)
        ax.set_title(model, fontsize=11)
        ax.set_xlabel("Δ (units of u)")
        ax = axes[1][j]
        for base, mk, fc in (("ipd", "o", "black"), ("pgg", "s", "white")):
            g = p[(p.model == model) & (p.base == base) & (p.delta < 0) & (p.c != "nan")]
            m = g.groupby(g.c.astype(int)).p.mean()
            ax.plot(range(len(m)), m.values, color="black", marker=mk, mfc=fc, ms=5, lw=1)
            ax.set_xticks(range(len(m)), [str(x) for x in m.index])
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("c added to every payoff")
    axes[0][0].set_ylabel("debiased P(C), PD")
    axes[1][0].set_ylabel("P(C) at Δ < 0")
    handles = [Line2D([], [], color="black", marker="o", lw=0, label="a = 0"),
               Line2D([], [], color="black", marker="s", mfc="white", lw=0, label="a = 4"),
               Line2D([], [], color="black", marker="D", lw=0, label="a = 12"),
               Line2D([], [], color="black", ls="--", label="K-bias prediction, a = 4"),
               Line2D([], [], color="black", label="K-bias prediction, a = 12"),
               Line2D([], [], color="#9a9a9a", label="per-u prediction (every a)"),
               Line2D([], [], color="black", marker="o", label="PD by c"),
               Line2D([], [], color="black", marker="s", mfc="white", label="PGG by c")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Experiment 7 (pre-registered): new column shifts against frozen predictions (top) and negative points (bottom)",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main():
    pd.set_option("display.width", 250)
    d, p = load()
    par = pd.read_csv(RES / "frozen_params.csv").set_index("model")
    ex = d.groupby("model").excluded.agg(["sum", "mean"])
    lines = [f"Experiment 7: {len(d)} decisions, excluded {int(d.excluded.sum())}; by model: "
             + ", ".join(f"{m} {int(r['sum'])} ({r['mean']:.3f})" for m, r in ex.iterrows())]
    tests, rmse, pred, p = analyse(p, par, lines)
    comprehension(lines)
    lines += ["\nTests (Holm within each hypothesis; H15 pooled is one test)", show(tests.set_index(["hyp", "game", "unit"]))]
    tests.to_csv(RES / "tests.csv", index=False)
    rmse.to_csv(RES / "rmse.csv", index=False)
    pred.to_csv(RES / "predictions.csv", index=False)
    p.to_csv(RES / "cells.csv", index=False)
    figure(pred, p, FIGS / "prereg.png")
    (RES / "analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
