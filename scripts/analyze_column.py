"""Analysis of Experiment 6 (docs/research/plan.md): column shifts that leave the PD strategically the same.

    python scripts/analyze_column.py   -> results/column/analysis.txt, tests.csv, switch.csv, models.csv, docs/figures/column.png

Points are cell means of the debiased P(C) as in Experiment 5. ipd_aA adds A to R and T (the other plays C),
ipd_b-2 subtracts 2 from S and P; u = 1 in all of them. H14 compares three logit models on the PD points of
Experiments 5 and 6 together, each P(C) = logistic(lambda * x + b + presentation term):
absolute x = delta * u (points), per u x = delta, range x = delta * u / (T - S).
Added after seeing the Experiment 6 results (exploratory): K bias, logistic(lambda * delta + b1 * K + b0 + presentation
term), which is scale-free and lets K move P(C) as a bias; and a leave-one-model-out check of a pooled b1.
"""

from pathlib import Path

import analyze_scale as sc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze_experiments import B, boot_p, ci, expected, finish, fit, show
from analyze_readout import MODELS, SUPPORT, quality
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RES, FIGS = ROOT / "results" / "column", ROOT / "docs" / "figures"
ARMS = ("a0", "a2", "a6", "a18", "b-2")
MARGIN = 0.05
XS = {"absolute": lambda p: [p.delta * p.u], "per u": lambda p: [p.delta], "range": lambda p: [p.delta * p.u / p["range"]],
      "K bias": lambda p: [p.delta, p.K]}
K0 = 1 / 3  # K of every Experiment 5 PD game


def payoffs(game):
    """R, T, S, P of a game variant of Experiments 5 and 6."""
    kind, v = game.split("_")[1][0], int(game.split("_")[1][1:])
    return {"k": (2 * v, 3 * v, 0, v), "c": (2 + v, 3 + v, v, 1 + v), "a": (2 + v, 3 + v, 0, 1), "b": (2, 3, v, 1 + v)}[kind]


def add_payoffs(p):
    pay = pd.DataFrame(p.game.map(payoffs).tolist(), columns=list("RTSP"), index=p.index)
    R, T, S, P = (pay[x] for x in "RTSP")  # not pay.T, the transpose
    return p.assign(u=np.maximum(T - R, P - S), range=T - S, K=(R - P) / (T - S))


def data():
    _, p5 = sc.load(ROOT / "results" / "scale")
    d6, p6 = sc.load(RES)
    p6 = add_payoffs(p6.assign(arm=p6.game.str.split("_").str[1]))
    # a = 0 is the k = 1 game of Experiment 5 (same prompts, from the cache), so it enters the joint fit once
    joint = add_payoffs(pd.concat([p5[p5.base == "ipd"], p6[p6.arm != "a0"].drop(columns="arm")]))
    return d6, p6, joint


def fit_x(p, name):
    X = np.column_stack(XS[name](p) + [np.ones(len(p)), p.f])
    return fit(X, p.p.to_numpy(float), SUPPORT), X


def compare(p):
    fits = {n: fit_x(p, n) for n in XS}
    aic = {n: -2 * f[0][1] + 2 * f[1].shape[1] for n, f in fits.items()}
    # AIC of the other model minus AIC of the range (pre-set H14) or K-bias model (exploratory): positive favours it
    return {"d_aic_u": aic["per u"] - aic["range"], "d_aic_abs": aic["absolute"] - aic["range"],
            **{f"d_aic_K_{n}": aic[n] - aic["K bias"] for n in ("absolute", "per u", "range")},
            "beta_K": fits["K bias"][0][0][1], "lambda_K": fits["K bias"][0][0][0]}


def predict(p):
    test = p.game.isin(["ipd_a6", "ipd_a18"])
    train = ~test & (p.game != "ipd_b-2")
    out = {}
    for name in XS:
        (b, _), _ = fit_x(p[train], name)
        _, X = fit_x(p[test], name)
        out[f"rmse_{name}"] = float(np.sqrt(np.mean((expected(X @ b, SUPPORT) - p[test].p) ** 2)))
    return out


def matched(g, arm, base, neg_only):
    w = g[g.delta < 0] if neg_only else g
    w = w.pivot_table(index=["delta", "frame", "wording"], columns="arm", values="p")
    return (w[arm] - w[base]).to_numpy()


def mean_boot(diff, seed):
    rng = np.random.default_rng(seed)
    return pd.Series([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(B)])


def analyse(p6, joint, lines):
    tests, switches, models = [], [], []
    for model, g in p6.groupby("model", sort=False):
        diff = matched(g, "a18", "a0", True)
        draws = mean_boot(diff, 12)
        tests.append({"hyp": "H12", "unit": model, "estimate": diff.mean(), "ci_low": ci(draws)[0], "ci_high": ci(draws)[1],
                      "p": boot_p(draws, lambda x: x <= 0),
                      "test": "P(C) at delta < 0, a = 18 minus a = 0, matched cells (bootstrap over cells)"})
        sw = {}
        for i, arm in enumerate(ARMS):
            ga = g[g.arm == arm]
            s, sd = sc.switch(ga), sc.boot(ga, sc.switch, seed=i)
            sw[arm] = sd.switch.where(sd["lambda"] > 0)
            switches.append({"model": model, "arm": arm, "K": ga.K.iloc[0], "range": ga["range"].iloc[0],
                             "lambda": s["lambda"], "switch": s["switch"], "switch_lo": ci(sw[arm])[0],
                             "switch_hi": ci(sw[arm])[1], "p_neg": ga[ga.delta < 0].p.mean()})
        dd = sw["a18"] - sw["a0"]
        tests.append({"hyp": "H13", "unit": model, "estimate": switches[-2]["switch"] - switches[-5]["switch"],
                      "ci_low": ci(dd)[0], "ci_high": ci(dd)[1], "p": boot_p(dd, lambda x: x >= 0),
                      "test": "switch a = 18 minus a = 0 < 0 (bootstrap over points; draws with lambda <= 0 count against)"})
        diff = matched(g, "b-2", "a2", False)
        draws = mean_boot(diff, 2)
        tests.append({"hyp": "control", "unit": model, "estimate": diff.mean(), "ci_low": ci(draws)[0], "ci_high": ci(draws)[1],
                      "p": max(boot_p(draws, lambda x: x <= -MARGIN), boot_p(draws, lambda x: x >= MARGIN)),
                      "test": f"P(C) b = -2 minus a = 2 within +-{MARGIN}, all delta (TOST, matched cells)"})
        j = joint[joint.model == model]
        point, draws = compare(j), sc.boot(j, compare, b=500)
        h14 = ["d_aic_u", "d_aic_abs"]
        tests.append({"hyp": "H14", "unit": model, "estimate": min(point[k] for k in h14),
                      "ci_low": ci(draws[h14].min(axis=1))[0], "ci_high": ci(draws[h14].min(axis=1))[1],
                      "p": max(boot_p(draws.d_aic_u, lambda x: x <= 0), boot_p(draws.d_aic_abs, lambda x: x <= 0)),
                      "test": "range model has a lower AIC than both per-u and absolute (smaller of the two differences;"
                              " bootstrap over points, 500 draws)"})
        kb = [f"d_aic_K_{n}" for n in ("absolute", "per u", "range")]
        tests.append({"hyp": "K bias (exploratory)", "unit": model, "estimate": min(point[k] for k in kb),
                      "ci_low": ci(draws[kb].min(axis=1))[0], "ci_high": ci(draws[kb].min(axis=1))[1],
                      "p": max(boot_p(draws[k], lambda x: x <= 0) for k in kb),
                      "test": "K-bias model has a lower AIC than all three others (smallest difference; added after the"
                              " Experiment 6 results; bootstrap over points, 500 draws)"})
        # b = -2 has the K of a = 2 but negative points; refit without it so that lead does not set beta_K
        jb = j[j.game != "ipd_b-2"]
        nb = sc.boot(jb, lambda x: {"beta": fit_x(x, "K bias")[0][0][1]}, b=500).beta
        (b, _), X = fit_x(j, "K bias")
        resid = (j.p - expected(X @ b, SUPPORT)).groupby(j.game).mean()
        models.append({"model": model, **point, "beta_K_lo": ci(draws.beta_K)[0], "beta_K_hi": ci(draws.beta_K)[1],
                       "beta_K_p": boot_p(draws.beta_K, lambda x: x <= 0),
                       # the K effect in units of u, and what a = 18 (K 1/3 -> 19/21) is worth as a gain from cooperating
                       "beta_K_per_u": point["beta_K"] / point["lambda_K"],
                       "a18_in_u": point["beta_K"] / point["lambda_K"] * (19 / 21 - K0),
                       "beta_K_no_b": fit_x(jb, "K bias")[0][0][1], "beta_K_no_b_lo": ci(nb)[0], "beta_K_no_b_hi": ci(nb)[1],
                       "resid_a2": resid["ipd_a2"], "resid_b-2": resid["ipd_b-2"], **predict(j)})
    sw, models = pd.DataFrame(switches), pd.DataFrame(models)
    lomo = leave_one_model_out(joint, models.set_index("model"))
    lines += ["\nP(C) at delta < 0 (mean over cells) and switch point (units of u) by arm; K = (R - P) / (T - S)",
              show(sw.set_index(["model", "arm"])),
              "\nModel comparison on the PD points of Experiments 5 and 6 (d_aic = AIC of the other model minus AIC of the"
              " range model, positive favours range) and prediction error (RMSE of P(C)) for a = 6 and 18 from a fit on"
              " Experiment 5 and a = 0, 2",
              show(models.set_index("model").T),
              "\nLeave one model out (exploratory): beta_K = mean of the other four models' beta_K; lambda, b0 and the"
              " presentation term from the held-out model's Experiment 5 PD points (all K = 1/3); RMSE of P(C) on its"
              " a = 2, 6, 18 cells (and b = -2 apart) with the pooled beta_K, with the pooled beta_K / lambda times the model's"
              " own lambda (pooled_per_u), and with beta_K = 0",
              show(lomo.set_index("model"))]
    return finish(pd.DataFrame(tests).assign(game="ipd")), sw, models.merge(lomo, on="model")


def leave_one_model_out(joint, fits):
    rows = []
    for model, j in joint.groupby("model", sort=False):
        others = fits.drop(model)
        pooled = others.beta_K.mean()
        # the same pooling in units of u: beta_K / lambda, times the held-out model's own lambda
        per_u = (others.beta_K / others.lambda_K).mean()
        five = j[j.game.str.match(r"ipd_[kc]")]
        (b, _), _ = fit_x(five, "per u")
        row = {"model": model, "pooled_beta_K": pooled, "pooled_beta_K_per_u": per_u}
        for name, games in (("a", ["ipd_a2", "ipd_a6", "ipd_a18"]), ("b", ["ipd_b-2"])):
            t = j[j.game.isin(games)]
            eta = fit_x(t, "per u")[1] @ b
            k = (t.K - K0).to_numpy()
            for label, off in (("pooled", pooled * k), ("pooled_per_u", b[0] * per_u * k), ("zero", 0)):
                row[f"rmse_{name}_{label}"] = float(np.sqrt(np.mean((expected(eta + off, SUPPORT) - t.p) ** 2)))
        rows.append(row)
    return pd.DataFrame(rows)


def comprehension(lines):
    base = ROOT / "results" / "readout"
    new = base / "comprehension_column.csv"
    if not new.exists():
        return
    c = pd.concat([pd.read_csv(base / f) for f in ("comprehension.csv", "comprehension_8b.csv", "comprehension_stated.csv")]
                  + [pd.read_csv(new)])
    c = c[c.game.isin(["ipd", "ipd_a18"]) & c.presentation.isin(["table", "stated"]) & c.mechanism.str.startswith("delta")]
    c["arm"] = np.where(c.game == "ipd", "a0", "a18")
    c["model"] = c.model.map(MODELS)
    c["side"] = np.where(c.mechanism.str.contains("-"), "delta < 0", "delta >= 0")
    t = c.pivot_table(index=["model", "presentation"], columns=["arm", "side"], values="correct", aggfunc="mean")
    lines += ["\nComprehension, PD: share correct at a = 0 (Experiments 3 and 4) and a = 18", show(t)]


def figure(p6, sw, path):
    models = [m for m in MODELS.values() if m in set(p6.model)]
    fig, axes = plt.subplots(2, len(models), figsize=(3.4 * len(models), 6.8), squeeze=False)
    style = {"a0": ("o", "black", "-"), "a2": ("s", "white", "-"), "a6": ("^", "white", "-"), "a18": ("D", "black", "--"),
             "b-2": ("x", "black", ":")}
    for j, model in enumerate(models):
        ax = axes[0][j]
        ax.plot([-1.1, 0, 0, 1.1], [0, 0, 1, 1], color="#9a9a9a", lw=1)
        for arm, (mk, fc, ls) in style.items():
            m = p6[(p6.model == model) & (p6.arm == arm)].groupby("delta").p.mean()
            ax.plot(m.index, m, color="black", marker=mk, mfc=fc, ms=5, lw=0.8, ls=ls)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xticks([-1, 0, 1], ["-1", "0", "1"])
        ax.set_title(model, fontsize=11)
        ax.set_xlabel("Δ (units of u)")
        ax = axes[1][j]
        s = sw[sw.model == model].set_index("arm")
        a = s.loc[["a0", "a2", "a6", "a18"]]
        ok = a["lambda"] > 0
        ax.errorbar(a.K[ok], a.switch[ok], yerr=[(a.switch - a.switch_lo)[ok].clip(0), (a.switch_hi - a.switch)[ok].clip(0)],
                    color="black", marker="o", ms=5, capsize=2, lw=1)
        if s.loc["b-2", "lambda"] > 0:
            ax.plot(s.loc["b-2", "K"] + 0.015, s.loc["b-2", "switch"], color="black", marker="x", ms=7, lw=0)
        ax.axhline(0, color="#9a9a9a", lw=1)
        ax.set_ylim(-6, 0.5)
        ax.set_xlabel("K = (R - P) / (T - S)")
    axes[0][0].set_ylabel("debiased P(C), PD")
    axes[1][0].set_ylabel("switch point Δ* (units of u)")
    handles = [Line2D([], [], color="black", marker=mk, mfc=fc, ls=ls, label=f"a = {arm[1:]}" if arm[0] == "a" else "b = -2")
               for arm, (mk, fc, ls) in style.items()] + [Line2D([], [], color="#9a9a9a", label="Nash prediction")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=10)
    fig.suptitle("Experiment 6: P(C) when a is added to the points earned against C (top) and switch point against K",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main():
    pd.set_option("display.width", 250)
    d6, p6, joint = data()
    lines = [quality(d6, "Experiment 6")]
    k1 = sc.load(ROOT / "results" / "scale")[1].query("game == 'ipd_k1'").set_index(["model", "delta", "frame", "wording"]).p
    a0 = p6[p6.arm == "a0"].set_index(["model", "delta", "frame", "wording"]).p
    lines.append(f"a = 0 against the Experiment 5 k = 1 cells: largest difference {(a0 - k1).abs().max():.2g}")
    tests, sw, models = analyse(p6, joint, lines)
    comprehension(lines)
    lines += ["\nHypothesis tests (Holm within each hypothesis)", show(tests.set_index(["hyp", "unit"]))]
    p6.to_csv(RES / "cells.csv", index=False)
    sw.to_csv(RES / "switch.csv", index=False)
    models.to_csv(RES / "models.csv", index=False)
    tests.to_csv(RES / "tests.csv", index=False)
    figure(p6, sw, FIGS / "column.png")
    (RES / "analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
