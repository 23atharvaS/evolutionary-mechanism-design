"""Analysis of Experiment 5 (docs/research/plan.md): are payoffs read as absolute differences or as proportions?

    python scripts/analyze_scale.py   -> results/scale/analysis.txt, tests.csv, switch.csv, docs/figures/scale.png

Points are the debiased P(C) of a cell (game variant, delta, presentation, wording), averaged over its 4
agents. Scale arm (c = 0): P(C) = logistic(lambda * delta * k^gamma + b + presentation term), fitted as a
fractional logit. gamma = 1 is the absolute model (lambda per point, bias in points), gamma = 0 the
proportional one (lambda per unit u, bias in units of u); both have the same number of parameters, so
AIC_abs - AIC_prop = 2 (ll(0) - ll(1)), positive when the proportional model fits better. gamma itself is
profiled on a grid. Bootstraps resample points; Holm runs within each hypothesis.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze_experiments import B, boot_p, ci, expected, finish, fit, show
from analyze_readout import MODELS, SUPPORT, quality
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RES, FIGS = ROOT / "results" / "scale", ROOT / "docs" / "figures"
GAMMAS = np.round(np.linspace(-0.5, 1.5, 21), 2)
KS = (1, 10, 100, 1000)
NAMES = {"ipd": "PD", "pgg": "PGG (binary)"}


def load(folder=RES):
    d = pd.read_json(folder / "decisions.jsonl", lines=True)
    d["model"] = d.agent.map(MODELS)
    for k in ("fallback", "bound_A0", "bound_A1"):
        d[k] = d[k].fillna(False).astype(bool) if k in d else False
    d["frame"] = d.population.str.split("_").str[1]
    d["delta"] = d.mechanism.str.split("_").str[1].astype(float)
    d[["base", "arm"]] = d.game.str.split("_", expand=True)
    d["k"] = np.where(d.arm.str[0] == "k", d.arm.str[1:], "1").astype(int)
    d["c"] = np.where(d.arm.str[0] == "c", d.arm.str[1:], "0").astype(int)
    p = d.groupby(["game", "base", "model", "k", "c", "delta", "frame", "wording"]).agg(
        p=("p_c", "mean"), bias=("label_bias", "mean")).reset_index()
    p["f"] = np.where(p.frame == "table", 0.5, -0.5)
    return d, p


def X(p, gamma):
    return np.column_stack([p.delta * p.k.astype(float) ** gamma, np.ones(len(p)), p.f])


def profile(p):
    ll = np.array([fit(X(p, g), p.p.to_numpy(float), SUPPORT)[1] for g in GAMMAS])
    i0, i1 = np.where(GAMMAS == 0)[0][0], np.where(GAMMAS == 1)[0][0]
    return {"gamma": GAMMAS[ll.argmax()], "d_aic": 2 * (ll[i0] - ll[i1]), "ll_abs": ll[i1], "ll_prop": ll[i0]}


def switch(p):
    b, _ = fit(X(p, 0), p.p.to_numpy(float), SUPPORT)
    return {"lambda": b[0], "switch": -b[1] / b[0] if b[0] else np.nan}


def boot(p, stat, b=B, seed=0):
    rng = np.random.default_rng(seed)
    p = p.reset_index(drop=True)
    return pd.DataFrame([stat(p.iloc[rng.integers(0, len(p), len(p))]) for _ in range(b)])


def scale_arm(p, lines):
    rows, tests = [], []
    for (base, model), g in p[p.c == 0].groupby(["base", "model"], sort=False):
        point, draws = profile(g), boot(g, profile, b=500)
        lo, hi = ci(draws.gamma)
        dlo, dhi = ci(draws.d_aic)
        winner = "proportional" if point["d_aic"] > 0 else "absolute"
        tests.append({"hyp": "H10", "game": base, "unit": model, "estimate": point["d_aic"], "ci_low": dlo, "ci_high": dhi,
                      "p": boot_p(draws.d_aic, lambda x: x <= 0), "gamma": point["gamma"], "gamma_lo": lo, "gamma_hi": hi,
                      "winner": winner, "test": "AIC_abs - AIC_prop > 0 (bootstrap over points, 500 draws)",
                      # k = 1 is the only scale with decimals in most cells, so refit without it as a check
                      **{f"{key}_k10up": v for key, v in profile(g[g.k >= 10]).items() if key in ("gamma", "d_aic")}})
        for k in KS:
            gk = g[g.k == k]
            s, sd = switch(gk), boot(gk, switch, seed=k)
            sw = sd.switch.where(sd["lambda"] > 0)
            rows.append({"game": base, "model": model, "k": k, "lambda": s["lambda"], "switch": s["switch"],
                         "switch_lo": ci(sw)[0], "switch_hi": ci(sw)[1], "label_bias": gk.bias.mean()})
    sw = pd.DataFrame(rows)
    lines += ["\nScale arm: switch point (units of u) by k, pooled Table/Stated fit (lambda per unit u)",
              show(sw.set_index(["game", "model", "k"]))]
    return sw, finish(pd.DataFrame(tests))


def shift_arm(p, lines):
    tests = []
    for (base, model), g in p[p.k == 1].groupby(["base", "model"], sort=False):
        w = g[g.delta < 0].pivot_table(index=["delta", "frame", "wording"], columns="c", values="p")
        for c in (10, 100):
            diff = (w[c] - w[0]).to_numpy()
            rng = np.random.default_rng(c)
            draws = pd.Series([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(B)])
            tests.append({"hyp": "H11" if c == 100 else "H11 (c=10)", "game": base, "unit": model,
                          "estimate": diff.mean(), "ci_low": ci(draws)[0], "ci_high": ci(draws)[1],
                          "p": boot_p(draws, lambda x: x <= 0),
                          "test": f"P(C) at delta < 0, c = {c} minus c = 0, matched cells (bootstrap over cells)"})
    t = p[p.k == 1].groupby(["base", "model", "c", "frame"]).p.mean().unstack(["c", "frame"])
    lines += ["\nShift arm: mean debiased P(C) over all delta (k = 1)", show(t)]
    return finish(pd.DataFrame(tests))


def comprehension(lines):
    base = [ROOT / "results" / "readout" / f for f in ("comprehension.csv", "comprehension_8b.csv")]
    new = ROOT / "results" / "readout" / "comprehension_scale.csv"
    if not new.exists():
        return
    c = pd.concat([pd.read_csv(f) for f in base] + [pd.read_csv(new)])
    c = c[(c.presentation == "table") & c.mechanism.str.startswith("delta")]
    c["variant"] = c.game.str.split("_").str[1].fillna("k1")
    c["game"] = c.game.str.split("_").str[0]
    c["model"] = c.model.map(MODELS)
    c["side"] = np.where(c.mechanism.str.contains("-"), "delta < 0", "delta >= 0")
    t = c.pivot_table(index=["game", "model"], columns=["variant", "side"], values="correct", aggfunc="mean")
    lines += ["\nComprehension, Table: share correct by variant (k1 = Experiment 3 prompts) and side of delta", show(t)]


def figure(p, sw, path):
    models = [m for m in MODELS.values() if m in set(p.model)]
    fig, axes = plt.subplots(3, len(models), figsize=(3.4 * len(models), 9.6), squeeze=False)
    for j, model in enumerate(models):
        ax = axes[0][j]
        for base, ls, mk in (("ipd", "-", "o"), ("pgg", "--", "s")):
            s = sw[(sw.game == base) & (sw.model == model)]
            ok = s["lambda"] > 0
            ax.errorbar(s.k[ok], s.switch[ok], yerr=[(s.switch - s.switch_lo)[ok].clip(0), (s.switch_hi - s.switch)[ok].clip(0)],
                        color="black", ls=ls, marker=mk, ms=5, mfc="white" if base == "pgg" else "black", capsize=2, lw=1)
        ax.axhline(0, color="#9a9a9a", lw=1)
        ax.set_xscale("log")
        ax.set_ylim(-6, 0.5)
        ax.set_title(model, fontsize=11)
        ax.set_xlabel("payoff scale k")
        for r, base in ((1, "ipd"), (2, "pgg")):
            ax = axes[r][j]
            ax.plot([-1.1, 0, 0, 1.1], [0, 0, 1, 1], color="#9a9a9a", lw=1)
            for c, mk in ((0, "o"), (10, "^"), (100, "s")):
                m = p[(p.base == base) & (p.model == model) & (p.k == 1) & (p.c == c)].groupby("delta").p.mean()
                ax.plot(m.index, m, color="black", marker=mk, ms=5, lw=0.8, mfc="black" if c == 0 else "white",
                        ls="-" if c == 0 else (":" if c == 10 else "--"))
            ax.set_ylim(-0.03, 1.05)
            ax.set_xticks([-1, 0, 1], ["-1", "0", "1"])
            ax.set_xlabel(f"Δ (units of u), {NAMES[base]}")
    axes[0][0].set_ylabel("switch point Δ* (units of u)")
    axes[1][0].set_ylabel("debiased P(C), PD")
    axes[2][0].set_ylabel("debiased P(C), PGG")
    handles = [Line2D([], [], color="black", marker="o", label="PD switch / c = 0"),
               Line2D([], [], color="black", marker="s", mfc="white", ls="--", label="PGG switch / c = 100"),
               Line2D([], [], color="black", marker="^", mfc="white", ls=":", label="c = 10"),
               Line2D([], [], color="#9a9a9a", label="Nash prediction")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10)
    fig.suptitle("Experiment 5: switch point against payoff scale k (top) and P(C) with c points added to every payoff",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main():
    pd.set_option("display.width", 250)
    d, p = load()
    lines = [quality(d, "Experiment 5")]
    sw, h10 = scale_arm(p, lines)
    h11 = shift_arm(p, lines)
    comprehension(lines)
    tests = pd.concat([h10, h11])
    lines += ["\nHypothesis tests (Holm within each hypothesis)", show(tests.set_index(["hyp", "game", "unit"]))]
    p.to_csv(RES / "cells.csv", index=False)
    sw.to_csv(RES / "switch.csv", index=False)
    tests.to_csv(RES / "tests.csv", index=False)
    figure(p, sw, FIGS / "scale.png")
    (RES / "analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
