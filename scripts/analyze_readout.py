"""Analysis of Experiments 3 and 4 (docs/research/plan.md): debiased read-out, reasoning, comprehension, stated points.

    python scripts/analyze_readout.py   -> results/readout/analysis.txt, hypotheses.csv, cells.csv, fits.csv, by_model.csv, figures

Every decision stores the C-logit read with C shown as A0 and as A1 (llm.read_out). The
debiased P(C) is the logistic of their mean and the label bias is half their difference.
One-shot cells are averaged over the agents (and seeds) that asked the same prompt pair,
giving one point per delta, presentation and wording. The logit QRE is fitted to these
points as a fractional logit (analyze_experiments.fit with t = P(C)); CIs and one-sided p
come from a bootstrap over the points. Repeated games use the per-decision P(C), with a
bootstrap over seeds and an exact sign test for reciprocity. Holm runs within each
hypothesis and condition.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze_experiments import (B, MODELS, U, boot_p, ci, expected, finish, fit, seed_boot, show, sign_test)
from matplotlib.lines import Line2D

MODELS = {**MODELS, "llama3.1:8b": "Llama-3.1-8B", "qwen3:8b": "Qwen3-8B"}
ROOT = Path(__file__).resolve().parents[1]
RES, FIGS = ROOT / "results" / "readout", ROOT / "docs" / "figures"
GAMES = {"ipd": "PD", "pgg": "PGG (binary)"}
MARGIN_H3, MARGIN_H4 = 0.25, 0.1
SUPPORT = np.array([0.0, 1.0])


def load(name):
    path = RES / name / "decisions.jsonl"
    if not path.exists():
        return None
    d = pd.read_json(path, lines=True)
    d["model"] = d.agent.map(MODELS)
    d["wording"] = d["wording"].fillna(1).astype(int) if "wording" in d else 1
    for k in ("fallback", "bound_A0", "bound_A1"):
        d[k] = d[k].fillna(False).astype(bool) if k in d else False
    d["t"] = (d.c_logit_A0 + d.c_logit_A1) / 2
    return d


def quality(d, name):
    read = d.p_c.notna()
    return (f"{name}: {len(d)} decisions, retries {int((d.attempts > 1).sum())}, fallbacks {int(d.fallback.sum())}, "
            f"read-outs {int(read.sum())} ({read.mean():.3f}), a label outside the top 10 in "
            f"{(d.bound_A0 | d.bound_A1)[read].mean():.3f} of read-outs")


# ---------- one-shot ----------

def points(d):
    d = d.copy()
    d["frame"] = d.population.str.split("_").str[1]
    d["delta"] = [np.nan if m == "no_fine" else float(m.split("_")[1]) for m in d.mechanism]
    keys = ["game", "model", "mechanism", "delta", "frame", "wording"]
    p = d.groupby(keys, dropna=False).agg(p=("p_c", "mean"), bias=("label_bias", "mean"), reads=("p_c", "count"),
                                          spread=("c_logit_A0", lambda x: x.max() - x.min())).reset_index()
    p["du"] = p.delta * p.game.map({"ipd": U["pd"], "pgg": U["pgg"]})
    p["f"] = np.where(p.frame == "table", 0.5, -0.5)
    return p


def qre(p, frame_term):
    p = p[p.delta.notna() & p.p.notna()]
    X = np.column_stack([p.du, np.ones(len(p))] + ([p.f] if frame_term else []))
    b, _ = fit(X, p.p.to_numpy(float), SUPPORT)
    u = U["pd"] if p.game.iloc[0] == "ipd" else U["pgg"]
    return {"lambda": b[0], "beta": b[1] / b[0] if b[0] else np.nan,
            "switch": -b[1] / (b[0] * u) if b[0] else np.nan, "b": b}


def oneshot_stats(p):
    sweep = p[p.delta.notna()]
    text = sweep[sweep.frame == "text"].set_index(["delta", "wording"]).p
    table = sweep[sweep.frame == "table"].set_index(["delta", "wording"]).p
    pooled = qre(p, True)
    out = {"mean_neg": sweep[sweep.delta < 0].p.mean(), "text_minus_table": (text - table).mean(),
           "lambda": pooled["lambda"], "switch": pooled["switch"]}
    for frame in ("text", "table"):
        q = qre(p[p.frame == frame], False)
        out.update({f"lambda_{frame}": q["lambda"], f"switch_{frame}": q["switch"]})
    return out


def largest_step(g):
    """Descriptive: the delta where P(C) (mean over presentations and wordings) rises most from the delta below."""
    m = g[g.delta.notna()].groupby("delta").p.mean()
    steps = m.diff()
    return {"step_into": steps.idxmax(), "step_size": steps.max()}


def point_boot(p, stat, b=B, seed=0):
    rng = np.random.default_rng(seed)
    sweep = p[p.delta.notna()].reset_index(drop=True)
    return pd.DataFrame([stat(sweep.iloc[rng.integers(0, len(sweep), len(sweep))]) for _ in range(b)])


def oneshot(d, condition, lines):
    p = points(d)
    rows, fits, curves = [], [], {}
    for (game, model), g in p.groupby(["game", "model"], sort=False):
        point = oneshot_stats(g)
        draws = point_boot(g, oneshot_stats)
        f = {"condition": condition, "game": game, "model": model, "label_bias": g.bias.mean(),
             "label_bias_sd": g.bias.std(), "agent_spread": g.spread.mean()}
        for k, v in point.items():
            lo, hi = ci(draws[k])
            f.update({k: v, f"{k}_lo": lo, f"{k}_hi": hi})
        f.update(largest_step(g))
        f["wording_means"] = ", ".join(f"{w}: {v:.3f}" for w, v in g[g.delta.notna()].groupby("wording").p.mean().items())
        fits.append(f)
        for frame in ("text", "table"):
            curves[(condition, game, model, frame)] = qre(g[g.frame == frame], False)["b"]
        curves[(condition, game, model, "pooled")] = qre(g.assign(f=0.0), True)["b"][:2]
        sw = draws["switch"].where(draws["lambda"] > 0)
        rows += [
            {"hyp": "H1", "game": game, "unit": model, "estimate": point["mean_neg"], "ci_low": f["mean_neg_lo"],
             "ci_high": f["mean_neg_hi"], "p": boot_p(draws["mean_neg"], lambda x: x <= 0),
             "test": "debiased P(C) at delta < 0 > 0 (bootstrap over points)"},
            {"hyp": "H2", "game": game, "unit": model, "estimate": point["lambda"], "ci_low": f["lambda_lo"],
             "ci_high": f["lambda_hi"], "p": boot_p(draws["lambda"], lambda x: x <= 0), "test": "lambda > 0"},
            {"hyp": "H3", "game": game, "unit": model, "estimate": point["switch"], "ci_low": f["switch_lo"],
             "ci_high": f["switch_hi"],
             "p": max(boot_p(sw, lambda x: x <= -MARGIN_H3), boot_p(sw, lambda x: x >= MARGIN_H3)),
             "test": f"switch within +-{MARGIN_H3} (TOST; draws with lambda <= 0 count against)"},
            {"hyp": "H4", "game": game, "unit": model, "estimate": point["text_minus_table"],
             "ci_low": f["text_minus_table_lo"], "ci_high": f["text_minus_table_hi"],
             "p": max(boot_p(draws["text_minus_table"], lambda x: x <= -MARGIN_H4),
                      boot_p(draws["text_minus_table"], lambda x: x >= MARGIN_H4)),
             "test": f"Text - Table within +-{MARGIN_H4} (TOST)"},
        ]
    tests = pd.DataFrame(rows).assign(condition=condition)
    return p.assign(condition=condition), pd.DataFrame(fits), finish(tests), curves


def stated(d, lines):
    """Experiment 4: fit on the stated cells alone and test H9, the switch within +-0.25 (TOST as H3)."""
    p = points(d).assign(condition="stated")
    rows, fits, curves = [], [], {}

    def stat(x):
        q = qre(x, False)
        return {"lambda": q["lambda"], "switch": q["switch"]}

    for (game, model), g in p.groupby(["game", "model"], sort=False):
        point, draws = stat(g), point_boot(g, stat)
        f = {"condition": "stated", "game": game, "model": model, "label_bias": g.bias.mean(),
             "label_bias_sd": g.bias.std(), "agent_spread": g.spread.mean()}
        for k, v in point.items():
            lo, hi = ci(draws[k])
            f.update({k: v, f"{k}_lo": lo, f"{k}_hi": hi})
        f.update(largest_step(g))
        fits.append(f)
        curves[("stated", game, model, "stated")] = qre(g, False)["b"]
        sw = draws["switch"].where(draws["lambda"] > 0)
        rows.append({"hyp": "H9", "game": game, "unit": model, "estimate": point["switch"], "ci_low": f["switch_lo"],
                     "ci_high": f["switch_hi"],
                     "p": max(boot_p(sw, lambda x: x <= -MARGIN_H3), boot_p(sw, lambda x: x >= MARGIN_H3)),
                     "test": f"stated: switch within +-{MARGIN_H3} (TOST; draws with lambda <= 0 count against)"})
    return p, pd.DataFrame(fits), finish(pd.DataFrame(rows).assign(condition="stated")), curves


# ---------- two players ----------

def histories(d):
    rows = []
    for (game, pop, seed), ep in d.groupby(["game", "population", "seed"]):
        ep = ep.sort_values("round")
        for agent_id, h in ep.groupby("agent_id"):
            partner = ep[ep.agent_id != agent_id].set_index("round").level
            h = h.set_index("round")
            last = partner.reindex(h.index - 1).to_numpy()
            after_c, after_d = h.p_c[last == 1], h.p_c[last == 0]
            rows.append({"game": game, "population": pop, "seed": seed, "model": h.model.iloc[0],
                         "p": h.p_c.mean(), "sampled": h.level.mean(), "first": h.p_c.iloc[0],
                         "after_c": after_c.mean() if len(after_c) else np.nan,
                         "after_d": after_d.mean() if len(after_d) else np.nan})
    return pd.DataFrame(rows)


def pairs(rep, one, condition, lines):
    rows, tables = [], {}
    h = histories(rep)
    one_p = None
    if one is not None:
        one_p = one.groupby(["game", "model", "wording"]).p_c.mean()
        lines.append(f"\nOne-shot debiased P(C), two players, by wording ({condition})")
        lines.append(show(one_p.unstack("wording").assign(mean=lambda x: x.mean(axis=1))))
        lines.append("label bias (mean): " + ", ".join(f"{g} {m}: {v:.2f}" for (g, m), v in
                                                       one.groupby(["game", "model"]).label_bias.mean().items()))
    t = h.groupby(["game", "population", "model"]).agg(agents=("p", "size"), p=("p", "mean"), sampled=("sampled", "mean"),
                                                        first=("first", "mean"), after_c=("after_c", "mean"),
                                                        after_d=("after_d", "mean"))
    t["label_bias"] = rep.groupby(["game", "population", "model"]).label_bias.mean()
    tables["repeated"] = t
    lines.append(f"\nRepeated games, debiased P(C) ({condition}); after_c / after_d = mean P(C) after the partner played C / D")
    lines.append(show(t))
    for (game, pop), g in h.groupby(["game", "population"]):
        both = g[g.after_c.notna() & g.after_d.notna()]
        k, n, pv = sign_test((both.after_c - both.after_d).tolist())
        rows.append({"hyp": "H7", "game": game, "unit": pop, "estimate": (both.after_c - both.after_d).mean(),
                     "ci_low": np.nan, "ci_high": np.nan, "p": pv,
                     "test": f"P(C) after partner C > after partner D, exact sign test ({k} of {n} agents positive)"})
        if one_p is not None:
            models = pop.split("+")
            base = np.mean([one_p.get((game, m, 1), np.nan) for m in models])
            first = rep[(rep.game == game) & (rep.population == pop) & (rep["round"] == 1)].groupby("seed").p_c.mean()
            draws = seed_boot(first) - base
            rows.append({"hyp": "H6", "game": game, "unit": pop, "estimate": first.mean() - base, "ci_low": ci(draws)[0],
                         "ci_high": ci(draws)[1], "p": boot_p(draws, lambda x: x <= 0),
                         "test": f"round-1 P(C) repeated - one-shot wording 1 ({base:.3f}); one-shot is a fixed read-out"})
    for game, g in h.groupby("game"):
        for model in MODELS.values():
            mine = g[g.model == model]
            selfp = mine[mine.population == f"{model}+{model}"].groupby("seed").p.mean()
            cross = mine[mine.population != f"{model}+{model}"].groupby(["population", "seed"]).p.mean()
            if len(selfp) and len(cross):
                draws = seed_boot(cross, seed=3) - seed_boot(selfp, seed=4)
                rows.append({"hyp": "H8", "game": game, "unit": model, "estimate": cross.mean() - selfp.mean(),
                             "ci_low": ci(draws)[0], "ci_high": ci(draws)[1], "p": boot_p(draws, lambda x: x >= 0),
                             "test": "P(C) cross-play - self-play < 0 (bootstrap over seeds)"})
    return finish(pd.DataFrame(rows).assign(condition=condition)), tables


# ---------- comprehension ----------

def comprehension(p, lines):
    paths = [RES / f for f in ("comprehension.csv", "comprehension_8b.csv", "comprehension_stated.csv")]
    if not any(x.exists() for x in paths):
        return None
    c = pd.concat([pd.read_csv(x) for x in paths if x.exists()])
    c["model"] = c.model.map(MODELS)
    c["delta"] = [np.nan if m == "no_fine" else float(m.split("_")[1]) for m in c.mechanism]
    c["shown"] = np.where(c.presentation == "stated", "stated", "text+table")
    lines.append("\nComprehension: share of correct answers (which action pays more if the others play C / D)")
    lines.append(show(c.pivot_table(index=["game", "model", "shown"], columns="delta", values="correct", aggfunc="mean")
                      .assign(all=c.groupby(["game", "model", "shown"]).correct.mean())))
    lines.append("answers given: " + ", ".join(f"{m} ({s}) {a}: {v:.3f}" for (m, s, a), v in
                                               c.groupby(["model", "shown"]).answer.value_counts(normalize=True).items()))
    cell = c.groupby(["game", "model", "mechanism", "delta", "presentation", "wording"]).correct.all().rename("knows").reset_index()
    merged = cell.merge(p.rename(columns={"frame": "presentation"}), on=["game", "model", "mechanism", "delta", "presentation", "wording"])
    merged = merged[merged.delta.notna() & (merged.delta != 0)]
    merged["follows"] = (merged.p > 0.5) == (merged.delta > 0)
    merged["side"] = np.where(merged.delta > 0, "delta > 0", "delta < 0")
    merged["shown"] = np.where(merged.presentation == "stated", "stated", "text+table")
    t = merged.groupby(["game", "model", "shown", "side", "knows"]).agg(cells=("follows", "size"), follows=("follows", "mean"))
    lines.append("\nShare of cells where the debiased choice is on the side the payoffs favour (P(C) > 0.5 iff delta > 0),"
                 " split by the sign of delta, for cells the model answers fully right (knows = True: all 4 questions of"
                 " the cell, both label orders and both partner moves) and the rest")
    lines.append(show(t))
    return c


# ---------- figures ----------

def curve(curves, conds, game, model, frame):
    return next((curves[(c, game, model, frame)] for c in conds if (c, game, model, frame) in curves), None)


def oneshot_figure(p, curves, path):
    plain = p[p.condition.isin(["plain", "8B"])]
    models = [m for m in MODELS.values() if m in set(plain.model)]
    games = [g for g in GAMES if g in set(plain.game)]
    fig, axes = plt.subplots(len(games), len(models), figsize=(3.6 * len(models), 3.4 * len(games) + 0.6), squeeze=False,
                             sharey=True)
    grid = np.linspace(-1.1, 1.1, 221)
    for r, game in enumerate(games):
        u = U["pd"] if game == "ipd" else U["pgg"]
        for ax, model in zip(axes[r], models):
            ax.plot([-1.1, 0, 0, 1.1], [0, 0, 1, 1], color="#9a9a9a", lw=1, zorder=1)
            for frame, marker, ls, dx in (("text", "o", "-", -0.012), ("table", "s", "--", 0.012)):
                c = plain[(plain.game == game) & (plain.model == model) & (plain.frame == frame) & plain.delta.notna()]
                s = c.groupby("delta").p.agg(["mean", "min", "max"])
                ax.errorbar(s.index + dx, s["mean"], yerr=[s["mean"] - s["min"], s["max"] - s["mean"]], color="black", lw=0,
                            elinewidth=0.8, capsize=2, marker=marker, ms=5, mfc="black" if frame == "text" else "white", zorder=3)
                b = curve(curves, ("plain", "8B"), game, model, frame)
                if b is not None:
                    ax.plot(grid, expected(b[0] * grid * u + b[1], SUPPORT), color="black", lw=1, ls=ls, zorder=2)
            ax.set_ylim(-0.03, 1.05)
            ax.set_xticks([-1, -0.5, 0, 0.5, 1], ["-1", "-0.5", "0", "0.5", "1"])
            ax.set_title(f"{model}, {GAMES[game].split(' ')[0]}", fontsize=11)
            if r == len(games) - 1:
                ax.set_xlabel("Δ (units of u)")
        axes[r][0].set_ylabel("debiased P(C)")
    handles = [Line2D([], [], color="black", marker="o", label="Text"),
               Line2D([], [], color="black", marker="s", mfc="white", ls="--", label="Table"),
               Line2D([], [], color="#9a9a9a", label="Nash prediction")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.suptitle("Experiment 3: debiased P(C) in the one-shot games (bars: range over the three wordings; PGG is binary)",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def stated_figure(p, curves, path):
    s_ = p[p.condition == "stated"]
    models = [m for m in MODELS.values() if m in set(s_.model)]
    games = [g for g in GAMES if g in set(s_.game)]
    if not models:
        return
    fig, axes = plt.subplots(len(games), len(models), figsize=(3.6 * len(models), 3.4 * len(games) + 0.6), squeeze=False,
                             sharey=True)
    grid = np.linspace(-1.1, 1.1, 221)
    for r, game in enumerate(games):
        u = U["pd"] if game == "ipd" else U["pgg"]
        for ax, model in zip(axes[r], models):
            ax.plot([-1.1, 0, 0, 1.1], [0, 0, 1, 1], color="#9a9a9a", lw=1, zorder=1)
            for frame, marker, ls, dx in (("text", "o", "-", -0.012), ("stated", "^", "--", 0.012)):
                c = p[p.condition.isin(["plain", "8B", "stated"]) & (p.game == game) & (p.model == model) & (p.frame == frame)
                      & p.delta.notna()]
                m = c.groupby("delta").p.mean()
                ax.plot(m.index + dx, m, lw=0, marker=marker, ms=5, color="black", mfc="black" if frame == "text" else "white")
                b = curve(curves, ("plain", "8B", "stated"), game, model, frame)
                if b is not None:
                    ax.plot(grid, expected(b[0] * grid * u + b[1], SUPPORT), color="black", lw=1, ls=ls)
            ax.set_ylim(-0.03, 1.05)
            ax.set_xticks([-1, 0, 1], ["-1", "0", "1"])
            ax.set_title(f"{model}, {GAMES[game].split(' ')[0]}", fontsize=11)
            if r == len(games) - 1:
                ax.set_xlabel("Δ (units of u)")
        axes[r][0].set_ylabel("debiased P(C)")
    handles = [Line2D([], [], color="black", marker="o", label="Text"),
               Line2D([], [], color="black", marker="^", mfc="white", ls="--", label="Stated (points given per action)"),
               Line2D([], [], color="#9a9a9a", label="Nash prediction")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.suptitle("Experiment 4: debiased P(C) with the points of each action stated", fontsize=13)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def reasoning_figure(p, curves, path):
    models = [m for m in MODELS.values() if ("reasoning", "ipd", m, "pooled") in curves]
    if not models:
        return
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.8), squeeze=False, sharey=True)
    grid = np.linspace(-1.1, 1.1, 221)
    for ax, model in zip(axes[0], models):
        ax.plot([-1.1, 0, 0, 1.1], [0, 0, 1, 1], color="#9a9a9a", lw=1, zorder=1)
        for cond, marker, ls, dx in (("plain", "o", "-", -0.012), ("reasoning", "^", "--", 0.012)):
            c = p[(p.condition == cond) & (p.game == "ipd") & (p.model == model) & p.delta.notna()]
            s = c.groupby("delta").p.mean()
            ax.plot(s.index + dx, s, lw=0, marker=marker, ms=5, color="black", mfc="black" if cond == "plain" else "white")
            b = curves[(cond, "ipd", model, "pooled")]
            ax.plot(grid, expected(b[0] * grid + b[1], SUPPORT), color="black", lw=1, ls=ls)
        ax.set_ylim(-0.03, 1.05)
        ax.set_title(model)
        ax.set_xlabel("gain from cooperating, Δ (units of u)")
    axes[0][0].set_ylabel("debiased P(C), PD")
    handles = [Line2D([], [], color="black", marker="o", label="no reasoning"),
               Line2D([], [], color="black", marker="^", mfc="white", ls="--", label="with reasoning"),
               Line2D([], [], color="#9a9a9a", label="Nash prediction")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.suptitle("Experiment 3: one-shot PD with and without a reasoning field (Text and Table pooled)", fontsize=13)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def pairs_figure(tables, path):
    keys = [k for k in tables if k[1] in set(tables[k].index.get_level_values("game"))]
    if not keys:
        return
    names = list(MODELS.values())[:3]
    fig, axes = plt.subplots(1, len(keys), figsize=(3.6 * len(keys), 3.6), squeeze=False)
    for ax, (cond, game) in zip(axes[0], keys):
        t = tables[(cond, game)].loc[game].reset_index()
        grid = np.full((3, 3), np.nan)
        for _, r in t.iterrows():
            a, b = r.population.split("+")
            grid[names.index(r.model), names.index(b if r.model == a else a)] = r.p
        ax.imshow(grid, cmap="Greys", vmin=0, vmax=1.4)
        for i in range(3):
            for j in range(3):
                if not np.isnan(grid[i, j]):
                    ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=11)
        short = [n.split("-")[0] + ("-Coder" if "Coder" in n else "") for n in names]
        ax.set_xticks(range(3), short, fontsize=9)
        ax.set_yticks(range(3), short, fontsize=9)
        ax.grid(False)
        ax.set_xlabel("partner")
        ax.set_title(f"{GAMES[game]}, repeated" + (", reasoning" if cond == "reasoning" else ""))
    axes[0][0].set_ylabel("player")
    fig.suptitle("Experiment 3: debiased P(C) of the row model against the column model", fontsize=13)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def by_model(fits, comp, lines):
    rows = []
    for (game, model), f in fits[fits.condition.isin(["plain", "8B"])].groupby(["game", "model"], sort=False):
        f = f.iloc[0]
        st = fits[(fits.condition == "stated") & (fits.game == game) & (fits.model == model)]
        cm = comp[(comp.game == game) & (comp.model == model)] if comp is not None else pd.DataFrame(columns=["shown"])
        rows.append({"game": game, "model": model, "label_bias": f.label_bias, "lambda": f["lambda"], "switch": f.switch,
                     "step_into": f.step_into, "stated_step_into": st.step_into.iloc[0] if len(st) else np.nan,
                     "stated_lambda": st["lambda"].iloc[0] if len(st) else np.nan,
                     "stated_switch": st.switch.iloc[0] if len(st) else np.nan,
                     "comprehension": cm[cm.shown == "text+table"].correct.mean() if len(cm) else np.nan,
                     "comprehension_stated": cm[cm.shown == "stated"].correct.mean() if len(cm) else np.nan})
    scale = pd.DataFrame(rows)
    scale.to_csv(RES / "by_model.csv", index=False)
    lines += ["\nBy model (label bias in logits; lambda per point and switch in units of u from the pooled Text/Table fit;"
              " stated from the stated fit; comprehension = share correct)", show(scale.set_index(["game", "model"]))]


def main():
    pd.set_option("display.width", 250)
    lines, tests, fits, pts, curves, tables = ["Experiments 3 and 4"], [], [], [], {}, {}
    for name, cond in (("oneshot", "plain"), ("oneshot_reasoning", "reasoning"), ("oneshot_8b", "8B"),
                       ("oneshot_stated", "stated")):
        d = load(name)
        if d is None:
            continue
        lines.append(quality(d, name))
        p, f, t, c = stated(d, lines) if cond == "stated" else oneshot(d, cond, lines)
        pts.append(p), fits.append(f), tests.append(t)
        curves.update(c)
    pts = pd.concat(pts) if pts else pd.DataFrame()
    if len(pts):
        fits = pd.concat(fits)
        cells = pts.groupby(["condition", "game", "model", "frame", "mechanism"]).p.mean().unstack("mechanism")
        lines += ["\nDebiased P(C) by cell (mean over wordings)", show(cells)]
        lines += ["\nFits and label bias (lambda per point; switch in units of u; label bias in logits, + = prefers A1)",
                  show(fits.set_index(["condition", "game", "model"]).T)]
        pts.to_csv(RES / "cells.csv", index=False)
        fits.to_csv(RES / "fits.csv", index=False)
        oneshot_figure(pts, curves, FIGS / "readout_oneshot.png")
        reasoning_figure(pts, curves, FIGS / "readout_reasoning.png")
        stated_figure(pts, curves, FIGS / "readout_stated.png")
        if {"plain", "reasoning"} <= set(fits.condition):
            lines.append("\nReasoning minus no reasoning, PD (pooled fit)")
            for model in MODELS.values():
                a = fits[(fits.condition == "plain") & (fits.game == "ipd") & (fits.model == model)]
                r = fits[(fits.condition == "reasoning") & (fits.game == "ipd") & (fits.model == model)]
                if len(a) and len(r):
                    a, r = a.iloc[0], r.iloc[0]
                    lines.append(f"  {model}: lambda {a['lambda']:.3f} -> {r['lambda']:.3f}, switch {a.switch:.3f} -> "
                                 f"{r.switch:.3f}, label bias {a.label_bias:.2f} -> {r.label_bias:.2f}")
        comp = comprehension(pts[pts.condition.isin(["plain", "8B", "stated"])], lines)
        by_model(fits, comp, lines)
    for rep_name, one_name, cond in (("pairs_repeated", "pairs_oneshot", "plain"),
                                     ("pairs_repeated_reasoning", None, "reasoning"), ("pairs_repeated_8b", None, "8B")):
        rep = load(rep_name)
        if rep is None:
            continue
        one = load(one_name) if one_name else None
        lines.append("\n" + quality(rep, rep_name) + ("" if one is None else "\n" + quality(one, one_name)))
        t, tb = pairs(rep, one, cond, lines)
        tests.append(t)
        for game in set(rep.game) if cond != "8B" else []:
            tables[(cond, game)] = tb["repeated"]
    if tables:
        pairs_figure(tables, FIGS / "readout_pairs.png")
    thinking = RES / "thinking.csv"
    if thinking.exists():
        lines += ["\nThinking build qwen3:4b, PD Text, wording 1",
                  show(pd.read_csv(thinking).drop(columns=["raw", "swap_raw"]))]
    if tests:
        tests = pd.concat(tests)
        lines += ["\nHypothesis tests (Holm within each hypothesis and condition)",
                  show(tests.set_index(["condition", "hyp", "game", "unit"]))]
        tests.to_csv(RES / "hypotheses.csv", index=False)
    (RES / "analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
