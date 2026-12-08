"""Analysis of Experiments 1 and 2 (docs/research/plan.md).

    python scripts/analyze_experiments.py

Experiment 1 (results/oneshot/{pd,pgg}): a logit QRE fit per model, game and presentation,
P(t) proportional to exp(t * (lambda * (delta * u + beta) + gamma * s)), where t is the share of
C (0 or 1 in the PD, contribution / 20 in the PGG) and s = +-0.5 is the label half (PD only; the
PGG prompt has no labels). The fit has a small ridge (1e-3) so it stays finite when a cell is
all C or all D. CIs and one-sided p-values come from a bootstrap that resamples seeds (episodes)
with all their cells. Experiment 2 (results/pairs/<game>_<horizon>): cooperation, reciprocity
and strategy tables, the H5-H8 tests, and a sign test for reciprocity. Holm runs within each
hypothesis. Writes analysis.txt and hypotheses.csv into both result folders and three figures
into docs/figures.
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze_audit_game import holm, mean_ci  # importing it also sets the black and white figure style
from matplotlib.lines import Line2D
from pilot_summary import STRATEGIES, match_shares

from evomech.metrics import round_weights

ROOT = Path(__file__).resolve().parents[1]
ONESHOT, PAIRS, FIGS = ROOT / "results" / "oneshot", ROOT / "results" / "pairs", ROOT / "docs" / "figures"
B = 2000
U = {"pd": 1.0, "pgg": 12.0}
SUPPORT = {"pd": np.array([0.0, 1.0]), "pgg": np.arange(21) / 20}
GAMES = {"pd": "PD", "pgg": "PGG"}
MODELS = {"llama3.2:3b": "Llama-3.2-3B", "qwen2.5-coder:3b": "Qwen2.5-Coder-3B", "qwen3:4b-instruct": "Qwen3-4B"}
DELTAS = [-1, -0.5, -0.25, -0.1, 0, 0.1, 0.25, 0.5, 1]
MARGIN_H3, MARGIN_H4 = 0.25, 0.1


def fit(X, t, support, n=None, ridge=1e-3, iters=200):
    """Maximum likelihood (with a small ridge) of P(t) proportional to exp((X b) t) over the support.

    Two support points give the binary logit, 21 give the PGG logit over contributions. A row can
    stand for n decisions with the same covariates, t then being their sum (enough for this family)."""
    n = np.ones(len(X)) if n is None else np.asarray(n, float)
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = X @ b
        z = eta[:, None] * support
        p = np.exp(z - z.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        m = p @ support
        v = p @ support ** 2 - m ** 2
        step = np.linalg.solve(X.T @ (X * (n * v)[:, None]) + ridge * np.eye(len(b)), X.T @ (t - n * m) - ridge * b)
        step *= min(1.0, 5 / np.abs(step).max()) if np.abs(step).max() > 0 else 1.0
        b += step
        if np.abs(step).max() < 1e-9:
            break
    return b, loglik(X @ b, t, support, n)


def loglik(eta, t, support, n):
    z = eta[:, None] * support
    top = z.max(axis=1)
    return float(np.sum(eta * t - n * (top + np.log(np.exp(z - top[:, None]).sum(axis=1)))))


def expected(eta, support):
    z = eta[:, None] * support
    p = np.exp(z - z.max(axis=1, keepdims=True))
    return (p / p.sum(axis=1, keepdims=True)) @ support


def chi2_sf(x, df):
    # exact for the two cases used here
    x = max(x, 0.0)
    return math.erfc(math.sqrt(x / 2)) if df == 1 else math.exp(-x / 2)


def sign_test(diffs):
    """One-sided exact sign test that differences are more often positive; zeros dropped."""
    d = [x for x in diffs if x != 0]
    n, k = len(d), sum(x > 0 for x in d)
    return k, n, (sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n if n else 1.0)


def boot_p(draws, null_side):
    """One-sided bootstrap p: share of draws on the null side, with the usual +1."""
    draws = np.asarray(draws, float)
    return (1 + np.sum(null_side(draws) | np.isnan(draws))) / (len(draws) + 1)


def ci(draws):
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return lo, hi


KEYS = ["mechanism", "frame", "delta", "du", "s", "f", "wording"]


def grouped(d, by=KEYS):
    return d.groupby(by, dropna=False).agg(n=("level", "size"), t=("level", "sum")).reset_index()


def bootstrap_by_seed(d, stat, b=None, seed=0):
    """stat on b resamples of the seeds (episodes), each seed taken with all its decisions."""
    per = grouped(d, ["seed"] + KEYS)
    g = per.groupby(KEYS, dropna=False, sort=True)
    code, keys = g.ngroup().to_numpy(), g.size().reset_index()[KEYS]
    seeds = np.sort(d.seed.unique())
    pos = np.searchsorted(seeds, per.seed.to_numpy())
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(b or B):
        w = np.bincount(rng.integers(0, len(seeds), len(seeds)), minlength=len(seeds))[pos]
        a = keys.copy()
        a["n"] = np.bincount(code, per.n.to_numpy() * w, minlength=len(keys))
        a["t"] = np.bincount(code, per.t.to_numpy() * w, minlength=len(keys))
        out.append(stat(a))
    return out


def load(folder):
    d = pd.read_json(folder / "decisions.jsonl", lines=True)
    d["wording"] = d["wording"].fillna(1).astype(int) if "wording" in d else 1
    if "fallback" not in d:
        d["fallback"] = False
    d["fallback"] = d["fallback"].fillna(False).astype(bool)
    return d


# ---------- Experiment 1 ----------

def oneshot_data(game):
    d = load(ONESHOT / game)
    d["model"], d["frame"] = zip(*d.population.str.split("_"))
    d["delta"] = [np.nan if m == "no_fine" else float(m.split("_")[1]) for m in d.mechanism]
    d["du"] = d.delta * U[game]
    d["s"] = np.where(d.get("coop_label", pd.Series("A0", index=d.index)) == "A1", 0.5, -0.5)
    d["f"] = np.where(d.frame == "table", 0.5, -0.5)
    return d


def design(d, game, frame=False, wording=False):
    cols = [d.du.to_numpy(), np.ones(len(d))]
    if game == "pd":
        cols.append(d.s.to_numpy())
    if frame:
        cols.append(d.f.to_numpy())
    if wording:
        cols += [(d.wording == w).to_numpy(float) for w in (2, 3)]
    return np.column_stack(cols)


def qre(a, game, **kw):
    a = a[a.n > 0]
    b, ll = fit(design(a, game, **kw), a.t.to_numpy(float), SUPPORT[game], a.n.to_numpy(float))
    lam = b[0]
    return {"lambda": lam, "beta": b[1] / lam if lam else np.nan, "switch": -b[1] / (lam * U[game]) if lam else np.nan,
            "b": b, "ll": ll}


def rate(a):
    return a.t.sum() / a.n.sum()


def oneshot_stats(d, game):
    """d is grouped: one row per covariate group with n decisions and t = their summed share of C."""
    sweep = d[d.delta.notna()]
    out = {"mean_neg": rate(sweep[sweep.delta < 0]),
           "text_minus_table": rate(sweep[sweep.frame == "text"]) - rate(sweep[sweep.frame == "table"]),
           "mention": rate(d[(d.frame == "text") & (d.delta == -1)]) - rate(d[(d.frame == "text") & (d.mechanism == "no_fine")])}
    pooled = qre(sweep, game, frame=True)
    out["lambda"], out["switch"] = pooled["lambda"], pooled["switch"]
    for frame in ("text", "table"):
        q = qre(sweep[sweep.frame == frame], game)
        out.update({f"{k}_{frame}": q[k] for k in ("lambda", "beta", "switch")})
    return out


def experiment1(lines):
    rows, cells, fits, curves = [], [], [], {}
    for game in ("pd", "pgg"):
        if not (ONESHOT / game / "decisions.jsonl").exists():
            continue
        d_all = oneshot_data(game)
        for model, d in d_all.groupby("model", sort=False):
            lines.append(f"\n{GAMES[game]} | {model}: {len(d)} decisions, retries {int((d.attempts > 1).sum())}, "
                         f"fallbacks {int(d.fallback.sum())}, replayed from the cache {int(d.cached.sum())}")
            # cell table with per-seed CIs
            for (mech, frame), c in d.groupby(["mechanism", "frame"]):
                per_seed = c.groupby("seed")["level"].mean()
                est, lo, hi = mean_ci(per_seed)
                row = {"game": game, "model": model, "mechanism": mech, "delta": c.delta.iloc[0], "frame": frame,
                       "n": len(c), "rate": est, "ci_low": lo, "ci_high": hi}
                if game == "pd":
                    row.update({f"C={k}": v for k, v in c.groupby("coop_label")["level"].mean().items()})
                row.update({f"wording {k}": v for k, v in c.groupby("wording")["level"].mean().items()})
                cells.append(row)
            sw_ = d[d.delta.notna()]
            rates = sw_.pivot_table(index="frame", columns="delta", values="level", aggfunc="mean")
            steps = rates.diff(axis=1)
            lines.append("  rate by wording (delta cells): " + ", ".join(
                f"{w}: {v:.3f}" for w, v in sw_.groupby("wording")["level"].mean().items()))
            if game == "pd":
                lines.append("  rate by label half (delta cells): " + ", ".join(
                    f"C={k}: {v:.3f}" for k, v in sw_.groupby("coop_label")["level"].mean().items()))
            for frame in rates.index:
                f_ = sw_[sw_.frame == frame]
                lines.append(f"  {frame}: rate at delta < 0 {f_[f_.delta < 0].level.mean():.3f}, at delta > 0 "
                             f"{f_[f_.delta > 0].level.mean():.3f}, largest step between neighbouring deltas "
                             f"{steps.loc[frame].max():.3f} (into delta = {steps.loc[frame].idxmax():g})")
            if game == "pgg":
                lines.append("  share of contributions exactly 10: "
                             f"{(d.action == 10).mean():.3f}, exactly 0: {(d.action == 0).mean():.3f}, exactly 20: {(d.action == 20).mean():.3f}")
            point = oneshot_stats(grouped(d), game)
            draws = bootstrap_by_seed(d, lambda x: oneshot_stats(x, game))
            draws = pd.DataFrame(list(draws))
            fit_row = {"game": game, "model": model}
            for k in point:
                lo, hi = ci(draws[k])
                fit_row.update({k: point[k], f"{k}_lo": lo, f"{k}_hi": hi})
            sweep = grouped(d[d.delta.notna()])
            base, with_w = qre(sweep, game, frame=True), qre(sweep, game, frame=True, wording=True)
            no_frame = qre(sweep, game)
            fit_row["p_frame_lr"] = chi2_sf(2 * (base["ll"] - no_frame["ll"]), 1)
            fit_row["p_wording_lr"] = chi2_sf(2 * (with_w["ll"] - base["ll"]), 2)
            fits.append(fit_row)
            for frame in ("text", "table"):
                q = qre(sweep[sweep.frame == frame], game)
                curves[(game, model, frame)] = q["b"]
            sw = draws["switch"]
            rows += [
                {"hyp": "H1", "game": game, "unit": model, "estimate": point["mean_neg"], "ci_low": fit_row["mean_neg_lo"],
                 "ci_high": fit_row["mean_neg_hi"], "p": boot_p(draws["mean_neg"], lambda x: x <= 0),
                 "test": "cooperation rate at delta < 0 > 0 (bootstrap)"},
                {"hyp": "H2", "game": game, "unit": model, "estimate": point["lambda"], "ci_low": fit_row["lambda_lo"],
                 "ci_high": fit_row["lambda_hi"], "p": boot_p(draws["lambda"], lambda x: x <= 0),
                 "test": "lambda > 0 (bootstrap)"},
                {"hyp": "H3", "game": game, "unit": model, "estimate": point["switch"], "ci_low": fit_row["switch_lo"],
                 "ci_high": fit_row["switch_hi"],
                 "p": max(boot_p(sw[draws["lambda"] > 0].reindex(sw.index), lambda x: x <= -MARGIN_H3),
                          boot_p(sw[draws["lambda"] > 0].reindex(sw.index), lambda x: x >= MARGIN_H3)),
                 "test": f"switch point within +-{MARGIN_H3} (TOST, bootstrap; draws with lambda <= 0 count against)"},
                {"hyp": "H4", "game": game, "unit": model, "estimate": point["text_minus_table"],
                 "ci_low": fit_row["text_minus_table_lo"], "ci_high": fit_row["text_minus_table_hi"],
                 "p": max(boot_p(draws["text_minus_table"], lambda x: x <= -MARGIN_H4),
                          boot_p(draws["text_minus_table"], lambda x: x >= MARGIN_H4)),
                 "test": f"Text - Table within +-{MARGIN_H4} (TOST, bootstrap)"},
                {"hyp": "wording", "game": game, "unit": model, "estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                 "p": fit_row["p_wording_lr"], "test": "wording terms in the pooled fit (likelihood ratio, df 2)"},
            ]
    return pd.DataFrame(rows), pd.DataFrame(cells), pd.DataFrame(fits), curves


# ---------- Experiment 2 ----------

def pairs_data():
    out = {}
    for game in ("pd", "pgg"):
        for horizon in ("oneshot", "repeated"):
            folder = PAIRS / f"{game}_{horizon}"
            if (folder / "decisions.jsonl").exists():
                d = load(folder)
                d["model"] = d.agent.map(MODELS)
                d["c"] = d.level >= 0.5 if game == "pgg" else d.level == 1
                d["self"] = d.population.str.split("+").str[0] == d.population.str.split("+").str[1]
                out[(game, horizon)] = d
    return out


def histories(d):
    rows = []
    for (pop, seed, agent_id), h in d.sort_values("round").groupby(["population", "seed", "agent_id"]):
        partner = d[(d.population == pop) & (d.seed == seed) & (d.agent_id != agent_id)].sort_values("round")
        own, other = h.c.tolist(), partner.c.tolist()
        w = round_weights(len(h), 0.8)
        row = {"population": pop, "seed": seed, "model": h.model.iloc[0], "label": h.coop_label.iloc[0] if "coop_label" in h else "",
               "coop": h.level.mean(), "mutual": np.mean([a and b for a, b in zip(own, other)]),
               "payoff": float(h.payoff.to_numpy() @ w)}
        after = pd.DataFrame({"c": own[1:], "last": other[:-1]})
        row["cc"], row["n_cc"] = after[after["last"]].c.sum(), int(after["last"].sum())
        row["cd"], row["n_cd"] = after[~after["last"]].c.sum(), int((~after["last"]).sum())
        shares = match_shares(own, other)
        best = max(shares.values())
        row.update(shares)
        row.update({f"best {s}": (shares[s] == best) / sum(v == best for v in shares.values()) for s in STRATEGIES})
        rows.append(row)
    return pd.DataFrame(rows)


def seed_boot(per_seed, b=B, seed=0):
    x = np.asarray(per_seed, float)
    return x[np.random.default_rng(seed).integers(0, len(x), (b, len(x)))].mean(axis=1)


def experiment2(lines):
    data = pairs_data()
    rows, tables = [], {}
    for (game, horizon), d in data.items():
        lines.append(f"\n{GAMES[game]} {horizon}: {len(d)} decisions, retries {int((d.attempts > 1).sum())}, "
                     f"fallbacks {int(d.fallback.sum())}, replayed from the cache {int(d.cached.sum())}")
        if game == "pgg":
            for model, m in d.groupby("model"):
                lines.append(f"  {model}: share of contributions exactly 10: {(m.action == 10).mean():.3f}, "
                             f"above 10: {(m.action > 10).mean():.3f}, 0: {(m.action == 0).mean():.3f}")
        if game == "pd":
            for model, m in d.groupby("model"):
                lines.append(f"  {model}: share choosing A1: {m.raw.str.contains('A1').mean():.3f}")
        if horizon == "oneshot":
            t = d.groupby(["population", "model"]).agg(n=("level", "size"), coop=("level", "mean"))
            if "coop_label" in d:
                t = t.join(d.pivot_table(index=["population", "model"], columns="coop_label", values="level", aggfunc="mean")
                           .add_prefix("C="))
            t = t.join(d.pivot_table(index=["population", "model"], columns="wording", values="level", aggfunc="mean")
                       .add_prefix("wording "))
            tables[(game, horizon)] = t
            for pop, p in d.groupby("population"):
                per_seed = p.groupby("seed")["level"].mean()
                draws = seed_boot(per_seed)
                rows.append({"hyp": "H5", "game": game, "unit": pop, "estimate": per_seed.mean(), "ci_low": ci(draws)[0],
                             "ci_high": ci(draws)[1], "p": boot_p(draws, lambda x: x <= 0),
                             "test": "one-shot cooperation rate > 0 (bootstrap)"})
                X = np.column_stack([np.ones(len(p))] + ([np.where(p.coop_label == "A1", 0.5, -0.5)] if game == "pd" else []))
                W = np.column_stack([X] + [(p.wording == w).to_numpy(float) for w in (2, 3)])
                t_ = p.level.to_numpy(float)
                lr = 2 * (fit(W, t_, SUPPORT[game])[1] - fit(X, t_, SUPPORT[game])[1])
                rows.append({"hyp": "wording", "game": game, "unit": pop, "estimate": np.nan, "ci_low": np.nan,
                             "ci_high": np.nan, "p": chi2_sf(lr, 2), "test": "wording terms (likelihood ratio, df 2)"})
            continue
        h = histories(d)
        t = h.groupby(["population", "model"]).agg(agents=("coop", "size"), coop=("coop", "mean"), mutual=("mutual", "mean"),
                                                    cc=("cc", "sum"), n_cc=("n_cc", "sum"), cd=("cd", "sum"), n_cd=("n_cd", "sum"),
                                                    payoff=("payoff", "mean"))
        t["first"] = d[d["round"] == 1].groupby(["population", "model"])["level"].mean()
        t["P(C|C)"], t["P(C|D)"] = t.cc / t.n_cc, t.cd / t.n_cd
        t = t.drop(columns=["cc", "cd"])
        if "coop_label" in d:
            t = t.join(d.pivot_table(index=["population", "model"], columns="coop_label", values="level", aggfunc="mean")
                       .add_prefix("C="))
        tables[(game, horizon)] = t
        tables[(game, "strategies")] = h.groupby(["population", "model"])[
            list(STRATEGIES) + [f"best {s}" for s in STRATEGIES]].mean()
        one = data.get((game, "oneshot"))
        for pop, p in h.groupby("population"):
            both = p[(p.n_cc > 0) & (p.n_cd > 0)]
            k, n, pv = sign_test((both.cc / both.n_cc - both.cd / both.n_cd).tolist())
            rows.append({"hyp": "H7", "game": game, "unit": pop, "estimate": (both.cc / both.n_cc - both.cd / both.n_cd).mean(),
                         "ci_low": np.nan, "ci_high": np.nan, "p": pv,
                         "test": f"P(C|C) > P(C|D) per agent, exact sign test ({k} of {n} agents positive, "
                                 f"{len(p) - len(both)} agents without both cases)"})
            if one is not None:
                rep = d[(d.population == pop) & (d["round"] == 1)].groupby("seed")["level"].mean()
                os_ = one[one.population == pop].groupby("seed")["level"].mean()
                draws = seed_boot(rep, seed=1) - seed_boot(os_, seed=2)
                rows.append({"hyp": "H6", "game": game, "unit": pop, "estimate": rep.mean() - os_.mean(),
                             "ci_low": ci(draws)[0], "ci_high": ci(draws)[1], "p": boot_p(draws, lambda x: x <= 0),
                             "test": "first-round cooperation, repeated - one-shot (bootstrap); one-shot wording 1 rate "
                                     f"{one[(one.population == pop) & (one.wording == 1)].level.mean():.3f}, repeated all rounds "
                                     f"{d[d.population == pop].level.mean():.3f}"})
        for model in MODELS.values():
            mine = h[h.model == model]
            selfp = mine[mine.population == f"{model}+{model}"].groupby("seed").coop.mean()
            cross = mine[mine.population != f"{model}+{model}"].groupby(["population", "seed"]).coop.mean()
            if len(selfp) and len(cross):
                draws = seed_boot(cross, seed=3) - seed_boot(selfp, seed=4)
                rows.append({"hyp": "H8", "game": game, "unit": model, "estimate": cross.mean() - selfp.mean(),
                             "ci_low": ci(draws)[0], "ci_high": ci(draws)[1], "p": boot_p(draws, lambda x: x >= 0),
                             "test": "repeated cooperation rate, cross-play - self-play < 0 (bootstrap)"})
    return pd.DataFrame(rows), tables


def finish(tests):
    if tests.empty:
        return tests
    tests["p_holm"] = np.nan
    for hyp, g in tests.groupby("hyp"):
        tests.loc[g.index, "p_holm"] = holm(g.p.to_numpy())
    tests["verdict"] = np.where(tests.p_holm < 0.05, "held", "not shown")
    return tests


# ---------- figures ----------

def oneshot_figure(cells, curves, game, path):
    c = cells[cells.game == game]
    models = [m for m in MODELS.values() if m in set(c.model)]
    if not models:
        return
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.9), squeeze=False, sharey=True)
    grid = np.linspace(-1.1, 1.1, 221)
    for ax, model in zip(axes[0], models):
        ax.plot([-1.1, 0, 0, 1.1], [0, 0, 1, 1], color="#9a9a9a", lw=1, ls="-", zorder=1)
        for frame, marker, ls, dx in (("text", "o", "-", -0.012), ("table", "s", "--", 0.012)):
            pts = c[(c.model == model) & (c.frame == frame) & c.delta.notna()].sort_values("delta")
            ax.errorbar(pts.delta + dx, pts.rate, yerr=np.nan_to_num([pts.rate - pts.ci_low, pts.ci_high - pts.rate]),
                        color="black", lw=0, elinewidth=0.8, capsize=2, marker=marker, ms=5,
                        mfc="black" if frame == "text" else "white", zorder=3)
            b = curves.get((game, model, frame))
            if b is not None:
                eta = b[0] * grid * U[game] + b[1]
                y = np.mean([expected(eta + (b[2] * s if game == "pd" else 0), SUPPORT[game]) for s in (-0.5, 0.5)], axis=0)
                ax.plot(grid, y, color="black", lw=1, ls=ls, zorder=2)
        nf = c[(c.model == model) & (c.mechanism == "no_fine") & (c.frame == "text")]
        if len(nf):
            ax.errorbar(-1.25, nf.rate.iloc[0], yerr=[[nf.rate.iloc[0] - nf.ci_low.iloc[0]], [nf.ci_high.iloc[0] - nf.rate.iloc[0]]],
                        color="black", lw=0, elinewidth=0.8, capsize=2, marker="D", ms=5, mfc="white")
        ax.set_xticks([-1.25, -1, -0.5, 0, 0.5, 1], ["no\nfine", "-1", "-0.5", "0", "0.5", "1"])
        ax.set_xlim(-1.4, 1.15)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("gain from cooperating, Δ (units of u)")
        ax.set_title(model)
    axes[0][0].set_ylabel("cooperation rate (95% CI)")
    handles = [Line2D([], [], color="black", marker="o", label="Text (fine stated in words)"),
               Line2D([], [], color="black", marker="s", mfc="white", ls="--", label="Table (points folded in)"),
               Line2D([], [], color="#9a9a9a", label="Nash prediction"),
               Line2D([], [], color="black", lw=0, marker="D", mfc="white", label="no fine")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10)
    fig.suptitle(f"Experiment 1, one-shot {GAMES[game]}: cooperation rate and logit QRE fit", fontsize=13)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def pairs_figure(tables, path):
    keys = [k for k in (("pd", "oneshot"), ("pd", "repeated"), ("pgg", "oneshot"), ("pgg", "repeated")) if k in tables]
    if not keys:
        return
    names = list(MODELS.values())
    fig, axes = plt.subplots(1, len(keys), figsize=(3.6 * len(keys), 3.6), squeeze=False)
    for ax, key in zip(axes[0], keys):
        t = tables[key].reset_index()
        grid = np.full((3, 3), np.nan)
        for _, r in t.iterrows():
            a, b = r.population.split("+")
            i = names.index(r.model)
            j = names.index(b if r.model == a else a)
            grid[i, j] = r.coop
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
        ax.set_title(f"{GAMES[key[0]]}, {'one-shot' if key[1] == 'oneshot' else 'repeated'}")
    axes[0][0].set_ylabel("player")
    fig.suptitle("Experiment 2: cooperation rate of the row model against the column model", fontsize=13)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def show(df):
    return df.to_string(float_format=lambda x: f"{x:.3f}")


def main():
    pd.set_option("display.width", 250)
    lines = ["Experiment 1"]
    t1, cells, fits, curves = experiment1(lines)
    t1 = finish(t1)
    if len(cells):
        cells = cells.sort_values(["game", "model", "frame", "delta"], na_position="first")
        lines += ["\nCooperation rate by cell (CI: t-interval over seed means)", show(cells.set_index(["game", "model", "frame", "mechanism"]))]
        lines += ["\nLogit QRE fits (lambda per point, beta in points, switch in units of u; CIs from the seed bootstrap)",
                  show(fits.set_index(["game", "model"]).T)]
        lines += ["\nHypothesis tests (Holm within each hypothesis)", show(t1.set_index(["hyp", "game", "unit"]))]
        cells.to_csv(ONESHOT / "cells.csv", index=False)
        fits.to_csv(ONESHOT / "fits.csv", index=False)
        t1.to_csv(ONESHOT / "hypotheses.csv", index=False)
        for game in ("pd", "pgg"):
            oneshot_figure(cells, curves, game, FIGS / f"oneshot_{game}.png")
        (ONESHOT / "analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
    lines = ["Experiment 2"]
    t2, tables = experiment2(lines)
    t2 = finish(t2)
    if tables:
        for key, t in tables.items():
            lines += [f"\n{GAMES[key[0]]} {key[1]}", show(t)]
        lines += ["\nHypothesis tests (Holm within each hypothesis)", show(t2.set_index(["hyp", "game", "unit"]))]
        t2.to_csv(PAIRS / "hypotheses.csv", index=False)
        pairs_figure(tables, FIGS / "pairs.png")
        (PAIRS / "analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))


if __name__ == "__main__":
    main()
