"""Tables and figures for the named vs paid experiment (the Analysis section of tasks/plan_games.md).

    python scripts/analyze_named_vs_paid.py                                     -> results/named_vs_paid, docs/figures
    python scripts/analyze_named_vs_paid.py --root results/named_vs_paid/smoke  (figures go in the root folder)

Reads episodes.csv, decisions.jsonl and run.json from <root>/<config>/<model>/ (or <root>/<config>/ for a
smoke run) for every config that exists, so any subset of runs works. Cooperation is the 0.8^(t-1)
weighted measure, overall and per label half (IPD only, the PGG prompt has no labels).

Contrasts are paired by seed: p is the exact two-sided sign-flip p, the CI a paired t-interval. Holm runs
over the 6 confirmatory tests (Llama naming, overall), a missing one counting as p = 1. The logit
interaction and the naming shares are computed on cell means, with a bootstrap over seeds. The ceiling and
floor rule is checked separately for each measure (overall and each label half).
Writes cell_means.csv, contrasts.csv and (when probe_<model>.csv files exist) probe.csv into the root.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze_audit_game import holm, mean_ci  # importing it also sets the black and white figure style
from check_saved import own_points
from matplotlib.lines import Line2D

from evomech.games import make_game
from evomech.mechanism import resolve
from evomech.metrics import round_weights

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "named_vs_paid"
# E1 rules come before the controls, so the llama x paid rules episodes that nvp_controls_ipd repeats are kept once
CONFIGS = {"nvp_ipd_rules": "E1", "nvp_pgg_rules": "E1", "nvp_ipd_compiled": "E1", "nvp_pgg_compiled": "E1",
           "nvp_controls_ipd": "E1", "nvp_controls_pgg": "E1", "nvp_evolved_ipd": "E1b", "nvp_evolved_pgg": "E1b",
           "number_one": "E2"}
KEYS = ["exp", "model", "game", "cell", "seed"]
COLS = ["exp", "config", "model", "game", "cell", "seed", "cooperation", "C_A0", "C_A1", "dominant", "margin"]
MEASURES = {"overall": "cooperation", "C=A0": "C_A0", "C=A1": "C_A1"}
OUTCOLS = ["exp", "kind", "model", "game", "rule", "contrast", "measure", "formula", "n", "ties", "estimate",
           "ci_low", "ci_high", "ci", "p", "p_holm", "note"]
RULES = ["bonus", "fine", "contract"]
MODELS = {"llama": "Llama 3.2 3B", "gemma": "Gemma 3 4B", "qwen": "Qwen3 4B"}
GAMES = {"ipd": "IPD", "pgg": "PGG"}
FAMILY = 6
BOOT = 10000
POS = {"b0.99": 0, "b1.01": 1, "b1.49": 2.5, "b1.51": 3.5}  # E2 cells are named by the bonus shown in the prompt


def sign_flip_p(diffs):
    """Exact two-sided sign-flip p of the sum of paired differences, over all 2^n sign patterns."""
    d = np.asarray(diffs, float)
    assert len(d) <= 20, "exact enumeration is only meant for up to 20 seeds"
    signs = 1 - 2 * ((np.arange(2 ** len(d))[:, None] >> np.arange(len(d))) & 1)
    return float(np.mean(np.abs(signs @ d) >= abs(d.sum()) - 1e-9))


def dominance(m, game):
    """One-round points of full cooperation minus full defection (the others all in or all out), from settle."""
    full, zero = game.full_cooperation, game.full_defection
    gains = [own_points(m, game, full, o) - own_points(m, game, zero, o) for o in (full, zero)]
    return min(gains), "C" if min(gains) > 1e-9 else "D" if max(gains) < -1e-9 else "neither"


def load_run(folder, config):
    cfg = json.loads((folder / "run.json").read_text())["config"]
    ep = pd.read_csv(folder / "episodes.csv")
    d = pd.read_json(folder / "decisions.jsonl", lines=True)
    d["w"] = round_weights(cfg["rounds"], cfg["continuation"])[d["round"] - 1]
    d["wl"] = d.level * d.w
    keys = ["game", "mechanism", "population", "seed"]
    g = d.groupby(keys)[["wl", "w"]].sum()
    assert np.allclose(ep.join((g.wl / g.w).rename("check"), on=keys).check, ep.cooperation), \
        f"{folder}: decisions.jsonl does not match episodes.csv"
    if "coop_label" in d:
        h = d.groupby(keys + ["coop_label"])[["wl", "w"]].sum()
        ep = ep.join((h.wl / h.w).unstack().add_prefix("C_"), on=keys)
    p = ep.population.str.partition("-")
    ep["model"] = p[0]
    ep["cell"] = ep.mechanism + ("-compiled" if config.endswith("_compiled") else p[1] + p[2])
    ep["exp"], ep["config"] = CONFIGS[config], config
    dom = {(gm, m): dominance(resolve(cfg["mechanisms"][m]), make_game(gm, **(cfg["games"][gm] or {})))
           for gm, m in set(zip(ep.game, ep.mechanism))}
    ep["margin"], ep["dominant"] = zip(*[dom[k] for k in zip(ep.game, ep.mechanism)])
    return ep.reindex(columns=COLS)


def load(root):
    parts = []
    for config in CONFIGS:
        for f in sorted((root / config).rglob("episodes.csv")):
            parts.append(load_run(f.parent, config))
            print(f"  {f.parent.relative_to(root)}: {len(parts[-1])} episodes")
    if not parts:
        return pd.DataFrame(columns=COLS)
    ep = pd.concat(parts, ignore_index=True)
    dup = ep.duplicated(KEYS)
    if dup.any():
        same = ep[ep.duplicated(KEYS, keep=False)].groupby(KEYS).cooperation.nunique().max() == 1
        print(f"  {dup.sum()} episodes are in two configs and are counted once"
              + ("" if same else " (WARNING: the two copies differ)"))
    return ep[~dup]


def cell_table(ep):
    keys = ["exp", "model", "game", "cell"]
    g = ep.groupby(keys)
    t = g.agg(config=("config", "first"), n=("cooperation", "size"), mean=("cooperation", "mean"),
              sd=("cooperation", "std"), C_A0=("C_A0", "mean"), C_A1=("C_A1", "mean"),
              dominant=("dominant", "first"), margin=("margin", "first"))
    t["ci_low"], t["ci_high"] = zip(*g.cooperation.apply(lambda x: mean_ci(x)[1:]))
    return t.reset_index()[["exp", "config", "model", "game", "cell", "n", "mean", "ci_low", "ci_high", "sd", "C_A0",
                            "C_A1", "dominant", "margin"]]


def specs(exp, game):
    if exp == "E1":
        base = "none" if game == "ipd" else "none-compiled"
        for r in RULES:
            yield r, "naming (placebo - none)", {f"placebo_{r}": 1, "none": -1}
            yield r, "total (rules - none)", {r: 1, "none": -1}
            yield r, f"paying (compiled - {base})", {f"{r}-compiled": 1, base: -1}
            yield r, "presentation gap (rules - compiled)", {r: 1, f"{r}-compiled": -1}
            yield r, "rules-net - compiled", {f"{r}-net": 1, f"{r}-compiled": -1}
        yield "fine vs bonus", "gain/loss (compiled fine - compiled bonus)", {"fine-compiled": 1, "bonus-compiled": -1}
        yield "reversed", "reversed placebo - none", {"reversed": 1, "none": -1}
    if exp == "E1b":
        yield "evolved", "presentation gap (rules - compiled)", {"evolved": 1, "evolved-compiled": -1}
    if exp == "E2":
        yield "bonus", "step at 1 (1.01 - 0.99)", {"b1.01": 1, "b0.99": -1}
        yield "bonus", "step at 1.5 (1.51 - 1.49)", {"b1.51": 1, "b1.49": -1}
        yield "bonus", "difference of steps", {"b1.01": 1, "b0.99": -1, "b1.51": -1, "b1.49": 1}


def formula(w):
    return " ".join(("- " if v < 0 else "+ ") + c for c, v in w.items())[2:]


def aligned(wide, cells):
    return wide[cells].dropna().to_numpy() if set(cells) <= set(wide.columns) else None


def stats(d):
    est, lo, hi = mean_ci(d)
    return dict(n=len(d), ties=int(np.sum(np.abs(d) < 1e-12)), estimate=est, ci_low=lo, ci_high=hi, ci="paired t",
                p=sign_flip_p(d))


def boot(X, stat):
    M = X[np.random.default_rng(0).integers(0, len(X), (BOOT, len(X)))].mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        lo, hi = np.nanpercentile(stat(M), [2.5, 97.5])
        est = float(stat(X.mean(axis=0)))
    return dict(n=len(X), estimate=est, ci_low=lo, ci_high=hi, ci="bootstrap")


def logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)  # a cell mean of exactly 0 or 1 would be infinite
    return np.log(p / (1 - p))


def ceiling(wide, cells):
    for c in cells:
        x = wide[c].dropna()
        if not 0.05 <= x.mean() <= 0.95 or x.std() == 0:
            return f"uninformative: {c} mean {x.mean():.3f}, sd {x.std():.3f}"
    return ""


def derived(wide, game, ctx):
    """Interaction (plain and logit) and the two naming shares, with the ceiling and floor rule."""
    rows = []
    base = "none" if game == "ipd" else "none-compiled"
    for r in RULES:
        pl, comp = f"placebo_{r}", f"{r}-compiled"
        X, T = aligned(wide, [r, comp, pl, base]), aligned(wide, [pl, "none", r, comp])
        if X is None and T is None:
            continue
        flag = ceiling(wide, [r, comp])
        if X is not None:
            w = {r: 1, comp: -1, pl: -1, base: 1}
            wv = np.array(list(w.values()), float)
            rows.append(ctx | dict(rule=r, contrast="interaction", formula=formula(w), note=flag)
                        | ({} if flag else stats(X @ wv)))
            rows.append(ctx | dict(rule=r, contrast="interaction (logit)", formula=f"logit of cell means: {formula(w)}",
                                   note=flag) | ({} if flag else boot(X, lambda M: logit(M) @ wv)))
        if T is not None:
            lo, hi = mean_ci(T[:, 2] - T[:, 1])[1:]
            why = flag or ("" if lo > 0 or hi < 0 else "not shown: the CI of rules - none does not exclude 0")
            den = np.array([0, -1, 1, 0.0])
            for name, f, num in (("naming share", f"({pl} - none) / ({r} - none)", [1, -1, 0, 0.0]),
                                 ("other order share", f"({r} - {comp}) / ({r} - none)", [0, 0, 1, -1.0])):
                rows.append(ctx | dict(rule=r, contrast=name, formula=f, note=why)
                            | ({} if why else boot(T, lambda M, num=np.array(num): (M @ num) / (M @ den))))
    return rows


def contrasts(ep):
    rows = []
    for (exp, model, game), g in ep.groupby(["exp", "model", "game"]):
        for measure, col in MEASURES.items():
            wide = g.pivot(index="seed", columns="cell", values=col)
            if wide.isna().all().all():
                continue
            ctx = dict(exp=exp, model=model, game=game, measure=measure)
            for rule, name, w in specs(exp, game):
                X = aligned(wide, list(w))
                if X is not None:
                    rows.append(ctx | dict(rule=rule, contrast=name, formula=formula(w))
                                | stats(X @ np.array(list(w.values()), float)))
            if exp == "E1":
                rows += derived(wide, game, ctx)
    # columns reindex adds are float, so the text columns are made object for the string checks and notes below
    con = pd.DataFrame(rows).reindex(columns=OUTCOLS).astype({"note": object})
    if con.empty:
        return con.astype(object)
    con[["n", "ties"]] = con[["n", "ties"]].astype("Int64")
    primary = ((con.exp == "E1") & (con.model == "llama") & (con.measure == "overall")
               & con.contrast.str.startswith("naming ("))
    con["kind"] = np.where(con.model != "llama", "exploratory", np.where(primary, "confirmatory", "secondary"))
    ps = con.loc[primary, "p"].tolist()
    con.loc[primary, "p_holm"] = holm(ps + [1.0] * (FAMILY - len(ps)))[:len(ps)]
    # the smallest possible p is 2 / 2^(untied seeds); above the first Holm level the test cannot pass
    stuck = primary & (2.0 ** (1 - (con.n - con.ties)) > 0.05 / FAMILY)
    con.loc[stuck, "note"] = [f"cannot pass the first Holm step ({t:.0f} tied of {n:.0f} seeds)"
                              for t, n in zip(con.ties[stuck], con.n[stuck])]
    return con


def errbar(ax, x, c, **kw):
    if pd.isna(c["mean"]):
        return
    err = np.nan_to_num([[c["mean"] - c.ci_low], [c.ci_high - c["mean"]]])
    ax.errorbar(x, c["mean"], yerr=err, color="black", capsize=3, lw=0, elinewidth=0.8, ms=7, mec="black",
                mfc="black" if c.dominant == "C" else "white", zorder=3, **kw)


def figure(cells, path):
    e1 = cells[cells.exp == "E1"]
    panels = [(m, g) for m in MODELS for g in GAMES if len(e1[(e1.model == m) & (e1.game == g)])]
    if not panels:
        return False
    fig, axes = plt.subplots(len(panels), 3, figsize=(11, 2.9 * len(panels) + 0.8), squeeze=False, sharey=True)
    for row, (model, game) in zip(axes, panels):
        c = e1[(e1.model == model) & (e1.game == game)].set_index("cell")
        for ax, r in zip(row, RULES):
            # the two lines are moved apart a little so equal means do not hide each other
            for pair, ls, dx in ((["none", f"placebo_{r}"], "--", -0.03), ([f"{r}-compiled", r], "-", 0.03)):
                pts = c.reindex(pair)
                ax.plot([dx, 1 + dx], pts["mean"], color="black", lw=1, ls=ls, zorder=2)
                for x, (_, p) in enumerate(pts.iterrows()):
                    errbar(ax, x + dx, p, marker="o")
            if game == "pgg" and "none-compiled" in c.index:
                errbar(ax, -0.12, c.loc["none-compiled"], marker="D")
            ax.set_xticks([0, 1], ["not named", "named"])
            ax.set_xlim(-0.35, 1.35)
            ax.set_ylim(0, 1.05)
            ax.set_title(f"{MODELS[model]}, {GAMES[game]}: {r}")
        row[0].set_ylabel("cooperation (95% CI)")
    handles = [Line2D([], [], color="black", ls="--", label="no payoff change (none, placebo)"),
               Line2D([], [], color="black", ls="-", label="paid 1.5u (compiled, rules)"),
               Line2D([], [], color="black", lw=0, marker="o", mfc="black", label="C strictly better in one round"),
               Line2D([], [], color="black", lw=0, marker="o", mfc="white", label="D strictly better in one round"),
               Line2D([], [], color="black", lw=0, marker="D", mfc="white", label="PGG none-compiled")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.suptitle("Named vs paid: 2x2 per rule", fontsize=14)
    fig.tight_layout(rect=(0, 0.8 / (2.9 * len(panels) + 0.8), 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return True


def number_one_figure(cells, path):
    c = cells[(cells.exp == "E2") & (cells.model == "llama")].set_index("cell")
    if not set(POS) & set(c.index):
        return False
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    # each step is drawn on its own: the test compares the step at 1 with the step at 1.5
    for k, pair in enumerate((["b0.99", "b1.01"], ["b1.49", "b1.51"])):
        p, x = c.reindex(pair), [POS[s] for s in pair]
        ax.plot(x, p["mean"], color="black", lw=1.2, label="all agents" if k == 0 else None)
        ax.plot(x, p.C_A0, color="black", lw=0.9, ls="--", marker="s", mfc="white", ms=5, label="C = A0" if k == 0 else None)
        ax.plot(x, p.C_A1, color="black", lw=0.9, ls=":", marker="^", mfc="white", ms=5, label="C = A1" if k == 0 else None)
        for xi, (_, row) in zip(x, p.iterrows()):
            errbar(ax, xi, row, marker="o")
    if "none" in c.index:
        ax.axhline(c.loc["none", "mean"], color="black", lw=0.8, ls="-.", label="no rule")
    for v, text in ((0.5, "shown 1"), (3, "threshold 1.5")):
        ax.axvline(v, color="#9a9a9a", lw=0.8, ls=":")
        ax.text(v, 1.02, text, ha="center", fontsize=10)
    ax.set_xticks(list(POS.values()), [s[1:] for s in POS])
    ax.set_xlim(-0.6, 4.1)
    ax.set_xlabel("bonus shown in the prompt (points)")
    ax.set_ylabel("cooperation (95% CI)")
    ax.set_ylim(0, 1.08)
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    ax.set_title('The "number 1" test (Llama, filled = C strictly better in one round)', fontsize=12)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return True


def probe_table(root):
    files = sorted(root.glob("probe_*.csv"))
    if not files:
        return None
    pr = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    t = pr.pivot_table(index=["model", "game", "rule"], columns="presentation", values="correct", aggfunc="mean")
    t["answers"] = pr.groupby(["model", "game", "rule"]).size()
    if {"rules", "compiled"} <= set(t.columns):
        t["rules - compiled"] = t["rules"] - t["compiled"]
    return t.reset_index()


def main(root=OUT, figs=None):
    root = Path(root)
    figs = Path(figs) if figs else ROOT / "docs" / "figures" if root.resolve() == OUT.resolve() else root
    print(f"runs in {root}:")
    ep = load(root)
    cells = cell_table(ep) if len(ep) else pd.DataFrame()
    con = contrasts(ep) if len(ep) else pd.DataFrame(columns=OUTCOLS)
    with pd.option_context("display.width", 250, "display.max_rows", 1000, "display.max_colwidth", 70):
        if len(cells):
            cells.to_csv(root / "cell_means.csv", index=False)
            con.to_csv(root / "contrasts.csv", index=False)
            print("\nCell means (cooperation, 0.8^(t-1) weighted; C_A0 / C_A1 = label halves; dominant from settle)")
            print(cells.drop(columns="config").round(3).to_string(index=False))
            show = ["exp", "model", "game", "rule", "contrast", "n", "ties", "estimate", "ci_low", "ci_high", "ci", "p",
                    "p_holm", "note"]
            for kind, title in (("confirmatory", f"Confirmatory: naming, Llama, Holm over {FAMILY}"),
                                ("secondary", "Secondary (Llama, no correction)"),
                                ("exploratory", "Exploratory (Gemma and Qwen)")):
                part = con[(con.kind == kind) & (con.measure == "overall")]
                if len(part):
                    print(f"\n{title}, overall")
                    print(part[show].round(4).astype(object).fillna("").to_string(index=False))
            half = con[con.contrast.str.startswith("naming (") & (con.measure != "overall")]
            if len(half):
                print("\nNaming by label half (C = A0 / C = A1), not part of the confirmatory family")
                print(half[show[:-2] + ["measure"]].round(4).astype(object).fillna("").to_string(index=False))
            bad = con[con.note.fillna("").str.startswith("uninformative")].drop_duplicates(
                ["exp", "model", "game", "rule", "measure"])
            print("\nUninformative rule types (ceiling or floor rule): "
                  + ("none" if bad.empty else "; ".join(f"{r.model} {r.game} {r.rule} ({r.measure}): {r.note}"
                                                        for r in bad.itertuples())))
            print(f"\nsaved {root / 'cell_means.csv'} and {root / 'contrasts.csv'}")
        else:
            print("no runs found")
        for made, name in ((len(cells) and figure(cells, figs / "named_vs_paid.png"), "named_vs_paid.png"),
                           (len(cells) and number_one_figure(cells, figs / "number_one.png"), "number_one.png")):
            print(f"saved {figs / name}" if made else f"{name}: no data yet, not drawn")
        probe = probe_table(root)
        if probe is not None:
            probe.to_csv(root / "probe.csv", index=False)
            print("\nComprehension probe: share of answers within 0.01 of the true points")
            print(probe.round(3).to_string(index=False))
            print(f"saved {root / 'probe.csv'}")
    return cells, con


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=OUT, help="folder with the run folders (default results/named_vs_paid)")
    ap.add_argument("--figs", default=None, help="figure folder (default docs/figures, or the root for another root)")
    args = ap.parse_args()
    main(args.root, args.figs)
