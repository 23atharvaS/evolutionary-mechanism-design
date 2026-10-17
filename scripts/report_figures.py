"""Figures for the midterm report, built from the saved result files.

    python scripts/report_figures.py      -> docs/midterm/figures/*.png

Prints the numbers each figure shows so they can be checked against the text.
"""

import json
import random
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from evomech import nsga2

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "docs" / "midterm" / "figures"

MODELS = ["llama3.2-3b", "gemma3-4b", "qwen3-4b"]
LABEL = {"llama3.2-3b": "Llama 3.2 3B", "gemma3-4b": "Gemma 3 4B", "qwen3-4b": "Qwen3 4B"}
# black and white only: models differ by fill/hatch (bars) and line style/marker (lines)
INK = "black"
BAR = {"llama3.2-3b": dict(color=INK, edgecolor=INK, lw=0.6),
       "gemma3-4b": dict(color="white", edgecolor=INK, lw=0.6),
       "qwen3-4b": dict(color="white", edgecolor=INK, lw=0.6, hatch="//////")}
LINE = {"llama3.2-3b": dict(color=INK, ls="-", marker="o", mfc=INK),
        "gemma3-4b": dict(color=INK, ls="--", marker="s", mfc="white"),
        "qwen3-4b": dict(color=INK, ls=":", marker="^", mfc="white")}
MECHS = ["none", "history", "reputation", "contract", "penalty", "bonus"]
GAMES = {"ipd": "Iterated Prisoner's Dilemma", "pgg": "Public Goods Game"}
COL_W = 3.45  # one IEEE column, inches

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#d9d9d9",
    "grid.linewidth": 0.5, "axes.axisbelow": True, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "hatch.linewidth": 0.5, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print(f"  saved {name}.png")


def episodes(run):
    return pd.read_csv(RES / run / "episodes.csv")


def mech_summary(df, value, pops):
    g = df[df.population.isin(pops)].groupby(["game", "population", "mechanism"])[value]
    return g.mean(), g.std()


def grouped_bars(ax, mean, sd, game, pops, ylabel, ylim=None):
    x = np.arange(len(MECHS))
    w = 0.26
    for k, m in enumerate(MODELS):
        pop = pops[k]
        mu = [mean[(game, pop, mech)] for mech in MECHS]
        er = [sd[(game, pop, mech)] for mech in MECHS]
        ax.bar(x + (k - 1) * w, mu, w * 0.92, yerr=er, label=LABEL[m], **BAR[m],
               error_kw={"elinewidth": 0.6, "capsize": 1.5, "ecolor": INK})
    ax.set_xticks(x, MECHS)
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_title(GAMES[game], loc="left")
    ax.grid(axis="x", visible=False)


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(COL_W, 2.25))
    ax.set_xlim(-0.12, 10.12)
    ax.set_ylim(0, 6.1)
    ax.axis("off")
    W, H = 2.95, 1.35
    xs = (0.0, 3.52, 7.05)
    boxes = {
        "genome": (xs[0], 4.55, "Mechanism genome\n$(b,\\,p,\\,s,\\,\\lambda,\\,v,\\,k)$", False),
        "prompt": (xs[1], 4.55, "Prompt builder\nrules, state, last 3\nrounds, labels A0/A1", False),
        "llm": (xs[2], 4.55, "4 LLM agents\nlocal models,\nJSON-schema output", False),
        "search": (xs[0], 2.35, "NSGA-II search\n(weeks 6-8)", True),
        "metrics": (xs[1], 2.35, "Episode metrics\n$C,\\,W,\\,F,\\,E,\\,S$", False),
        "engine": (xs[2], 2.35, "Payoff engine\nbase game, transfers,\nreputation update", False),
    }
    for key, (x, y, text, dashed) in boxes.items():
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc="white", ec=INK, lw=0.7,
                                    ls="--" if dashed else "-"))
        ax.text(x + W / 2, y + H / 2, text, ha="center", va="center", fontsize=5.9, linespacing=1.2)
    ax.add_patch(FancyBboxPatch((xs[1], 0.25), xs[2] + W - xs[1], 1.0, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="white", ec=INK, lw=0.7))
    ax.text((xs[1] + xs[2] + W) / 2, 0.75, "Logs: episodes, rounds, every decision and raw reply",
            ha="center", va="center", fontsize=5.6)

    def arrow(a, b, dashed=False):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=0.7, color=INK,
                                     ls="--" if dashed else "-", shrinkA=0, shrinkB=0))
    mid = 4.55 + H / 2
    low = 2.35 + H / 2
    arrow((xs[0] + W, mid), (xs[1], mid))
    arrow((xs[1] + W, mid), (xs[2], mid))
    arrow((xs[2] + W / 2, 4.55), (xs[2] + W / 2, 2.35 + H))
    ax.text(xs[2] + W / 2 + 0.12, 4.2, "actions", fontsize=5.6, color=INK)
    arrow((xs[2], low), (xs[1] + W, low))
    arrow((xs[1], low), (xs[0] + W, low), dashed=True)
    arrow((xs[0] + W / 2, 2.35 + H), (xs[0] + W / 2, 4.55), dashed=True)
    ax.text(xs[0] + W / 2 + 0.12, 4.2, "candidates", fontsize=5.6, color=INK)
    arrow((xs[1] + W / 2, 2.35), (xs[1] + W / 2, 1.25))
    arrow((xs[2] + W / 2, 2.35), (xs[2] + W / 2, 1.25))
    save(fig, "fig1_pipeline")


def fig_throughput():
    df = pd.read_csv(RES / "benchmark" / "throughput.csv")
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    names = {"llama3.2:3b": "Llama 3.2 3B", "gemma3:4b": "Gemma 3 4B", "qwen3:4b": "Qwen3 4B",
             "qwen3.5:4b": "Qwen3.5 4B"}
    styles = {"llama3.2:3b": LINE["llama3.2-3b"], "gemma3:4b": LINE["gemma3-4b"], "qwen3:4b": LINE["qwen3-4b"],
              "qwen3.5:4b": dict(color=INK, ls="-.", marker="x", mfc=INK)}
    for model, sub in df.groupby("model", sort=False):
        ax.plot(sub.concurrency, sub.calls_per_sec, ms=3.5, lw=1.1, label=names[model], **styles[model])
        last = sub.iloc[-1]
        ax.annotate(f"{last.calls_per_sec:.1f}", (last.concurrency, last.calls_per_sec), xytext=(4, -2),
                    textcoords="offset points", fontsize=6.5, color=INK)
        print(f"  throughput {model}: " + ", ".join(f"{c}->{v}" for c, v in zip(sub.concurrency, sub.calls_per_sec)))
    ax.set_xticks([1, 4, 8])
    ax.set_xlim(0.5, 9.2)
    ax.set_xlabel("concurrent requests to the local server")
    ax.set_ylabel("decisions per second")
    ax.legend(frameon=False, ncol=2, loc="upper left")
    save(fig, "fig2_throughput")


def fig_cooperation():
    df = episodes("pilot")
    mean, sd = mech_summary(df, "cooperation", MODELS)
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 3.5), sharex=True)
    for ax, game in zip(axes, GAMES):
        grouped_bars(ax, mean, sd, game, MODELS, "cooperation rate", (0, 1.08))
    axes[0].legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.32))
    fig.tight_layout(h_pad=0.6)
    for game in GAMES:
        for m in MODELS:
            print(f"  coop {game} {m}: " + " ".join(f"{mech}={mean[(game, m, mech)]:.2f}" for mech in MECHS))
    save(fig, "fig3_cooperation_by_mechanism")


def fig_rounds():
    rows = [json.loads(l) for l in open(RES / "pilot" / "rounds.jsonl")]
    curves = defaultdict(list)
    for r in rows:
        if r["game"] == "ipd" and r["population"] in MODELS and r["mechanism"] in ("none", "penalty"):
            curves[(r["population"], r["mechanism"])].append(r["cooperation"])
    fig, axes = plt.subplots(1, 3, figsize=(COL_W, 1.45), sharey=True)
    t = np.arange(1, 16)
    for ax, m in zip(axes, MODELS):
        for mech, style in (("none", dict(color=INK, ls="--", lw=0.9)), ("penalty", dict(color=INK, ls="-", lw=1.3))):
            y = np.mean(curves[(m, mech)], axis=0)
            ax.plot(t, y, label="no mechanism" if mech == "none" else "penalty $p$=1", **style)
        ax.set_title(LABEL[m], fontsize=7)
        ax.set_xticks([1, 5, 10, 15])
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("round")
    axes[0].set_ylabel("cooperation")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=INK, ls="--", lw=0.9), Line2D([], [], color=INK, lw=1.3)]
    fig.legend(h, ["no mechanism", "penalty $p$=1"], frameon=False, ncol=2, loc="upper center",
               bbox_to_anchor=(0.5, 1.1), fontsize=6.5)
    fig.tight_layout(w_pad=0.4)
    save(fig, "fig4_cooperation_by_round")


def fig_label_bias():
    split = defaultdict(lambda: [0, 0])
    for line in open(RES / "pilot" / "decisions.jsonl"):
        d = json.loads(line)
        if d["game"] != "ipd" or d.get("role") == "probe" or "coop_label" not in d:
            continue
        pop = d["population"].replace("+probe", "")
        s = split[(pop, d["coop_label"])]
        s[0] += d["level"]
        s[1] += 1
    fig, ax = plt.subplots(figsize=(COL_W, 1.7))
    x = np.arange(len(MODELS))
    for j, (lab, fill) in enumerate((("A0", "white"), ("A1", INK))):
        vals = [split[(m, lab)][0] / split[(m, lab)][1] for m in MODELS]
        bars = ax.bar(x + (j - 0.5) * 0.36, vals, 0.33, color=fill, edgecolor=INK, lw=0.6,
                      label=f'"{lab}" means cooperate')
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=6.5)
        print(f"  label bias {lab}: " + " ".join(f"{m}={v:.2f}" for m, v in zip(MODELS, vals)))
    ax.set_xticks(x, [LABEL[m] for m in MODELS])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("cooperation rate")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    save(fig, "fig5_label_bias")


def fig_exploitability():
    df = episodes("pilot")
    probes = [m + "+probe" for m in MODELS]
    mean, sd = mech_summary(df, "exploitability", probes)
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 3.3), sharex=True)
    for ax, game in zip(axes, GAMES):
        grouped_bars(ax, mean, sd, game, probes, "probe advantage ($u$)")
        if game == "ipd":
            ax.set_yticks([-0.5, 0, 0.5, 1.0, 1.5])
        ax.axhline(0, color=INK, lw=0.6)
    axes[0].legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.32))
    fig.tight_layout(h_pad=0.6)
    for game in GAMES:
        for m in probes:
            print(f"  expl {game} {m}: " + " ".join(f"{mech}={mean[(game, m, mech)]:.2f}" for mech in MECHS))
    save(fig, "fig6_exploitability")


def fig_reasoning():
    base = episodes("pilot")
    reas = episodes("pilot_reasoning")
    mechs = ["none", "contract", "penalty"]
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 3.1), sharex=True)
    for ax, game in zip(axes, GAMES):
        labels, x0 = [], 0
        for m in MODELS:
            for mech in mechs:
                a = base[(base.game == game) & (base.population == m) & (base.mechanism == mech)].cooperation.mean()
                b = reas[(reas.game == game) & (reas.population == m) & (reas.mechanism == mech)].cooperation.mean()
                ax.plot([x0, x0], [a, b], color=INK, lw=0.6, zorder=1)
                ax.scatter([x0], [a], s=16, facecolor="white", edgecolor=INK, lw=0.9, zorder=2)
                ax.scatter([x0], [b], s=16, color=INK, zorder=3)
                labels.append(mech)
                print(f"  reasoning {game} {m} {mech}: {a:.2f} -> {b:.2f}")
                x0 += 1
            x0 += 0.6
        ticks = [i + 0.6 * (i // 3) for i in range(9)]
        ax.set_xticks(ticks, labels, rotation=0, fontsize=5.6)
        ax.set_ylim(-0.03, 1.05)
        ax.set_ylabel("cooperation rate")
        ax.set_title(GAMES[game], loc="left")
        ax.grid(axis="x", visible=False)
        for k, m in enumerate(MODELS):
            ax.text(ticks[3 * k + 1], 1.0, LABEL[m], ha="center", fontsize=6.5, color=INK)
    axes[0].scatter([], [], s=16, facecolor="white", edgecolor=INK, lw=0.9, label="action only")
    axes[0].scatter([], [], s=16, color=INK, label="with short reasoning")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(h_pad=0.8)
    save(fig, "fig7_reasoning")


def fig_welfare():
    df = episodes("pilot")
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    for game, marker in (("ipd", "o"), ("pgg", "^")):
        sub = df[df.game == game]
        ax.scatter(sub.cooperation, sub.welfare, s=9, marker=marker, facecolor="none",
                   edgecolor=INK, lw=0.5, label=GAMES[game])
    ax.plot([0, 1], [0, 1], color=INK, lw=0.6, ls="--", zorder=0)
    ax.set_xlabel("cooperation $C$")
    ax.set_ylabel("normalised welfare $W$")
    ax.legend(frameon=False, loc="upper left")
    print(f"  welfare-cooperation max |diff| = {np.abs(df.welfare - df.cooperation).max():.1e} over {len(df)} episodes")
    save(fig, "fig8_welfare_vs_cooperation")


def hypervolume(points, ref):
    """2-D hypervolume (both objectives minimised) of the points that beat the reference point."""
    pts = sorted(p for p in points if p[0] < ref[0] and p[1] < ref[1])
    hv, best_f2 = 0.0, ref[1]
    for f1, f2 in pts:
        if f2 < best_f2:
            hv += (ref[0] - f1) * (best_f2 - f2)
            best_f2 = f2
    return hv


def fig_nsga2_check():
    # Schaffer's problem: f1 = x^2, f2 = (x-2)^2, Pareto set 0 <= x <= 2
    ref = (4.4, 4.4)
    xs = np.linspace(0, 2, 2001)
    hv_true = hypervolume(list(zip(xs ** 2, (xs - 2) ** 2)), ref)
    ratio = []

    def evaluate(pop):
        return [(x[0] ** 2, (x[0] - 2) ** 2) for x in pop]

    def track(g, pop, objs):
        ratio.append(hypervolume(objs, ref) / hv_true)
    pop, objs = nsga2.run(evaluate, [(-10, 10)], pop_size=20, generations=30, seed=1, on_generation=track)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL_W, 1.6))
    a1.plot(xs ** 2, (xs - 2) ** 2, color=INK, lw=0.8, ls="--", label="true front")
    a1.scatter([o[0] for o in objs], [o[1] for o in objs], s=9, color=INK, zorder=3, label="NSGA-II, gen. 30")
    a1.set_xlabel("$f_1 = x^2$")
    a1.set_ylabel("$f_2 = (x-2)^2$")
    a1.legend(frameon=False, fontsize=6)
    a2.plot(range(len(ratio)), ratio, color=INK, lw=1.2)
    a2.set_ylim(0, 1.05)
    a2.set_xlabel("generation")
    a2.set_ylabel("hypervolume / true")
    fig.tight_layout(w_pad=0.8)
    print(f"  nsga2 check: HV ratio gen0={ratio[0]:.3f}, gen5={ratio[5]:.3f}, gen30={ratio[-1]:.3f}, "
          f"x range {min(p[0] for p in pop):.3f}..{max(p[0] for p in pop):.3f}")
    save(fig, "fig9_nsga2_check")


def fig_fine_sweep():
    df = episodes("fine_sweep")
    order = ["none", "p0.01", "p0.1", "p0.25", "p0.5", "p1", "p1.5", "p2"]
    ticks = ["none", "0.01", "0.1", "0.25", "0.5", "1", "1.5", "2"]
    homo = df[df.population == "llama3.2-3b"].groupby("mechanism").cooperation.agg(["mean", "std"]).reindex(order)
    probe = df[df.population != "llama3.2-3b"].groupby("mechanism").exploitability.agg(["mean", "std"]).reindex(order)
    x = np.arange(len(order))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(COL_W, 2.9), sharex=True)
    for ax, data, ylabel in ((a1, homo, "cooperation rate"), (a2, probe, "probe advantage ($u$)")):
        ax.errorbar(x, data["mean"], yerr=data["std"], color=INK, marker="o", ms=3.5, lw=1.2,
                    capsize=1.8, elinewidth=0.6, ecolor=INK)
        ax.axvline(5, color=INK, lw=0.6, ls="--")
        ax.set_ylabel(ylabel)
    a1.set_ylim(0.3, 0.95)
    a1.text(5.08, 0.34, "threshold $p=1$", fontsize=6, color=INK)
    a2.axhline(0, color=INK, lw=0.6)
    a2.set_xticks(x, ticks)
    a2.set_xlabel("defection penalty $p$ (multiples of $u$)")
    fig.tight_layout(h_pad=0.5)
    for m in order:
        print(f"  fine sweep {m}: coop {homo.loc[m, 'mean']:.3f}±{homo.loc[m, 'std']:.3f}  "
              f"expl {probe.loc[m, 'mean']:.3f}±{probe.loc[m, 'std']:.3f}")
    save(fig, "fig10_fine_sweep")


def front_of(points):
    """Non-dominated (size, cooperation) pairs: smaller size and higher cooperation are better."""
    pts = sorted(points)
    out, best = [], -1.0
    for size, coop in pts:
        if coop > best:
            out.append((size, coop))
            best = coop
    return out


def fig_nsga2_preliminary():
    ev = pd.read_csv(RES / "evolve_demo" / "evaluated.csv")
    ck = pd.read_csv(RES / "evolve_demo" / "check.csv")
    names = {"none": "no rule", "penalty": "fine 1", "contract": "contract 1", "bonus": "bonus 1"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL_W, 1.95), sharey=True)
    tried = ev[ev.source == "nsga2"]
    a1.scatter(tried.rule_size, tried.cooperation, s=6, facecolor="none", edgecolor=INK, lw=0.35, label="rules tried", zorder=1)
    for ax, data in ((a1, ev), (a2, ck)):
        hand = data[data.source.str.startswith("hand-picked")]
        evolved = tried if ax is a1 else data[data.source == "evolved"]
        fr = front_of(list(zip(evolved.rule_size, evolved.cooperation))) if ax is a1 else \
            sorted(zip(evolved.rule_size, evolved.cooperation))
        ax.plot(*zip(*fr), "o-", color=INK, ms=3, lw=1.0, label="evolved front", zorder=2)
        ax.scatter(hand.rule_size, hand.cooperation, marker="s", s=20, facecolor="white", edgecolor=INK, lw=0.9, zorder=3, label="hand-picked")
        for _, r in hand.iterrows():
            key = r.source.split(":")[1]
            label = names[key]
            if ax is a2 and key in ("penalty", "bonus"):
                # both land on the same spot in the re-check, so they share one label
                if key == "penalty":
                    continue
                label = "fine 1, bonus 1"
            dx, dy, ha = {"bonus": (4, -9, "left"), "none": (4, -9, "left")}.get(key, (4, 3, "left"))
            ax.annotate(label, (r.rule_size, r.cooperation), xytext=(dx, dy), textcoords="offset points",
                        fontsize=5.6, color=INK, ha=ha)
        ax.set_xlabel("rule size $b+p+k$")
        ax.set_ylim(0.35, 1.02)
    a1.set_ylabel("cooperation rate")
    a1.set_title("search (seeds 0-1)", fontsize=7)
    a2.set_title("re-check (seeds 10-13)", fontsize=7)
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.09), fontsize=6.3)
    fig.tight_layout(w_pad=0.6)
    print(f"  nsga2 preliminary: {len(tried)} rules tried")
    print(ck.round(3).to_string())
    save(fig, "fig11_nsga2_preliminary")


def numbers():
    """Values quoted in the text that do not come from a figure."""
    df = episodes("pilot")
    llm = df[df.llm_decisions.notna()]
    print(f"  pilot: {len(df)} episodes, {int(llm.llm_decisions.sum())} LLM decisions, "
          f"retry {llm.retry_rate.max()}, fallback {llm.fallback_rate.max()}")
    r = episodes("pilot_reasoning")
    print(f"  reasoning arm: {len(r)} episodes, {int(r.llm_decisions.sum())} decisions")
    for m in MODELS:
        sub = r[r.population == m]
        print(f"    {m}: retry {sub.retry_rate.mean():.3f} fallback {sub.fallback_rate.mean():.3f}")
    homo = df[df.population.isin(MODELS)].groupby(["game", "population", "mechanism"]).cooperation.std()
    probe = df[~df.population.isin(MODELS)].groupby(["game", "population", "mechanism"]).cooperation_players.std()
    print(f"  seed sd of cooperation: homogeneous max {homo.max():.2f}, probe groups max {probe.max():.2f}, "
          f"median {homo.median():.2f}")
    fair = df[df.population.isin(MODELS)].groupby(["game"]).fairness.agg(["min", "max"])
    print(f"  fairness range per episode:\n{fair}")
    sc = episodes("scripted_check")
    print("  scripted check (best responders):")
    print(sc[sc.population == "best_response"].groupby(["game", "mechanism"]).cooperation.mean().round(3).to_string())
    print(sc[sc.population != "best_response"].groupby(["game", "population", "mechanism"]).exploitability.mean().round(3).to_string())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig_pipeline, fig_throughput, fig_cooperation, fig_rounds, fig_label_bias, fig_exploitability,
              fig_reasoning, fig_welfare, fig_nsga2_check, fig_fine_sweep, fig_nsga2_preliminary, numbers):
        print(f.__name__)
        f()
