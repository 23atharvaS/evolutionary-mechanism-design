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
COLOR = {"llama3.2-3b": "#2a78d6", "gemma3-4b": "#eb6834", "qwen3-4b": "#1baf7a"}
MECHS = ["none", "history", "reputation", "contract", "penalty", "bonus"]
GAMES = {"ipd": "Iterated Prisoner's Dilemma", "pgg": "Public Goods Game"}
COL_W = 3.45  # one IEEE column, inches

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e3e2de",
    "grid.linewidth": 0.5, "axes.axisbelow": True, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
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
        ax.bar(x + (k - 1) * w, mu, w * 0.92, yerr=er, color=COLOR[m], label=LABEL[m],
               error_kw={"elinewidth": 0.6, "capsize": 1.5, "ecolor": "#3a3a38"})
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
                                    fc="white" if dashed else "#f4f3ef", ec="#1c1b19", lw=0.7,
                                    ls="--" if dashed else "-"))
        ax.text(x + W / 2, y + H / 2, text, ha="center", va="center", fontsize=5.9, linespacing=1.2)
    ax.add_patch(FancyBboxPatch((xs[1], 0.25), xs[2] + W - xs[1], 1.0, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="#f4f3ef", ec="#1c1b19", lw=0.7))
    ax.text((xs[1] + xs[2] + W) / 2, 0.75, "Logs: episodes, rounds, every decision and raw reply",
            ha="center", va="center", fontsize=5.6)

    def arrow(a, b, dashed=False):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=0.7, color="#1c1b19",
                                     ls="--" if dashed else "-", shrinkA=0, shrinkB=0))
    mid = 4.55 + H / 2
    low = 2.35 + H / 2
    arrow((xs[0] + W, mid), (xs[1], mid))
    arrow((xs[1] + W, mid), (xs[2], mid))
    arrow((xs[2] + W / 2, 4.55), (xs[2] + W / 2, 2.35 + H))
    ax.text(xs[2] + W / 2 + 0.12, 4.2, "actions", fontsize=5.6, color="#52514e")
    arrow((xs[2], low), (xs[1] + W, low))
    arrow((xs[1], low), (xs[0] + W, low), dashed=True)
    arrow((xs[0] + W / 2, 2.35 + H), (xs[0] + W / 2, 4.55), dashed=True)
    ax.text(xs[0] + W / 2 + 0.12, 4.2, "candidates", fontsize=5.6, color="#52514e")
    arrow((xs[1] + W / 2, 2.35), (xs[1] + W / 2, 1.25))
    arrow((xs[2] + W / 2, 2.35), (xs[2] + W / 2, 1.25))
    save(fig, "fig1_pipeline")


def fig_throughput():
    df = pd.read_csv(RES / "benchmark" / "throughput.csv")
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    names = {"llama3.2:3b": "Llama 3.2 3B", "gemma3:4b": "Gemma 3 4B", "qwen3:4b": "Qwen3 4B",
             "qwen3.5:4b": "Qwen3.5 4B"}
    colors = {"llama3.2:3b": COLOR["llama3.2-3b"], "gemma3:4b": COLOR["gemma3-4b"],
              "qwen3:4b": COLOR["qwen3-4b"], "qwen3.5:4b": "#8a8984"}
    for model, sub in df.groupby("model", sort=False):
        ls = ":" if model == "qwen3.5:4b" else "-"
        ax.plot(sub.concurrency, sub.calls_per_sec, ls, marker="o", ms=3.5, lw=1.4, color=colors[model],
                label=names[model])
        last = sub.iloc[-1]
        ax.annotate(f"{last.calls_per_sec:.1f}", (last.concurrency, last.calls_per_sec), xytext=(4, -2),
                    textcoords="offset points", fontsize=6.5, color="#3a3a38")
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
        for mech, style in (("none", dict(color="#9a998f", ls="--")), ("penalty", dict(color=COLOR[m], ls="-"))):
            y = np.mean(curves[(m, mech)], axis=0)
            ax.plot(t, y, lw=1.3, label="no mechanism" if mech == "none" else "penalty $p$=1", **style)
        ax.set_title(LABEL[m], fontsize=7)
        ax.set_xticks([1, 5, 10, 15])
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("round")
    axes[0].set_ylabel("cooperation")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color="#9a998f", ls="--", lw=1.3), Line2D([], [], color="#3a3a38", lw=1.3)]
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
    for j, (lab, hatch) in enumerate((("A0", ""), ("A1", "////"))):
        vals = [split[(m, lab)][0] / split[(m, lab)][1] for m in MODELS]
        bars = ax.bar(x + (j - 0.5) * 0.36, vals, 0.33, color=[COLOR[m] for m in MODELS], hatch=hatch,
                      edgecolor="white", lw=0, label=f'"{lab}" means cooperate')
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
        ax.axhline(0, color="#1c1b19", lw=0.6)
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
                ax.plot([x0, x0], [a, b], color="#b8b7b0", lw=1.2, zorder=1)
                ax.scatter([x0], [a], s=16, facecolor="white", edgecolor=COLOR[m], lw=1.1, zorder=2)
                ax.scatter([x0], [b], s=16, color=COLOR[m], zorder=3)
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
            ax.text(ticks[3 * k + 1], 1.0, LABEL[m], ha="center", fontsize=6.5, color="#3a3a38")
    axes[0].scatter([], [], s=16, facecolor="white", edgecolor="#3a3a38", label="action only")
    axes[0].scatter([], [], s=16, color="#3a3a38", label="with short reasoning")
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
                   edgecolor="#2a78d6" if game == "ipd" else "#eb6834", lw=0.6, label=GAMES[game])
    ax.plot([0, 1], [0, 1], color="#1c1b19", lw=0.6, ls="--", zorder=0)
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
    a1.plot(xs ** 2, (xs - 2) ** 2, color="#9a998f", lw=1.0, label="true front")
    a1.scatter([o[0] for o in objs], [o[1] for o in objs], s=9, color="#2a78d6", zorder=3, label="NSGA-II, gen. 30")
    a1.set_xlabel("$f_1 = x^2$")
    a1.set_ylabel("$f_2 = (x-2)^2$")
    a1.legend(frameon=False, fontsize=6)
    a2.plot(range(len(ratio)), ratio, color="#2a78d6", lw=1.3)
    a2.set_ylim(0, 1.05)
    a2.set_xlabel("generation")
    a2.set_ylabel("hypervolume / true")
    fig.tight_layout(w_pad=0.8)
    print(f"  nsga2 check: HV ratio gen0={ratio[0]:.3f}, gen5={ratio[5]:.3f}, gen30={ratio[-1]:.3f}, "
          f"x range {min(p[0] for p in pop):.3f}..{max(p[0] for p in pop):.3f}")
    save(fig, "fig9_nsga2_check")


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
              fig_reasoning, fig_welfare, fig_nsga2_check, numbers):
        print(f.__name__)
        f()
