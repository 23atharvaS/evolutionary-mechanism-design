"""Tables and figures for a pilot run.

    python scripts/analyze_pilot.py results/pilot --reference results/scripted_check
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MECHANISMS = ["none", "history", "reputation", "contract", "penalty", "bonus"]
GAMES = {"ipd": "Prisoner's Dilemma", "pgg": "Public Goods Game"}
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def split_population(df):
    df["probe"] = df["population"].str.endswith("+probe")
    df["model"] = df["population"].str.replace("+probe", "", regex=False)
    return df


def load(run_dir):
    eps = pd.read_csv(run_dir / "episodes.csv")
    with open(run_dir / "rounds.jsonl") as f:
        rounds = pd.DataFrame([json.loads(line) for line in f])
    return split_population(eps), split_population(rounds)


def present(df):
    return [m for m in MECHANISMS if m in set(df["mechanism"])]


def grouped_bars(eps, column, ylabel, path, models, reference=None, ylim=None, zero_line=False):
    mechs = present(eps)
    fig, axes = plt.subplots(1, 2, figsize=(10 * max(len(mechs), 3) / 6 + 1, 3.4), sharey=True)
    width = 0.8 / len(models)
    x = np.arange(len(mechs))
    for ax, (game, title) in zip(axes, GAMES.items()):
        style(ax)
        sub = eps[eps["game"] == game]
        for k, model in enumerate(models):
            vals = sub[sub["model"] == model].groupby("mechanism")[column]
            means = [vals.get_group(m).mean() if m in vals.groups else np.nan for m in mechs]
            pos = x - 0.4 + width * (k + 0.5)
            ax.bar(pos, means, width * 0.9, color=COLORS[k], label=model, zorder=2)
            for j, m in enumerate(mechs):
                if m in vals.groups:
                    pts = vals.get_group(m).values
                    ax.scatter(np.full(len(pts), pos[j]), pts, s=9, color=INK, zorder=3, linewidths=0)
        if reference is not None:
            ref = reference[reference["game"] == game].groupby("mechanism")[column].mean()
            ax.scatter(x, [ref.get(m, np.nan) for m in mechs], marker="_", s=260, color=INK,
                       linewidths=1.6, zorder=4, label="selfish best response")
        if zero_line:
            ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_xticks(x, mechs)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        if ylim:
            ax.set_ylim(*ylim)
    axes[0].set_ylabel(ylabel, fontsize=9, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def rounds_grid(rounds, models, path):
    mechs = present(rounds)
    fig, axes = plt.subplots(2, len(mechs), figsize=(2.2 * len(mechs), 4.6), sharex=True, sharey=True,
                             squeeze=False)
    for r, game in enumerate(GAMES):
        for c, mech in enumerate(mechs):
            ax = axes[r, c]
            style(ax)
            for k, model in enumerate(models):
                sub = rounds[(rounds["game"] == game) & (rounds["mechanism"] == mech)
                             & (rounds["model"] == model) & ~rounds["probe"]]
                if sub.empty:
                    continue
                curve = np.mean(np.stack(sub["cooperation"].values), axis=0)
                ax.plot(np.arange(1, len(curve) + 1), curve, color=COLORS[k], linewidth=1.6, label=model)
            ax.set_ylim(-0.05, 1.05)
            if r == 0:
                ax.set_title(mech, fontsize=9, color=INK)
            if c == 0:
                ax.set_ylabel(f"{game.upper()}\ncooperation", fontsize=8, color=INK)
            if r == 1:
                ax.set_xlabel("round", fontsize=8, color=MUTED)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def mean_sd(series):
    return f"{series.mean():.2f} ± {series.std(ddof=1):.2f}" if len(series) > 1 else f"{series.mean():.2f}"


def tables(eps):
    homo = eps[~eps["probe"]]
    probe = eps[eps["probe"]]
    columns = ["model", "mechanism", "cooperation", "welfare", "fairness"]
    if not probe.empty:
        columns += ["exploitability", "cooperation with probe"]
    out = []
    for game, title in GAMES.items():
        out.append(f"### {title}\n")
        out.append("| " + " | ".join(columns) + " |")
        out.append("|" + "---|" * len(columns))
        for model in sorted(homo["model"].unique()):
            for mech in MECHANISMS:
                h = homo[(homo["game"] == game) & (homo["model"] == model) & (homo["mechanism"] == mech)]
                if h.empty:
                    continue
                cells = [model, mech, mean_sd(h["cooperation"]), mean_sd(h["welfare"]), mean_sd(h["fairness"])]
                if not probe.empty:
                    p = probe[(probe["game"] == game) & (probe["model"] == model) & (probe["mechanism"] == mech)]
                    cells += [mean_sd(p["exploitability"]), mean_sd(p["cooperation_players"])] if not p.empty else ["-", "-"]
                out.append("| " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def responsiveness(eps):
    """Cooperation under each mechanism minus cooperation under none, same model/game/seed."""
    homo = eps[~eps["probe"]].set_index(["game", "model", "seed", "mechanism"])["cooperation"].unstack()
    diff = homo.sub(homo["none"], axis=0).drop(columns="none")
    return diff.groupby(["game", "model"]).mean().round(2)[[m for m in MECHANISMS if m in diff]]


def label_bias(run_dir):
    """IPD cooperation split by which label meant cooperate for the agent."""
    rows = []
    with open(run_dir / "decisions.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r["game"] == "ipd" and "coop_label" in r:
                rows.append((r["agent"], r["coop_label"], r["level"]))
    df = pd.DataFrame(rows, columns=["model", "coop_label", "level"])
    return df.pivot_table(index="model", columns="coop_label", values="level", aggfunc="mean").round(3)


def llm_health(eps):
    g = eps.groupby("model")
    return pd.DataFrame({
        "decisions": g["llm_decisions"].sum().astype(int),
        "retry_rate": g["retry_rate"].mean().round(4),
        "fallback_rate": g["fallback_rate"].mean().round(4),
        "mean_latency_s": g["mean_latency"].mean().round(3),
    })


def markdown(df):
    df = df.reset_index()
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--reference", help="scripted_check run dir for best-response markers")
    args = p.parse_args()
    run_dir = Path(args.run_dir)
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    eps, rounds = load(run_dir)
    models = sorted(eps["model"].unique())
    ref = ref_probe = None
    if args.reference:
        r = pd.read_csv(Path(args.reference) / "episodes.csv")
        ref = r[r["population"] == "best_response"]
        ref_probe = r[r["population"] == "best_response_probe"]

    grouped_bars(eps[~eps["probe"]], "cooperation", "cooperation (delta-weighted)",
                 fig_dir / "cooperation_by_mechanism.png", models, ref, ylim=(0, 1.05))
    if eps["probe"].any():
        grouped_bars(eps[eps["probe"]], "exploitability", "probe advantage (units of u)",
                     fig_dir / "exploitability_by_mechanism.png", models, ref_probe, zero_line=True)
    rounds_grid(rounds, models, fig_dir / "cooperation_by_round.png")

    report = [
        "## Per-condition results (mean ± sd over seeds)\n",
        tables(eps),
        "## Change in cooperation relative to no mechanism\n",
        markdown(responsiveness(eps)),
        "\n## IPD cooperation by the label that meant cooperate\n",
        markdown(label_bias(run_dir)),
        "\n## LLM output health\n",
        markdown(llm_health(eps)),
        "",
    ]
    (run_dir / "summary.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
