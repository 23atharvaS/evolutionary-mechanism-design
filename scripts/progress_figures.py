"""Figures for the progress meeting after the mid-stage report: hand-picked
rules against the rules from the full search, in both games.

    python scripts/progress_figures.py      -> docs/figures/progress_*.png

All numbers come from results/evolve_*/summary.csv (rules played again on 5
new runs) and results/evolve_*/evaluated.csv (every rule tried in the search).
Run scripts/analyze_search.py first.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from analyze_search import convergence

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "docs" / "figures"
GAMES = {"ipd": "Prisoner's Dilemma", "pgg": "Public Goods Game"}
GROUPS = ["No rule", "Best hand-picked", "Evolved, same or\nlower cost", "Evolved, best"]
STYLE = [dict(color="white", edgecolor="black", hatch=""), dict(color="white", edgecolor="black", hatch="////"),
         dict(color="#9a9a9a", edgecolor="black", hatch=""), dict(color="black", edgecolor="black", hatch="")]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 11, "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#dddddd",
    "axes.axisbelow": True, "savefig.dpi": 200, "savefig.bbox": "tight", "hatch.linewidth": 0.6,
})


def describe(r):
    names = [("cooperation_bonus", "bonus"), ("defection_penalty", "fine"), ("reputation_strength", "reputation"),
             ("contract_strength", "contract")]
    parts = [f"{n} {r[g]:.2f}" for g, n in names if r[g] > 0]
    if r.information_visibility:
        parts.append(f"visibility {int(r.information_visibility)}")
    return ", ".join(parts) or "no rule"


def pick(game):
    s = pd.read_csv(RES / f"evolve_{game}" / "summary.csv")
    hand, evo = s[s.source != "evolved"], s[s.source == "evolved"]
    best_hand = hand.loc[hand.cooperation.idxmax()]
    cheap = evo[evo.designer_cost <= best_hand.designer_cost]
    return [s[s.source == "hand-picked:none"].iloc[0], best_hand,
            cheap.loc[cheap.cooperation.idxmax()], evo.loc[evo.cooperation.idxmax()]]


def bars(field, ylabel, title, name, zero_line=False):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (game, gname) in zip(axes, GAMES.items()):
        rows = pick(game)
        vals = [r[field] for r in rows]
        b = ax.bar(range(4), vals, width=0.7, lw=0.8, **{k: [s[k] for s in STYLE] for k in ("color", "edgecolor")})
        for bar, st in zip(b, STYLE):
            bar.set_hatch(st["hatch"])
        for i, v in enumerate(vals):
            ax.annotate(f"{v:+.2f}" if zero_line else f"{v:.2f}", (i, v), ha="center",
                        va="bottom" if v >= 0 else "top", xytext=(0, 3 if v >= 0 else -3), textcoords="offset points")
        if zero_line:
            ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(range(4), GROUPS, fontsize=10)
        ax.set_title(gname)
        ax.margins(y=0.15)
    axes[0].set_ylabel(ylabel)
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def search_progress():
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for (game, gname), st in zip(GAMES.items(), [dict(marker="o", ls="-"), dict(marker="s", ls="--", mfc="white")]):
        hv = convergence(pd.read_csv(RES / f"evolve_{game}" / "evaluated.csv"))
        gain = 100 * (hv / hv[0] - 1)
        ax.plot(range(len(gain)), gain, color="black", ms=4, label=gname, **st)
        ax.annotate(f"+{gain[-1]:.0f}%", (len(gain) - 1, gain[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center")
        print(f"{gname}: trade-off score +{gain[-1]:.0f}% over generation 0, +{gain[-1] - gain[-6]:.0f} points "
              f"in the last 5 generations")
    ax.set_xlabel("generation")
    ax.set_ylabel("improvement over generation 0 (%)")
    ax.legend(loc="upper left", frameon=False)
    fig.suptitle("Quality of the whole set of trade-offs found (hypervolume)", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "progress_3_search.png")
    plt.close(fig)


def cost():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, (game, gname) in zip(axes, GAMES.items()):
        s = pd.read_csv(RES / f"evolve_{game}" / "summary.csv")
        hand, evo = s[s.source != "evolved"], s[s.source == "evolved"]
        ax.scatter(evo.designer_cost, evo.cooperation, c="black", s=28, label="evolved")
        ax.scatter(hand.designer_cost, hand.cooperation, marker="s", s=50, facecolors="white", edgecolors="black",
                   lw=1.2, label="hand-picked")
        ax.axvline(0, color="black", lw=0.8, ls="--")
        ax.set_title(gname)
        ax.set_xlabel("designer cost (bonus paid minus fines, u per agent and round)")
        ax.legend(loc="lower right", frameon=False)
    axes[0].set_ylabel("cooperation (5 new runs)")
    fig.suptitle("What the cooperation costs: left of the dashed line the rule pays for itself", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "progress_4_cost.png")
    plt.close(fig)


def rule_usage():
    rules = {"cooperation_bonus": "Bonus", "defection_penalty": "Fine", "reputation_strength": "Reputation",
             "information_visibility": "Visibility", "contract_strength": "Contract"}
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for k, ((game, gname), st) in enumerate(zip(GAMES.items(), [STYLE[3], STYLE[0]])):
        s = pd.read_csv(RES / f"evolve_{game}" / "summary.csv")
        evo = s[s.source == "evolved"]
        used = [int((evo[g] > 0).sum()) for g in rules]
        x = [i + (k - 0.5) * 0.38 for i in range(len(rules))]
        ax.bar(x, used, 0.38, label=gname, color=st["color"], edgecolor="black", lw=0.8)
        for xi, u in zip(x, used):
            ax.annotate(f"{u}", (xi, u), ha="center", va="bottom", xytext=(0, 2), textcoords="offset points")
        print(f"{gname}: rules used in the {len(evo)} evolved rule sets: {dict(zip(rules.values(), used))}")
    ax.set_xticks(range(len(rules)), rules.values())
    ax.set_ylabel(f"evolved rule sets using it (out of {len(evo)})")
    ax.set_ylim(0, len(evo) + 9)
    ax.legend(loc="upper center", frameon=False, ncol=2)
    fig.suptitle("Which rules the search kept", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "progress_5_rules.png")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for game, gname in GAMES.items():
        print(gname)
        for label, r in zip(GROUPS, pick(game)):
            print(f"  {label.replace(chr(10), ' '):<28} {describe(r):<62} coop {r.cooperation:.2f}  "
                  f"gain {r.exploitability:+.2f}  cost {r.designer_cost:+.2f}  rules {r.rules}")
    bars("cooperation", "cooperation (5 new runs)", "Cooperation: hand-picked rules against evolved rules",
         "progress_1_cooperation")
    bars("exploitability", "selfish agent's gain (u per round)",
         "Selfish agent: above 0 it wins, below 0 it loses", "progress_2_selfish", zero_line=True)
    search_progress()
    cost()
    rule_usage()
    print(f"saved progress_1 to progress_5 in {OUT}")


if __name__ == "__main__":
    main()
