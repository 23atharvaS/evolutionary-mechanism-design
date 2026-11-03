"""Analysis of the full NSGA-II runs (results/evolve_ipd, results/evolve_pgg).

- convergence: hypervolume of the best front found so far, per generation
- designer cost of every rechecked rule
- figure: cooperation against defector gain on the new seeds, and convergence

    python scripts/analyze_search.py      -> docs/figures/search_*.png, results/evolve_*/summary.csv

Designer cost is what the bonus pays minus what the fine takes, per agent and
round, in units u. Both are linear in cooperation (b*u*x and p*u*(1-x)), so it
can be worked out exactly from the saved cooperation: b*C - p*(1-C).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evomech import nsga2

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "docs" / "figures"
GAMES = {"ipd": "Iterated Prisoner's Dilemma", "pgg": "Public Goods Game"}
SAMPLES = 200_000
INK = "black"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#d9d9d9", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def objectives(df):
    # the same four objectives the search minimised
    return np.column_stack([-df.cooperation, -df.fairness, df.exploitability, df.rules])


def designer_cost(df):
    return df.cooperation_bonus * df.cooperation - df.defection_penalty * (1 - df.cooperation)


def hypervolume(points, lo, ref, rng):
    """Monte Carlo hypervolume: share of the box [lo, ref] dominated by the points."""
    s = rng.uniform(lo, ref, size=(SAMPLES, len(lo)))
    hit = np.zeros(SAMPLES, bool)
    for p in points:
        hit |= (s >= p).all(axis=1)
    return hit.mean()


def convergence(ev):
    objs = objectives(ev)
    lo, ref = objs.min(axis=0), objs.max(axis=0)
    ref = ref + 0.05 * (ref - lo)
    gen = ev.source.str[3:].astype(int).to_numpy()
    rng = np.random.default_rng(0)
    out = []
    for g in range(gen.max() + 1):
        seen = objs[gen <= g]
        front = seen[nsga2.non_dominated_sort([tuple(o) for o in seen])[0]]
        out.append(hypervolume(front, lo, ref, rng))
    return np.array(out)


def check_cost_formula():
    ep = pd.read_csv(RES / "pilot" / "episodes.csv")
    ep = ep[~ep.population.str.contains("probe")]
    b = ep.mechanism.eq("bonus").astype(float)
    p = ep.mechanism.eq("penalty").astype(float)
    assert np.allclose(b * ep.cooperation - p * (1 - ep.cooperation), ep.designer_cost), "cost formula"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    check_cost_formula()
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6), gridspec_kw={"width_ratios": [1.4, 1]})
    for row, (game, title) in zip(axes, GAMES.items()):
        ev = pd.read_csv(RES / f"evolve_{game}" / "evaluated.csv")
        ck = pd.read_csv(RES / f"evolve_{game}" / "check.csv")
        ck["designer_cost"] = designer_cost(ck)
        ck.to_csv(RES / f"evolve_{game}" / "summary.csv", index=False)

        hv = convergence(ev)
        last5 = (hv[-1] - hv[-6]) / hv[-6]
        print(f"{title}: hypervolume gen 0 {hv[0]:.3f}, gen 10 {hv[10]:.3f}, gen {len(hv) - 1} {hv[-1]:.3f}, "
              f"last 5 generations {last5:+.1%}")
        evo, hand = ck[ck.source == "evolved"], ck[ck.source != "evolved"]
        print(f"  designer cost (u per agent and round): hand-picked {hand.designer_cost.min():+.2f} to "
              f"{hand.designer_cost.max():+.2f}, evolved {evo.designer_cost.min():+.2f} to {evo.designer_cost.max():+.2f}")
        for _, r in ck.sort_values("cooperation", ascending=False).head(3).iterrows():
            print(f"  top: {r.source:<22} coop {r.cooperation:.2f}  expl {r.exploitability:+.2f}  "
                  f"rules {r.rules}  cost {r.designer_cost:+.2f}")

        ax = row[0]
        for n, mk in zip(range(1, 6), "o^sDv"):
            e = evo[evo.rules == n]
            ax.scatter(e.exploitability, e.cooperation, marker=mk, s=16, c=INK, lw=0, label=f"evolved, {n} rule{'s' * (n > 1)}")
        ax.scatter(hand.exploitability, hand.cooperation, marker="s", s=26, facecolors="white", edgecolors=INK,
                   lw=0.8, label="hand-picked")
        ax.axvline(0, color=INK, lw=0.6, ls="--")
        ax.set_title(f"{title}: rules played again on 5 new runs")
        ax.set_xlabel("defector gain (u per round)")
        ax.set_ylabel("cooperation")
        ax = row[1]
        ax.plot(range(len(hv)), hv, color=INK, marker="o", ms=2.5, lw=0.8)
        ax.set_title(f"{title}: search progress")
        ax.set_xlabel("generation")
        ax.set_ylabel("hypervolume of best front")
    axes[0][0].legend(loc="lower left", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "search_results.png")
    print(f"saved {OUT / 'search_results.png'}")


if __name__ == "__main__":
    main()
