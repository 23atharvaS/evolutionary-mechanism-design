"""Frozen predictions for Experiment 7a (docs/research/preregistration.md), written before any Experiment 7 run.

    python scripts/prereg_predictions.py   -> results/prereg/frozen_params.csv, frozen_predictions.csv, and a markdown table

Both models are fitted per model on all PD points of Experiments 5 and 6 (analyze_column.data), as in analyze_column:
K bias, P(C) = logistic(lambda * delta + b1 * K + b0 + bf * f), and per u, logistic(lambda * delta + b0 + bf * f),
with f = +0.5 for Table and -0.5 for Stated. The table gives the predictions with b0 from that fit (unanchored);
the confirmatory test re-estimates b0 per model and wording from the a = 0 cells of Experiment 7 (analyze_prereg).
"""

from pathlib import Path

import analyze_column as col
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "prereg"
DELTAS = (-1, -0.5, -0.25, -0.1, 0, 0.1, 0.25, 0.5, 1)
AS = (0, 4, 12)


def sigma(x):
    return 1 / (1 + np.exp(-x))


def md(t, first):
    cols = [" ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in t.columns]
    rows = [f"| {first} | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    return "\n".join(rows + [f"| {i} | " + " | ".join(f"{v:.3f}" for v in r) + " |" for i, r in zip(t.index, t.values)])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _, _, joint = col.data()
    params, preds = [], []
    for model, j in joint.groupby("model", sort=False):
        (bk, _), _ = col.fit_x(j, "K bias")
        (bu, _), _ = col.fit_x(j, "per u")
        params.append({"model": model, "lambda_K": bk[0], "beta_K": bk[1], "b0_K": bk[2], "bf_K": bk[3],
                       "lambda_u": bu[0], "b0_u": bu[1], "bf_u": bu[2]})
        for a in AS:
            K = (1 + a) / (3 + a)
            for frame, f in (("table", 0.5), ("stated", -0.5)):
                for d in DELTAS:
                    preds.append({"model": model, "a": a, "K": K, "frame": frame, "delta": d,
                                  "p_K": sigma(bk[0] * d + bk[1] * K + bk[2] + bk[3] * f),
                                  "p_u": sigma(bu[0] * d + bu[1] + bu[2] * f)})
    params, preds = pd.DataFrame(params), pd.DataFrame(preds)
    params.to_csv(OUT / "frozen_params.csv", index=False)
    preds.to_csv(OUT / "frozen_predictions.csv", index=False)
    pd.set_option("display.width", 200)
    print(params.round(4).to_string(index=False))
    for model, g in preds.groupby("model", sort=False):
        t = g.pivot_table(index="delta", columns=["a", "frame"], values="p_K")
        print(f"\n{model}\n" + md(t, "Δ"))
    neg = preds[preds.delta < 0].groupby(["model", "a"]).p_K.mean().unstack("a")
    print("\nPredicted mean P(C) at delta < 0 (unanchored)\n" + md(neg, "model"))


if __name__ == "__main__":
    main()
