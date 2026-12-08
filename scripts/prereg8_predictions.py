"""Frozen predictions for Experiment 8 (docs/research/preregistration_exp8.md), written before any Experiment 8 run.

    python scripts/prereg8_predictions.py   -> results/prereg8/frozen_params.csv, frozen_predictions.csv, frozen_tables.md

For each model and game, the per-u model (gamma = 0) and the absolute model (gamma = 1) are fitted to the Experiment 5
scale arm (c = 0; analyze_scale.X and fit): P(C) = logistic(lambda * delta * k^gamma + b0 + bf * f), f = +0.5 Table,
-0.5 Stated. The tables use b0 from that fit (unanchored); the test re-estimates b0 per wording on its k = 1 cells.
"""

from pathlib import Path

import analyze_scale as sc
import numpy as np
import pandas as pd
from analyze_experiments import fit
from analyze_readout import SUPPORT
from prereg_predictions import DELTAS, md, sigma

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "prereg8"
KS = (1, 10, 100, 1000)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _, p = sc.load()
    p = p[p.c == 0]
    sw = pd.read_csv(ROOT / "results" / "scale" / "switch.csv").query("k == 1").set_index(["game", "model"])
    params, preds = [], []
    for (game, model), g in p.groupby(["base", "model"], sort=False):
        bu, _ = fit(sc.X(g, 0), g.p.to_numpy(float), SUPPORT)
        ba, _ = fit(sc.X(g, 1), g.p.to_numpy(float), SUPPORT)
        params.append({"game": game, "model": model, "lambda_u": bu[0], "b0_u": bu[1], "bf_u": bu[2],
                       "lambda_abs": ba[0], "b0_abs": ba[1], "bf_abs": ba[2],
                       "switch_k1_exp5": sw.loc[(game, model), "switch"]})
        for k in KS:
            for frame, f in (("table", 0.5), ("stated", -0.5)):
                for d in DELTAS:
                    preds.append({"game": game, "model": model, "k": k, "frame": frame, "delta": d,
                                  "p_u": sigma(bu[0] * d + bu[1] + bu[2] * f),
                                  "p_abs": sigma(ba[0] * d * k + ba[1] + ba[2] * f)})
    params, preds = pd.DataFrame(params), pd.DataFrame(preds)
    params.to_csv(OUT / "frozen_params.csv", index=False)
    preds.to_csv(OUT / "frozen_predictions.csv", index=False)
    out = [md(params.set_index(["game", "model"]).round(4).astype(float), "game, model")]
    for (game, model), g in preds[preds.k > 1].groupby(["game", "model"], sort=False):
        t = g.pivot_table(index="delta", columns=["k", "frame"], values=["p_u", "p_abs"])
        out.append(f"{game.upper()} {model}\n" + md(t, "Δ"))
    (OUT / "frozen_tables.md").write_text("\n\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
