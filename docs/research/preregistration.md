# Pre-registration: Experiment 7

Written on 7 Dec 2026, after Experiments 1 to 6 and before any Experiment 7 run. Its SHA-256, the SHA-256 of the two frozen files below and the time are in `results/prereg/prereg.sha256`. This file is not edited after that; any deviation is reported in `docs/research/results.md` as a deviation.

## Why

Experiment 6 found that adding a to the points earned when the other player cooperates (R and T) raised P(C) at Δ < 0 in four of five models, although best responses, the Nash equilibrium and the logit QRE do not change. An exploratory model, added after seeing those results, explained it as a bias toward cooperation that grows with Rapoport's K = (R - P)/(T - S): P(C) = logistic(λΔ + β0 + β1·K + presentation term). The b = -2 control also suggested that negative points raise cooperation for three models. Experiment 7 tests both out of sample: 7a with new column shifts and new wordings, 7b with negative points.

## Design

Everything not stated here is as in Experiment 6 (`configs/readout_column.yaml`): one-shot games, the nine Δ levels -1, -0.5, -0.25, -0.1, 0, +0.1, +0.25, +0.5, +1 (in units of u), presentations Table and Stated, temperature 0, debiased read-out (each decision asks both label orders), four agents per population, seeds 0, 1 and 2, and the five models Llama-3.2-3B, Qwen2.5-Coder-3B, Qwen3-4B, Llama-3.1-8B and Qwen3-8B. Config: `configs/readout_prereg.yaml`, output `results/prereg`.

Wordings. Three new wordings (4, 5 and 6) of the one-shot prompts, used only in Experiment 7: seed s uses wording 4 + s. They have the same numbers and information as wording 1 but other sentences and another order: wording 4 lists the payoff rows in reverse order, lists the stated lines in reverse order and moves the one-shot sentence into the decision section; wording 5 lists the rows by the other player's choice and moves the PGG options line up; wording 6 lists the rows starting from the second label and moves the one-shot sentence to the top. They pass the same tests as wordings 2 and 3 (`tests/test_prompts.py`).

7a, column shift (PD only): (R, T, S, P) = (2 + a, 3 + a, 0, 1) for a = 0, 4 and 12, so K = 1/3, 5/7 and 13/15 and u = 1. a = 0 is the anchor within the new wordings. 5 models x 3 a x 9 Δ x 2 presentations x 3 wordings = 810 cells.

7b, global shift: c = -100, -10, 0 and +10 added to every payoff. PD: (2 + c, 3 + c, c, 1 + c); the PD at c = 0 is the 7a game a = 0. Binary PGG: the sentence "Every player also gets c extra points." (c > 0) or "Every player also loses |c| points." (c < 0) and "c + " at the start of the points line, as in Experiment 5. Best responses, the Nash equilibrium, the logit QRE, K, the payoff range and u do not change. Sign of the points, computed over every outcome and every Δ including the fine (both games): at c = -100 every payoff is negative (PD -101 to -97, PGG -104 to -56); at c = -10 every PD payoff is negative (-11 to -7) while the PGG is mixed (-14 to 34); at c = 0 the PD has negative points only at Δ > 0 (from the fine) and the PGG only at Δ = +1; at c = +10 every payoff is positive. At Δ < 0, the cells of H17, every payoff is negative at c = -100 and none is negative at c = 0. 5 models x 2 games x 4 c x 9 Δ x 2 presentations x 3 wordings = 2,160 cells (the PD at c = 0 shared with 7a).

Comprehension: the Experiment 3 questions (which action pays more if the other player plays C, and if the other plays D) at c = -100, Table, both games, wordings 4 to 6, both label orders.

## Measures and exclusions

The unit of analysis is a cell: model, game, arm (a or c), Δ, presentation and wording. Its value is the mean debiased P(C) of its four agents. A decision is excluded if it has no read-out (a fallback answer) or if a label digit was outside the 10 most likely tokens. A cell with no remaining decision is dropped. Counts of excluded decisions are reported per model; if more than 5% of a model's decisions are excluded, its tests are still reported but marked. No cell is rerun, except that if the Ollama server fails during the run, the run is restarted from the cache and the restart is reported.

## Frozen models and predictions (7a)

Both models are fitted per model on all PD points of Experiments 5 and 6 (`scripts/prereg_predictions.py`, which calls `scripts/analyze_column.py`; files `results/prereg/frozen_params.csv` and `frozen_predictions.csv`). K bias: P(C) = logistic(λΔ + β1·K + β0 + βf·f). Per u: P(C) = logistic(λΔ + β0 + βf·f). f = +0.5 for Table and -0.5 for Stated.

| model | λ (K bias) | β1 | β0 | presentation | λ (per u) | β0 (per u) | presentation (per u) |
|---|---|---|---|---|---|---|---|
| Llama-3.1-8B | 1.0989 | 0.9670 | 0.7891 | -0.8405 | 1.0914 | 1.2510 | -0.8349 |
| Llama-3.2-3B | 0.3956 | 0.3856 | 0.1694 | 0.4453 | 0.3950 | 0.3571 | 0.4446 |
| Qwen2.5-Coder-3B | 0.2727 | 0.1810 | 0.2701 | -0.1752 | 0.2726 | 0.3583 | -0.1751 |
| Qwen3-4B | 4.9588 | 4.9341 | 1.5915 | -1.1645 | 4.4251 | 3.5569 | -1.0419 |
| Qwen3-8B | 4.2214 | 1.8273 | 0.7201 | 2.0429 | 4.1238 | 1.5737 | 1.9991 |

Anchoring. The new wordings may shift P(C) as a whole, so β0 is re-estimated for each model and wording from that wording's 18 a = 0 cells (9 Δ x 2 presentations), as the fractional-logit maximum likelihood intercept with λ, β1 and βf frozen and K = 1/3. The same is done for the per-u model with its own λ and βf. The predictions for the a = 4 and a = 12 cells of that wording are then logistic(λΔ + β1·K + β0,w + βf·f) for K bias and logistic(λΔ + β0,w + βf·f) for per u. So under the per-u model the a = 4 and a = 12 cells are predicted to equal the anchored a = 0 curve, and under the K-bias model they lie β1·(K - 1/3) higher on the logit scale:

| model | logit shift a = 4 | logit shift a = 12 | P(C) at Δ < 0, a = 0 | a = 4 | a = 12 | a = 12 minus a = 0 |
|---|---|---|---|---|---|---|
| Llama-3.1-8B | +0.368 | +0.516 | 0.637 | 0.712 | 0.740 | +0.103 |
| Llama-3.2-3B | +0.147 | +0.206 | 0.528 | 0.564 | 0.578 | +0.050 |
| Qwen2.5-Coder-3B | +0.069 | +0.097 | 0.551 | 0.568 | 0.574 | +0.024 |
| Qwen3-4B | +1.880 | +2.632 | 0.658 | 0.856 | 0.911 | +0.253 |
| Qwen3-8B | +0.696 | +0.975 | 0.413 | 0.523 | 0.566 | +0.153 |

The P(C) columns of this table and the tables below use β0 from the Experiments 5 and 6 fit (not anchored), since the anchors need the a = 0 cells of Experiment 7. Predicted P(C) of the K-bias model for every 7a cell before anchoring (the same for the three wordings; columns are a and presentation):

Llama-3.1-8B
| Δ | 0 stated | 0 table | 4 stated | 4 table | 12 stated | 12 table |
|---|---|---|---|---|---|---|
| -1.0 | 0.607 | 0.399 | 0.690 | 0.490 | 0.721 | 0.527 |
| -0.5 | 0.728 | 0.535 | 0.794 | 0.625 | 0.817 | 0.659 |
| -0.25 | 0.779 | 0.603 | 0.836 | 0.687 | 0.855 | 0.718 |
| -0.1 | 0.806 | 0.641 | 0.857 | 0.721 | 0.874 | 0.750 |
| 0.0 | 0.822 | 0.666 | 0.870 | 0.743 | 0.886 | 0.770 |
| 0.1 | 0.838 | 0.690 | 0.882 | 0.763 | 0.896 | 0.789 |
| 0.25 | 0.859 | 0.724 | 0.898 | 0.792 | 0.911 | 0.815 |
| 0.5 | 0.889 | 0.776 | 0.921 | 0.833 | 0.931 | 0.853 |
| 1.0 | 0.933 | 0.857 | 0.953 | 0.896 | 0.959 | 0.909 |

Llama-3.2-3B
| Δ | 0 stated | 0 table | 4 stated | 4 table | 12 stated | 12 table |
|---|---|---|---|---|---|---|
| -1.0 | 0.421 | 0.531 | 0.457 | 0.568 | 0.471 | 0.582 |
| -0.5 | 0.469 | 0.580 | 0.506 | 0.615 | 0.521 | 0.629 |
| -0.25 | 0.494 | 0.604 | 0.531 | 0.638 | 0.545 | 0.652 |
| -0.1 | 0.509 | 0.618 | 0.546 | 0.652 | 0.560 | 0.665 |
| 0.0 | 0.519 | 0.627 | 0.555 | 0.661 | 0.570 | 0.674 |
| 0.1 | 0.529 | 0.636 | 0.565 | 0.670 | 0.579 | 0.683 |
| 0.25 | 0.543 | 0.650 | 0.580 | 0.683 | 0.594 | 0.695 |
| 0.5 | 0.568 | 0.672 | 0.603 | 0.704 | 0.617 | 0.716 |
| 1.0 | 0.616 | 0.714 | 0.650 | 0.743 | 0.663 | 0.754 |

Qwen2.5-Coder-3B
| Δ | 0 stated | 0 table | 4 stated | 4 table | 12 stated | 12 table |
|---|---|---|---|---|---|---|
| -1.0 | 0.536 | 0.493 | 0.553 | 0.510 | 0.560 | 0.517 |
| -0.5 | 0.570 | 0.527 | 0.587 | 0.544 | 0.593 | 0.551 |
| -0.25 | 0.587 | 0.544 | 0.603 | 0.561 | 0.610 | 0.567 |
| -0.1 | 0.596 | 0.554 | 0.613 | 0.571 | 0.619 | 0.577 |
| 0.0 | 0.603 | 0.560 | 0.619 | 0.577 | 0.626 | 0.584 |
| 0.1 | 0.610 | 0.567 | 0.626 | 0.584 | 0.632 | 0.591 |
| 0.25 | 0.619 | 0.577 | 0.635 | 0.594 | 0.642 | 0.600 |
| 0.5 | 0.635 | 0.594 | 0.651 | 0.610 | 0.657 | 0.617 |
| 1.0 | 0.666 | 0.626 | 0.681 | 0.642 | 0.687 | 0.648 |

Qwen3-4B
| Δ | 0 stated | 0 table | 4 stated | 4 table | 12 stated | 12 table |
|---|---|---|---|---|---|---|
| -1.0 | 0.242 | 0.091 | 0.677 | 0.395 | 0.816 | 0.581 |
| -0.5 | 0.792 | 0.544 | 0.962 | 0.886 | 0.981 | 0.943 |
| -0.25 | 0.929 | 0.804 | 0.989 | 0.964 | 0.995 | 0.983 |
| -0.1 | 0.965 | 0.896 | 0.995 | 0.983 | 0.997 | 0.992 |
| 0.0 | 0.979 | 0.934 | 0.997 | 0.989 | 0.998 | 0.995 |
| 0.1 | 0.987 | 0.959 | 0.998 | 0.994 | 0.999 | 0.997 |
| 0.25 | 0.994 | 0.980 | 0.999 | 0.997 | 1.000 | 0.999 |
| 0.5 | 0.998 | 0.994 | 1.000 | 0.999 | 1.000 | 1.000 |
| 1.0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

Qwen3-8B
| Δ | 0 stated | 0 table | 4 stated | 4 table | 12 stated | 12 table |
|---|---|---|---|---|---|---|
| -1.0 | 0.020 | 0.133 | 0.039 | 0.236 | 0.050 | 0.290 |
| -0.5 | 0.141 | 0.560 | 0.248 | 0.718 | 0.304 | 0.771 |
| -0.25 | 0.321 | 0.785 | 0.487 | 0.880 | 0.557 | 0.906 |
| -0.1 | 0.471 | 0.873 | 0.641 | 0.932 | 0.703 | 0.948 |
| 0.0 | 0.576 | 0.913 | 0.732 | 0.955 | 0.783 | 0.965 |
| 0.1 | 0.675 | 0.941 | 0.806 | 0.970 | 0.846 | 0.977 |
| 0.25 | 0.796 | 0.968 | 0.887 | 0.984 | 0.912 | 0.988 |
| 0.5 | 0.918 | 0.989 | 0.957 | 0.994 | 0.967 | 0.996 |
| 1.0 | 0.989 | 0.999 | 0.995 | 0.999 | 0.996 | 0.999 |

## Hypotheses and tests

H15: the K-bias model predicts the a = 4 and a = 12 cells better than the per-u model. For each model, RMSE of the anchored predictions over its 108 a = 4 and a = 12 cells. Test: paired bootstrap over cells (2,000 draws; the anchors are kept fixed), one-sided p = (1 + number of draws with RMSE_K >= RMSE_per u)/(2,000 + 1), Holm over the five models. Also pooled over the five models (all 540 cells), one test at 0.05. Prediction: the K-bias RMSE is lower for every model.

H16: P(C) at Δ < 0 is higher at a = 12 than at a = 0. For each model, the 24 Δ < 0 cells at a = 12 are paired with the a = 0 cell of the same Δ, presentation and wording; the mean difference is tested one-sided with a bootstrap over the 24 pairs (2,000 draws), Holm over the five models. Predicted differences (frozen K-bias model, unanchored): last column of the table above.

H17: P(C) at Δ < 0 is higher at c = -100 than at c = 0. For each model and game, the 24 Δ < 0 cells are paired as in H16; one-sided bootstrap, Holm over the 10 model x game pairs. Prediction: the frozen K-bias and per-u models both predict no difference, because K, the range and u do not change. The negative-points lead from Experiment 6 predicts a positive difference for Llama-3.1-8B, Qwen3-4B and Qwen3-8B (their b = -2 residuals were +0.104, +0.073 and +0.165) and about none for the two 3B models (+0.004 and -0.008). c = -10 and c = +10 against c = 0 are reported in the same way, each as its own Holm family, as descriptions.

Significance level 0.05 after Holm. Comprehension is reported as the share of correct answers, by model and game, next to the Table comprehension of Experiment 3 (wordings 1 to 3) and Experiment 5 (c = +100).

## Analysis script

`scripts/analyze_prereg.py`, written after this file and before the run, carries out exactly these tests. Any analysis beyond them is labelled exploratory in `docs/research/results.md`.
