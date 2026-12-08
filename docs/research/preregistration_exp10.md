# Pre-registration: Experiment 10

Written on 8 Dec 2026, after Experiments 1 to 9 and before any Experiment 10 run. Its SHA-256, the SHA-256 of the config `configs/readout_prereg10.yaml` and the time are in `results/prereg10/prereg.sha256`. This file is not edited after that; any deviation is reported in `docs/research/results.md` as a deviation.

## Why

Experiment 9 fitted a logit model at k = 1 and predicted k = 100 and 1000. The model per unit u predicted better than the absolute model for three of five models (H21), but not for Qwen3-4B and Qwen3-8B: their k = 1 curves are already steep (λ 9.18 and 5.59 per unit u, `results/prereg9/fits.csv`), so the absolute model's near-step at k = 1000 is close to them and the test cannot tell the two models apart. Experiment 10 reverses the direction. Fitted at k = 1000, the absolute model has λ per point = λ/1000, so at k = 1 and k = 10 it predicts the slope in Δ divided by 1000 and 100: a nearly flat curve at P(C) = σ(b + presentation and wording terms). The model per unit u predicts the same curve as at k = 1000. For a model with a steep curve the two predictions are now far apart, so this test has power exactly where Experiment 9 did not.

## Design

One-shot PD only, payoffs (R, T, S, P) = (2k, 3k, 0, k) for k = 1, 10 and 1000 (so u = k and the fine is (Δ + 1)k points), the nine Δ levels -1, -0.5, -0.25, -0.1, 0, +0.1, +0.25, +0.5, +1 (units of u), presentations Table and Stated, the five models Llama-3.2-3B, Qwen2.5-Coder-3B, Qwen3-4B, Llama-3.1-8B and Qwen3-8B, four agents per population, temperature 0, and the debiased read-out (each decision asks both label orders). Three new wordings, 10, 11 and 12, used only here: the same numbers and information as wording 1, with other sentences and another order of the payoff rows and of the stated lines, and the one-shot sentence in place (10), under the decision (11) or at the top of the rules (12). They pass the same tests as wordings 2 to 9 (`tests/test_prompts.py`). 5 models x 3 k x 9 Δ x 2 presentations x 3 wordings = 810 cells, 3,240 decisions.

Run command, from the repository root, with the Ollama server started by `scripts/start_ollama.ps1`:

    .venv/Scripts/python.exe -m evomech run configs/readout_prereg10.yaml > results/readout/prereg10.log 2>&1

Seeds 0, 1 and 2; seed s uses wording 10 + s (`first_wording: 10`), and agent i of an episode has the call seed 100·s + i (`experiment.build_agents`). Labels are balanced within each population. Ollama 0.34.4, cache `results/readout/cache.sqlite`; none of these prompts has been asked before.

## Measures and exclusions

A cell is model, k, Δ, presentation and wording; its value is the mean debiased P(C) of its four agents. A decision is excluded if it has no read-out (a fallback answer after failed parsing) or if a label digit was outside the 10 most likely tokens; a cell with no remaining decision is dropped; counts are reported per model. If the Ollama server fails, the run is restarted from the cache and the restart is reported.

## Fitting procedure

Code path: `analyze_experiments.fit(X, t, SUPPORT)` with `SUPPORT = [0, 1]` (the binary fractional logit used throughout), its default ridge of 0.001 and 200 Newton iterations; no bounds on any parameter. For each model, fit on its 54 k = 1000 cells:

    logit P(C) = λ·Δ + b + βf·f + β11·[wording 11] + β12·[wording 12]

with Δ in units of u, f = +0.5 for Table and -0.5 for Stated, and wording 10 as the baseline. As the absolute model this is λ/1000 per point (the gain at k = 1000 is 1000Δ points) with the same intercept and terms in points. Without refitting, each model predicts every k = 1 and k = 10 cell of the same model, presentation and wording:

- absolute: logit P(C) = (λ·k/1000)·Δ + b + βf·f + β11·[w11] + β12·[w12] (the gain is kΔ points);
- per unit u: logit P(C) = λ·Δ + b + βf·f + β11·[w11] + β12·[w12] (the gain is Δ units of u).

The absolute model's analytic prediction at k = 1 is a nearly flat curve: slope λ/1000 per unit u, level σ(b + βf·f + wording terms) for each presentation and wording; we report its level, averaged over wordings, next to the observed curve.

## Hypotheses and tests

H23 (primary): the per-unit model predicts the k = 1 and k = 10 cells with a lower RMSE than the absolute model. Per model, RMSE of P(C) over its 108 cells (2 k x 9 Δ x 2 presentations x 3 wordings). Paired bootstrap over cells (2,000 draws, the k = 1000 fit kept fixed): one-sided p = (1 + number of draws with RMSE_per unit >= RMSE_absolute)/(2,000 + 1). Holm over the five models. The same over all 540 cells is reported as one extra test.

H24: the slope per unit u at k = 1000 is within a factor of 3 of the slope at k = 1. Fit the per-unit model above separately on the 54 k = 1 cells and on the 54 k = 1000 cells of a model; r = λ(k = 1000)/λ(k = 1). Bootstrap with the k = 1 and k = 1000 cells resampled independently (2,000 draws); a draw with λ(k = 1) <= 0 counts against. p = max(share of draws with r <= 1/3, share with r >= 3), each with the usual +1, Holm over the five models. The 95% percentile CI of r is reported; H24 holds for a model if its Holm p < 0.05, which corresponds to a CI of r inside [1/3, 3] (0.33 to 3). The absolute model predicts r = 1000.

Why the band is wider than Experiment 9's [0.5, 2]: with 54 cells per scale, the 95% CIs of r in Experiment 9 had an upper end 2.2 to 7.2 times their lower end (`results/prereg9/tests.csv`), so even a true ratio of 1 often gives a CI that leaves [0.5, 2], whose ends are only a factor of 4 apart. [1/3, 3] (a factor of 9) is still more than two orders of magnitude away from the absolute model's 1000.

Significance level 0.05 after Holm. Expectation: in Experiment 9 the k = 1000 curves were close to the k = 1 curves for every model (slope ratios 0.82 to 1.25), so we expect the per-unit model to win H23 for every model, most clearly for the two Qwen3 models, whose k = 1 curves are steep while the absolute model predicts a flat one, and r to lie between 1/3 and 3. For the model with the flattest curve (Qwen2.5-Coder-3B, λ 0.21 per unit u at k = 1 in Experiment 9) the absolute model's flat prediction is close to the observed curve, so H23 may not pass for it.

## Exploratory (decided now, labelled exploratory)

Pooled over Experiments 9 and 10, per model: the per-unit model fitted on all k = 1 cells (108: wordings 7 to 12) and on all k = 1000 cells (108), with a dummy for each wording against wording 7, and the slope ratio λ(k = 1000)/λ(k = 1) with a bootstrap 95% CI (cells resampled within each scale, 2,000 draws). No test and no decision rule.

## Analysis script

`scripts/analyze_prereg10.py`, with a self-check in `tests/test_analyze_prereg10.py`, written after this file and before the run, carries out exactly these fits and tests and draws one figure (per model: the k = 1000 fit, which is the per-unit prediction for k = 1, the absolute prediction for k = 1, and the observed k = 1000 and k = 1 points). Anything else is labelled exploratory in `docs/research/results.md`.
