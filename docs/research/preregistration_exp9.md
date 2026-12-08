# Pre-registration: Experiment 9

Written on 8 Dec 2026, after Experiments 1 to 8 and before any Experiment 9 run. Its SHA-256, the SHA-256 of the config `configs/readout_prereg9.yaml` and the time are in `results/prereg9/prereg.sha256`. This file is not edited after that; any deviation is reported in `docs/research/results.md` as a deviation.

## Why

The paper's main result is that the models' choices are scale-free: the precision of a logit quantal response fit is fixed per unit of the game's incentive u, not per point. In Experiment 8 the pre-registered test of frozen predictions (H18) had little power, because the absolute model fitted jointly over all scales had a nearly flat slope. Experiment 9 tests the result the way quantal response is used in practice: estimate the precision at one payoff scale and predict choices at another. At k = 1 the absolute model and the model per unit u are the same fit; they differ only in how they carry it to k = 100 and k = 1000. The absolute model says the slope in Δ grows by the factor k, so at k = 1000 the curve is a near-step at a switch 1000 times closer to 0. The model per unit u says the curve does not change.

## Design

One-shot PD only, payoffs (R, T, S, P) = (2k, 3k, 0, k) for k = 1, 100 and 1000 (so u = k and the fine is (Δ + 1)k points), the nine Δ levels -1, -0.5, -0.25, -0.1, 0, +0.1, +0.25, +0.5, +1 (units of u), presentations Table and Stated, the five models Llama-3.2-3B, Qwen2.5-Coder-3B, Qwen3-4B, Llama-3.1-8B and Qwen3-8B, four agents per population, temperature 0, and the debiased read-out (each decision asks both label orders). Three new wordings, 7, 8 and 9, used only here: the same numbers and information as wording 1, with other sentences and another order of the payoff rows, of the stated lines and of the one-shot sentence. They pass the same tests as wordings 2 to 6 (`tests/test_prompts.py`). 5 models x 3 k x 9 Δ x 2 presentations x 3 wordings = 810 cells, 3,240 decisions.

Run command, from the repository root, with the Ollama server started by `scripts/start_ollama.ps1`:

    .venv/Scripts/python.exe -m evomech run configs/readout_prereg9.yaml > results/readout/prereg9.log 2>&1

Seeds 0, 1 and 2; seed s uses wording 7 + s (`first_wording: 7`), and agent i of an episode has the call seed 100·s + i (`experiment.build_agents`). Labels are balanced within each population. Ollama 0.34.4, cache `results/readout/cache.sqlite`; none of these prompts has been asked before.

## Measures and exclusions

A cell is model, k, Δ, presentation and wording; its value is the mean debiased P(C) of its four agents. A decision is excluded if it has no read-out (a fallback answer after failed parsing) or if a label digit was outside the 10 most likely tokens; a cell with no remaining decision is dropped; counts are reported per model. If the Ollama server fails, the run is restarted from the cache and the restart is reported.

## Fitting procedure

Code path: `analyze_experiments.fit(X, t, SUPPORT)` with `SUPPORT = [0, 1]` (the binary fractional logit used throughout), its default ridge of 0.001 and 200 Newton iterations; no bounds on any parameter. For each model, fit on its 54 k = 1 cells:

    logit P(C) = λ·Δ + b + βf·f + β8·[wording 8] + β9·[wording 9]

with f = +0.5 for Table and -0.5 for Stated and wording 7 as the baseline. At k = 1 the gain from cooperating is Δ points (u = 1), so this one fit is both the absolute model (λ per point, β = b/λ in points) and the model per unit u. Without refitting, each model predicts every k = 100 and k = 1000 cell of the same model, presentation and wording:

- absolute: logit P(C) = λ·k·Δ + b + βf·f + β8·[w8] + β9·[w9] (the gain is kΔ points);
- per unit u: logit P(C) = λ·Δ + b + βf·f + β8·[w8] + β9·[w9] (the gain is Δ units of u).

The absolute model's analytic prediction at k = 1000 is a near-step at Δ* = -(b + βf·f + wording terms)/(1000·λ); we report it next to the observed curve.

## Hypotheses and tests

H21 (primary): the per-unit model predicts the k = 100 and k = 1000 cells with a lower RMSE than the absolute model. Per model, RMSE of P(C) over its 108 cells (2 k x 9 Δ x 2 presentations x 3 wordings). Paired bootstrap over cells (2,000 draws, the k = 1 fit kept fixed): one-sided p = (1 + number of draws with RMSE_per unit >= RMSE_absolute)/(2,000 + 1). Holm over the five models. The same over all 540 cells is reported as one extra test.

H22: the slope per unit u at k = 1000 is within a factor of 2 of the slope at k = 1. Fit the per-unit model above separately on the 54 k = 1 cells and on the 54 k = 1000 cells of a model; r = λ(k = 1000)/λ(k = 1). Bootstrap with the k = 1 and k = 1000 cells resampled independently (2,000 draws); a draw with λ(k = 1) <= 0 counts against. p = max(share of draws with r <= 0.5, share with r >= 2), each with the usual +1, Holm over the five models. The 95% percentile CI of r is reported; H22 holds for a model if its Holm p < 0.05, which corresponds to a CI of r inside [0.5, 2]. The absolute model predicts r = 1000.

Significance level 0.05 after Holm. Expectation from Experiment 5 (PD, wordings 1 to 3, pooled presentations, `results/scale/switch.csv`): r = 1.60 (Llama-3.2-3B), 1.29 (Qwen2.5-Coder-3B), 0.97 (Qwen3-4B), 1.14 (Llama-3.1-8B) and 1.32 (Qwen3-8B), so we expect the per-unit model to win H21 for every model and r to lie between 0.5 and 2. For the models with a flat curve (Qwen2.5-Coder-3B, λ about 0.3 per point at k = 1) the RMSE difference and the CI of r may be too wide to pass.

## Analysis script

`scripts/analyze_prereg9.py`, with a self-check in `tests/test_analyze_prereg9.py`, written after this file and before the run, carries out exactly these fits and tests and draws one figure (per model: the k = 1 fit, the absolute and per-unit predictions at k = 1000, and the observed k = 1 and k = 1000 points). Anything else is labelled exploratory in `docs/research/results.md`.
