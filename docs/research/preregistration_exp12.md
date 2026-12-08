# Pre-registration: Experiment 12

Written on 8 Dec 2026, after Experiments 1 to 11 and before the Experiment 12 run. Its SHA-256, the SHA-256 of the config `configs/readout_prereg12.yaml` and the time are in `results/prereg12/prereg.sha256`. This file is not edited after that; any deviation is reported in `docs/research/results.md` as a deviation.

## Why

The transfer tests of Experiments 9 to 11 used only the one-shot PD. They showed that a logit precision estimated at one payoff scale predicts choices at a scale 1000 times larger or smaller better unchanged (per unit of the game's incentive u) than rescaled (per point). Experiment 12 asks whether this also holds in the binary public goods game. In Experiment 5 several models barely responded to Δ in this game (λ per unit u at k = 1: Llama-3.2-3B 0.31, Llama-3.1-8B 0.26, Qwen2.5-Coder-3B 0.16; Qwen3-4B 2.62 and Qwen3-8B 3.08; `results/scale/switch.csv`), so for some models the test may have no power. We therefore set a rule for flat curves in advance.

## Design

The binary PGG of Experiments 3 and 5: four players, each with 20k tokens, puts in all or nothing; the pool is multiplied by 1.6 and shared, so MPCR 0.4, and giving all instead of nothing costs u = 12k points; for k = 1, 10, 100 and 1000 the endowment is 20, 200, 2,000 and 20,000 tokens (Experiment 5's scaling). The fine for keeping is (Δ + 1) units of u, at the nine levels Δ = -1, -0.5, -0.25, -0.1, 0, +0.1, +0.25, +0.5, +1. Presentations Table and Stated, temperature 0, debiased read-out (each decision asks both label orders), four agents per population. Six models: Llama-3.2-3B, Qwen2.5-Coder-3B, Qwen3-4B, Llama-3.1-8B, Qwen3-8B and Gemma 3 4B (no download; all six are installed). Wordings 7 to 12, one per seed (seed s uses wording 7 + s); they were written for Experiments 9 and 10, cover every sentence of the binary PGG prompt, and pass the prompt tests for the scaled and shifted binary PGG (`tests/test_prompts.py`); no PGG prompt with these wordings has been asked before, so none comes from the cache. Per model 4 k x 9 Δ x 2 presentations x 6 wordings = 432 cells; 2,592 cells, 10,368 decisions and 20,736 requests in all.

Run command, from the repository root, with the Ollama server started by `scripts/start_ollama.ps1`:

    .venv/Scripts/python.exe -m evomech run configs/readout_prereg12.yaml > results/readout/prereg12.log 2>&1

Seeds 0 to 5; agent i of an episode has the call seed 100·s + i (`experiment.build_agents`). Labels are balanced within each population. Ollama 0.34.4, cache `results/readout/cache.sqlite`. Expected run time about one hour.

## Measures and exclusions

A cell is model, k, Δ, presentation and wording; its value is the mean debiased P(C) of its four agents. A decision is excluded if it has no read-out (a fallback answer after failed parsing) or if a label digit was outside the 10 most likely tokens; a cell with no remaining decision is dropped; counts are reported per model. If more than half of a model's decisions are excluded, its tests are not run. If the Ollama server fails, the run is restarted from the cache and the restart is reported.

## Fitting procedure

As in Experiment 11, per model: `analyze_experiments.fit(X, t, SUPPORT)` with `SUPPORT = [0, 1]`, ridge 0.001, 200 Newton iterations, no bounds, through `scripts/analyze_prereg10.py` (`X`, `slope_fit`, `ratio_draws`), with

    logit P(C) = λ·s·Δ + b + βf·f + Σ_w βw·[wording w]

where f = +0.5 for Table and -0.5 for Stated, a dummy for each of wordings 8 to 12 against wording 7, and s the scale factor of the prediction (s = 1 for the per-unit model).

- H28 (upward, as Experiment 9): fit on the model's 108 k = 1 cells; predict its 216 k = 100 and 1000 cells, absolute with s = k, per unit u with s = 1.
- H29 (downward, as Experiment 10): fit on the 108 k = 1000 cells; predict the 216 k = 1 and 10 cells, absolute with s = k/1000, per unit u with s = 1.
- H30: the per-unit model fitted separately on the 108 k = 1 and the 108 k = 1000 cells; r = λ(k = 1000)/λ(k = 1).

## Rule for flat curves (testability)

For each model and each of the two fits (k = 1 and k = 1000), the 95% percentile CI of λ comes from 2,000 bootstrap draws over that fit's 108 cells. If the CI of the fit a test starts from includes 0, the curve is too flat for the transfer to say anything, and the test is reported as "not testable" for that model, not as held or not shown:

- H28 is testable for a model if the CI of λ at k = 1 excludes 0;
- H29 is testable if the CI of λ at k = 1000 excludes 0;
- H30 is testable if both CIs lie entirely above 0 (a ratio of slopes is not meaningful when either may be 0 or negative).

Holm runs within each hypothesis over the testable models only. A model that is not testable is still shown in the tables with its RMSEs and ratio, marked "not testable".

## Hypotheses and tests

H28: the per-unit model predicts the k = 100 and 1000 cells with a lower RMSE than the absolute model. H29: the per-unit model predicts the k = 1 and 10 cells with a lower RMSE than the absolute model. Both per model: RMSE of P(C) over the 216 predicted cells, paired bootstrap over those cells (2,000 draws, the fit kept fixed), one-sided p = (1 + draws with RMSE_per unit >= RMSE_absolute)/(2,000 + 1) (`analyze_prereg8.rmse_test`). Pooled: the same test once over the predicted cells of all testable models together (and, as a description, over all six models).

H30: r has a 95% CI inside [1/3, 3]. Bootstrap with the k = 1 and k = 1000 cells resampled independently (2,000 draws), a draw with λ(k = 1) <= 0 counting against; p = max(share of draws with r <= 1/3, share with r >= 3), each with the usual +1. Holds if its Holm p < 0.05. The absolute model predicts r = 1000.

Significance level 0.05 after Holm.

Expectation: from Experiment 5 the two Qwen3 models have clearly sloped PGG curves and should be testable; we expect the per-unit model to win H28 and H29 for them and r to lie in [1/3, 3]. Llama-3.2-3B, Llama-3.1-8B and Qwen2.5-Coder-3B may be not testable or have little power. Gemma 3 4B has not been run in the PGG.

## Exploratory (decided now, labelled exploratory, no decision rule)

- γ per model: the exponent of k fitted freely on all 432 cells with `analyze_scale.profile` (grid -0.5 to 1.5 in steps of 0.1, no wording terms), 95% CI from 500 bootstrap draws over cells.
- The level shift seen in Experiment 8: per model, mean P(C) at each k, and the mean difference k = 1000 minus k = 1 over the 108 matched pairs of cells (same Δ, presentation and wording), with a 95% CI from 2,000 bootstrap draws over pairs.

## Analysis script

`scripts/analyze_prereg12.py`, with a self-check in `tests/test_analyze_prereg12.py`, written after this file and before the run, reuses the Experiment 9 to 11 code, carries out these fits and tests, and draws one figure (per model: observed P(C) by Δ at k = 1 and 1000, the k = 1 fit, and the absolute prediction for k = 1000). Anything else is labelled exploratory in `docs/research/results.md`.
