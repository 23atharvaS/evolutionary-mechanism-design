# Pre-registration: Experiment 11

Written on 8 Dec 2026, after Experiments 1 to 10 and before the Experiment 11 run. Its SHA-256, the SHA-256 of the config `configs/readout_prereg11.yaml` and the time are in `results/prereg11/prereg.sha256`. This file is not edited after that; any deviation is reported in `docs/research/results.md` as a deviation.

## Why

Experiments 5 and 8 to 10 found that the models' choices are scale-free: the slope of the choice curve is fixed per unit of the game's incentive u, not per point. All five models came from two families, Llama and Qwen. Experiment 11 repeats the transfer tests of Experiments 9 and 10 on a model from a third family, Gemma 3 4B (Google), which none of the earlier experiments used.

## The model and the smoke test

`gemma3:4b` was pulled once with Ollama 0.34.4. `ollama show gemma3:4b` (saved in `results/readout/models_gemma.txt`): architecture gemma3, 3.9B parameters, quantization Q4_K_M, 3.4 GB; `ollama ps` showed it 100% on the GPU with a context of 4096.

Before this file was written we ran a smoke test of the read-out: wording 1 only (not used in this experiment), k = 1 and 1000, Δ = -1 and +1, Table and Stated, seeds 0 and 1, 64 decisions, with its own cache and output folder outside the repository, so none of its prompts can enter the main run through the cache. Every reply was valid JSON on the first attempt, the label digit and its alternative were among the 10 most likely tokens in all 128 reads (no bound), and the read-out worked under both label mappings. The smoke test also showed a very large label preference: the label bias b was 4.2 to 12.2 logits and the answer at temperature 0 was A1 in 60 of 64 decisions. The debiased read-out removes an additive preference of this size as long as both digits stay in the top 10; if they do not, the decision is excluded (below). No smoke-test number is used in the analysis.

## Design

One-shot PD only, payoffs (R, T, S, P) = (2k, 3k, 0, k) for k = 1, 10, 100 and 1000 (u = k, fine (Δ + 1)k points), the nine Δ levels -1, -0.5, -0.25, -0.1, 0, +0.1, +0.25, +0.5, +1 (units of u), presentations Table and Stated, Gemma 3 4B only, four agents per population, temperature 0, and the debiased read-out (each decision asks both label orders). Wordings 7 to 12 (written for Experiments 9 and 10, never asked of this model), one per seed: seed s uses wording 7 + s (`wordings: 6`, `first_wording: 7`). 4 k x 9 Δ x 2 presentations x 6 wordings = 432 cells, 1,728 decisions, 3,456 requests.

Run command, from the repository root, with the Ollama server started by `scripts/start_ollama.ps1`:

    .venv/Scripts/python.exe -m evomech run configs/readout_prereg11.yaml > results/readout/prereg11.log 2>&1

Seeds 0 to 5; agent i of an episode has the call seed 100·s + i (`experiment.build_agents`). Labels are balanced within each population. Cache `results/readout/cache.sqlite`.

## Measures and exclusions

A cell is k, Δ, presentation and wording; its value is the mean debiased P(C) of its four agents. A decision is excluded if it has no read-out (a fallback answer after failed parsing) or if a label digit was outside the 10 most likely tokens; a cell with no remaining decision is dropped. If more than half of the decisions are excluded, the tests are not run and the experiment is reported as a failure of the read-out for this model. If the Ollama server fails, the run is restarted from the cache and the restart is reported.

## Fitting procedure

Code path as in Experiments 9 and 10: `analyze_experiments.fit(X, t, SUPPORT)` with `SUPPORT = [0, 1]`, ridge 0.001, 200 Newton iterations, no bounds, through `scripts/analyze_prereg10.py` (`X`, `slope_fit`, `ratio_draws`). The model is

    logit P(C) = λ·s·Δ + b + βf·f + Σ_w βw·[wording w]

with f = +0.5 for Table and -0.5 for Stated, a dummy for each of wordings 8 to 12 against wording 7, and s the scale factor of the prediction (s = 1 for the per-unit model).

- H25 (upward, as Experiment 9): fit on the 108 k = 1 cells; predict the 216 k = 100 and 1000 cells, absolute with s = k, per unit u with s = 1.
- H26 (downward, as Experiment 10): fit on the 108 k = 1000 cells; predict the 216 k = 1 and 10 cells, absolute with s = k/1000, per unit u with s = 1.

## Hypotheses and tests

H25: the per-unit model predicts the k = 100 and 1000 cells with a lower RMSE than the absolute model. H26: the per-unit model predicts the k = 1 and 10 cells with a lower RMSE than the absolute model. Both: RMSE of P(C) over the predicted cells, paired bootstrap over those cells (2,000 draws, the fit kept fixed), one-sided p = (1 + draws with RMSE_per unit >= RMSE_absolute)/(2,000 + 1) (`analyze_prereg8.rmse_test`).

H27: the slope per unit u at k = 1000 is within a factor of 3 of the slope at k = 1. The per-unit model fitted separately on the 108 k = 1 and the 108 k = 1000 cells; r = λ(k = 1000)/λ(k = 1); bootstrap with the two sets of cells resampled independently (2,000 draws), a draw with λ(k = 1) <= 0 counting against; p = max(share of draws with r <= 1/3, share with r >= 3), each with the usual +1. H27 holds if its Holm p < 0.05 (a 95% CI of r inside [1/3, 3]). The absolute model predicts r = 1000.

Holm over the three tests H25, H26 and H27 together; significance level 0.05.

Expectation: in Experiments 9 and 10 the per-unit model won in every test that had power, and every slope ratio was between 0.82 and 1.45. If Gemma's curve is flat in Δ (λ near 0), the absolute and per-unit predictions are close in the direction of H26 and the CI of r is wide, so H26 and H27 may not pass even if the choices are scale-free; we report that as a lack of power, not as a failure of the result.

## Exploratory (decided now, labelled exploratory, no decision rule)

- γ: the exponent of k fitted freely on all 432 cells with `analyze_scale.profile` (P(C) = σ(λΔk^γ + b + βf·f), grid -0.5 to 1.5 in steps of 0.1, no wording terms, as in Experiments 5 and 8), with a 95% CI from 500 bootstrap draws over cells (`analyze_scale.boot`).
- The label bias b: the mean over decisions of half the difference of the two C-logits, overall and per k.
- The switch point at k = 1 in units of u, Δ* = -b/λ from `analyze_scale.switch` on the 108 k = 1 cells, with a 95% CI from 2,000 bootstrap draws (draws with λ <= 0 dropped), to see whether the early switch of the other models appears in a third family.

## Analysis script

`scripts/analyze_prereg11.py`, with a self-check in `tests/test_analyze_prereg11.py`, written after this file and before the run, reuses the Experiment 9 and 10 code, carries out these fits and tests, and draws one figure (the k = 1 fit with the absolute prediction at k = 1000, the k = 1000 fit with the absolute prediction at k = 1, and the observed points by k). Anything else is labelled exploratory in `docs/research/results.md`.
