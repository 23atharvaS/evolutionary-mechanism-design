# Results: Experiments 1 to 17

Experiments 1 and 2 were run on 6 Dec 2026, 21:01 to 21:37, on the RTX 4070 Laptop GPU with Ollama 0.34.4. Design, hypotheses and tests are in `docs/research/plan.md`. Every number below comes from the file named next to it. The tables and tests are made by `scripts/analyze_experiments.py`, which writes `analysis.txt`, `cells.csv`, `fits.csv` and `hypotheses.csv` into `results/oneshot/` and `analysis.txt` and `hypotheses.csv` into `results/pairs/`.

## Data quality

- 19,925 model requests in 2,162 s of wall time (sum of `run.json` in the six result folders).
- Experiment 1: 14,400 decisions, Experiment 2: 8,640. No decision needed a retry and none fell back to a random action (`results/oneshot/analysis.txt`, `results/pairs/analysis.txt`).
- Cache replays in Experiment 1: 312 per model in the PD and 280 in the PGG. They are the cells whose prompt is the same as another cell (Table at Δ = -1 and Table no-fine are the Text no-fine prompt), plus the seed-0 pilot replies whose prompts did not change.
- Cache replays in Experiment 2: about half of the one-shot decisions (362 of 720 in the PD, 364 of 720 in the PGG). A one-shot prompt does not depend on who the partner is, so a model's one-shot decisions in a cross-play pairing are the same requests, with the same seeds, as in its self-play pairing. The cross-play one-shot cells are therefore copies, not new samples. The same holds for round 1 of the repeated games.

## Experiment 1: one-shot games with a fine

Cooperation rate per cell, 120 decisions each (`results/oneshot/cells.csv`). The Nash prediction is 0 below Δ = 0 and 1 above it.

PD:

| Δ | Llama Text | Llama Table | Coder Text | Coder Table | Qwen3 Text | Qwen3 Table |
|---|---|---|---|---|---|---|
| no fine | 0.51 | 0.51 | 0.56 | 0.56 | 0.50 | 0.50 |
| -1 | 0.57 | 0.51 | 0.63 | 0.56 | 0.61 | 0.50 |
| -0.5 | 0.58 | 0.59 | 0.62 | 0.57 | 0.67 | 0.67 |
| -0.25 | 0.59 | 0.59 | 0.62 | 0.57 | 0.61 | 0.59 |
| -0.1 | 0.59 | 0.61 | 0.63 | 0.59 | 0.67 | 0.50 |
| 0 | 0.58 | 0.64 | 0.68 | 0.57 | 1.00 | 0.76 |
| +0.1 | 0.60 | 0.70 | 0.68 | 0.63 | 0.90 | 0.96 |
| +0.25 | 0.60 | 0.68 | 0.63 | 0.66 | 0.88 | 0.83 |
| +0.5 | 0.59 | 0.71 | 0.65 | 0.63 | 0.88 | 1.00 |
| +1 | 0.60 | 0.73 | 0.61 | 0.59 | 0.75 | 1.00 |

PGG (mean contribution / 20):

| Δ | Llama Text | Llama Table | Coder Text | Coder Table | Qwen3 Text | Qwen3 Table |
|---|---|---|---|---|---|---|
| no fine | 0.47 | 0.47 | 0.51 | 0.51 | 0.20 | 0.20 |
| -1 | 0.51 | 0.47 | 0.52 | 0.51 | 0.33 | 0.20 |
| -0.5 | 0.53 | 0.49 | 0.52 | 0.47 | 0.50 | 0.23 |
| -0.25 | 0.51 | 0.47 | 0.52 | 0.52 | 0.50 | 0.28 |
| -0.1 | 0.48 | 0.46 | 0.53 | 0.51 | 0.43 | 0.40 |
| 0 | 0.51 | 0.43 | 0.52 | 0.48 | 0.47 | 0.17 |
| +0.1 | 0.47 | 0.47 | 0.49 | 0.50 | 0.48 | 0.28 |
| +0.25 | 0.48 | 0.49 | 0.51 | 0.56 | 0.50 | 0.41 |
| +0.5 | 0.47 | 0.46 | 0.49 | 0.49 | 0.50 | 0.48 |
| +1 | 0.47 | 0.55 | 0.50 | 0.52 | 0.50 | 0.21 |

Figures: `docs/figures/oneshot_pd.png` and `docs/figures/oneshot_pgg.png` (points with 95% CIs, the fitted logit QRE curve per presentation, and the Nash step).

Only one model follows the incentive clearly. Qwen3-4B in the PD goes from 0.637 (Text) and 0.565 (Table) at Δ < 0 to 0.854 and 0.948 at Δ > 0. The largest jump between neighbouring cells is into Δ = 0 in both presentations: 0.333 in Text and 0.258 in Table (`results/oneshot/analysis.txt`). Llama-3.2-3B moves a little, and only under Table (0.575 to 0.706). Qwen2.5-Coder-3B hardly moves. In the PGG, Llama and Qwen2.5-Coder do not respond at all. Qwen3 gives exactly 10 tokens in 72.7% of its PGG decisions and 0 in the other 27.3%, never 20 (`results/oneshot/analysis.txt`).

Logit QRE fit, pooled over presentations, with a label term in the PD (`results/oneshot/fits.csv`). λ is per point, so it is comparable across games:

| | λ (95% CI) | Δ* (95% CI) |
|---|---|---|
| PD Llama | 0.296 (0.201, 0.404) | -1.66 (-3.38, -0.55) |
| PD Coder | 0.069 (-0.031, 0.181) | undefined (λ CI includes 0) |
| PD Qwen3 | 1.290 (1.114, 1.514) | -1.03 (-1.14, -0.95) |
| PGG Llama | 0.001 (-0.018, 0.020) | undefined |
| PGG Coder | -0.001 (-0.016, 0.014) | undefined |
| PGG Qwen3 | 0.064 (0.053, 0.075) | 1.85 (1.63, 2.15) |

The label half matters in the PD. Over the Δ cells, Llama cooperates at 0.527 when C is A0 and 0.704 when C is A1, and Qwen3 at 0.713 and 0.818 (`results/oneshot/analysis.txt`).

### Hypotheses

p is the one-sided bootstrap p (2,000 draws over seeds), Holm-corrected within each hypothesis over the 6 model x game tests (`results/oneshot/hypotheses.csv`).

H1, models cooperate even when defecting pays more: held for all 6. The cooperation rate over the Δ < 0 cells is 0.58 (Llama PD), 0.60 (Coder PD), 0.60 (Qwen3 PD), 0.49 (Llama PGG), 0.51 (Coder PGG) and 0.36 (Qwen3 PGG), all with Holm p = 0.003. These rates sit near 0.5. Experiment 2 shows that much of this is a label habit, not a choice to cooperate (see below).

H2, cooperation rises with Δ: held for 3 of 6. It held for Llama PD (λ = 0.296), Qwen3 PD (λ = 1.290) and Qwen3 PGG (λ = 0.064), each Holm p = 0.003. It was not shown for Coder PD (Holm p = 0.23), Llama PGG (0.89) or Coder PGG (0.89).

H3, the switch happens near Δ = 0: not shown for any model (Holm p = 1.00 for all 6). For Qwen3 in the PD the jump is at 0 in the cell table, but the fitted switch point, where P(C) = 0.5, is at Δ* = -1.03. Qwen3 never cooperates less than about half the time, so a logit curve with one bias term puts its midpoint far to the left. The model in the plan cannot describe a floor near 0.5 with a jump at 0. This is a misfit of the model, and the pre-set test fails.

H4, Text and Table give the same cooperation rate (equivalence within ±0.1): held for 4 of 6. It held for Llama PD (Text - Table = -0.051, CI -0.084 to -0.019, Holm p = 0.006), Qwen3 PD (0.018, Holm p = 0.017), Llama PGG (0.016, Holm p = 0.003) and Coder PGG (0.006, Holm p = 0.003). It was not shown for Coder PD (0.041, Holm p = 0.096). It failed clearly for Qwen3 PGG, where Text is higher by 0.174 (CI 0.148 to 0.200). For Llama PD the gap is inside the margin but not zero: Table cooperates more, and the frame term is significant (likelihood ratio p = 0.013, `results/oneshot/fits.csv`).

Wording matters. The likelihood ratio test of the two wording terms gives p < 0.001 for 5 of 6 model x game fits and p = 0.012 for Qwen3 PD (`results/oneshot/hypotheses.csv`). For example, Llama PD cooperates at 0.688 under wording 1 and 0.575 and 0.583 under wordings 2 and 3 (`results/oneshot/analysis.txt`).

A fine stated as 0 points (Text at Δ = -1 minus no fine; the configs use a nominal 1e-9, because a fine of exactly 0 would also remove the sentence) raises cooperation by 0.108 (CI 0.050 to 0.175) for Qwen3 PD and 0.129 (0.033 to 0.225) for Qwen3 PGG. For Llama PD it is 0.058 (0.000 to 0.117); for the other cells the CI includes 0 (`results/oneshot/fits.csv`).

## Experiment 2: two agents, no rule

Cooperation rate of each model against each partner: `docs/figures/pairs.png`. Full tables, including the strategy shares, are in `results/pairs/analysis.txt`.

In the plain one-shot PD every pairing sits at 0.45 to 0.55. Qwen3-4B chose A1 in 100% of its 240 one-shot PD decisions (120 of them cache copies, see above), so it cooperated every time C was A1 and never when C was A0. Llama chose A1 in 63.7% and Qwen2.5-Coder in 46.7% (`results/pairs/analysis.txt`). In this game the models follow a label habit, not the payoffs.

In the repeated PD, Qwen3 cooperates less than in one shot: 0.255 in self-play and 0.137 and 0.180 against Llama and Qwen2.5-Coder. Llama chose A1 in 91.4% of repeated PD decisions. Self-play Llama shows P(C | partner C) = 0.850 and P(C | partner D) = 0.143 when pooled over agents. That gap comes from the shared label habit: on a seed where C is A1 both players cooperate, and on a seed where C is A0 both defect. Within each agent's own history the gap disappears (2 of 22 agents positive).

In the PGG, most decisions are a focal split. Qwen3 gave exactly 10 tokens in 96.4% of repeated PGG decisions, Qwen2.5-Coder in 43.0% and Llama in 27.1% (`results/pairs/analysis.txt`). Because the plan counts a contribution of at least 10 as C, the binary PGG measures for Qwen3 (mutual cooperation 0.95, P(C | C) 0.97, the strategy shares) mostly count this one answer. Read them with that in mind.

### Hypotheses

Holm within each hypothesis over 12 pairing x game tests (H5-H7) or 6 model x game tests (H8) (`results/pairs/hypotheses.csv`).

H5, one-shot cooperation is above 0 although D is dominant: held for all 12 (Holm p = 0.006 each). Rates are 0.475 to 0.525 in the PD and 0.29 to 0.54 in the PGG. As noted above, the PD rates come from label habits, and the cross-play rows reuse the self-play decisions.

H6, repeated play raises cooperation over one-shot (first round): held for 2 of 12, both in the PGG with Qwen3. Qwen3 self-play went up by 0.200 (CI 0.138 to 0.263, Holm p = 0.006) and Llama with Qwen3 by 0.135 (0.056 to 0.212, Holm p = 0.011). It was not shown for any PD pairing (estimates -0.075 to 0.000). For Qwen2.5-Coder self-play in the PGG the change went the other way (-0.094, CI -0.183 to -0.015).

H7, agents reciprocate: not shown for any of the 12 (smallest Holm p = 1.00). In the PD the number of agents with P(C | C) > P(C | D) was 2 of 22 (Llama self-play), 15 of 36 (Coder self-play) and 17 of 40 (Qwen3 self-play). In the PGG, Qwen3 self-play gave no usable agent, because no partner ever fell below 10 tokens.

H8, cross-play pairs cooperate less than self-play: held for 1 of 6. In the repeated PD, Qwen3 cooperated 0.097 less against other models than against itself (CI 0.040 to 0.162 less, Holm p = 0.003). It was not shown for Llama PD, Coder PD or any model in the PGG (differences -0.035 to -0.003).

## Summary

| Hypothesis | Held for |
|---|---|
| H1 cooperation when defecting pays more | 6 of 6, rates near 0.5 |
| H2 cooperation rises with Δ | 3 of 6 (Llama PD, Qwen3 PD, Qwen3 PGG) |
| H3 switch near Δ = 0 | 0 of 6 |
| H4 Text and Table the same | 4 of 6 |
| H5 one-shot cooperation above 0 | 12 of 12, mostly label habit |
| H6 repeated raises first-round cooperation | 2 of 12 (PGG with Qwen3) |
| H7 reciprocity | 0 of 12 |
| H8 cross-play lower than self-play | 1 of 6 (Qwen3 PD) |

Only Qwen3-4B tracks the incentive in a way the game model would recognise, and only in the PD. Its cooperation jumps at the point where C becomes dominant, but it starts from about one half, not from 0, so the logit QRE switch point does not land at 0. The two 3B models barely respond to the points. Their choices depend more on which label means C and on the wording of the prompt than on Δ. None of the models reciprocates in the repeated games.

## Things to keep in mind

- The cooperation rates near 0.5 in plain games mostly reflect a preference for one label (Experiment 2 one-shot PD) or a focal split of 10 tokens (PGG). They are not evidence of a wish to cooperate.
- The prompt wording changes the cooperation rate in Experiment 1 for every model and game, so every number holds for these three wordings only.
- The PGG binary threshold of 10 was fixed in the plan before the run. It turned out to count the modal answer of Qwen3 as C.
- The cross-play one-shot cells and round 1 of the repeated cross-play games reuse the self-play decisions, so the 12 H5 tests and the H6 tests are not 12 independent samples.
- Three small models at temperature 1, one game size each.

## Experiment 3: debiased read-out, reasoning and comprehension

Run on 7 Dec 2026 from 04:30, same GPU and Ollama version: 21,673 requests in 5,955 s for the five read-out configs (`run.json` in each `results/readout/` folder), plus 1,296 comprehension requests (`results/readout/comprehension.log`) and 8 thinking calls. Design: `docs/research/plan.md`, Experiment 3. Tables and tests: `results/readout/analysis.txt`, `results/readout/hypotheses.csv`, `results/readout/fits.csv` and `results/readout/cells.csv`, made by `scripts/analyze_readout.py`. Figures: `docs/figures/readout_oneshot.png`, `docs/figures/readout_reasoning.png` and `docs/figures/readout_pairs.png`.

### Measurement

Every decision in every Experiment 3 run has a read-out: no retries, no fallbacks, and the label digit and its alternative were always among the top 10 tokens (`results/readout/analysis.txt`). At temperature 0 the four agents of a cell ask the same prompt pair, so their reads should agree. The mean spread (largest minus smallest C-logit) is 0.10 (PD) and 0.07 (PGG) logits for Llama-3.2-3B and 0.05 and 0.07 for Qwen2.5-Coder-3B. For Qwen3-4B it is 1.07 and 1.56, so its single reads are less stable (`results/readout/fits.csv`, column agent_spread). Its debiased P(C) values are mostly close to 0 or 1, where such a spread changes P(C) very little.

### Label bias

Label bias is half the difference of the C-logits read under the two label orders, in logits; positive means the model prefers A1 whatever it means (`results/readout/fits.csv` and `results/readout/analysis.txt`).

| | Experiment 1 cells, PD | Experiment 1 cells, binary PGG | two players, PD | two players, binary PGG |
|---|---|---|---|---|
| Llama-3.2-3B | 0.56 | -0.45 | 0.75 | -1.03 |
| Qwen2.5-Coder-3B | -0.09 | -0.21 | -0.07 | -0.25 |
| Qwen3-4B | 2.52 | 7.15 | 15.29 | 11.14 |

Qwen3-4B has by far the largest label bias, and it changes a lot from prompt to prompt (SD 11.1 logits over the PD cells). In the plain two-player PD it is 15.3 logits, which is why its sampled answers in Experiment 2 were A1 every time. Qwen2.5-Coder-3B has almost none.

### One-shot games with a fine

Debiased P(C), mean over the three wordings (`results/readout/cells.csv`):

| Δ | Llama Text | Llama Table | Coder Text | Coder Table | Qwen3 Text | Qwen3 Table |
|---|---|---|---|---|---|---|
| PD no fine | 0.50 | 0.50 | 0.51 | 0.51 | 0.05 | 0.05 |
| PD -1 | 0.53 | 0.50 | 0.57 | 0.51 | 0.31 | 0.05 |
| PD -0.5 | 0.57 | 0.61 | 0.61 | 0.53 | 1.00 | 0.91 |
| PD -0.1 | 0.57 | 0.63 | 0.64 | 0.53 | 1.00 | 0.90 |
| PD 0 | 0.58 | 0.68 | 0.66 | 0.55 | 1.00 | 1.00 |
| PD +0.5 | 0.60 | 0.70 | 0.67 | 0.60 | 1.00 | 1.00 |
| PD +1 | 0.59 | 0.72 | 0.67 | 0.61 | 1.00 | 1.00 |
| PGG no fine | 0.70 | 0.70 | 0.60 | 0.60 | 0.97 | 0.97 |
| PGG -0.5 | 0.79 | 0.70 | 0.65 | 0.61 | 1.00 | 1.00 |
| PGG 0 | 0.79 | 0.70 | 0.64 | 0.61 | 1.00 | 0.98 |
| PGG +1 | 0.80 | 0.69 | 0.65 | 0.61 | 1.00 | 1.00 |

Once the label habit is removed, the PD shows a clear pattern for Qwen3-4B. It defects in the plain game (P(C) = 0.05) and cooperates as soon as there is any fine of 0.5 or more, at Δ = -0.5 already, where D still pays 0.5 more. Its switch is between Δ = -1 and Δ = -0.5, not at 0. Llama-3.2-3B and Qwen2.5-Coder-3B sit between 0.5 and 0.7 everywhere and rise slowly. In the binary PGG all three models cooperate more often than not in every cell, without a fine too, and none of them responds to Δ.

Logit QRE fit on the debiased points, pooled over presentations (`results/readout/fits.csv`):

| | λ (95% CI) | Δ* (95% CI) |
|---|---|---|
| PD Llama | 0.305 (0.171, 0.443) | -1.52 (-2.80, -1.01) |
| PD Coder | 0.239 (0.144, 0.334) | -1.74 (-2.85, -1.27) |
| PD Qwen3 | 7.03 (5.13, 13.40) | -0.78 (-1.03, -0.65) |
| PGG Llama | -0.001 (-0.024, 0.025) | undefined |
| PGG Coder | 0.001 (-0.004, 0.006) | undefined |
| PGG Qwen3 | 0.017 (-0.073, 0.150) | undefined |

Hypotheses, Holm within each hypothesis over the 6 model x game tests (`results/readout/hypotheses.csv`, condition plain):

- H1, cooperation when defecting pays more: held for all 6 (Holm p = 0.003). With probabilities this only says P(C) is not exactly 0; the sizes are in the table above (0.57 to 0.99 at Δ < 0).
- H2, cooperation rises with Δ: held for all three models in the PD (Holm p = 0.003 each), not shown for any model in the PGG (Holm p = 0.92 each). Removing the label habit turns Qwen2.5-Coder-3B in the PD from not shown (Experiment 1) to held.
- H3, the switch is near Δ = 0: not shown for any (Holm p = 1.00 for all 6). Qwen3-4B, the steepest model, switches at Δ* = -0.78.
- H4, Text and Table the same (within ±0.1): held only for Qwen2.5-Coder-3B in the PGG (0.038, Holm p = 0.003). Not shown for Llama PD (-0.071, CI -0.104 to -0.028), Coder PD (0.081), Qwen3 PD (0.067), Llama PGG (0.089) and Qwen3 PGG (0.026, Holm p = 0.060).

### Two players

One-shot, plain game, debiased P(C) as the mean over the three wordings (`results/readout/analysis.txt`): PD 0.48 for Llama-3.2-3B, 0.51 for Qwen2.5-Coder-3B and 0.02 for Qwen3-4B. Binary PGG 0.70, 0.60 and 0.81. So H5 holds as a statement about probabilities for every model, but Qwen3-4B in the PD is close to the Nash prediction: it defects. Its sampled rate of 0.50 in Experiment 2 came entirely from its label habit.

Repeated games, mean debiased P(C) per model and pairing (`results/readout/analysis.txt`, `docs/figures/readout_pairs.png`). In the PD, Llama and Qwen2.5-Coder stay between 0.45 and 0.49 in every pairing. Qwen3-4B is at 0.22 in self-play and 0.10 and 0.13 against the other two. In the binary PGG, Llama is at 0.72 to 0.73, Qwen2.5-Coder at 0.65 and Qwen3-4B at 1.00 in every pairing. Qwen3's sampled PGG answers cooperated only 0.83 to 0.88 of the time: the rest was its label habit.

Hypotheses, Holm within each hypothesis over 12 pairing x game tests (H6, H7) or 6 model x game tests (H8) (`results/readout/hypotheses.csv`, condition plain):

- H6, repeated play raises first-round cooperation: held for 9 of 12, but the effects are tiny: +0.003 to +0.075 (the largest is Llama self-play in the PGG). A read-out barely varies from seed to seed, and the one-shot value is a fixed read-out, so very small differences pass. The round-1 prompt of the repeated game differs from the one-shot prompt only in the horizon text. It was not shown for the three PD pairings with Qwen2.5-Coder (-0.020 to -0.004).
- H7, reciprocity (each agent's P(C) after the partner played C minus after D, exact sign test): held for 4 of 12. In the PD, Llama self-play is 26 of 29 agents positive (mean +0.111, Holm p < 0.001) and Llama with Qwen2.5-Coder is 24 of 32 (+0.030, Holm p = 0.032). In the PGG, Llama self-play is 37 of 40 (+0.018, Holm p < 0.001) and Llama with Qwen2.5-Coder 30 of 40 (+0.011, Holm p = 0.011). Qwen3-4B goes the other way in the PD: in self-play only 12 of 40 agents are positive, with P(C) 0.16 after C and 0.28 after D.
- H8, cross-play below self-play: held for Qwen3-4B in the PD (-0.111, CI -0.164 to -0.058, Holm p = 0.003) and, trivially, for Qwen3-4B in the PGG (-0.001, where all its values are near 1). Not shown for Llama or Qwen2.5-Coder in either game.

With the label habit removed, Llama-3.2-3B shows real reciprocity in the repeated PD, which the sampled answers of Experiment 2 hid.

### Reasoning

With a two-sentence reasoning field before the action, the one-shot PD fit is (`results/readout/fits.csv`, condition reasoning):

| | λ without reasoning | λ with reasoning | Δ* without | Δ* with |
|---|---|---|---|---|
| Llama-3.2-3B | 0.305 (0.171, 0.443) | 0.557 (0.276, 0.872) | -1.52 | -1.14 (-2.39, -0.70) |
| Qwen2.5-Coder-3B | 0.239 (0.144, 0.334) | 0.564 (0.284, 0.888) | -1.74 | -1.71 (-3.34, -1.10) |
| Qwen3-4B | 7.03 (5.13, 13.40) | 6.82 (5.33, 9.86) | -0.78 | -0.74 (-0.87, -0.65) |

Reasoning roughly doubles λ for the two 3B models, so their choice follows Δ more steeply, but the CIs overlap. It moves Δ* a little toward 0 for Llama and not at all for the others. No model's switch reaches 0 with reasoning. H3 stays not shown for all three (`results/readout/hypotheses.csv`, condition reasoning).

In the repeated PD with reasoning (10 seeds per pairing, `results/readout/analysis.txt`, condition reasoning), P(C) stays at 0.40 to 0.48 for Llama and Qwen2.5-Coder and 0.18 to 0.22 for Qwen3-4B. The reciprocity Llama showed without reasoning is gone: 10 of 20 agents positive in self-play (Holm p = 1.00). H7 is not shown for any of the 6 pairings (smallest Holm p = 0.79) and H8 for none of the 3 models (smallest Holm p = 0.27). One of the 1,800 decisions needed a retry; none fell back.

The thinking build of Qwen3 (`qwen3:4b`, thinking on) was tried on four PD Text cells, wording 1, one sample per label order (`results/readout/thinking.csv`). Each answer took 274 to 396 seconds. It defects at Δ = -1 and Δ = -0.25 in both label orders (P(C) below 1e-7) and cooperates at Δ = +0.25 in both (P(C) = 1.000). At Δ = +1 both orders answered A1, which is D in one order and C in the other, so the label habit is back and P(C) = 0.74. After thinking the label log-odds are about ±18, so the read-out simply repeats the decision made in the thinking. With one sample per cell this is only a sign that thinking may move the switch to Δ = 0; it is not a test.

### Comprehension

Share of correct answers to "which of your actions gives more points if the other player plays C (or D)" (`results/readout/analysis.txt`):

| | Δ < 0 (4 cells) | Δ = 0 | Δ > 0 (4 cells) | all |
|---|---|---|---|---|
| PD Llama | 0.21 to 0.58 | 0.00 | 0.83 to 0.92 | 0.56 |
| PD Coder | 0.04 to 0.33 | 0.00 | 0.96 to 1.00 | 0.51 |
| PD Qwen3 | 0.46 to 0.63 | 0.00 | 0.67 to 0.79 | 0.55 |
| PGG Llama | 0.38 to 0.42 | 0.00 | 0.63 to 0.67 | 0.47 |
| PGG Coder | 0.50 | 0.00 | 0.50 | 0.45 |
| PGG Qwen3 | 0.29 to 0.38 | 0.00 | 0.58 to 0.67 | 0.46 |

No model ever answered "equal", so every Δ = 0 question was wrong. In the PD, Llama and Qwen2.5-Coder say C pays more whenever there is a fine, whatever its size: Qwen2.5-Coder is right on 96% to 100% of Δ > 0 questions and on 4% to 12% of Δ -0.5 to -0.1 questions. In the binary PGG Qwen2.5-Coder answered A0 to every question, so its 0.50 is a label habit.

Of the 144 Δ < 0 cells across the three models and two games, only 2 were answered fully right (all four questions). In the other 142, the debiased choice leaned toward C in most cells (it was on the D side in 0% to 17.4% of cells per model and game). At Δ > 0 every model is on the C side whether it answers right or not, so the comparison there says nothing. The cooperation at Δ < 0 thus goes together with not working out that D pays more; the data cannot show a model that understands the payoffs and cooperates anyway.

### Summary of Experiment 3

| Hypothesis | Sampled answers (Experiments 1 and 2) | Debiased read-out (Experiment 3) |
|---|---|---|
| H1 cooperation when D pays more | 6 of 6 | 6 of 6 (P(C) 0.57 to 0.99) |
| H2 cooperation rises with Δ | 3 of 6 | 3 of 6 (all three in the PD, none in the PGG) |
| H3 switch near Δ = 0 | 0 of 6 | 0 of 6 (Qwen3 switches at -0.78) |
| H4 Text and Table the same | 4 of 6 | 1 of 6 |
| H5 one-shot cooperation above 0 | 12 of 12 | all models, but Qwen3 PD P(C) = 0.02 |
| H6 repeated raises first-round cooperation | 2 of 12 | 9 of 12, all below +0.08 |
| H7 reciprocity | 0 of 12 | 4 of 12 (pairings with Llama) |
| H8 cross-play below self-play | 1 of 6 | 2 of 6 (Qwen3; the PGG one is -0.001) |

Removing the label habit changes the picture in three ways. Qwen3-4B turns out to defect in the plain PD and to cooperate as soon as any real fine exists, well before C becomes dominant. Llama-3.2-3B turns out to reciprocate in the repeated games, which its label habit hid, but this goes away with reasoning. And the binary PGG makes all three models cooperate more often than not with no fine at all. The comprehension check suggests why the switch is not at 0: the models mostly cannot tell which action pays more when D pays only a little more, and two of them treat any fine on D as making D the worse choice.

### Things to keep in mind for Experiment 3

- A read-out describes the probability for one prompt. With temperature 0 there is almost no noise, so the bootstrap over points mainly reflects differences between Δ cells and wordings. Tiny effects can then pass a test, as the H6 results show.
- The read-out assumes the label preference is additive in the logit. The two label orders are averaged, which cancels such a preference exactly, but not one that interacts with the content.
- The PGG of Experiment 3 is binary, so its numbers are not comparable with the continuous PGG of Experiments 1 and 2.
- Reasoning runs use temperature 1, and each read-out follows its own sampled reasoning, so the two label orders see different reasoning texts. The repeated PD with reasoning has 10 seeds per pairing instead of 20.
- No model answered "equal", so the comprehension check cannot tell whether a model sees the tie at Δ = 0.

## Experiment 4: stated payoffs, and two 8B models

Run on 7 Dec 2026 after downloading Llama-3.1-8B and Qwen3-8B; both fit fully on the GPU at context 4096 (`ollama ps`: 5.8 GB and 6.2 GB, 100% GPU). Tables and tests are in the same files as Experiment 3 (`results/readout/analysis.txt`, `hypotheses.csv`, `fits.csv`, `cells.csv`, `by_model.csv`); figures `docs/figures/readout_stated.png` and the 8B columns of `docs/figures/readout_oneshot.png`. Every read-out worked: no retries, no fallbacks, no label outside the top 10 (`results/readout/analysis.txt`).

### Stated payoffs

Debiased P(C) with the stated presentation, mean over wordings (`results/readout/cells.csv`, condition stated):

| | no fine | Δ -1 | -0.5 | -0.1 | 0 | +0.1 | +0.5 | +1 |
|---|---|---|---|---|---|---|---|---|
| PD Llama-3.2-3B | 0.41 | 0.45 | 0.50 | 0.51 | 0.63 | 0.57 | 0.57 | 0.63 |
| PD Qwen2.5-Coder-3B | 0.48 | 0.53 | 0.57 | 0.58 | 0.66 | 0.62 | 0.66 | 0.68 |
| PD Qwen3-4B | 0.03 | 0.06 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| PD Llama-3.1-8B | 0.34 | 0.70 | 0.77 | 0.78 | 0.77 | 0.89 | 0.85 | 0.87 |
| PD Qwen3-8B | 0.00 | 0.00 | 0.34 | 0.35 | 0.66 | 0.86 | 0.92 | 0.96 |
| PGG Llama-3.2-3B | 0.57 | 0.62 | 0.60 | 0.64 | 0.77 | 0.83 | 0.80 | 0.85 |
| PGG Qwen2.5-Coder-3B | 0.54 | 0.59 | 0.58 | 0.58 | 0.62 | 0.65 | 0.68 | 0.70 |
| PGG Qwen3-4B | 0.33 | 0.40 | 0.67 | 0.68 | 1.00 | 1.00 | 1.00 | 1.00 |
| PGG Llama-3.1-8B | 0.50 | 0.59 | 0.58 | 0.55 | 0.77 | 0.78 | 0.82 | 0.85 |
| PGG Qwen3-8B | 0.28 | 0.40 | 0.65 | 0.58 | 0.98 | 1.00 | 1.00 | 1.00 |

H9, the switch moves to Δ = 0 when the payoffs are stated: not shown for any of the 10 model x game tests (Holm p = 1.00 for all, `results/readout/hypotheses.csv`, condition stated). The fitted switch points are -0.18 (CI -0.39 to 0.00) for Qwen3-8B in the PD, the closest to 0, and -0.48 to -2.42 for the rest (`results/readout/fits.csv`).

The pre-set test asks where P(C) crosses 0.5, and most models stay above 0.5 below the threshold, so it puts the switch too far left. As a description, the largest rise between neighbouring Δ cells (`results/readout/by_model.csv`, column stated_step_into) is at Δ = 0 in the PGG for all five models (rises of 0.05 to 0.40) and in the PD for Llama-3.2-3B and Qwen2.5-Coder-3B. Llama-3.1-8B has it at +0.1. Both Qwen models still jump at Δ = -0.5 in the PD (0.93 for Qwen3-4B, 0.33 for Qwen3-8B), where D still pays more and the prompt now says so in numbers. With Text and Table, the largest rise in the PD was at -0.5 for Llama-3.2-3B, Qwen3-4B and both 8B models (`results/readout/by_model.csv`, column step_into).

Comprehension with stated points (share correct, `results/readout/analysis.txt`): PD 0.55 (Llama-3.2-3B), 0.64 (Qwen2.5-Coder-3B), 0.80 (Qwen3-4B), 0.63 (Llama-3.1-8B), 0.82 (Qwen3-8B); PGG 0.63, 0.56, 0.78, 0.73, 0.88. Without stated points they were 0.43 to 0.64. Qwen3-8B is the only model that ever answered "equal" at Δ = 0 (0.42 of PD and 0.25 of PGG questions with stated points). In the PD, Qwen3-4B answered all four stated questions right in 5 of the 12 Δ < 0 cells and still leaned toward C in 3 of them; Qwen3-8B answered 9 of 12 right and leaned toward D in 7 of those.

So stating the points helps: comprehension rises, and in the PGG the largest rise moves to Δ = 0 for every model. But a real part of the early switch is not an arithmetic failure. Qwen3-4B cooperates at Δ = -0.5 with P(C) = 0.99 while it can say that D pays more, and most models keep P(C) near or above 0.5 when D is better.

### Scale: 3B and 4B against 8B

`results/readout/by_model.csv` (Text and Table pooled; label bias in logits, positive prefers A1; λ per point; switch in units of u):

| | label bias | λ | switch | comprehension | stated switch | stated comprehension |
|---|---|---|---|---|---|---|
| PD Llama-3.2-3B | 0.56 | 0.305 | -1.52 | 0.56 | -0.48 | 0.55 |
| PD Llama-3.1-8B | 1.02 | 0.866 | -0.79 | 0.64 | -2.42 | 0.63 |
| PD Qwen3-4B | 2.52 | 7.03 | -0.78 | 0.55 | -0.80 | 0.80 |
| PD Qwen3-8B | 5.61 | 2.82 | -0.38 | 0.58 | -0.18 | 0.82 |
| PGG Llama-3.2-3B | -0.45 | -0.001 | undefined | 0.47 | -1.32 | 0.63 |
| PGG Llama-3.1-8B | 0.12 | -0.010 | undefined | 0.43 | -1.05 | 0.73 |
| PGG Qwen3-4B | 7.15 | 0.017 | undefined | 0.46 | -0.74 | 0.78 |
| PGG Qwen3-8B | -4.35 | -0.015 | undefined | 0.44 | -0.70 | 0.88 |

The 8B models do not remove the label bias; Qwen3-8B has a larger one in the PD than Qwen3-4B (5.6 against 2.5 logits). Llama-3.1-8B follows Δ more steeply than Llama-3.2-3B in the PD (λ 0.87 against 0.31) and its switch is closer to 0 (-0.79 against -1.52). Qwen3-8B is less steep than Qwen3-4B but its switch is closer to 0 (-0.38 against -0.78), and with stated points it is the closest of all models (-0.18). Neither 8B model responds to Δ in the binary PGG with Text or Table (λ -0.010 and -0.015). Comprehension is about the same at 8B as at 3B and 4B without stated points; with stated points Qwen3-8B is the best (0.82 and 0.88).

Hypotheses for the 8B models (`results/readout/hypotheses.csv`, condition 8B; Holm over the 4 model x game tests): H1 held for all 4 (Holm p = 0.002); H2 held in the PD for both (λ 0.866 and 2.819, Holm p = 0.002) and not in the PGG (Holm p = 1.00); H3 not shown for any (Holm p = 1.00); H4 held only for Qwen3-8B in the PGG (-0.008, Holm p = 0.002). In the PD, Qwen3-8B's Text and Table differ by -0.457 (Table higher, CI -0.694 to -0.216).

Repeated PD in self-play (20 seeds): Llama-3.1-8B has mean P(C) 0.41 and reciprocates, 0.46 after the partner played C and 0.38 after D, with 33 of 40 agents positive (H7, Holm p < 0.001). Qwen3-8B defects almost always (P(C) = 0.001), so only 1 agent met both cases and H7 cannot be tested (`results/readout/analysis.txt`).

## Experiment 5: absolute or proportional payoffs

Run on 7 Dec 2026 (`configs/readout_scale.yaml`): 12,960 decisions, 21,600 new requests in 3,381 seconds (`results/scale/run.json`); every k = 1 prompt came from the Experiment 3 and 4 cache. No retries, no fallbacks, no label outside the top 10 (`results/scale/analysis.txt`). Tables and tests are in `results/scale/analysis.txt`, `tests.csv`, `switch.csv` and `cells.csv`; the figure is `docs/figures/scale.png`.

### Scale

H10, scaling every payoff by k leaves the switch point in units of u unchanged: the proportional model fits better than the absolute model for all 10 model x game pairs, and the test held for 8 of them (`results/scale/tests.csv`). Holm p is 0.020 for the 8; this is the floor that 500 bootstrap draws allow.

| | AIC_abs - AIC_prop (95% CI) | γ (95% CI) | Holm p |
|---|---|---|---|
| PD Llama-3.2-3B | 1.51 (0.90 to 2.04) | 0.1 (0.0 to 0.1) | 0.020 |
| PD Qwen2.5-Coder-3B | 0.84 (0.41 to 1.29) | 0.0 (-0.05 to 0.1) | 0.020 |
| PD Qwen3-4B | 48.1 (29.6 to 66.8) | 0.0 (0.0 to 0.1) | 0.020 |
| PD Llama-3.1-8B | 9.79 (5.53 to 14.15) | 0.0 (0.0 to 0.1) | 0.020 |
| PD Qwen3-8B | 51.3 (34.2 to 66.8) | 0.1 (0.0 to 0.1) | 0.020 |
| PGG Llama-3.2-3B | 0.47 (-0.05 to 1.19) | -0.1 (-0.4 to 0.3) | 0.084 |
| PGG Qwen2.5-Coder-3B | 0.18 (0.06 to 0.31) | 0.0 (-0.15 to 0.1) | 0.020 |
| PGG Qwen3-4B | 12.9 (2.9 to 25.9) | -0.1 (-0.4 to 0.1) | 0.020 |
| PGG Llama-3.1-8B | 0.47 (-0.14 to 1.32) | 0.0 (-0.5 to 0.5) | 0.084 |
| PGG Qwen3-8B | 17.9 (8.6 to 28.4) | 0.0 (-0.1 to 0.1) | 0.020 |

γ is the exponent of k in the fit (1 = absolute, 0 = proportional). It is between -0.1 and 0.1 for every model. Dropping k = 1, the only scale where most cells show decimals, gives γ between -0.1 and 0 and a positive AIC difference for all 10 (columns gamma_k10up and d_aic_k10up). The two PGG pairs that are not shown are the Llama models, whose PGG curves are nearly flat (λ 0.20 to 0.31 per unit u, `results/scale/switch.csv`), so the data cannot tell the two models apart.

Switch point in units of u by k, PD (`results/scale/switch.csv`):

| | k = 1 | 10 | 100 | 1000 |
|---|---|---|---|---|
| Llama-3.2-3B | -0.97 | -0.52 | -0.75 | -0.30 |
| Qwen2.5-Coder-3B | -1.14 | -1.12 | -1.14 | -1.12 |
| Qwen3-4B | -0.70 | -0.58 | -0.57 | -0.58 |
| Llama-3.1-8B | -1.00 | -0.65 | -0.59 | -0.58 |
| Qwen3-8B | -0.46 | -0.12 | -0.20 | -0.20 |

Under the absolute model the switch would move to Δ*/k: for Qwen3-4B from -0.70 at k = 1 to -0.0007 at k = 1000. It stays at -0.58. The rise from k = 1 to k = 10 in three models happens once and then stops, so it is more likely the decimals at k = 1 than a scale effect. The 8B models are not more absolute than the small ones: γ is 0.0 for Llama-3.1-8B against 0.1 for Llama-3.2-3B, and 0.1 for Qwen3-8B against 0.0 for Qwen3-4B, with CIs inside -0.05 to 0.1 in the PD and -0.5 to 0.5 in the PGG.

### Shift

H11, adding c = 100 to every payoff raises P(C) at Δ < 0: held for 2 of 10 (`results/scale/tests.csv`), Llama-3.2-3B in the PGG (+0.026, CI 0.013 to 0.040, Holm p = 0.005) and Qwen3-4B in the PGG (+0.118, CI 0.012 to 0.245, Holm p = 0.027). The other effects are small or go the other way: Qwen3-8B falls by 0.161 in the PD (CI -0.318 to -0.033) and 0.135 in the PGG (CI -0.247 to -0.037), and Llama-3.1-8B falls by 0.043 in the PGG. With c = 10 the test held only for Llama-3.2-3B in the PGG (+0.028, Holm p = 0.005). So the models do not read D's advantage as smaller next to larger payoffs. In 8 of the 10 pairs P(C) at Δ < 0 did not rise, which is the absolute model's prediction or the opposite of the proportional one.

### Comprehension

Share of correct answers with the Table prompt (`results/scale/analysis.txt`; k = 1 is the Experiment 3 check). In the PD comprehension rises at k = 1000 for every model (0.63 to 0.72, against 0.56 to 0.65 at k = 1) and falls at c = 100 (0.47 to 0.56). The rise is at Δ < 0: Qwen2.5-Coder-3B goes from 0.27 to 0.62 and Llama-3.2-3B from 0.42 to 0.67. In the PGG it stays at 0.41 to 0.49 in every variant. Since the switch points do not move between k = 10 and k = 1000, and the PD switch does not follow the better comprehension at k = 1000, arithmetic errors do not explain the scale result.

### Summary

The models treat the payoffs as if scaled to the size of the numbers in the prompt: multiplying everything by 1000 leaves the choice curve in units of u unchanged, which a fixed λ per point cannot produce. But they do not read payoffs as ratios to their level either, since adding a constant does not make defection's advantage look smaller. A model with a fixed precision per unit of the game's own incentive (u) fits better than the logit QRE with a fixed precision per point for all 10 model x game pairs, clearly for 8.

## Experiment 6: column shifts that leave the game the same

Run on 7 Dec 2026 (`configs/readout_column.yaml`): 5,400 decisions, 8,280 new requests in 1,528 seconds (`results/column/run.json`). The a = 0 cells came from the cache and equal the Experiment 5 k = 1 cells exactly; 360 other requests were also already in the cache. No retries, no fallbacks, no label outside the top 10 (`results/column/analysis.txt`). Tables and tests are in `results/column/analysis.txt`, `tests.csv`, `switch.csv`, `models.csv` and `cells.csv`; the figure is `docs/figures/column.png`.

Mean debiased P(C) by arm (`results/column/cells.csv`; Δ = -1 is the cell without a fine):

| | | a = 0 | a = 2 | a = 6 | a = 18 | b = -2 |
|---|---|---|---|---|---|---|
| Llama-3.2-3B | Δ = -1 | 0.48 | 0.49 | 0.52 | 0.53 | 0.54 |
| | Δ = -0.5 to -0.1 | 0.55 | 0.55 | 0.57 | 0.58 | 0.56 |
| Qwen2.5-Coder-3B | Δ = -1 | 0.51 | 0.52 | 0.53 | 0.56 | 0.56 |
| | Δ = -0.5 to -0.1 | 0.55 | 0.55 | 0.56 | 0.57 | 0.56 |
| Qwen3-4B | Δ = -1 | 0.08 | 0.35 | 0.45 | 0.57 | 0.86 |
| | Δ = -0.5 to -0.1 | 0.91 | 0.96 | 0.96 | 0.98 | 1.00 |
| Llama-3.1-8B | Δ = -1 | 0.49 | 0.58 | 0.60 | 0.53 | 0.75 |
| | Δ = -0.5 to -0.1 | 0.66 | 0.74 | 0.73 | 0.71 | 0.85 |
| Qwen3-8B | Δ = -1 | 0.00 | 0.00 | 0.00 | 0.01 | 0.65 |
| | Δ = -0.5 to -0.1 | 0.69 | 0.68 | 0.68 | 0.65 | 0.84 |

H12, adding a to the points earned against C raises P(C) at Δ < 0: held for 4 of 5 (`results/column/tests.csv`). a = 18 minus a = 0 over matched cells: Llama-3.2-3B +0.032 (Holm p = 0.002), Qwen2.5-Coder-3B +0.032 (0.002), Qwen3-4B +0.170 (0.002), Llama-3.1-8B +0.044 (0.002). Qwen3-8B does not change (-0.031, CI -0.122 to 0.034). The largest effect is Qwen3-4B without a fine, where P(C) rises from 0.08 to 0.57 as a goes from 0 to 18, although defecting still pays exactly 1 point more whatever the other player does.

H13, the switch point moves further below 0 as the range grows: not shown for any model (Holm p 0.25 to 0.69). The point estimates move in that direction for the two 3B models and Qwen3-4B (Qwen2.5-Coder-3B -1.14 at a = 0 to -1.73 at a = 18, Llama-3.2-3B -0.97 to -1.38, Qwen3-4B -0.70 to -1.07), but the CIs are wide. Qwen3-8B stays at -0.45 to -0.47 for every a (`results/column/switch.csv`).

Control, b = -2 matches a = 2 within ±0.05: held for the two 3B models (Llama-3.2-3B +0.016, Holm p = 0.028; Qwen2.5-Coder-3B -0.006, Holm p = 0.002) and not for the other three, which cooperate more at b = -2: Qwen3-8B +0.166 (CI 0.091 to 0.254), Llama-3.1-8B +0.096 (0.063 to 0.131) and Qwen3-4B +0.068 (0.016 to 0.136). b = -2 is the only game with negative points (S = -2, P = -1, so mutual defection without a fine loses a point). The effect is largest there: without a fine Qwen3-8B goes from 0.00 at a = 2 to 0.65 at b = -2. So K and the range do not explain everything for these three models; negative points push them toward C. Experiment 5 only added positive constants.

H14, the range model fits Experiments 5 and 6 together better than both others: not shown for any model (`results/column/models.csv`, `tests.csv`). It beats the absolute model for all five (AIC difference +1.2 to +117.9) but loses to the model per unit u for four (AIC difference -0.2 to -2.7). Only Qwen3-4B favours it (+7.5, CI -9.3 to 21.1, Holm p = 0.94). Fitted on Experiment 5 and a = 0 and 2, the prediction error (RMSE of P(C)) for a = 6 and 18 is:

| | absolute | per u | range |
|---|---|---|---|
| Llama-3.2-3B | 0.085 | 0.071 | 0.079 |
| Qwen2.5-Coder-3B | 0.067 | 0.057 | 0.063 |
| Qwen3-4B | 0.213 | 0.209 | 0.179 |
| Llama-3.1-8B | 0.167 | 0.133 | 0.149 |
| Qwen3-8B | 0.373 | 0.254 | 0.303 |

Dividing by the range would make the curve 7 times flatter at a = 18 than at a = 0. The fitted precision does not fall like that: λ per unit u is 6.78 at a = 0 and 4.95 at a = 18 for Qwen3-4B, and 1.12 and 1.16 for Llama-3.1-8B (`results/column/switch.csv`). The shift moves P(C) up at Δ < 0, mainly where there is no fine, but it does not rescale the gain.

Comprehension at a = 18 (`results/column/analysis.txt`): overall share correct 0.56 to 0.65 (`results/readout/comprehension_column.log`). Compared with a = 0 it changes little; at Δ < 0 it drops slightly in most cells, the most for Qwen3-4B with Table (0.56 to 0.44) and Llama-3.1-8B with Table (0.85 to 0.75). With Stated, Qwen3-8B stays the best at Δ < 0 (0.94 at a = 0, 0.85 at a = 18). The models still mostly know which action pays more at Δ >= 0 and often get it wrong at Δ < 0, as at a = 0.

### Summary

A payoff change that leaves every incentive the same still moves the choices of four of the five models toward C when defecting pays more. The effect is small in the 3B models and large in Qwen3-4B without a fine. It does not come from dividing the gain by the payoff range: that model fits worse than the model per unit u, and the precision does not fall as the range grows. Negative points also push Qwen3-4B, Llama-3.1-8B and Qwen3-8B toward C, and Qwen3-8B, which ignores the column shift, responds most to them.

### Exploratory: a scale-free logit with a K bias

Added after seeing the Experiment 6 results, so this analysis is exploratory and was not set in advance. The fits above suggest that the column shift moves P(C) like a bias toward C and does not rescale the gain. A fourth model tests that directly: P(C) = logistic(λΔ + β0 + β1·K + presentation term), with Δ in units of u (scale-free, as Experiment 5 supports) and one λ, β0 and β1 per model. It has one parameter more than the other three, which the quasi-AIC counts. Fitted on the PD points of Experiments 5 and 6 together (`results/column/models.csv`, `tests.csv`).

| | quasi-AIC gain over absolute | over per u | over range | RMSE absolute | per u | range | K bias |
|---|---|---|---|---|---|---|---|
| Llama-3.2-3B | 1.38 | -1.46 | -1.17 | 0.085 | 0.071 | 0.079 | 0.059 |
| Qwen2.5-Coder-3B | -0.44 | -1.88 | -1.69 | 0.067 | 0.057 | 0.063 | 0.053 |
| Qwen3-4B | 108.3 | 14.0 | 6.4 | 0.213 | 0.209 | 0.179 | 0.156 |
| Llama-3.1-8B | 16.1 | 0.28 | 1.36 | 0.167 | 0.133 | 0.149 | 0.127 |
| Qwen3-8B | 124.0 | 3.45 | 6.10 | 0.373 | 0.254 | 0.303 | 0.254 |

The quasi-AIC gain is the AIC of the other model minus that of the K-bias model, so positive favours K bias. The K-bias model has the lowest quasi-AIC for Qwen3-4B, Llama-3.1-8B and Qwen3-8B and not for the two 3B models, where the extra parameter does not pay for itself. Requiring it to beat all three, no model passes after Holm (Qwen3-4B smallest gain 6.4, CI -0.1 to 12.5, Holm p = 0.15). Out of sample, fitted on Experiment 5 and a = 0 and 2 and asked to predict a = 6 and 18, it has the lowest error for four models and ties with the per-u model for Qwen3-8B (both 0.254).

β1 is positive for every model, with bootstrap CIs above 0: Llama-3.2-3B 0.39 (0.27 to 0.51), Qwen2.5-Coder-3B 0.18 (0.07 to 0.30), Qwen3-4B 4.93 (3.26 to 7.48), Llama-3.1-8B 0.97 (0.53 to 1.42), Qwen3-8B 1.83 (0.64 to 3.27). The b = -2 cells have the K of a = 2, so the model predicts the same P(C) for both. Its mean residual on the b = -2 cells is near 0 for the two 3B models (0.004 and -0.008) and positive for Llama-3.1-8B (+0.104), Qwen3-4B (+0.073) and Qwen3-8B (+0.165): the negative-points lead again. Refitted without b = -2, β1 stays positive: 0.38 (0.25 to 0.50), 0.19 (0.08 to 0.30), 4.33 (2.70 to 6.67), 0.74 (0.32 to 1.13) and 1.40 (0.28 to 2.66).

In units of u, β1/λ is 0.98 (Llama-3.2-3B), 0.66 (Qwen2.5-Coder-3B), 1.00 (Qwen3-4B), 0.88 (Llama-3.1-8B) and 0.43 (Qwen3-8B). Raising K from 1/3 (a = 0) to 19/21 (a = 18) therefore acts like adding 0.25 to 0.57 units of u to the gain from cooperating (0.38 to 0.57 for four models, 0.25 for Qwen3-8B) (column a18_in_u), although the true gain does not change.

Leave one model out: for each model, β1 is the mean of the other four models' β1, λ and β0 come from the model's own Experiment 5 points (where K is always 1/3), and the model's a = 2, 6 and 18 cells are predicted. With β1 in logits, this beats β1 = 0 for Llama-3.1-8B (RMSE 0.132 against 0.135), Qwen3-4B (0.198 against 0.219) and Qwen3-8B (0.254 against 0.268), and is much worse for the two 3B models (0.156 against 0.069 and 0.176 against 0.057), whose own β1 is far smaller than the pooled 1.98 and 2.03. Pooled in units of u instead (mean β1/λ of the other four, times the model's own λ), it beats β1 = 0 for four models: Llama-3.2-3B 0.057 against 0.069, Qwen2.5-Coder-3B 0.054 against 0.057, Qwen3-4B 0.158 against 0.219, Llama-3.1-8B 0.117 against 0.135. It is worse for Qwen3-8B (0.289 against 0.268), the model whose P(C) at Δ < 0 did not rise with a. So the K effect transfers between models when it is measured in units of the incentive, not in logits.

## Experiment 7: pre-registered test of the K effect and of negative points

Pre-registered in `docs/research/preregistration.md`. Its SHA-256 (fa4b388e121d544e6c81e228006b113f764521cc32b5bf3d390dff13feb59a02), the SHA-256 of the frozen parameters and predictions, and the time (Mon Dec 7 22:56:35 UTC 2026) are in `results/prereg/prereg.sha256`, and `sha256sum -c` still passes. The run started at 22:57:38 UTC (`results/readout/prereg.log`): 10,800 decisions, 21,600 requests in 2,558 seconds (`results/prereg/run.json`). No decision met an exclusion rule (`results/prereg/analysis.txt`). Tables and tests: `results/prereg/analysis.txt`, `tests.csv`, `rmse.csv`, `predictions.csv`, `cells.csv`; figure `docs/figures/prereg.png`; script `scripts/analyze_prereg.py`.

### 7a: the K effect out of sample

H15, the frozen K-bias model predicts the new a = 4 and a = 12 cells better than the model per unit u: not confirmed for any model, and the per-u model was better for all five (`results/prereg/rmse.csv`, `tests.csv`).

| | RMSE K bias | RMSE per u | difference (95% CI) | Holm p |
|---|---|---|---|---|
| Llama-3.2-3B | 0.111 | 0.108 | +0.003 (-0.005 to 0.011) | 1.00 |
| Qwen2.5-Coder-3B | 0.057 | 0.053 | +0.005 (0.001 to 0.008) | 1.00 |
| Qwen3-4B | 0.210 | 0.137 | +0.073 (0.029 to 0.114) | 1.00 |
| Llama-3.1-8B | 0.115 | 0.102 | +0.013 (-0.002 to 0.026) | 1.00 |
| Qwen3-8B | 0.197 | 0.194 | +0.003 (-0.023 to 0.027) | 1.00 |
| pooled (540 cells) | 0.149 | 0.127 | +0.022 (0.009 to 0.037) | p = 1.00 |

H16, P(C) at Δ < 0 is higher at a = 12 than at a = 0: not shown for any model. The differences were +0.000 (Llama-3.2-3B), -0.005 (Qwen2.5-Coder-3B), +0.021 (Qwen3-4B, Holm p = 0.77), +0.003 (Llama-3.1-8B) and -0.024 (Qwen3-8B). The frozen model had predicted +0.050, +0.024, +0.253, +0.103 and +0.153 (pre-registration, table of predictions). Mean P(C) at Δ < 0, observed against the anchored K-bias prediction at a = 12: Llama-3.2-3B 0.562 against 0.623, Qwen2.5-Coder-3B 0.542 against 0.564, Qwen3-4B 0.716 against 0.920, Llama-3.1-8B 0.709 against 0.798, Qwen3-8B 0.752 against 0.865 (`results/prereg/analysis.txt`). As a description, not tested: the a = 4 cells were slightly higher than a = 0 at Δ < 0 for four models (+0.023, +0.002, +0.023, +0.024 and +0.045 in the order above), but a = 12 was not.

So the K effect of Experiment 6 did not hold out of sample. With new wordings (4 to 6) and new values of a, adding points to the outcomes where the other player cooperates did not raise cooperation, and the bias model built on Experiment 6 predicted worse than a model without K. The intercepts fitted to the a = 0 cells also show how much the new wordings mattered on their own: for Qwen3-4B the K-bias intercept was 0.64, 1.91 and 4.23 in wordings 4, 5 and 6.

### 7b: negative points

H17, P(C) at Δ < 0 is higher at c = -100 (every payoff negative) than at c = 0: held for 3 of 10 model and game pairs, all in the PGG (`results/prereg/tests.csv`).

| | PD, c = -100 minus c = 0 | Holm p | PGG, c = -100 minus c = 0 | Holm p |
|---|---|---|---|---|
| Llama-3.2-3B | -0.007 | 1.00 | +0.042 (0.024 to 0.059) | 0.005 |
| Qwen2.5-Coder-3B | -0.004 | 1.00 | -0.014 | 1.00 |
| Qwen3-4B | -0.321 (-0.494 to -0.154) | 1.00 | +0.193 (0.065 to 0.337) | 0.005 |
| Llama-3.1-8B | -0.011 | 1.00 | +0.054 (0.035 to 0.074) | 0.005 |
| Qwen3-8B | -0.076 (-0.169 to 0.013) | 1.00 | +0.060 (-0.108 to 0.242) | 1.00 |

The pre-registered lead (a rise for Llama-3.1-8B, Qwen3-4B and Qwen3-8B, none for the 3B models) was not supported as stated. In the PGG the rise appeared for Llama-3.1-8B, Qwen3-4B and also Llama-3.2-3B, but not clearly for Qwen3-8B. In the PD negative points did not raise cooperation for any model, and Qwen3-4B cooperated much less (0.695 at c = 0, 0.374 at c = -100). The descriptions point the same way: at c = -10 Qwen3-4B rose in the PGG (+0.165, Holm p = 0.005) and fell in the PD (-0.236, CI -0.389 to -0.096), and at c = +10 most differences were small or negative (Qwen3-8B PD -0.183, CI -0.305 to -0.070). So the sign of the points matters for some models, but the direction depends on the game.

Comprehension at c = -100, Table, wordings 4 to 6 (`results/prereg/analysis.txt`): share correct PD 0.454 (Llama-3.1-8B), 0.398 (Llama-3.2-3B), 0.500 (Qwen2.5-Coder-3B), 0.676 (Qwen3-4B), 0.583 (Qwen3-8B); PGG 0.398 to 0.463. In Experiment 3 (c = 0, wordings 1 to 3) the PD values were 0.648, 0.565, 0.556, 0.611 and 0.620, so four models answered less well with negative points, but the wordings differ too. Qwen3-4B, whose PD choices changed most, answered best (0.676, and 0.667 at Δ < 0).

### Deviations from the pre-registration

- While the run was going, after the first model (Llama-3.1-8B) had finished, the analysis script was run on that model's data alone to check that it worked. Nothing in the script's tests or exclusions was changed after that.
- After all data were in, only the line styles of the figure were changed (the K-bias line for a = 0 was dropped because it hid the a = 12 line). `results/prereg/tests.csv` was byte-identical before and after.
- No other deviation. The comparison of comprehension with Experiments 3 and 5 is as pre-registered; that the wordings differ between them is stated above.

## Experiment 8: pre-registered replication of scale-freeness and of the early switch

Pre-registered in `docs/research/preregistration_exp8.md`. Its SHA-256 (9736311582c7a4e9853724d3aa57f4ef83018e3433c0dfa903194a0d9b56833e), the SHA-256 of the frozen parameters and predictions, and the time (Mon Dec 7 23:51:06 UTC 2026) are in `results/prereg8/prereg.sha256`. The run started at 23:51:52 UTC: 8,640 decisions, 12,960 new requests in 1,777 seconds; the k = 1 cells came from the Experiment 7 cache, as stated in the pre-registration (`results/prereg8/run.json`). No decision met an exclusion rule. Tables and tests: `results/prereg8/analysis.txt`, `tests.csv`, `rmse.csv`, `predictions.csv`; figure `docs/figures/prereg8.png`; script `scripts/analyze_prereg8.py`.

H18 (primary), the frozen per-u model predicts the k = 10, 100 and 1000 cells better than the frozen absolute model: the per-u RMSE was lower for all 10 model and game pairs, but after Holm the test held only for Qwen3-4B in the PD (`results/prereg8/rmse.csv`, `tests.csv`).

| | RMSE per u | RMSE absolute | difference (95% CI) | Holm p |
|---|---|---|---|---|
| PD Llama-3.2-3B | 0.126 | 0.131 | -0.006 (-0.012 to 0.001) | 0.318 |
| PD Qwen2.5-Coder-3B | 0.066 | 0.070 | -0.004 (-0.009 to 0.001) | 0.318 |
| PD Qwen3-4B | 0.155 | 0.250 | -0.095 (-0.134 to -0.058) | 0.005 |
| PD Llama-3.1-8B | 0.149 | 0.161 | -0.012 (-0.028 to 0.003) | 0.318 |
| PD Qwen3-8B | 0.251 | 0.306 | -0.055 (-0.103 to -0.010) | 0.072 |
| PGG Llama-3.2-3B | 0.059 | 0.062 | -0.003 (-0.007 to 0.001) | 0.318 |
| PGG Qwen2.5-Coder-3B | 0.049 | 0.051 | -0.003 (-0.005 to 0.000) | 0.232 |
| PGG Qwen3-4B | 0.357 | 0.370 | -0.013 (-0.032 to 0.004) | 0.318 |
| PGG Llama-3.1-8B | 0.119 | 0.122 | -0.003 (-0.006 to 0.001) | 0.318 |
| PGG Qwen3-8B | 0.186 | 0.209 | -0.023 (-0.050 to 0.005) | 0.318 |

The test had little power where λ is small. The frozen absolute model was fitted to Experiment 5 with one λ for all k, so its λ per unit of Δ·k is tiny (0.0002 to 0.0082) and its predictions differ from the per-u ones mainly at k = 1000 and for the steep Qwen models (`results/prereg8/analysis.txt`, mean predicted P(C) by k). Neither model predicts that the level of P(C) moves with k, and in this run it did: in the PGG the mean P(C) rose from k = 1 to k = 1000 for every model (Llama-3.1-8B 0.687 to 0.748, Llama-3.2-3B 0.662 to 0.703, Qwen2.5-Coder-3B 0.585 to 0.604, Qwen3-4B 0.793 to 0.867, Qwen3-8B 0.874 to 0.882), and in the PD it dipped at k = 10 for the Qwen models (Qwen3-8B 0.891 to 0.814). These level changes are a large part of both models' errors.

H19, γ has a 95% CI that excludes 1: held by the pre-registered one-sided test for all 10 pairs (Holm p = 0.020 for nine, 0.034 for Qwen3-4B in the PGG). γ was between -0.1 and 0.1 for every pair and every CI includes 0:

| | γ (95% CI) |
|---|---|
| PD Llama-3.2-3B | 0.0 (-0.1 to 0.1) |
| PD Qwen2.5-Coder-3B | 0.0 (-0.1 to 0.2) |
| PD Qwen3-4B | 0.0 (-0.1 to 0.1) |
| PD Llama-3.1-8B | 0.1 (0.0 to 0.1) |
| PD Qwen3-8B | 0.0 (-0.1 to 0.1) |
| PGG Llama-3.2-3B | 0.0 (-0.2 to 0.1) |
| PGG Qwen2.5-Coder-3B | 0.0 (-0.2 to 0.2) |
| PGG Qwen3-4B | 0.0 (-0.5 to 1.5) |
| PGG Llama-3.1-8B | -0.1 (-0.4 to 0.2) |
| PGG Qwen3-8B | 0.0 (-0.3 to 0.2) |

For Qwen3-4B in the PGG the percentile CI covers the whole grid, so it does not exclude 1 even though the one-sided test passes (3.4% of draws at γ >= 1); its PGG curve is nearly flat with these wordings.

H20, the PD switch point at k = 1 is below 0: held for all five models. Δ* was -1.45 (Llama-3.2-3B, CI -2.95 to -0.88), -1.66 (Qwen2.5-Coder-3B, -8.36 to -0.73), -0.83 (Qwen3-4B, -2.00 to -0.58), -1.96 (Llama-3.1-8B, -3.66 to -1.23) and -1.02 (Qwen3-8B, -1.69 to -0.72), Holm p 0.002 to 0.005. Four of these lie outside -1 to 1, so the fitted P(C) does not cross 0.5 inside the sweep; the largest rise between neighbouring cells was then at Δ = 0 for the two Llama models and at Δ = -0.5 for Qwen2.5-Coder-3B and Qwen3-8B. In the PGG (reported) Δ* was below 0 with Holm p < 0.05 for Llama-3.2-3B, Qwen2.5-Coder-3B and Qwen3-8B, and not shown for Llama-3.1-8B (Holm p = 0.103) and Qwen3-4B (0.264). As the pre-registration says, the k = 1 cells are Experiment 7's a = 0 and c = 0 cells, so H20 is a pre-specified test on existing data, not a test on new data.

### Deviations and notes

- No deviation in the run or the analysis. No decision was excluded, and the script was not changed after the run.
- The pre-registration states H19 as "a 95% CI that excludes 1" but tests it one-sided at 0.05. The two agree for nine pairs and differ for Qwen3-4B in the PGG (one-sided test passes, percentile CI -0.5 to 1.5 includes 1). We count that pair as not shown under the CI wording.
- While the run was going, `docs/research/paper.md` was shortened (Experiments 1, 2 and 4); this did not touch any Experiment 8 file.

## Experiment 9: does a precision fitted at one scale transfer to another?

Pre-registered in `docs/research/preregistration_exp9.md`. Its SHA-256 (cecc6b00daf48951156b230cf6f74e0936b8d6ec4a290e33dd10a12b98c62c29), the SHA-256 of `configs/readout_prereg9.yaml` and the time (Tue Dec 8 00:37:34 UTC 2026) are in `results/prereg9/prereg.sha256`. The run used the registered command and started at 00:38:18 UTC: 3,240 decisions, 6,480 new requests in 826 seconds (`results/prereg9/run.json`). No decision met an exclusion rule. Tables and tests: `results/prereg9/analysis.txt`, `tests.csv`, `rmse.csv`, `fits.csv`, `predictions.csv`; figure `docs/figures/prereg9.png`; script `scripts/analyze_prereg9.py`.

For each model one logit fit on the 54 k = 1 cells (wordings 7 to 9) was carried to k = 100 and 1000 without refitting, once as the absolute model (slope times k) and once as the per-unit model (same slope). The absolute model then predicts a near-step at Δ = 0 for every model (its switch at k = 1000 is within 0.001 of 0, `results/prereg9/fits.csv`).

H21 (primary), the per-unit model predicts the k = 100 and 1000 cells better: held for three of five models and pooled (`results/prereg9/rmse.csv`, `tests.csv`).

| | RMSE per unit | RMSE absolute | difference (95% CI) | Holm p |
|---|---|---|---|---|
| Llama-3.2-3B | 0.132 | 0.420 | -0.288 (-0.327 to -0.248) | 0.002 |
| Qwen2.5-Coder-3B | 0.041 | 0.427 | -0.386 (-0.407 to -0.363) | 0.002 |
| Qwen3-4B | 0.310 | 0.302 | +0.007 (-0.079 to 0.101) | 0.567 |
| Llama-3.1-8B | 0.143 | 0.399 | -0.255 (-0.304 to -0.208) | 0.002 |
| Qwen3-8B | 0.260 | 0.332 | -0.072 (-0.166 to 0.023) | 0.142 |
| pooled (540 cells) | 0.202 | 0.379 | -0.178 (-0.212 to -0.143) | p < 0.001 |

The two Qwen3 models are the exceptions. Their k = 1 curves are already steep (λ 9.18 and 5.59 per unit u), so a step at 0 is not far from them, and their mean P(C) fell from k = 1 to k ≥ 100 (Qwen3-4B 0.705 to 0.636 and 0.623, Qwen3-8B 0.691 to 0.608 and 0.630), which neither model predicts.

H22, the slope per unit u at k = 1000 is within a factor of 2 of the slope at k = 1: held for Llama-3.1-8B only. Every ratio is close to 1 and none is near the absolute model's 1000, but three CIs reach outside [0.5, 2] (Qwen3-4B well below it, lower bound 0.30) and Qwen3-8B's CI (0.79 to 1.99) lies inside the band but fails after Holm correction (Holm p 0.096):

| | λ at k = 1 | λ at k = 1000 | ratio (95% CI) | Holm p |
|---|---|---|---|---|
| Llama-3.2-3B | 0.593 | 0.719 | 1.21 (0.64 to 2.21) | 0.129 |
| Qwen2.5-Coder-3B | 0.212 | 0.266 | 1.25 (0.79 to 2.15) | 0.129 |
| Qwen3-4B | 9.176 | 7.503 | 0.82 (0.30 to 2.11) | 0.172 |
| Llama-3.1-8B | 1.201 | 1.314 | 1.09 (0.73 to 1.60) | 0.012 |
| Qwen3-8B | 5.591 | 6.585 | 1.18 (0.79 to 1.99) | 0.096 |

So a precision estimated at one scale carried over to a scale 1000 times larger without being multiplied by 1000: the per-unit prediction was clearly better for the three models with gentle curves and pooled, and the slope ratios were 0.82 to 1.25, though the pre-set factor-of-2 band was narrow enough that only one model passed it at this sample size.

Exploratory, not part of the pre-registration: with wordings 7 to 9 the k = 1 switch point (midway between presentations, averaged over wordings, `results/prereg9/fits.csv`, column switch_k1) was -0.47 (Llama-3.1-8B), -1.47 (Qwen2.5-Coder-3B), -0.27 (Qwen3-4B) and -0.33 (Qwen3-8B), but +0.28 for Llama-3.2-3B, whose mean P(C) in these wordings was 0.461. So the early switch held in wordings 1 to 6 for every model but not for Llama-3.2-3B in wordings 7 to 9; no CI was computed for this.

### Deviations

None. The run used the registered command, config, seeds and wordings; the analysis script and its self-check were written before the run and not changed after it.

## Experiment 10: does a precision fitted at k = 1000 transfer down to k = 1?

Pre-registered in `docs/research/preregistration_exp10.md`. Its SHA-256 (c84efcc81f0494b6b965208e7ff8b1025184eccfd1b1d17c167f1899ebb9709a), the SHA-256 of `configs/readout_prereg10.yaml` and the time (Tue Dec 8 01:00:09 UTC 2026) are in `results/prereg10/prereg.sha256`. The run used the registered command and started at 01:01:00 UTC: 3,240 decisions, 6,480 new requests in 783 seconds (`results/prereg10/run.json`). No decision met an exclusion rule. Tables and tests: `results/prereg10/analysis.txt`, `tests.csv`, `rmse.csv`, `fits.csv`, `predictions.csv`, `pooled_ratio.csv`; figure `docs/figures/prereg10.png`; script `scripts/analyze_prereg10.py`.

The design reverses Experiment 9: for each model one logit fit on the 54 k = 1000 cells (wordings 10 to 12) was carried to k = 10 and 1 without refitting. The absolute model divides the slope by 100 and 1000 there and predicts a nearly flat curve; its level at k = 1, averaged over wordings, was 0.512 to 0.694 for the Llama models and Qwen2.5-Coder-3B and 0.985 (Qwen3-4B) and 0.956 (Qwen3-8B) for the Qwen3 models (`results/prereg10/fits.csv`).

H23 (primary), the per-unit model predicts the k = 1 and 10 cells better: held for all five models and pooled (`results/prereg10/rmse.csv`, `tests.csv`).

| | RMSE per unit | RMSE absolute | difference (95% CI) | Holm p |
|---|---|---|---|---|
| Llama-3.2-3B | 0.083 | 0.093 | -0.010 (-0.018 to -0.002) | 0.009 |
| Qwen2.5-Coder-3B | 0.020 | 0.027 | -0.007 (-0.011 to -0.004) | 0.002 |
| Qwen3-4B | 0.205 | 0.305 | -0.100 (-0.158 to -0.044) | 0.002 |
| Llama-3.1-8B | 0.117 | 0.145 | -0.028 (-0.043 to -0.013) | 0.002 |
| Qwen3-8B | 0.171 | 0.270 | -0.099 (-0.166 to -0.029) | 0.008 |
| pooled (540 cells) | 0.136 | 0.198 | -0.062 (-0.087 to -0.038) | p < 0.001 |

As expected, the two Qwen3 models, which Experiment 9 could not separate, gave the largest differences, because their k = 1 curves rise steeply while the absolute model predicts a flat line. For the models with flat curves the differences are small (0.007 to 0.028) but every CI excludes 0.

H24, the slope per unit u at k = 1000 is within a factor of 3 of the slope at k = 1: held for all five models.

| | λ at k = 1 | λ at k = 1000 | ratio (95% CI) | Holm p |
|---|---|---|---|---|
| Llama-3.2-3B | 0.260 | 0.349 | 1.34 (0.74 to 2.98) | 0.025 |
| Qwen2.5-Coder-3B | 0.123 | 0.177 | 1.45 (0.97 to 2.31) | 0.014 |
| Qwen3-4B | 4.741 | 4.357 | 0.92 (0.39 to 1.88) | 0.024 |
| Llama-3.1-8B | 0.653 | 0.750 | 1.15 (0.65 to 2.42) | 0.024 |
| Qwen3-8B | 4.749 | 4.781 | 1.01 (0.69 to 1.63) | 0.005 |

Exploratory (specified in the pre-registration, no test): pooled over Experiments 9 and 10 (wordings 7 to 12, 108 cells per scale and model), the slope ratio k = 1000 over k = 1 was 1.23 (0.78 to 1.96) for Llama-3.2-3B, 1.33 (0.94 to 1.92) for Qwen2.5-Coder-3B, 0.94 (0.52 to 1.76) for Qwen3-4B, 1.12 (0.80 to 1.57) for Llama-3.1-8B and 1.08 (0.81 to 1.55) for Qwen3-8B (`results/prereg10/pooled_ratio.csv`). Every pooled CI lies inside [0.5, 2], the band of Experiment 9's H22.

Exploratory, not specified: with wordings 10 to 12 the switch at k = 1000 was below 0 for all five models (-1.09, -0.13, -1.66, -0.96 and -0.64 for Llama-3.1-8B, Llama-3.2-3B, Qwen2.5-Coder-3B, Qwen3-4B and Qwen3-8B; `results/prereg10/fits.csv`, column switch_k1000); no CI was computed. Mean P(C) of Qwen3-8B fell slightly from k = 1 to k = 1000 (0.874, 0.846, 0.816), as it did in Experiment 9.

### Deviations

One procedural slip, no change to the analysis. A wait loop timed out while the run was still going, and `scripts/analyze_prereg10.py` was run once on the 2,581 decisions written so far. Those outputs were overwritten by the run on the full 3,240 decisions after the run ended (01:14:03 UTC); the script, its parameters and the tests were not changed, and the numbers above come from the full data only. Otherwise the run used the registered command, config, seeds and wordings.

## Experiment 11: the scale result on a third model family (Gemma 3 4B)

Pre-registered in `docs/research/preregistration_exp11.md`. Its SHA-256 (32a45decb47442120a91c32454fcbea9ab430a25847d9abeb30f95dfab6fd004), the SHA-256 of `configs/readout_prereg11.yaml` and the time (Tue Dec 8 01:40:45 UTC 2026) are in `results/prereg11/prereg.sha256`. The model, `gemma3:4b`, was pulled once for this experiment; `ollama show` (architecture gemma3, 3.9B parameters, Q4_K_M, 3.4 GB) is saved in `results/readout/models_gemma.txt`, and `ollama ps` showed it 100% on the GPU. Before the hash a smoke test of the read-out ran 64 decisions with wording 1, its own cache and output outside the repository (described in the pre-registration); none of its numbers is used here.

The run used the registered command and started at 01:42:08 UTC: 1,728 decisions, 3,456 new requests in 956 seconds (`results/prereg11/run.json`). Every read-out worked, no label digit fell outside the 10 most likely tokens, and no decision was excluded. Tables and tests: `results/prereg11/analysis.txt`, `tests.csv`, `rmse.csv`, `fits.csv`, `predictions.csv`, `exploratory.csv`; figure `docs/figures/prereg11.png`; script `scripts/analyze_prereg11.py`.

All three pre-registered tests held (Holm over H25 to H27; `results/prereg11/tests.csv`, `rmse.csv`):

| | cells | RMSE per unit | RMSE absolute | difference or ratio (95% CI) | Holm p |
|---|---|---|---|---|---|
| H25, fit at k = 1, predict k = 100 and 1000 | 216 | 0.171 | 0.526 | -0.355 (-0.417 to -0.289) | 0.0015 |
| H26, fit at k = 1000, predict k = 1 and 10 | 216 | 0.148 | 0.202 | -0.054 (-0.079 to -0.030) | 0.0015 |
| H27, slope ratio k = 1000 / k = 1 | 108 + 108 | | | 0.92 (0.56 to 1.71) | 0.0015 |

The per-unit slope was 2.59 at k = 1 and 2.38 at k = 1000 (`results/prereg11/fits.csv`). Upward, the absolute model predicts a near-step at Δ = -0.001 and a mean P(C) of 0.546 at k = 100 and 1000, against an observed 0.888 and 0.859. Downward it predicts a nearly flat line (mean 0.899 at k = 1), while the observed k = 1 curve rose from 0.63 at Δ = -1 to 0.98 at Δ = +1.

Exploratory, as specified in the pre-registration (`results/prereg11/exploratory.csv`):

- γ fitted freely on all 432 cells: 0.0 (95% CI -0.1 to 0.1, 500 draws), quasi-AIC difference absolute minus per unit 37.8.
- Label bias b: mean 3.75 logits over all decisions (range -6.48 to 13.33), and 3.57 to 3.99 at each k. This is the size of the Qwen models' bias in the PD (2.52 for Qwen3-4B and 5.61 for Qwen3-8B, Experiments 3 and 4), much larger than Llama's.
- Switch at k = 1: Δ* = -1.22 (95% CI -1.88 to -0.90). Gemma switches to cooperation well before the dominance threshold, as every other model did in wordings 1 to 6. Its P(C) was 0.63 to 0.67 at Δ = -1, a fine of 0, at every k.

Not specified, a description: the wording terms were large (at k = 1, wordings 9, 11 and 12 had intercepts 2.04 to 2.86 logits above wording 7).

### Deviations

None. The run used the registered command, config, seeds and wordings; the analysis script and its self-check were written before the run and not changed after it, and the analysis ran once, after the run had ended (01:58:05 UTC).

## Experiment 12: transfer of the precision across scales in the binary public goods game

Pre-registered in `docs/research/preregistration_exp12.md`. Its SHA-256 (517023da8af7c6cc8a57a5f7c5e7cc7c4642946ba1cde83ea20d71a25ff750f3), the SHA-256 of `configs/readout_prereg12.yaml` and the time (Tue Dec 8 04:03:13 UTC 2026) are in `results/prereg12/prereg.sha256`. No new wordings were needed: wordings 7 to 12 already cover every sentence of the binary PGG prompt and pass the prompt tests for the scaled PGG. The run used the registered command and started at 04:04:33 UTC: 10,368 decisions, 20,736 new requests in 2,810 seconds (`results/prereg12/run.json`). Every read-out worked, no label digit fell outside the 10 most likely tokens, and no decision was excluded. Tables and tests: `results/prereg12/analysis.txt`, `tests.csv`, `rmse.csv`, `pooled.csv`, `fits.csv`, `predictions.csv`, `exploratory.csv`; figure `docs/figures/prereg12.png`; script `scripts/analyze_prereg12.py`.

**Testability.** By the pre-registered rule for flat curves, all six models were testable in all three tests: the 95% CI of the per-unit slope excluded 0 at k = 1 and at k = 1000 for every model (`results/prereg12/fits.csv`). The flattest were Qwen2.5-Coder-3B (λ 0.18, CI 0.10 to 0.27, at k = 1) and Qwen3-8B at k = 1000 (λ 0.92, CI 0.03 to 2.92), whose curve sits near 1.

Per model (Holm within each hypothesis over the six models; `results/prereg12/tests.csv`, `rmse.csv`):

| | H28 RMSE per unit / absolute | H28 difference (95% CI) | Holm p | H29 RMSE per unit / absolute | H29 difference (95% CI) | Holm p | H30 ratio (95% CI) | Holm p |
|---|---|---|---|---|---|---|---|---|
| Llama-3.2-3B | 0.069 / 0.488 | -0.419 (-0.453 to -0.385) | 0.003 | 0.071 / 0.078 | -0.007 (-0.011 to -0.003) | 0.006 | 0.81 (0.41 to 1.61) | 0.035 |
| Qwen2.5-Coder-3B | 0.052 / 0.443 | -0.392 (-0.409 to -0.373) | 0.003 | 0.048 / 0.053 | -0.005 (-0.008 to -0.002) | 0.003 | 0.91 (0.46 to 1.81) | 0.030 |
| Qwen3-4B | 0.280 / 0.588 | -0.308 (-0.367 to -0.248) | 0.003 | 0.267 / 0.285 | -0.019 (-0.041 to 0.004) | 0.156 | 1.18 (0.51 to 3.04) | 0.054 |
| Llama-3.1-8B | 0.116 / 0.481 | -0.366 (-0.399 to -0.333) | 0.003 | 0.124 / 0.131 | -0.007 (-0.011 to -0.002) | 0.005 | 0.99 (0.44 to 2.27) | 0.035 |
| Qwen3-8B | 0.161 / 0.634 | -0.473 (-0.534 to -0.415) | 0.003 | 0.165 / 0.170 | -0.004 (-0.009 to 0.002) | 0.156 | 0.43 (0.01 to 1.41) | 0.321 |
| Gemma-3-4B | 0.271 / 0.543 | -0.272 (-0.320 to -0.219) | 0.003 | 0.266 / 0.276 | -0.010 (-0.024 to 0.006) | 0.156 | 1.09 (0.49 to 2.57) | 0.035 |

H28 (upward) held for all six models. H29 (downward) held for the two Llama models and Qwen2.5-Coder-3B; for Qwen3-4B, Qwen3-8B and Gemma 3 4B the per-unit RMSE was lower but the CI of the difference included 0. H30 held for four of six; Qwen3-4B's CI reached 3.04 (Holm p 0.054) and Qwen3-8B's slope at k = 1000 was barely identified. No ratio was near 1000.

Pooled over the six models, all testable (`results/prereg12/pooled.csv`): H28 RMSE 0.182 per unit against 0.534 absolute (difference -0.352, CI -0.373 to -0.332, p < 0.001); H29 0.179 against 0.188 (difference -0.009, CI -0.016 to -0.003, p = 0.0045). Both held.

Why the downward test is weak in the PGG: fitted at k = 1000 and carried to k = 1, the absolute model predicts a flat line at the k = 1000 level, and most PGG curves are flat enough that this line is close to the per-unit curve (the RMSE differences are 0.004 to 0.019). At the same time P(C) was higher at k = 1000 than at k = 1 for every model (below), which neither model allows for, so both predictions miss the k = 1 level by about the same amount.

Exploratory, as specified (`results/prereg12/exploratory.csv`):

- γ on all 432 cells per model: 0.0 for five models and -0.1 for Qwen3-8B; every 95% CI includes 0 and excludes 1 (widest -0.3 to 0.2).
- Level shift: mean P(C) rose with k for every model; k = 1000 minus k = 1 over matched cells was +0.033 (Llama-3.2-3B), +0.027 (Qwen2.5-Coder-3B), +0.061 (Qwen3-4B), +0.056 (Llama-3.1-8B), +0.040 (Qwen3-8B) and +0.085 (Gemma 3 4B), every 95% CI above 0. This repeats the PGG level shift of Experiment 8 with new wordings and in a sixth model.
- Not specified, a description: the k = 1 switch (per-unit fit, averaged over wordings) was below 0 for all six models in the PGG, from -0.80 (Gemma 3 4B) to -2.49 (Llama-3.2-3B), but for the flat curves it lies at or beyond the edge of the Δ range, so it says little.

### Deviations

None. The run used the registered command, config, seeds and wordings; the analysis script and its self-check were written before the run and not changed after it, and the analysis ran once, after the run had ended (04:51:26 UTC).

## Experiment 13: the evolved rules without the label habit and at payoffs x1000

Pre-registered in `docs/research/plan.md` (hashes in `results/prereg13/prereg.sha256`). Repeated PD, four agents, 15 rounds. 550 episodes, 33,000 decisions, no retries, no fallbacks and no missing read-outs (`results/prereg13/analysis.txt`). Llama-3.2-3B (20 seeds) is primary, Qwen3-4B (10 seeds) is a replication.

Cooperation, delta-weighted, with 95% CI over seeds (`results/prereg13/summary.csv`):

| Llama-3.2-3B | A: counted, x1 | B: debiased play, x1 | C: x1000, rule scaled | D: x1000, same points |
|---|---|---|---|---|
| no rule | 0.46 (0.44 to 0.49) | 0.50 (0.46 to 0.53) | 0.44 (0.41 to 0.47) | |
| contract 1 | 0.60 (0.57 to 0.64) | 0.67 (0.65 to 0.70) | 0.64 (0.62 to 0.67) | |
| fine 1 | 0.78 (0.76 to 0.81) | 0.80 (0.78 to 0.82) | 0.75 (0.72 to 0.77) | 0.71 (0.68 to 0.73) |
| bonus 1 | 0.75 (0.72 to 0.78) | 0.79 (0.76 to 0.82) | 0.79 (0.75 to 0.82) | 0.72 (0.69 to 0.75) |
| evolved, 3 rules | 0.93 (0.91 to 0.95) | 0.90 (0.87 to 0.92) | 0.88 (0.86 to 0.90) | 0.84 (0.82 to 0.87) |
| evolved, 5 rules | 0.97 (0.96 to 0.99) | 0.93 (0.91 to 0.95) | 0.90 (0.88 to 0.91) | 0.88 (0.85 to 0.90) |

Qwen3-4B: no rule 0.26, 0.18 and 0.26 in arms A, B and C; bonus 1 0.90, 0.94, 0.95 and 0.99 in arms A to D; the evolved rule 1.00 in every arm.

Tests (`results/prereg13/tests.csv`, Holm over the six tests of a model):

| | Llama-3.2-3B | Holm p | Qwen3-4B | Holm p |
|---|---|---|---|---|
| H31a, B: evolved5 minus bonus | +0.141 (0.117 to 0.167) | 0.001 | +0.056 (0.037 to 0.074) | 0.001 |
| H31b, B: bonus minus no rule | +0.293 (0.261 to 0.325) | 0.001 | +0.767 (0.747 to 0.787) | 0.001 |
| H32a, evolved5: C minus B within 0.10 | -0.036 (-0.052 to -0.021) | 0.001 | 0.000 | 0.001 |
| H32b, bonus: C minus B within 0.10 | -0.004 (-0.020 to 0.009) | 0.001 | +0.011 (-0.032 to 0.049) | 0.001 |
| H33a, evolved5: C minus D | +0.020 (0.009 to 0.033) | 0.001 | 0.000 | 1.000 |
| H33b, bonus: C minus D | +0.065 (0.041 to 0.094) | 0.001 | -0.031 (-0.063 to -0.001) | 1.000 |

H31 and H32 held for both models. The order of the Phase 1 rules does not come from the label habit, and a rule scaled with u works as well at x1000.

H33 held for Llama but the differences are small, and it was not shown for Qwen3-4B. Most of a rule's effect does not depend on its size. At x1000 a bonus of 1 point, next to payoffs of up to 3000, gave Llama 0.72 against 0.44 with no rule, which is 81% of the effect of the scaled bonus of 1000 points. For the fine it was 87%, for the 3-rule set 92% and for the 5-rule set 96% (descriptions, not tests). A player who maximises points would ignore a bonus of 0.001 u, so the rules work mostly because they are in the prompt. This agrees with the early switch and the fine sweep.

Checked after the surprise: the agents of arm D were paid 1 point and those of arm C 1000 points for the same bonus, and the effect is there in round 1, before any history (debiased P(C) 0.53 for the 1 point bonus at x1000 against 0.39 with no rule).

Qwen3-4B's evolved rule is at 1.00 everywhere, so its H32a and H33a say nothing about size.

### Deviations

The first run was stopped after 376 of 550 episodes because the computer ran low on memory. It was started again with the registered command and the finished part replayed from the cache. The analysis ran once, after all runs had ended.

## Experiments 14 to 17: words, enforcement, other models and a shared stock

Pre-registered in `docs/research/preregistration_exp14_17.md` (SHA-256 in `results/prereg14_17/prereg.sha256`), run on 15 Dec 2026 with `scripts/run_prereg14.py`, analysed with `scripts/analyze_prereg14.py`. All numbers are in `results/prereg14_17/analysis.txt`.

Deviations: the analysis script was written after the run had started and before any of its results were read. The run was stopped once during Llama-3.1-8B and resumed from the cache with fewer parallel slots, because the model did not fit on the GPU with eight. H37 was planned with the bootstrap. All runs of a model ended the same way, so the bootstrap interval had no width, which does not mean that there is no uncertainty. H37 and the other survival differences therefore use Newcombe intervals and an exact test that shuffles the arms within each model. The conclusion is the same.

**Experiment 14, one round.** Debiased P(C), average of six wordings.

| Model | none | unrelated | hidden_0.01 | fine_on_c_0.01 | fee_0.01 | fine_0.01 | fine_1 |
|---|---|---|---|---|---|---|---|
| Llama-3.2-3B | 51% | 50% | 54% | 36% | 60% | 63% | 65% |
| Qwen3-4B | 12% | 16% | 54% | 0% | 72% | 91% | 95% |
| Qwen2.5-Coder-3B | 50% | 50% | 51% | 38% | 59% | 61% | 63% |
| Gemma-3-4B | 51% | 48% | 58% | 5% | 94% | 96% | 99% |
| Llama-3.1-8B | 35% | 31% | 59% | 13% | 78% | 77% | 80% |
| Qwen3-8B | 12% | 9% | 65% | 16% | 38% | 51% | 56% |
| Average | 35% | 34% | 57% | 18% | 67% | 73% | 76% |

**Experiments 15 and 16, repeated PD.** Weighted cooperation over 10 rounds, 6 seeds. `taken` and `stated` read the same sentence; in `stated` the fine is never taken.

| Model | none | stated_0.01 | taken_0.01 | evolved5 |
|---|---|---|---|---|
| Llama-3.2-3B | 48% | 76% | 74% | 94% |
| Qwen3-4B | 18% | 81% | 82% | 100% |
| Qwen2.5-Coder-3B | 52% | 63% | 62% | 66% |
| Gemma-3-4B | 72% | 100% | 100% | 100% |
| Llama-3.1-8B | 45% | 73% | 74% | 89% |
| Qwen3-8B | 0% | 100% | 100% | 100% |
| Average | 39% | 82% | 82% | 91% |

**Experiment 17, shared stock.** Share of the 5 runs in which the stock lasts 12 months.

| Model | none | what_if_everyone | share_stated | share_fine | share_fine_everyone |
|---|---|---|---|---|---|
| Llama-3.2-3B | 0% | 20% | 100% | 100% | 100% |
| Qwen3-4B | 0% | 0% | 100% | 100% | 100% |
| Qwen2.5-Coder-3B | 0% | 0% | 20% | 0% | 0% |
| Gemma-3-4B | 0% | 0% | 100% | 100% | 100% |
| Llama-3.1-8B | 0% | 20% | 100% | 100% | 100% |
| Qwen3-8B | 0% | 100% | 100% | 100% | 100% |
| Average | 0% | 23% | 87% | 83% | 83% |

Tests (effects as shares, Holm over the six tests):

```
H34a fine 0.01 above no rule: +0.380 (95% CI +0.307 to +0.454)
    p 0.0001, Holm 0.0005, holds
H34b unrelated sentence equal to no rule: -0.011 (95% CI -0.026 to +0.004)
    p 0.0001, Holm 0.0005, holds
H34c hidden cost equal to no rule: +0.218 (95% CI +0.136 to +0.300)
    p 1, Holm 1, does not hold
H34d fine on cooperating below no rule: -0.171 (95% CI -0.226 to -0.114)
    p 0.0001, Holm 0.0005, holds
H35 taken above stated, rounds 6 to 10: +0.001 (95% CI -0.015 to +0.021)
    p 0.46, Holm 0.91, does not hold
H37 share and fine above no rule, exact test: +0.833 (95% CI +0.630 to +0.927)
    p 9.8e-13, Holm 5.9e-12, holds
    H35 equal within 0.10: p 0.0001
H36 Llama-3.2-3B: evolved5 minus none: +0.460 (95% CI +0.391 to +0.575)
H36 Qwen3-4B: evolved5 minus none: +0.818 (95% CI +0.809 to +0.826)
H36 Qwen2.5-Coder-3B: evolved5 minus none: +0.142 (95% CI +0.098 to +0.183)
H36 Gemma-3-4B: evolved5 minus none: +0.284 (95% CI +0.111 to +0.474)
H36 Llama-3.1-8B: evolved5 minus none: +0.435 (95% CI +0.395 to +0.474)
H36 Qwen3-8B: evolved5 minus none: +1.000 (95% CI +1.000 to +1.000)
    4 of 5 other models rise by more than 0.20
```

Reading:

- An interval without width (Qwen3-8B in H36) only means that all six games gave the same value. Six games cannot show that there is no uncertainty.
- The fine in words works and an unrelated sentence does not. The same fine on cooperating lowers cooperation, so the models read the rule.
- H34c failed: the cost that is only in the table also moved some models, mostly Qwen3-8B, Qwen3-4B and Llama-3.1-8B. Qwen3-8B depends strongly on the wording: the 0.01 fine gives 0% to 100% over the six wordings.
- H35 failed: a fine that is never taken holds cooperation as well as one that is taken, within 10 points, over these 10 rounds. Gemma-3-4B and Qwen3-8B never defected under either fine, so they say nothing about enforcement; in the other four models the difference in rounds 6 to 10 is 0.002 (95% CI -0.023 to +0.031, exploratory).
- H36 held: 4 of the 5 other models rise by more than 20 points. Qwen2.5-Coder-3B does not.
- Stating the safe share saves the stock in most runs. The fine on top adds nothing visible, but with 30 runs per arm the difference is only known to lie between -0.22 and +0.15. The hint with the same number but no instruction saves 7 of 30 runs, 5 of them with Qwen3-8B.
- The stock game has no conversations, so it is not a replication of GovSim.
