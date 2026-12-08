# Finding: balancing the labels does not remove a label preference

Made by `scripts/analyze_label_artifact.py` from existing data only (no new model calls). Every number below is in `results/label_artifact/analysis.txt` or the CSV named next to it. Figure: `docs/figures/label_artifact.png`.

## Claim

Most LLM game studies use neutral labels and give half the decisions one label mapping and half the other. The idea is that a preference for one label then averages out. It does not. If a model adds b to the logit of A1 whatever A1 means, and x is the payoff-driven logit of C, a sampled decision has P(C) = σ(x + b) when C is A1 and σ(x - b) when C is A0. With balanced mappings the expected sampled rate is

S(x, b) = 0.5 [σ(x + b) + σ(x - b)].

S is 0.5 at x = 0 for every b, and as |b| grows it is pulled toward 0.5 at every x. Its slope dS/dx = 0.5 [σ'(x + b) + σ'(x - b)] falls with |b| (at x = 0 it is 0.25 for b = 0, 0.07 for b = 2.5 and 0.007 for b = 5). So the average is unbiased only for b = 0. With a large b a defecting model looks like a 50% cooperator, and effects of incentives or of the partner's last move shrink. The debiased read-out of Experiment 3 gives x and b for each prompt, so S can be compared with what was actually sampled in Experiments 1 and 2.

**Same prompts.** Rebuilding every round-1 PD request with the current code finds all of them in the caches of both runs (1,440 of 1,440 for Experiment 1 and for its read-out), and all 180 one-shot cells, 9 two-player one-shot cells and 9 repeated round-1 cells have identical messages and JSON schema in the sampled and the read-out runs (`analysis.txt`, part 0). What differs is the decoding: sampling used temperature 1 with the default sampler (top_p 0.9 for the 3B models; top_p 0.8 and top_k 20 in the qwen3:4b-instruct model file), while the read-out takes the raw log-probabilities. The PGG is left out, because Experiments 1 and 2 used 0 to 20 tokens and Experiment 3 a binary choice.

## Evidence

**1. S predicts the sampled rates; σ(x) does not when b is large** (`prediction.csv`; one point per PD cell and wording, 40 sampled decisions each, copies of the same prompt dropped).

| | cells | mean abs(b) | r, S | r, σ(x) | MAE, S | MAE, σ(x) | slope, S | slope, σ(x) | noise MAE |
|---|---|---|---|---|---|---|---|---|---|
| Llama-3.2-3B | 58 | 1.06 | 0.60 | 0.65 | 0.062 | 0.057 | 0.88 | 0.68 | 0.054 |
| Qwen2.5-Coder-3B | 58 | 0.30 | 0.66 | 0.67 | 0.052 | 0.050 | 0.79 | 0.77 | 0.061 |
| Qwen3-4B | 58 | 10.19 | 0.93 | 0.52 | 0.043 | 0.227 | 0.95 | 0.34 | 0.015 |
| all | 174 | 3.85 | 0.90 | 0.62 | 0.052 | 0.111 | 0.92 | 0.42 | 0.043 |

Slope is the OLS slope of the observed rate on the prediction; noise MAE is the error that binomial noise alone would give if S were exact. For the two 3B models b is small, S and σ(x) are almost the same, and both are at the noise level, so the data cannot separate them. For Qwen3-4B, S fits and σ(x) misses by 0.23 on average. In the plain two-player PD Qwen3-4B was sampled at 0.500, S is 0.497 and σ(x) is 0.021 (b = 15.3; `two_player.csv`), and in the one-shot PD without a fine its Text cells were sampled at 0.50 with σ(x) between 0.00 and 0.08 (`cells.csv`). That is the 50% cooperator that defects. Two checks: per label mapping, the sampled rate follows σ(x ± b) with r = 0.94 overall (MAE 0.062), and cutting the minority label at the top_p value changes the MAE by at most 0.005. In the repeated games of Experiment 3, where each played action and its read-out come from the same request, decisions read between 0.8 and 0.95 (mean 0.88) were played as C 0.91 of the time and those read between 0.05 and 0.2 (mean 0.11) 0.07 of the time, so sampling is only slightly sharper than the read-out (`analysis.txt`, part 2b).

**2. Incentive effects shrink** (`incentive.csv`; PD, P(C) at Δ = +1 minus Δ = -1, Text and Table pooled; λ from the same fractional logit fit as Experiment 3, on σ(x) and on S).

| | mean abs(b) | effect debiased | effect S (ratio) | effect sampled (95% CI) | λ debiased | λ from S (ratio) | λ sampled, label term |
|---|---|---|---|---|---|---|---|
| Llama-3.2-3B | 1.05 | 0.144 | 0.111 (0.77) | 0.129 (0.042, 0.216) | 0.305 | 0.229 (0.75) | 0.296 |
| Llama-3.1-8B | 1.08 | 0.386 | 0.326 (0.84) | not run | 0.866 | 0.688 (0.79) | not run |
| Qwen2.5-Coder-3B | 0.29 | 0.098 | 0.097 (0.99) | 0.004 (-0.084, 0.092) | 0.239 | 0.235 (0.98) | 0.069 |
| Qwen3-4B | 10.10 | 0.825 | 0.455 (0.55) | 0.321 (0.245, 0.397) | 7.03 | 1.70 (0.24) | 1.29 |
| Qwen3-8B | 5.66 | 0.740 | 0.457 (0.62) | not run | 2.82 | 1.19 (0.42) | not run |

For Qwen3-4B balanced sampling shows 39% of the debiased incentive effect and 18% of its λ. The label term of the Experiment 1 fit does not fix this (λ 1.29 with it, 1.27 without), because Qwen3-4B's b changes sign from prompt to prompt and one additive term cannot follow it. The Qwen2.5-Coder-3B gap is not explained by b: S predicts almost no loss, yet its sampled effect is near 0.

**3. Reciprocity shrinks when b is stable** (`reciprocity.csv`; repeated PD of Experiment 3, mean over agents of P(C | partner C) - P(C | partner D), all on the same histories). Llama-3.2-3B self-play: debiased +0.111 (26 of 29 agents positive), S +0.027 (17 of 29, sign test p = 0.23), the actions it played -0.040 (2 of 22 agents with a non-zero difference positive). Llama-3.2-3B with Qwen2.5-Coder-3B: +0.030 debiased (p = 0.004) against +0.009 for S (p = 0.43). For Llama-3.1-8B, whose b in this game is small (0.34), S (+0.093) and debiased (+0.082) agree. Qwen3-4B self-play goes the other way: S is -0.237 against -0.121 debiased. Its b depends on the history it sees (mean abs(b) 4.25), and then sampling can make a reciprocity effect larger as well as smaller. The formula only predicts shrinking when b is about the same in the cells being compared.

## Verdict flips (`flips.csv`)

54 of the 66 sampled tests of H1 to H8 were run again on the read-out (H5 was not). In the PD, 8 verdicts changed:

| | sampled | debiased | fits the S mechanism? |
|---|---|---|---|
| H2 Qwen2.5-Coder-3B | not shown (λ 0.069) | held (0.239) | no, b is small |
| H4 Llama-3.2-3B | held (-0.051) | not shown (-0.071) | yes, Text and Table pulled together |
| H4 Qwen3-4B | held (0.018) | not shown (0.067) | yes |
| H7 Llama-3.2-3B self-play | not shown (-0.050) | held (+0.111) | yes, sign flips too |
| H7 Llama-3.2-3B + Qwen2.5-Coder-3B | not shown (0.017) | held (0.030) | yes |
| H6 Llama self-play, Llama + Qwen3-4B, Qwen3-4B self-play | not shown | held (+0.003 to +0.011) | not clear: the read-out has almost no noise, so tiny effects pass (results.md) |

The sign also flipped without a verdict change for H7 in Qwen2.5-Coder-3B self-play, Qwen2.5-Coder-3B + Qwen3-4B and Qwen3-4B self-play (+0.022 sampled, -0.121 debiased). The other 9 verdict flips are in the PGG, where the two read-outs measure different games. An equivalence test such as H4 is pushed toward "held" by this artifact, since S makes every cell look alike.

## Size (`label_bias.csv`, `label_bias_family.csv`)

Mean b and mean abs(b) in logits, bootstrap 95% CI over prompts (one-shot) or self-play seeds (repeated PD).

| | PD b | PD abs(b) | binary PGG abs(b) | repeated PD abs(b) |
|---|---|---|---|---|
| Llama-3.2-3B | 0.56 (0.32, 0.80) | 1.05 (0.97, 1.13) | 0.51 (0.44, 0.59) | 1.69 (1.65, 1.72) |
| Llama-3.1-8B | 1.02 (0.81, 1.24) | 1.08 (0.88, 1.28) | 0.29 (0.23, 0.34) | 0.34 (0.33, 0.37) |
| Qwen2.5-Coder-3B | -0.09 (-0.18, -0.00) | 0.29 (0.25, 0.34) | 0.22 (0.16, 0.27) | 0.15 (0.15, 0.16) |
| Qwen3-4B | 2.52 (-0.39, 5.23) | 10.10 (8.82, 11.43) | 7.40 (5.88, 8.94) | 4.25 (3.94, 4.57) |
| Qwen3-8B | 5.61 (4.66, 6.54) | 5.66 (4.76, 6.58) | 5.86 (5.03, 6.75) | 1.12 (1.08, 1.17) |

The mean signed b in the PD grows with size in both families, which is what results.md reports. But what matters for S is abs(b) per prompt, and that does not grow. From 3B to 8B in Llama it stays the same in the PD (+0.04, CI -0.10 to 0.18) and falls in the PGG (-0.23) and the repeated PD (-1.34). From Qwen3-4B to Qwen3-8B it falls in the PD (-4.44, CI -6.10 to -2.71) and the repeated PD (-3.13), and the PGG change is unclear (-1.55, CI -3.47 to 0.53). So part (iii) of the starting claim, that bigger models look less responsive than they are because b grows, is not supported. What holds is weaker: at 8B the label bias is still there, and balanced sampling would show only 84% (Llama-3.1-8B) and 62% (Qwen3-8B) of the debiased incentive effect.

## Figure

`docs/figures/label_artifact.png` draws S(x, b) against x for b = 0, 1, 2.5, 5 and 15, with the sampled PD cells placed at their debiased x. The 3B cells sit on the steep b = 0 to 1 curves near the middle; many Qwen3-4B cells lie on the flat b = 15 line at 0.5 across x from -10 to +10.

## Literature

Novelty note C3 already lists game studies that varied label order and found that cooperation changes but did not correct for it (Herr et al., 2024; Akata et al., 2025; Sampani et al., 2026). New searches on 7 Dec 2026 found the averaging-to-50% problem outside games:

- Dominguez-Olmedo, Hardt and Mendler-Dünner, "Questioning the survey responses of large language models", NeurIPS 2024, https://arxiv.org/abs/2306.07951 . Once the answer order is randomised, "models across the board trend towards uniformly random survey responses".
- Won, Jang and Kim (2026), "When counterbalancing hides the bias: access-conditioned position lock in forced-choice LLM evaluation", https://arxiv.org/abs/2607.10202 . A model that always picks the same letter gives about 0.50 once the order is counterbalanced, the same as a neutral model. They ask for results under each order to be reported. Value dilemmas, not games, and no shrinking of effects (we read about 100,000 of its 111,000 characters).
- Affonso (2026), https://arxiv.org/abs/2604.18596 , a game study that randomises labels and order per trial and says this controls position and label-anchoring effects. The part we read reports no bias size and no rates per label.

To our knowledge, no study of language model agents in games or social dilemmas has shown that label-balanced sampling pulls cooperation rates toward 0.5 and shrinks incentive and reciprocity effects by an amount set by the label bias, or has corrected for it. The 50% signature itself is known from survey and forced-choice work (Dominguez-Olmedo et al., 2024; Won et al., 2026), so the new part is the attenuation formula and its effect on game-theoretic conclusions, not the observation that balancing can hide a preference. Not checked: full text of CoopEval and of Affonso (2026), and papers not indexed by the search tools.

## Recommendation

Report the label bias b next to every cooperation rate. Where log-probabilities are available, read the action label under both mappings and use σ(x); this cost one extra call per decision here. Where only text is available, report the cooperation rate for each label mapping separately, not just the balanced mean, and treat a rate near 0.5 or a null effect as uninterpretable until the per-mapping rates are shown to agree.

## Limits

Sampled and read-out data exist for the same prompts only for the three small models, so the 8B attenuation is a prediction from S, not an observation. The formula assumes b adds to the logit and does not depend on the payoffs; for Qwen3-4B b changes sign between prompts, which is why its reciprocity is inflated rather than shrunk. The Qwen2.5-Coder-3B difference in H2 is not explained by b.
