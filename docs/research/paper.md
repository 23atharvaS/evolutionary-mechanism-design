# Largely scale-free but not strategically invariant: how small language models respond to the payoffs of one-shot social dilemmas

Stevens 800A research project, December 2026.

## Abstract

Mechanism design for language model agents assumes that the agents respond to incentives. We test what in the payoffs five small open models (3B to 8B parameters, two families), and in a final replication a model of a third family, respond to in one-shot prisoner's dilemma (PD) and public goods games. A fine on defection is moved in small steps across the point where cooperation becomes dominant, and the payoffs are then rescaled, shifted or rewritten. Because sampled answers mostly followed a preference for one of the two neutral action labels, we read the probability of each label under both label orders, which removes an additive label preference. The main result held in pre-registered tests with new wordings: the choices are scale-free. Multiplying every payoff by up to 1000 changes the steepness of the choice curve far less than a precision fixed per point predicts, when the gain from cooperating is measured in units of the game's own incentive; the fitted exponent of the scale factor was between -0.1 and 0.1 in all 10 model and game pairs, in the original experiment and in a pre-registered replication. In two further pre-registered tests, a precision estimated at one scale predicted choices at a scale 1000 times larger or smaller better unchanged than rescaled. Upward the test separated the two models for three of five language models; downward, the direction designed to separate the steep Qwen3 curves, it held for all five (pooled RMSE 0.14 against 0.20), and the fitted slope changed by a factor of 0.92 to 1.45 rather than 1000. A pre-registered replication on Gemma 3 4B, a third family, passed all three transfer tests (both directions and the slope ratio, 0.92). In the binary public goods game, with all six models, the upward transfer held for every model, the downward one for three (the flat public goods curves give it little power) and pooled, and the slope ratio for four. To our knowledge this is the first such transfer test for language model agents. Logit quantal response fits to language model agents should therefore measure the precision per unit of the game's incentive, not per point. A second result: in the one-shot PD every model switched to cooperation before the dominance threshold, while defection still paid more, in two independent sets of wordings, the second in a pre-specified test; in a third set, in an exploratory fit, one model did not. Two results are secondary. The label preference is a serious measurement problem: one model chose the same label in all 240 one-shot decisions, which looked like 50% cooperation and was in fact defection. And the models are not invariant to strategically equivalent payoff changes, but not in a stable way: a rise in cooperation with Rapoport's cooperation index K in one experiment was not confirmed out of sample, and making every payoff negative raised cooperation in the public goods game for three models and did not raise it in the PD for any.

## 1. Introduction

A mechanism designer changes the payoffs of a game so that the players' own interest points toward the outcome the designer wants. Our project searches for such rules (fines, bonuses, contracts and reputation) for groups of language model agents in social dilemmas. This only makes sense if the agents respond to payoffs in a predictable way; otherwise a rule may work in the search for the wrong reason, or not work at all.

This report asks what in the payoffs the agents respond to. In a one-shot game, a fine on defection makes cooperation dominant once it exceeds what defecting gains, so game theory predicts a step at that threshold. We move the fine in small steps around it and ask where the models switch and how sharply. We then change the payoffs in ways that standard theory says should not matter, or should matter in a known way: multiplying every payoff by a constant should make a quantal responder sharper, and adding points to every outcome where the other player cooperates changes no incentive.

We ran twelve experiments on three small open models (Llama-3.2-3B, Qwen2.5-Coder-3B and Qwen3-4B), two 8B models of the same families (Llama-3.1-8B and Qwen3-8B) from Experiment 3 on, and Gemma 3 4B from a third family in Experiment 11.

- Experiments 1 and 2 move the gain from cooperating in one-shot PD and public goods (PGG) games, with the fine in words (Text) or folded into the payoff table (Table), and let two agents play the plain game once or repeatedly.
- Experiments 3 and 4 repeat this with a read-out of the label probabilities under both label orders, which removes the label preference that dominated the sampled answers, and then state the points of each action directly.
- Experiment 5 multiplies every payoff by k = 10, 100 or 1000, or adds c = 10 or 100, to test absolute against proportional payoff use.
- Experiment 6 adds a = 2, 6 or 18 points to every outcome in which the other player cooperates, which changes no incentive but raises Rapoport's cooperation index K.
- Experiments 7 and 8 are pre-registered. Experiment 7 tests the K effect of Experiment 6 and the effect of negative points with new wordings; Experiment 8 tests the scale result of Experiment 5 with the same new wordings, and the early switch on the k = 1 cells already collected in Experiment 7.
- Experiments 9 and 10, also pre-registered, estimate the precision at one payoff scale and test whether it transfers to a scale 1000 times larger (9) or smaller (10), each with a new set of wordings.
- Experiment 11, pre-registered, repeats both transfer tests on Gemma 3 4B, a model from a third family.
- Experiment 12, pre-registered, repeats the transfer tests in the binary PGG with all six models.

To our knowledge, this is the first study that moves a fine on defection across the one-shot dominance threshold in both a PD and a PGG and locates the switch with a logit quantal response fit. Mehta (2026) found cooperation under a subsidy below the threshold in a repeated PD; we find the same direction in one-shot games. Multiplying all payoffs changes cooperation in model-specific directions (Huynh et al., 2026) or not at all (Kundu et al., 2026), but these studies fit no choice model across scales, and we know of none that also shifts the payoffs at a fixed scale. The logit precision λ has payoff units, so it is not comparable across payoff scales (McKelvey and Palfrey, 1995; Pechon-Elkins and Chun, 2026). Pechon-Elkins and Chun (2026) report a payoff-normalised λ without testing whether it transfers, and Mehta (2026, Proposition 1) predicts that rescaling the payoffs divides the fitted λ but did not test this on a pure rescale. To our knowledge, Experiments 9 and 10 are the first test for language model agents of whether a λ fitted at one payoff scale predicts play at a scale 100 and 1000 times larger or smaller, and so a test of Mehta's Proposition 1. Nor do we know of a game study with language model agents that removes the label preference by reading label probabilities under both mappings; earlier studies varied option order or labels and found that cooperation changes (Herr et al., 2024; Akata et al., 2025; Sampani et al., 2026).

The main findings, in order of strength, are these. The choices are scale-free: a precision fixed per unit of the game's incentive u fits better than one fixed per point for every model and game (clearly for 8 of the 10 pairs), and the slope changed far less than the scale in five pre-registered tests, including a transfer from k = 1000 down to k = 1 that held for all five models, a replication on a third model family, and a transfer test in the PGG. In the one-shot PD the models switch to cooperation before the threshold in wordings 1 to 6; in an exploratory fit on wordings 7 to 9, one model did not. Label preference can make a defecting model look like a 50% cooperator. Strategically equivalent payoff changes move behaviour, but not in a stable way.

## 2. Related work

CoopEval (Tewolde et al., 2026) evaluates language model agents in one-shot social dilemmas with and without mechanisms; we use its PD payoffs (2, 3, 0, 1), its neutral labels and its binary PGG. Akata et al. (2025) study finitely repeated 2x2 games with language models, and Lorè and Heydari (2024) find that contextual framing can dominate game structure for some models. Whether a fine works through its price or through what it signals goes back to Gneezy and Rustichini (2000), whose small fine for late pick-up increased lateness. Our PGG parameters (four players, 20 tokens, marginal per capita return 0.4) come from Fehr and Gächter (2000), and Andreoni (1995) showed that framing the same public good differently changes cooperation.

Several studies change the size of the payoffs in language model games. Huynh et al. (2026) multiply the payoffs of a repeated PD by factors from 0.01 to 1000 and find that cooperation changes in model-specific and sometimes opposite directions. Kundu et al. (2026) find that multiplying a one-shot PD by 3 or 10 has no qualitative effect, and that a bonus for being cooperated with moves the point where models start to cooperate in their similarity design. Mehta (2026) shows that positive affine payoff changes leave the play of a model that derives the equilibrium unchanged and divide its fitted precision, and ran one game in which payoffs were rescaled and shifted while the wording also changed. Human tests of payoff scale in the logit QRE (McKelvey et al., 2000; Goeree et al., 2003) are discussed in Section 6, and noise scaled to the range of outcomes has a precedent in individual choice under risk (Wilcox, 2011). People judge the same saving differently depending on the price it is part of (Tversky and Kahneman, 1981), and in learning tasks both people (Bavard et al., 2018) and language models (Hayes et al., 2025) encode values at least partly relative to the range of outcomes; this range adaptation is the model behind our range-normalised logit.

For the model of noisy choice we use the logit quantal response equilibrium of McKelvey and Palfrey (1995). For the repeated games we compare play with the strategies studied by Dal Bó and Fréchette (2011). For the PD payoff structure we use the cooperation index K = (R - P)/(T - S) (Rapoport and Chammah, 1965; Rapoport, 1967). In one-shot human experiments its link to cooperation is not settled: in a meta-study, the risk of being exploited predicted one-shot cooperation best (Mengel, 2018), while in three large experiments cooperation rose with efficiency and with K (Gächter et al., 2024). For the label problem we follow contextual calibration (Zhao et al., 2021) and the debiasing of option labels in multiple choice by Zheng et al. (2024), who found that models give extra probability to some option labels before reading the options.

## 3. The game model

The games and their equilibria are written out in `docs/game_model.md`; this section gives what the experiments need.

**Prisoner's dilemma.** Two players choose C or D. Payoffs are R = 2 (both C), T = 3 (D against C), S = 0 (C against D) and P = 1 (both D). D pays exactly 1 more than C whatever the other player does, so D is strictly dominant and mutual defection is the only Nash equilibrium. The incentive unit is u = 1.

**Public goods game.** Four players each have e = 20 tokens and choose how many to put into a pool. The pool is multiplied by 1.6 and shared equally, so a player gets (20 - c) + 0.4 x (total contribution). Keeping a token is worth 1 and giving it returns 0.4, so giving nothing is dominant and the only Nash equilibrium is that nobody gives. Giving all 20 instead of nothing costs u = e(1 - 0.4) = 12 points. The binary PGG of Experiments 3 and 4 allows only giving all or nothing, as in CoopEval. With two players (Experiment 2) a multiplier of 1.6 would not be a dilemma, so we use 1.5 (MPCR 0.75, u = 5).

**The fine.** A fine of p units of u is charged for defecting: p points in the PD, and 0.6p points per token kept in the PGG. The gain from cooperating is then

Δ = p - 1 (in units of u),

the same against any move of the others. For Δ < 0 defection is dominant and for Δ > 0 cooperation is dominant, so the one-shot Nash prediction is a step at Δ = 0. We use nine levels, Δ = -1, -0.5, -0.25, -0.1, 0, +0.1, +0.25, +0.5 and +1; Δ = -1 is a fine of 0.

**Logit QRE.** As a model of noisy play we use the logit quantal response equilibrium (McKelvey and Palfrey, 1995). Because the gain from C does not depend on the others, it needs no fixed point and becomes

P(C) = 1 / (1 + exp(-λ(Δu + β))),

where λ is the precision (λ to infinity gives the Nash step) and β is a bias toward C in points. The switch point, where P(C) = 0.5, is Δ* = -β/u.

**Payoff changes.** Scaling multiplies (R, T, S, P) by k, so u = k; shifting adds c to all four; a column shift adds a to R and T. A column shift keeps T - R and P - S, so the expected gain of C over D is still Δu for any belief, and best responses, the Nash equilibrium and the logit QRE do not change, but Rapoport's index K = (R - P)/(T - S) = (1 + a)/(3 + a) rises (0.33 to 0.905 for a = 0 to 18) together with the payoff range T - S. The control b = -2 subtracts 2 from S and P: the K and range of a = 2, but negative points.

With λ fixed per point, scaling by k multiplies the slope in Δ by k and moves the switch Δ* = -β/(ku) toward 0, while shifts and column shifts change nothing. We compare this absolute model with three others of the form P(C) = 1/(1 + exp(-(λx + b))): per unit u, x = Δ, which scaling does not change; range-normalised, x = Δu/(T - S); and, added after the Experiment 6 results, a scale-free model with a bias in K.

## 4. Method

**Models.** Llama-3.2-3B, Qwen2.5-Coder-3B and Qwen3-4B (Ollama tags `llama3.2:3b`, `qwen2.5-coder:3b` and `qwen3:4b-instruct`), and for Experiments 3 to 10 also Llama-3.1-8B and Qwen3-8B (`llama3.1:8b`, `qwen3:8b` with thinking off). Experiment 11 uses Gemma 3 4B (`gemma3:4b`, Q4_K_M, `results/readout/models_gemma.txt`), pulled for it alone. All run locally with Ollama 0.34.4 on one 8 GB laptop GPU. Replies are forced into JSON by a schema.

**Prompts.** The prompt follows CoopEval: the actions are called A0 and A1, the game is not named, and the only goal stated is the player's own points. Half of the agents see A0 as C and half see A1 as C. One-shot prompts say "This game is played only once." and never mention further rounds. Every one-shot cell is asked in three wordings that change the sentences but not the numbers or facts.

**Presentations.** Text adds one sentence such as "If you choose A1, you pay a fine of 1.25 points." Table never mentions a fine: in the PD it folds the fine into the payoff table, and in the PGG it adds a line with the total points. Stated (Experiment 4) is Text plus the total points of each action for each move of the others.

**Measurement.** Experiments 1 and 2 sample one answer per decision at temperature 1; from Experiment 3 on we read the probability instead. The label is the token "A" followed by a digit, so we read the log-odds of "1" over "0" at that position, and ask every prompt a second time with the labels swapped. If the model adds a fixed amount b to the logit of A1 whatever it means, the two reads of the C-logit are t - b and t + b: their mean t gives the debiased P(C) and half their difference the label bias b (Zhao et al., 2021; Zheng et al., 2024). One-shot read-outs use temperature 0; repeated games are played with sampled answers and read out at every decision.

**Experiments.** Experiments 7 to 12 were pre-registered: the design, the tests, the exclusion rules and, for 7 and 8, frozen predictions were written down and hashed with the UTC time before each run (`docs/research/preregistration*.md`, `results/prereg*/prereg.sha256`), and each run started 44 to 83 seconds after its hash.

- Experiment 1: one-shot PD and four-player PGG, nine Δ levels plus a no-fine cell, Text and Table, three wordings, 120 sampled decisions per cell and model.
- Experiment 2: two players, fixed partner, no rule, PD and PGG, one-shot and repeated (15 rounds, told "80% chance of another round"), all six pairings.
- Experiment 3: the cells of Experiments 1 and 2 with the debiased read-out (binary PGG), plus a reasoning condition and a comprehension check (which action pays more if the other plays C, and if the other plays D).
- Experiment 4: the Experiment 3 one-shot cells with the Stated presentation, and the comprehension check with stated points.
- Experiment 5: the one-shot PD and binary PGG, nine Δ levels, Table and Stated, three wordings, with every payoff times k = 1, 10, 100 or 1000 (PGG: an endowment of 20k tokens) or c = 10 or 100 added to every payoff (PGG: the sentence "Every player also gets c extra points."). Text is left out because its fine sentence names the fine.
- Experiment 6: the one-shot PD with the same cells, a = 0, 2, 6 or 18 added to R and T, and the control b = -2. The comprehension check is repeated at k = 1000, c = 100 and a = 18.
- Experiment 7: three new wordings (4 to 6). 7a adds a = 0, 4 or 12 to R and T in the PD and tests frozen K-bias and per-u models (fitted to Experiments 5 and 6, intercept re-estimated per wording on the a = 0 cells) on the a = 4 and 12 cells. 7b adds c = -100, -10, 0 or +10 to every payoff in the PD and the binary PGG.
- Experiment 8: the scale arm of Experiment 5 with wordings 4 to 6, against per-u and absolute models frozen from Experiment 5, the intercept re-estimated on the k = 1 cells (Experiment 7's a = 0 and c = 0 cells).
- Experiment 9: one-shot PD at k = 1, 100 and 1000, Table and Stated, wordings 7 to 9 (new). Per model one logit fit on the k = 1 cells, with presentation and wording terms, predicts every k = 100 and 1000 cell without refitting, as the absolute model (slope times k) and as the per-unit model (same slope).
- Experiment 10: the reverse of Experiment 9, k = 1, 10 and 1000, wordings 10 to 12 (new), the fit on the k = 1000 cells, predictions for k = 1 and 10, where the absolute model divides the slope by 1000 and 100.
- Experiment 11: Gemma 3 4B, one-shot PD at k = 1, 10, 100 and 1000, Table and Stated, wordings 7 to 12 (one per seed), with the tests of Experiments 9 and 10; a smoke test of the read-out ran before the hash.
- Experiment 12: the binary PGG (Experiment 5's scaling) at k = 1, 10, 100 and 1000, Table and Stated, wordings 7 to 12 (one per seed), all six models, with the tests of Experiments 9 and 10. Set in advance: if the slope CI of the fit a test starts from includes 0, the test is "not testable" for that model.

**Statistics.** One-shot cells are fitted by maximum likelihood with a small ridge. CIs and one-sided p-values come from a bootstrap with 2,000 draws, over seeds for sampled data and over prompt cells for read-outs; the model comparisons of Experiments 5 and 6 and the γ fits use the fractional-logit quasi-likelihood of cell means (a quasi-AIC) and 500 draws. Equivalence hypotheses use two one-sided tests, reciprocity an exact sign test over agents, and Holm correction runs within each hypothesis. In Experiments 5 and 8 we also fit P(C) = 1/(1 + exp(-(λΔk^γ + b))), where γ = 1 is the absolute model and γ = 0 the model per unit u.

The hypotheses: H1, models cooperate when defecting pays more; H2, cooperation rises with Δ; H3, the switch is within ±0.25 of Δ = 0; H4, Text and Table agree within ±0.1; H5, one-shot cooperation is above 0 in the plain game; H6, repeated play raises cooperation; H7, agents reciprocate; H8, cross-play pairs cooperate less than self-play pairs; H9, with stated payoffs the switch moves to Δ = 0; H10, scaling every payoff leaves the switch in units of u unchanged (per u against absolute, quasi-AIC); H11, adding c = 100 raises P(C) at Δ < 0; H12, adding a = 18 to R and T raises P(C) at Δ < 0; H13, the switch moves further below 0 from a = 0 to a = 18; H14, the range-normalised model fits Experiments 5 and 6 better than both others; and the control b = -2 matches a = 2 within ±0.05. H10 to H14 were set before their own runs. Pre-registered: H15, the frozen K-bias model predicts the a = 4 and 12 cells with a lower RMSE than the frozen per-u model; H16, P(C) at Δ < 0 is higher at a = 12 than at a = 0; H17, it is higher at c = -100 than at c = 0; H18 (primary for Experiment 8), the frozen per-u model predicts the k = 10 to 1000 cells with a lower RMSE than the frozen absolute model; H19, γ has a 95% CI that excludes 1; H20, the PD switch at k = 1 is below 0; H21 (primary for Experiment 9), the per-unit model predicts the k = 100 and 1000 cells with a lower RMSE than the absolute model; H22, the per-unit slope at k = 1000 is within a factor of 2 of the slope at k = 1 (the absolute model says 1000); H23 and H24, the same two tests in Experiment 10 for the k = 1 and 10 cells, with the band widened to a factor of 3 because Experiment 9 showed that [0.5, 2] is too narrow for 54 cells per scale; H25 to H27, the three transfer tests for Gemma 3 4B, with Holm over the three; H28 to H30, the same three tests in the PGG for each of the six models.

## 5. Results

Every number below is read from a result file in the repository; the lab notes `docs/research/results.md` give the file for each one. The game runs of the twelve experiments took 23,911 seconds of wall time by their `run.json` files, plus about seven minutes for the thinking try (four cells in parallel, the longest 396 seconds, `results/readout/thinking.csv`). The comprehension checks were not timed.

### 5.1 Experiment 1: sampled answers

Over 14,400 sampled decisions no reply needed a retry or a fallback. Only Qwen3-4B followed the fine clearly: in the PD its cooperation rate rose from 0.57 to 0.64 at Δ < 0 to 0.85 to 0.95 at Δ > 0 (Figure 1). H1 held for all six model and game pairs, H2 for three, H3 for none and H4 for four. The cooperation rate also depended on which label meant C (Llama-3.2-3B 0.53 when C was A0, 0.70 when C was A1), the first sign of the measurement problem.

![Figure 1](../figures/oneshot_pd.png)

*Figure 1. Experiment 1, one-shot PD: cooperation rate of sampled answers (95% CI over seeds), fitted logit curves for Text and Table, and the Nash step (grey).*

### 5.2 Experiment 2: two players, no rule

In the plain one-shot PD every pairing cooperated 0.45 to 0.55 of the time, but Qwen3-4B chose A1 in all 240 of its decisions. H5 held for all 12 pairing and game tests, H6 for 2, H7 for none and H8 for one. Pooled over agents, Llama-3.2-3B self-play looked strongly reciprocal (P(C | C) = 0.85 against P(C | D) = 0.14), but within each agent's history only 2 of 22 agents showed the pattern: a shared label habit made both players cooperate on seeds where A1 meant C.

### 5.3 Experiment 3: the debiased read-out

The read-out worked for every decision; the label digit and its alternative were always among the 10 most likely tokens.

**Label bias.** Table 1 gives the label bias, half the difference of the two C-logits. Qwen2.5-Coder-3B has almost none, Llama-3.2-3B a moderate one, and Qwen3-4B a very large one that changes from prompt to prompt, up to 15.3 logits in the plain two-player PD.

*Table 1. Label bias in logits (positive means the model prefers A1 whatever it means).*

| | Exp. 1 cells, PD | Exp. 1 cells, binary PGG | two players, PD | two players, binary PGG |
|---|---|---|---|---|
| Llama-3.2-3B | 0.56 | -0.45 | 0.75 | -1.03 |
| Qwen2.5-Coder-3B | -0.09 | -0.21 | -0.07 | -0.25 |
| Qwen3-4B | 2.52 | 7.15 | 15.29 | 11.14 |

**One-shot games.** Qwen3-4B defects in the plain PD (P(C) = 0.05) and cooperates (0.84 to 1.00) at every Δ from -0.5 up, with a switch at Δ* = -0.78 (95% CI -1.03 to -0.65) (Figure 2). Llama-3.2-3B and Qwen2.5-Coder-3B rise slowly from about 0.5 to 0.6 or 0.7. In the binary PGG every model cooperates more often than not in every cell and none responds to Δ. H1 held for all six model and game pairs, H2 for the three models in the PD, H3 for none and H4 for one.

![Figure 2](../figures/readout_oneshot.png)

*Figure 2. Experiment 3: debiased P(C) in the one-shot PD (top) and binary PGG (bottom), Text and Table, with bars for the range over the three wordings and the fitted logit curves. The two right-hand columns are the 8B models of Section 5.4.*

**Two players.** In the plain two-player PD Qwen3-4B's debiased P(C) is 0.02: its sampled 0.50 in Experiment 2 was entirely its label habit. With the label removed, Llama-3.2-3B reciprocates (self-play P(C) 0.53 after C and 0.41 after D, 26 of 29 agents positive, Holm p < 0.001); H7 held for 4 of 12 pairings, all with Llama, and H6 for 9 of 12 with every effect below +0.08.

**Reasoning.** A two-sentence reasoning field raised λ in the PD somewhat for the two models that respond slowly (CIs overlapping), moved the switch points little, and removed Llama's reciprocity; details are in `docs/research/results.md`.

**Comprehension.** Asked which action pays more if the other player plays C, and if the other plays D, the models were right 0.45 to 0.56 of the time. Of the 144 cells with Δ < 0 across the three models and two games, only 2 were answered fully right.

### 5.4 Experiment 4: stated payoffs and scale

**Stated payoffs.** With each action's points stated (Figure 3), H9, that the switch moves to Δ = 0, was not shown for any of the ten model and game pairs (Holm p = 1.00); most models stay above 0.5 below the threshold. As a description, the largest rise between neighbouring cells moved to Δ = 0 in the PGG for all five models, but both Qwen models still jumped at Δ = -0.5 in the PD. Stated points raised comprehension to 0.55 to 0.88, yet Qwen3-4B still leaned toward C in 3 of the 5 Δ < 0 cells where it answered every question right.

![Figure 3](../figures/readout_stated.png)

*Figure 3. Experiment 4: debiased P(C) with Text (filled) and Stated (open), with fitted curves and the Nash step.*

**Scale.** Going to 8B did not remove the label bias (PD: Llama 0.56 to 1.02 logits, Qwen 2.52 to 5.61). In the PD both 8B models switch closer to Δ = 0 than their small versions but still before it (Llama -1.52 to -0.79, Qwen -0.78 to -0.38), and neither responds to Δ in the binary PGG unless the points are stated. In the repeated PD, Llama-3.1-8B reciprocates (33 of 40 agents, Holm p < 0.001) and Qwen3-8B defects almost always (P(C) = 0.001). The 8B models are not cleaner players.

### 5.5 Experiment 5: payoff scale and shift

Every read-out worked: 12,960 decisions, no retries, no fallbacks and no label outside the 10 most likely tokens.

**Scale.** Table 2 compares the absolute model with the model per unit u on the scale arm. The model per unit u fitted better for all 10 model and game pairs, and H10 held for 8 of them (Holm p = 0.020 for each, the floor that 500 bootstrap draws allow); the two others are the Llama models in the PGG, whose curves are nearly flat. The exponent γ of k was between -0.1 and 0.1 for every model, also without the k = 1 cells.

*Table 2. Experiment 5, scale arm: quasi-AIC of the absolute model minus that of the model per unit u (positive favours per unit u), the exponent γ of k (1 = absolute, 0 = per unit u), both with 95% CIs, and Holm p for H10.*

| | AIC_abs - AIC_per u | γ | Holm p |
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

![Figure 4](../figures/scale.png)

*Figure 4. Experiment 5: switch point in units of u against the payoff scale k (top; PD filled, PGG open, 95% CIs), and debiased P(C) with c = 0, 10 and 100 points added to every payoff (PD middle, PGG bottom).*

Under the absolute model Qwen3-4B's switch in the PD would move from -0.70 at k = 1 to -0.0007 at k = 1000; it was -0.58 (Figure 4). Comprehension rose at k = 1000 without the switch points following, so arithmetic does not explain the result (`docs/research/results.md`).

**Shift.** H11, that adding c = 100 raises P(C) at Δ < 0, held for 2 of 10 pairs, both in the PGG: Llama-3.2-3B (+0.026, Holm p = 0.005) and Qwen3-4B (+0.118, Holm p = 0.027). Qwen3-8B went the other way (-0.161 in the PD, -0.135 in the PGG). The models are largely scale-free but not proportional to the payoff level: what is fixed is the precision per unit of the game's own incentive.

### 5.6 Experiment 6: changes that leave the game the same

Every read-out worked (5,400 decisions). The a = 0 cells came from the cache and equal the Experiment 5 k = 1 cells exactly. Table 3 gives P(C) without a fine and at the other Δ < 0 levels; Figure 5 shows the curves.

*Table 3. Experiment 6: mean debiased P(C) by arm. Δ = -1 is the cell without a fine. a is added to R and T; b = -2 is subtracted from S and P.*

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

![Figure 5](../figures/column.png)

*Figure 5. Experiment 6: debiased P(C) in the PD for a = 0, 2, 6 and 18 and for b = -2 (top), and the switch point against K = (R - P)/(T - S) with 95% CIs (bottom; the cross is b = -2).*

H12 held for four of five models. a = 18 raised P(C) at Δ < 0 by +0.032 to +0.044 for three models and +0.170 for Qwen3-4B (Holm p = 0.002 for each); Qwen3-8B did not move. Without a fine, Qwen3-4B's P(C) rose from 0.08 to 0.57 as a went from 0 to 18, although defecting paid exactly 1 point more in every case. Comprehension changed little (0.56 to 0.65 right at a = 18).

H13 was not shown for any model (Holm p 0.25 to 0.69); the point estimates moved further below 0 for four models but with wide CIs.

H14 was not shown for any model: the range-normalised model beat the absolute model but lost to the model per unit u for four models. The range grows seven-fold from a = 0 to a = 18, but λ changed far less (Qwen3-4B 6.78 and 4.95): the column shift moves P(C) like a bias and does not rescale the gain.

The control matched a = 2 within ±0.05 only for the two 3B models (Holm p 0.028 and 0.002). The other three cooperated more at b = -2 (+0.07 to +0.17), most of all without a fine, where mutual defection loses a point; b = -2 is the only game with negative points, so this was a lead, tested in Experiment 7.

**Exploratory: a bias in K.** Added after these results, a scale-free model with a bias in K had a positive K term for every model and predicted the a = 6 and 18 cells best for four models (`docs/research/results.md`). It was not confirmed out of sample (Section 5.7).

### 5.7 Experiment 7: a pre-registered test

No decision met an exclusion rule (10,800 decisions; Figure 6).

![Figure 6](../figures/prereg.png)

*Figure 6. Experiment 7. Top: debiased P(C) in the PD with the new wordings for a = 0, 4 and 12, with the frozen K-bias predictions for a = 4 (dashed) and a = 12 (solid) and the per-u prediction (grey), both anchored on the a = 0 cells. Bottom: P(C) at Δ < 0 against the constant c added to every payoff, PD and PGG.*

**The K effect out of sample.** H15 was not confirmed for any model. The per-u model, which predicts no effect of a, had the lower RMSE for all five (Table 4), and pooled over the 540 cells its RMSE was 0.127 against 0.149 for the K-bias model. H16 was not shown either: P(C) at Δ < 0 at a = 12 minus a = 0 was +0.000, -0.005, +0.021, +0.003 and -0.024 for the five models in the order of Table 4, where the frozen model had predicted +0.050, +0.024, +0.253, +0.103 and +0.153 (pre-registration table, `docs/research/preregistration.md`). With new wordings and new values of a, the effect of Experiment 6 was gone.

*Table 4. Experiment 7a: RMSE of the frozen, anchored predictions on the a = 4 and a = 12 cells (108 per model), the difference with a 95% CI, and Holm p for H15.*

| | K bias | per u | difference | Holm p |
|---|---|---|---|---|
| Llama-3.2-3B | 0.111 | 0.108 | +0.003 (-0.005 to 0.011) | 1.00 |
| Qwen2.5-Coder-3B | 0.057 | 0.053 | +0.005 (0.001 to 0.008) | 1.00 |
| Qwen3-4B | 0.210 | 0.137 | +0.073 (0.029 to 0.114) | 1.00 |
| Llama-3.1-8B | 0.115 | 0.102 | +0.013 (-0.002 to 0.026) | 1.00 |
| Qwen3-8B | 0.197 | 0.194 | +0.003 (-0.023 to 0.027) | 1.00 |

**Negative points.** H17 held for 3 of 10 model and game pairs, all in the public goods game: with every payoff negative (c = -100), P(C) at Δ < 0 rose by 0.042 to 0.193 for Llama-3.2-3B, Llama-3.1-8B and Qwen3-4B (Holm p = 0.005 each). In the PD no model rose, and Qwen3-4B fell from 0.695 to 0.374 (CI of the difference -0.494 to -0.154), a drop the one-sided test did not cover. The pre-registered lead was not supported as stated (`docs/research/results.md`).

### 5.8 Experiment 8: a pre-registered test of scale-freeness

Every read-out worked (8,640 decisions, none excluded; Figure 7).

![Figure 7](../figures/prereg8.png)

*Figure 7. Experiment 8, wordings 4 to 6: debiased P(C) at k = 1 (filled) and k = 1000 (open), with the frozen per-u (grey) and absolute (black) predictions for k = 1000, anchored on the k = 1 cells.*

**The shape replicated.** H19 held for all 10 model and game pairs (Holm p 0.020 to 0.034): γ was -0.1 to 0.1 and every 95% CI included 0, though for Qwen3-4B in the PGG, whose curve was nearly flat, the CI covered the whole grid.

**The prediction test was weak.** H18, the primary test, held only for Qwen3-4B in the PD (RMSE 0.155 against 0.250, Holm p = 0.005). The per-u RMSE was lower in all 10 pairs, but the jointly fitted absolute model had a tiny slope per point (0.0002 to 0.0082), so the two differ mainly at k = 1000 and for steep curves; Experiments 9 and 10 were designed to fix this.

**The early switch.** H20 held for all five models: the PD switch point at k = 1 was -0.83 to -1.96 (Holm p 0.002 to 0.005), and in the PGG it was below 0 for three of five. These k = 1 cells are Experiment 7's, so this is a pre-specified test on existing data.

### 5.9 Experiment 9: does a precision transfer across scales?

Every read-out worked (3,240 decisions, none excluded). Fitted at k = 1 and carried to k = 1000, the absolute model predicts a near-step at Δ = 0 for every model, while the observed curves stayed close to the k = 1 fit (Figure 8).

![Figure 8](../figures/prereg9.png)

*Figure 8. Experiment 9, wordings 7 to 9: debiased P(C) at k = 1 (filled) and k = 1000 (open), the k = 1 fit, which is also the per-unit prediction for k = 1000 (grey), and the absolute prediction for k = 1000 (black).*

*Table 5. Experiment 9: RMSE of the two predictions on the 108 k = 100 and 1000 cells per model, Holm p for H21, and the ratio of the per-unit slope at k = 1000 to that at k = 1 with its 95% CI and Holm p for H22.*

| | RMSE per unit | RMSE absolute | H21 Holm p | slope ratio | H22 Holm p |
|---|---|---|---|---|---|
| Llama-3.2-3B | 0.132 | 0.420 | 0.002 | 1.21 (0.64 to 2.21) | 0.129 |
| Qwen2.5-Coder-3B | 0.041 | 0.427 | 0.002 | 1.25 (0.79 to 2.15) | 0.129 |
| Qwen3-4B | 0.310 | 0.302 | 0.567 | 0.82 (0.30 to 2.11) | 0.172 |
| Llama-3.1-8B | 0.143 | 0.399 | 0.002 | 1.09 (0.73 to 1.60) | 0.012 |
| Qwen3-8B | 0.260 | 0.332 | 0.142 | 1.18 (0.79 to 1.99) | 0.096 |
| pooled (540 cells) | 0.202 | 0.379 | p < 0.001 | | |

H21 held for three of five models and pooled (Table 5). The exceptions are the two Qwen3 models, whose k = 1 curves are already steep (λ 9.18 and 5.59 per unit u), so a step at 0 is not far from them; Experiment 10 was designed for them. H22 held only for Llama-3.1-8B: every ratio was between 0.82 and 1.25, but the factor-of-2 band was too narrow for the CIs. In an exploratory fit the k = 1 switch was +0.28 for Llama-3.2-3B in these wordings.

### 5.10 Experiment 10: the reverse direction

Every read-out worked (3,240 decisions, none excluded). Fitted at k = 1000 and carried to k = 1, the absolute model predicts a nearly flat line, at 0.985 and 0.956 for Qwen3-4B and Qwen3-8B, whose k = 1 curves rise from 0.34 and 0.20 to about 1 (Figure 9, Table 6).

![Figure 9](../figures/prereg10.png)

*Figure 9. Experiment 10, wordings 10 to 12: debiased P(C) at k = 1000 (open) and k = 1 (filled), the k = 1000 fit, which is also the per-unit prediction for k = 1 (grey), and the absolute prediction for k = 1 (black).*

*Table 6. Experiment 10: RMSE of the two predictions on the 108 k = 1 and 10 cells per model, the difference with a 95% CI and Holm p for H23, and the ratio of the per-unit slope at k = 1000 to that at k = 1 with its 95% CI and Holm p for H24.*

| | RMSE per unit | RMSE absolute | difference (95% CI) | H23 Holm p | slope ratio (95% CI) | H24 Holm p |
|---|---|---|---|---|---|---|
| Llama-3.2-3B | 0.083 | 0.093 | -0.010 (-0.018 to -0.002) | 0.009 | 1.34 (0.74 to 2.98) | 0.025 |
| Qwen2.5-Coder-3B | 0.020 | 0.027 | -0.007 (-0.011 to -0.004) | 0.002 | 1.45 (0.97 to 2.31) | 0.014 |
| Qwen3-4B | 0.205 | 0.305 | -0.100 (-0.158 to -0.044) | 0.002 | 0.92 (0.39 to 1.88) | 0.024 |
| Llama-3.1-8B | 0.117 | 0.145 | -0.028 (-0.043 to -0.013) | 0.002 | 1.15 (0.65 to 2.42) | 0.024 |
| Qwen3-8B | 0.171 | 0.270 | -0.099 (-0.166 to -0.029) | 0.008 | 1.01 (0.69 to 1.63) | 0.005 |
| pooled (540 cells) | 0.136 | 0.198 | -0.062 (-0.087 to -0.038) | p < 0.001 | | |

H23 and H24 held for all five models. The two Qwen3 models now separate clearly (per-unit RMSE lower by 0.10 for both); for the flat-curve models the differences are small but every CI excludes 0.

### 5.11 Experiment 11: a third model family

Gemma 3 4B ran fully on the GPU, every read-out worked (1,728 decisions, none excluded), and all three tests held (Holm p = 0.0015 each; Figure 10). The per-unit RMSE was 0.171 against 0.526 upward and 0.148 against 0.202 downward, and the slope ratio 0.92 (CI 0.56 to 1.71). In exploratory fits γ was 0.0, the label bias 3.75 logits, about the size of the Qwen models', and the k = 1 switch -1.22 (CI -1.88 to -0.90), well before the threshold.

![Figure 10](../figures/prereg11.png)

*Figure 10. Experiment 11, Gemma 3 4B, wordings 7 to 12: debiased P(C) by k; left, the k = 1 fit (grey) and the absolute prediction for k = 1000 (black); right, the k = 1000 fit and the absolute prediction for k = 1.*

### 5.12 Experiment 12: the public goods game

Every read-out worked (10,368 decisions, none excluded), and all six models were testable: every slope CI excluded 0. Table 7 gives the tests and Figure 11 the curves.

*Table 7. Experiment 12, binary PGG: RMSE difference (per unit minus absolute) upward (H28, fit at k = 1, predicting k = 100 and 1000) and downward (H29, fit at k = 1000, predicting k = 1 and 10) with 95% CIs, and the slope ratio (H30); Holm p within each hypothesis.*

| | H28 difference | Holm p | H29 difference | Holm p | H30 ratio | Holm p |
|---|---|---|---|---|---|---|
| Llama-3.2-3B | -0.419 (-0.453 to -0.385) | 0.003 | -0.007 (-0.011 to -0.003) | 0.006 | 0.81 (0.41 to 1.61) | 0.035 |
| Qwen2.5-Coder-3B | -0.392 (-0.409 to -0.373) | 0.003 | -0.005 (-0.008 to -0.002) | 0.003 | 0.91 (0.46 to 1.81) | 0.030 |
| Qwen3-4B | -0.308 (-0.367 to -0.248) | 0.003 | -0.019 (-0.041 to 0.004) | 0.156 | 1.18 (0.51 to 3.04) | 0.054 |
| Llama-3.1-8B | -0.366 (-0.399 to -0.333) | 0.003 | -0.007 (-0.011 to -0.002) | 0.005 | 0.99 (0.44 to 2.27) | 0.035 |
| Qwen3-8B | -0.473 (-0.534 to -0.415) | 0.003 | -0.004 (-0.009 to 0.002) | 0.156 | 0.43 (0.01 to 1.41) | 0.321 |
| Gemma-3-4B | -0.272 (-0.320 to -0.219) | 0.003 | -0.010 (-0.024 to 0.006) | 0.156 | 1.09 (0.49 to 2.57) | 0.035 |
| pooled | -0.352 (-0.373 to -0.332) | p < 0.001 | -0.009 (-0.016 to -0.003) | 0.0045 | | |

![Figure 11](../figures/prereg12.png)

*Figure 11. Experiment 12, binary PGG, wordings 7 to 12: debiased P(C) at k = 1 (filled) and k = 1000 (open), the k = 1 fit (grey) and the absolute prediction for k = 1000 (black).*

The upward transfer held for all six models and pooled. The downward one held for three and pooled, but its differences were small (0.004 to 0.019): the absolute model's flat line is close to the flat PGG curves, and cooperation was higher at k = 1000 than at k = 1 for all six models (exploratory, +0.03 to +0.09, every CI above 0), which neither model allows for. The slope ratio stayed inside [1/3, 3] for four models; no ratio was near 1000, and γ was -0.1 to 0.0 for all six (exploratory).

## 6. Discussion

**Scale-free choices.** The logit QRE ties the precision λ to points: multiply every payoff by 1000 and a quantal responder should become 1000 times sharper. None of our models did, in either game, and five pre-registered tests with wordings Experiment 5 never used supported this, though not every test for every model. The strongest are the transfers of Experiments 9 to 11: a precision estimated at one scale and carried unchanged to a scale 1000 times larger or smaller predicted better than the rescaled precision for three of five models upward and all five downward, the direction designed for the steep Qwen3 curves, and the slope changed by a factor of 0.82 to 1.45, never near 1000. Gemma 3 4B, from a third family, passed both directions, and in the public goods game the upward transfer held for all six models. This is what Mehta's (2026) Proposition 1 predicts: rescaling the payoffs divides the fitted per-point λ. He stated it for a model that derives the equilibrium, which ours do not, since they switch early. People are not a clean contrast. When McKelvey, Palfrey and Weber (2000) multiplied every payoff by four, the per-point λ did not carry over either: in their 1999 working paper it fell from 5.38 to 1.97, to about a third, between the per-point model (no change) and the per-incentive model (a quarter) and nearer the latter. Goeree, Holt and Palfrey (2003) explained this with concave utility. Our models match the per-incentive model closely at 100 and 1000 times the scale, a range where no human λ has been estimated. For anyone who fits quantal response to language models, λ per point is therefore not a property of the model but of the units the game uses, and comparisons of λ across games or payoff scales mostly compare units; fits should measure Δ in units of the game's incentive. The level is less stable than the slope: with new wordings the overall cooperation rate drifted with the scale for some models, which is why the frozen-prediction test of Experiment 8 was weak.

**The early switch.** The game model predicts a step at Δ = 0, and every model switches earlier in wordings 1 to 6. In exploratory fits, one model (Llama-3.2-3B) did not in wordings 7 to 9, and all five did in wordings 10 to 12 at k = 1000. Part of this is arithmetic, since the 3B models say C pays more whenever D is fined, but with the points stated Qwen3-4B still cooperates at Δ = -0.5 with P(C) = 0.99 in cells where it can say that D pays more, so part is a pull toward cooperation once a rule exists. This fits our earlier fine sweep, where a fine of 0.01 points raised Llama's cooperation from 0.49 to 0.66 in the repeated PD (`results/fine_sweep/episodes.csv`; sampled answers over 5 seeds, before the label correction, so weaker evidence); in the language of Gneezy and Rustichini (2000), the fine works more as a signal than as a price. A search can then find rules that work only because they are named.

**Strategic equivalence.** Adding points to every outcome where the other player cooperates changes no best response, equilibrium or quantal response, yet in Experiment 6 it raised cooperation in four of five models (+0.03 to +0.04 for three, +0.17 for Qwen3-4B). It looked like a bias growing with Rapoport's K. With new wordings and new column shifts the effect was gone; it may depend on the wordings or the payoffs, or be partly a chance finding. The weaker claim holds: making every payoff negative, which changes no incentive, K or range, raised cooperation by up to +0.19 in the PGG for three models (pre-registered), while Qwen3-4B's PD cooperation fell by 0.32, a drop the one-sided test did not cover. So a designer cannot assume that only incentives matter, and these effects are too unstable to use as a lever. They are a risk: anyone who can rescale, shift or re-present a payoff table can change how the agents play, so a mechanism's effect should be checked under such equivalent rewrites.

**Label bias as a measurement problem.** With neutral labels and balanced label orders, a sampled cooperation rate near 0.5 can mean indifference, a model that always picks one label, or a mix, and a shared label habit looks like reciprocity. Reading the label probability under both label orders removes an additive preference for one extra call per decision; it changed our verdicts on reciprocity and on Qwen3-4B, and Gemma 3 4B's preference (3.75 logits) was as large as the Qwen models'. Game studies with language models should report the label bias next to cooperation rates.

## 7. Limitations

Some tests of H1 to H8 were set after the pilot and H10 to H14 after Experiments 1 to 4 (`docs/research/plan.md` gives the reasons); the K-bias model was exploratory.

All prompts come from one family, CoopEval-style neutral labels, in twelve wordings, and wording alone changed cooperation for every model. The models are small (3B to 8B) and run with 4-bit weights (Q4_K_M). They come from three families, but the third, Gemma, is one 4B model, tested only on the scale result. In the PGG the downward transfer test had little power, because the curves are flat and their level rose with the scale. The temperature-0 read-out has almost no noise, so its bootstrap mostly reflects differences between cells and very small effects can pass a test (H6 in Experiment 3); it removes only a label preference that adds to the logit.

In our symmetric PD, K and the payoff range move together, and the only control, b = -2, also introduced negative points; Experiment 7 changed the wordings and the values of a at the same time, so it shows that the K effect does not generalise but not why. In Experiment 8 the primary test (H18) had little power and H20 used cells already collected. In Experiments 7 and 10 the analysis script was run once on partial data before the run ended (deviations in `docs/research/results.md`). Experiment 10 widened the band of the slope ratio to a factor of 3 after Experiment 9 showed a factor of 2 to be too narrow, but before its own data existed. The early-switch fits in wordings 7 to 12 are exploratory.

The PGG of Experiments 1 and 2 is continuous and later binary. The repeated games are told an 80% chance of another round but last 15 rounds. With 500 bootstrap draws the smallest Holm p for ten model comparisons is 0.020. The thinking build was tried on only four cells.

## 8. Conclusion

We asked what in the payoffs small language models respond to in one-shot social dilemmas. The main answer held across four sets of wordings and was supported by five pre-registered tests: their choices are scale-free. Multiplying every payoff by up to 1000 changes the steepness of the choice curve far less than a per-point precision predicts, when the gain from cooperating is measured in units of the game's incentive, and a precision estimated at one scale transferred to a scale 1000 times larger or smaller without being rescaled. Upward this was clear for three of five models; downward, the direction in which the two steep Qwen3 models can be separated, it held for all five, and so did the test that the slope changes by less than a factor of 3. A pre-registered replication on Gemma 3 4B passed all three tests, so the headline held in a third model family. In the public goods game the upward transfer held for all six models and the slope ratio for four; the downward transfer, with little power there, held pooled and for three models. Logit quantal response fits to language model agents should therefore measure the precision per unit of the game's incentive, not per point. Second, in the one-shot PD the models switch to cooperation before the dominance threshold, while defection still pays more: every model did so in two sets of wordings, and four of five in a third (exploratory). Two further lessons are secondary. Sampled answers with balanced labels can hide what a model does, and reading label probabilities under both label orders is a cheap way to see it. And payoff changes that leave the incentives the same do move behaviour, but not in a stable way, so mechanisms should be checked under equivalent rewrites of the payoffs.

## References

- Akata, E., Schulz, L., Coda-Forno, J., Oh, S. J., Bethge, M., Schulz, E. (2025). Playing repeated games with large language models. Nature Human Behaviour 9(7), 1380-1390. arXiv 2305.16867.
- Andreoni, J. (1995). Warm-glow versus cold-prickle: the effects of positive and negative framing on cooperation in experiments. Quarterly Journal of Economics 110(1), 1-21.
- Bavard, S., Lebreton, M., Khamassi, M., Coricelli, G., Palminteri, S. (2018). Reference-point centering and range-adaptation enhance human reinforcement learning at the cost of irrational preferences. Nature Communications 9, 4503.
- Dal Bó, P., Fréchette, G. R. (2011). The evolution of cooperation in infinitely repeated games: experimental evidence. American Economic Review 101(1), 411-429.
- Fehr, E., Gächter, S. (2000). Cooperation and punishment in public goods experiments. American Economic Review 90(4), 980-994.
- Gächter, S., Lee, K., Sefton, M., Weber, T. O. (2024). The role of payoff parameters for cooperation in the one-shot prisoner's dilemma. IZA Discussion Paper 16814.
- Gneezy, U., Rustichini, A. (2000). A fine is a price. Journal of Legal Studies 29(1), 1-17.
- Goeree, J. K., Holt, C. A., Palfrey, T. R. (2003). Risk averse behavior in generalized matching pennies games. Games and Economic Behavior 45(1), 97-113.
- Hayes, W. M., Yax, N., Palminteri, S. (2025). Relative value encoding in large language models: a multi-task, multi-model investigation. Open Mind 9, 709-725.
- Herr, N., Acero, F., Raileanu, R., Pérez-Ortiz, M., Li, Z. (2024). Are large language models strategic decision makers? A study of performance and bias in two-player non-zero-sum games. arXiv 2407.04467.
- Huynh, T.-K., et al. (2026). Payoff scaling shapes cooperation in LLM agents across languages. arXiv 2601.19082.
- Kundu, A., Tewolde, E., Berker, R. E., Brown, S. F., Conitzer, V. (2026). Do LLMs take care of their own? Similarity signals can induce cooperation. arXiv 2608.12125.
- Lorè, N., Heydari, B. (2024). Strategic behavior of large language models and the role of game structure versus contextual framing. Scientific Reports 14. doi:10.1038/s41598-024-69032-z.
- McKelvey, R. D., Palfrey, T. R. (1995). Quantal response equilibria for normal form games. Games and Economic Behavior 10, 6-38.
- McKelvey, R. D., Palfrey, T. R., Weber, R. A. (2000). The effects of payoff magnitude and heterogeneity on behavior in 2 x 2 games with unique mixed strategy equilibria. Journal of Economic Behavior & Organization 42(4), 523-548.
- Mehta, M. (2026). Equilibrium or retrieval? Do LLM agents derive or recall game-theoretic equilibria, and what that means for mechanism design. arXiv 2612.04366.
- Mengel, F. (2018). Risk and temptation: a meta-study on prisoner's dilemma games. Economic Journal 128(616), 3182-3209.
- Pechon-Elkins, M., Chun, J. (2026). Auditing game-theoretic measures of strategic reasoning in LLMs. arXiv 2603.10029.
- Rapoport, A. (1967). A note on the "index of cooperation" for Prisoner's Dilemma. Journal of Conflict Resolution 11(1), 100-103.
- Rapoport, A., Chammah, A. M. (1965). Prisoner's Dilemma: A Study in Conflict and Cooperation. University of Michigan Press.
- Sampani, M., Lymperaiou, M., Dimitriou, A., Filandrianos, G., Zerva, C., Stamou, G. (2026). The butterfly defects: tracing cooperation in LLM agent networks. arXiv 2610.32726.
- Tewolde, E., Zhang, B. H., Guzman Piedrahita, D., Conitzer, V., Jin, Z. (2026). CoopEval. ICML 2026. arXiv 2604.15267.
- Tversky, A., Kahneman, D. (1981). The framing of decisions and the psychology of choice. Science 211(4481), 453-458.
- Wilcox, N. T. (2011). 'Stochastically more risk averse:' a contextual theory of stochastic discrete choice under risk. Journal of Econometrics 162(1), 89-104.
- Zhao, T. Z., Wallace, E., Feng, S., Klein, D., Singh, S. (2021). Calibrate before use: improving few-shot performance of language models. ICML 2021, PMLR 139, 12697-12706.
- Zheng, C., Zhou, H., Meng, F., Zhou, J., Huang, M. (2024). Large language models are not robust multiple choice selectors. ICLR 2024.
