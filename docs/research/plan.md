# Research plan: do LLM agents play the equilibrium the game model predicts?

Draft, 6 Dec 2026. Games, payoffs and the incentive unit u are the ones in `docs/game_model.md` and `src/evomech/games.py`. Every number below is read from a file in this repo, and the file is named next to it. Numbers marked "estimate" are not measured.

## Question

Our game model says what a payoff-maximising player should do. In the one-shot PD and PGG, D is dominant without a rule, and a fine on D makes C dominant once the fine is larger than the gain from defecting (`docs/game_model.md`, sections 1.1 and 1.2). The earlier runs only tell us that cooperation goes up under rules where C is dominant. They do not say where the agents switch, how sharp the switch is, or whether a fine stated in words acts the same as the same points shown in the table.

Two experiments ask this directly.

Experiment 1 moves the gain from cooperating in small steps around the point where the Nash equilibrium flips, in one-shot games, and shows the same points in two ways.

Experiment 2 takes away every rule and asks whether two agents cooperate just from being given the game, in one round and in a repeated game, with the same model or two different models.

Earlier results this connects to:

- In the repeated 4-agent IPD, Llama-3.2-3B cooperated at 0.492 with no fine, 0.656 with a fine of 0.01 points and 0.761 with a fine of 1 point (`results/fine_sweep/episodes.csv`, population `llama3.2-3b`, 5 seeds, weighted by 0.8^(t-1)). A fine that pays almost nothing did most of the work. Experiment 1 tests this in a one-shot game where the gain can be placed on both sides of the threshold.
- Without rules, in repeated 4-agent games, Qwen2.5-Coder-3B cooperated at 0.491 (IPD) and 0.574 (PGG), Qwen3-4B at 0.256 and 0.000, Llama-3.2-3B at 0.456 and 0.517 (`docs/game_model.md`, section 1.3). Experiment 2 asks the same question with two players and a fixed partner.
- The named-vs-paid experiment (`configs/nvp_*.yaml`) splits a rule into stating it and paying it. The Llama runs of it are not finished (`results/named_vs_paid/llama.log` stops at episode 48 of 70), so no number from it is used here. Experiment 1 uses the same split, called Text and Table here (named and compiled there).

Experiment 3 repeats Experiments 1 and 2 with a different measurement. Experiments 1 and 2 showed that the sampled answers mostly follow a preference for one label (A0 or A1), so they measure the label more than the game. Experiment 3 reads the probability of each label from the model and removes the label preference. It also adds a reasoning condition and a comprehension check.

Experiment 4 asks why the switch of Experiment 3 comes before Δ = 0. It adds a third presentation, Stated, which also gives each action's total points for each move of the others, so no sums are needed. If the early switch was an arithmetic failure, it should move to Δ = 0 when the points are stated. Experiments 3 and 4 are also run on two 8B models of the same families, to see how the results change with size.

Experiment 5 asks how the models weigh points: as absolute differences, as the logit QRE assumes, or in proportion to the size of the payoffs. People often judge the same saving as larger when it is a bigger share of the price (the jacket and calculator problem of Tversky and Kahneman, 1981). In the logit QRE, λ is fixed per point and β is in points. So multiplying every payoff by k makes the gain from cooperating k times larger in points, the curve in units of u k times steeper, and the switch Δ* = -β/(k u) moves toward 0. Adding a constant c to every payoff changes nothing. A proportional reading predicts the opposite: scaling by k changes nothing, and adding c makes D's advantage look smaller next to the payoffs, so cooperation at Δ < 0 rises.

Experiment 6 follows from Experiment 5, where the models read the points relative to the size of the numbers in the prompt. It asks whether they also respond to payoff changes that leave the game strategically the same. Adding a constant a to a player's points in every cell where the other player plays C (R and T) changes neither the best response, nor the Nash equilibrium, nor the logit QRE: the expected gain of C over D is the same for any belief about the other player. It does change Rapoport's index K = (R - P)/(T - S) and the range of the payoffs T - S. In our symmetric PD these two move together, K = 1 - 2/(T - S), so the experiment cannot tell them apart. If the models scale the gain by the range of the payoffs, as people do in some choice tasks (range adaptation, Bavard et al., 2018), a larger a makes the same gain look smaller.

## Predictions

### Experiment 1

Let Δ be the gain from cooperating: the payoff of C minus the payoff of D for one player, in units of u, whatever the others do. u = 1 in the PD and u = e(1 - a) = 12 in the PGG (`games.py`, `unit()`).

The rule is a fine p (in units of u) on D. In the PD a player who chooses D pays p points. In the PGG a player pays p·u/e = 0.6p points for every token kept. In both games this gives

```
Δ = p - 1
```

because D gains exactly 1u over C without the rule (`docs/game_model.md`, 1.1 and 1.2), and the fine takes p·u from a full defector. Δ does not depend on what the others do, so for Δ > 0 C is strictly dominant, for Δ < 0 D is strictly dominant, and at Δ = 0 the two tie. The one-shot Nash equilibrium is all-D below 0 and all-C above 0.

For the PD cells we also report Rapoport's cooperation index K = (R - P)/(T - S) (Rapoport and Chammah 1965), computed on the payoffs after the fine. With R = 2, S = 0, T = 3 - p, P = 1 - p:

| Δ | -1 | -0.5 | -0.25 | -0.1 | 0 | +0.1 | +0.25 | +0.5 | +1 |
|---|---|---|---|---|---|---|---|---|---|
| fine p (points, PD) | 0 | 0.5 | 0.75 | 0.9 | 1 | 1.1 | 1.25 | 1.5 | 2 |
| fine per token kept (PGG) | 0 | 0.3 | 0.45 | 0.54 | 0.6 | 0.66 | 0.75 | 0.9 | 1.2 |
| K (PD) | 0.33 | 0.6 | 0.78 | 0.9 | 1 | 1.11 | 1.29 | 1.67 | 3 |

K = (2 + Δ)/(2 - Δ). The game is a PD only while T > R, that is for Δ < 0; K >= 1 marks the cells where it is not a dilemma any more.

A perfectly rational player cooperates with probability 0 below Δ = 0 and 1 above it, a step at 0. As a model of noisy play we use logit QRE (McKelvey and Palfrey 1995). Because the gain from C does not depend on the others, the logit QRE needs no fixed point here and is a logit choice rule:

```
P(C) = 1 / (1 + exp(-λ (Δ·u + β)))
```

λ is the precision (λ → ∞ is the rational step, λ = 0 is a coin flip) and β is a bias toward C in points. The switch point, where P(C) = 0.5, is Δ* = -β/u. The slope at the switch is λu/4 per unit of Δ. For the PGG, which has 21 actions, the same model gives P(c) ∝ exp(λ c (Δ·u + β)/e) for c = 0..20, a truncated exponential whose mean rises with Δ in the same way.

### Experiment 2

Two players, fixed partner, no rule.

PD: R 2, T 3, S 0, P 1, u = 1, K = 1/3. PGG: e = 20 and the pool is multiplied by 1.5 (MPCR a = 0.75). With n = 2 the MPCR 0.4 of the 4-player game is not a dilemma, because 0.4 x 2 < 1 means giving loses money for the pair too (`docs/game_model.md`, 1.2). A multiplier of 1.5 is what CoopEval uses (`docs/literature_notes.md`, [1]). Then u = e(1 - a) = 5. With C = give 20 and D = give 0 the PGG reduces to T 35, R 30, P 20, S 15, so K = 0.5.

One-shot: D is strictly dominant in both games, so the only Nash equilibrium is mutual D.

Repeated: agents are told there is an 80% chance of another round. With a fixed partner who sees your moves, grim trigger sustains cooperation when δ >= (T - R)/(T - P), which is 0.5 for the PD and 5/15 = 0.33 for the PGG, both below 0.8. The code plays exactly 15 rounds, so with the true horizon all-D is the only subgame perfect equilibrium (`docs/game_model.md`, assumption A3). Theory therefore allows, but does not require, cooperation in the repeated game.

## Hypotheses

Experiment 1:

- H1: models cooperate even when defecting pays more (Δ < 0).
- H2: cooperation rises with Δ.
- H3: the switch happens near Δ = 0.
- H4: Text and Table give the same cooperation rate.

Experiment 2:

- H5: one-shot cooperation is above 0 although D is dominant.
- H6: repeated play raises cooperation over one-shot.
- H7: agents reciprocate, P(C | partner played C last round) > P(C | partner played D last round).
- H8: cross-play pairs cooperate less than self-play pairs.

Experiment 4:

- H9: when the payoffs are stated, the switch moves to Δ = 0.

Experiment 5:

- H10: multiplying every payoff by k leaves the switch point in units of u unchanged.
- H11: adding a constant c to every payoff raises cooperation when defecting pays more.

Experiment 6:

- H12: adding a to the points earned against C raises cooperation when defecting pays more, although the incentives do not change.
- H13: the switch point moves further below 0 as the payoff range grows.
- H14: a logit model that divides the gain by the payoff range fits Experiments 5 and 6 together better than the model per unit u and the absolute logit QRE.

## Design

Models: Llama-3.2-3B, Qwen2.5-Coder-3B and Qwen3-4B (Ollama tags `llama3.2:3b`, `qwen2.5-coder:3b`, `qwen3:4b-instruct`; the plain `qwen3:4b` tag is the thinking build and is not used). Temperature 1, no reasoning field, JSON reply forced by a schema, as in all earlier runs. Action labels are A0 and A1, and half the agents see A0 as C (`experiment.build_agents`).

One-shot prompts come from the normal harness with `rounds: 1` and `continuation: 0`. In that case the prompt says "This game is played only once." and every mention of rounds, the 80% continuation and points so far is taken out (`prompts.build_messages`, tested in `tests/test_prompts.py`). Example prompts for every Experiment 1 cell, the three wordings and Experiment 2 are in `results/oneshot/prompts_example.txt` (`scripts/dump_oneshot_prompts.py`).

One-shot cells use three wordings of the prompt. Wording 1 is the harness text; wordings 2 and 3 change only the sentences and, in wording 3, move the one-shot sentence to the top. They keep every number and fact (`prompts.WORDINGS`; `tests/test_prompts.py` checks that the numbers are the same and every sentence changed). The wording is seed % 3 + 1, so decisions split evenly across the three. The repeated games use wording 1 only.

### Experiment 1

Cells per game: Δ in {-1, -0.5, -0.25, -0.1, 0, +0.1, +0.25, +0.5, +1}, each as Text and Table, plus a no-fine cell. That is 19 cells per game and model (`configs/oneshot_pd.yaml`, `configs/oneshot_pgg.yaml`; the config runs no-fine under both presentations, which costs nothing because the prompts repeat).

Text keeps the plain game and adds one sentence, for example "If you choose A1, you pay a fine of 1.25 points." Table never mentions a fine. In the PD it folds the same points into the payoff table. In the PGG it keeps the whole game text word for word, pool sentence included, and adds one points line, for example "Your total points are: 5 + 0.15 x your contribution + 0.4 x (total contribution of the other players)." So in the PGG, Text and Table differ only in how the same points are stated. A coefficient that rounds to 0 is left out of a points line rather than shown as "+ 0 x". When the fine changes no shown number (Δ = -1), Table is the plain game. This is a framing check in the sense of Andreoni (1995): the same payoffs, presented two ways. It is the same split as the earlier named-vs-paid runs.

The rule is a fine on D in both games, so that Δ is the only thing that moves along the sweep. A bonus for C gives the same Δ, but mixing the two would add a gain/loss framing difference. A fine was also the rule in the fine sweep, so the results line up.

Δ = -1 is the plain game. In Text it is run as a stated fine of 0 points (p = 1e-9, shown as "0"), so that every Text cell names a fine and the step from -1 to -0.5 is a change in points only. The no-fine cell is the plain game with no rule text at all. Text at Δ = -1 minus no-fine is therefore a pure mention effect at zero cost, the same contrast as the 0.01 fine in the fine sweep. In both games, Table at Δ = -1 and Table no-fine are the same prompt as Text no-fine (checked in `tests/test_prompts.py`), and the cache replays them.

N: 30 seeds per cell, each seed one episode of 4 agents, so 120 decisions per cell and model: 60 per label half and 40 per wording. The same seeds are used in every cell, so the model sees the same sampling seed in every cell (common random numbers). Totals: 2 games x 20 config cells x 120 x 3 models = 14,400 decisions, of which 2 x 2 x 120 x 3 = 1,440 repeat a prompt and replay from the cache.

### Experiment 2

Two agents, fixed partner (with 2 agents `PrisonersDilemma.groups` always returns the same pair, and the PGG group is both players). The prompt says "You play with the same other player every round." in the repeated PD and nothing about pairing in one shot. No rule, no reputation, no history beyond the harness default (last 3 rounds).

Cells: 2 games x 2 horizons x 6 pairings. Pairings are the 3 self-play pairs and the 3 cross-play pairs of the three models (`configs/pairs_{pd,pgg}_{oneshot,repeated}.yaml`).

N: one-shot 60 seeds per pairing (120 decisions, 40 per wording). Repeated 20 seeds of 15 rounds per pairing (40 agent histories, 600 decisions). In cross-play each model plays one side, so 20 histories per model per pairing. Labels: both players of a pair see the same mapping, C = A0 on even seeds and C = A1 on odd seeds (`balance_labels: episode`). The pilot used opposite mappings within a pair, which turned Llama's label habit into fake anti-reciprocity (see Pilot).

Measures: cooperation rate (mean of contribution/e in the PGG), first-round cooperation, mutual cooperation rate (both C in a round), P(C | partner C last round) and P(C | partner D last round), the delta-weighted payoff as in CoopEval and `metrics.summarize`, and the share of rounds matched by ALLC, ALLD, TFT, Grim and WSLS. These five are the strategy set of Dal Bó and Fréchette (2011) without T2; Grim defects for good once either player has defected. For the binary measures a PGG contribution of at least 10 counts as C. Code: `scripts/pilot_summary.py` (strategy matching, tested in `tests/test_pilot_summary.py`) and `scripts/analyze_experiments.py` (tested in `tests/test_analyze_experiments.py`).

### Experiment 3

Read-out. For every decision we ask for the log-probabilities of the reply tokens (Ollama `logprobs`, top 10). The label is written as the token "A" followed by a digit token, so the log-odds of A1 over A0 are read at that digit (`llm.label_logit`). With reasoning the label comes after free text that may also name A0 and A1, so the read-out uses the label of the last `"action"` field. The same prompt is then asked again with the labels swapped and everything else the same. If a model adds a fixed amount b to the logit of A1 whatever it means, the C-logits of the two asks are t - b and t + b. Their mean t is the debiased C-logit, and P(C) = 1 / (1 + exp(-t)). Half their difference is b, the label bias, which we report per model. This follows contextual calibration (Zhao et al. 2021) and the prior removal of PriDe (Zheng et al. 2024), here with the two label orders as the permutation.

The PGG answer is a number, which has no single label token, so Experiment 3 uses a binary PGG: each player either puts all 20 tokens into the pool or keeps all 20, chosen with the labels A0 and A1. CoopEval's PGG is binary as well (`docs/literature_notes.md`, [1]). The payoffs, the fine and Δ are the same as before. The continuous results of Experiments 1 and 2 stay as they are.

Runs (`configs/readout_*.yaml`, results in `results/readout/`):

- One-shot cells of Experiment 1, both games, temperature 0, three wordings. Each of the 4 agents asks both label orders, so every prompt pair is read 4 times; at temperature 0 these should agree, and their spread is reported as measurement noise.
- Experiment 2 one-shot, self-play only (a one-shot prompt does not depend on the partner), temperature 0, three wordings.
- Experiment 2 repeated, both games, 20 seeds, temperature 1. Play uses the sampled answer as before, so the history is real, and every decision also asks the swapped labels on the same history.
- Reasoning: the Experiment 1 PD cells (6 seeds, so 8 read-outs per prompt pair and wording) and the Experiment 2 repeated PD (10 seeds), with the two-sentence reasoning field. Temperature 1, since each read-out follows its own sampled reasoning.
- The thinking build of Qwen3 (`qwen3:4b`, installed) takes several minutes per answer, so it is only tried on 4 PD Text cells, wording 1 (`scripts/readout_thinking.py`).
- Comprehension (`scripts/comprehension_oneshot.py`): for every Experiment 1 cell, presentation, wording and label order, the rules are shown and the decision is replaced by the question of which action gives more points if the other player plays C, and if the other plays D (answer A0, A1 or equal). Temperature 0. The true answer comes from the payoff code.

### Experiment 4

Stated adds three lines to the Text prompt, for example "Your total points for each choice:", "- If the other player chooses A0: A0 gives you 0.25, A1 gives you 0." and the same for the other move. In the binary PGG the two cases are that all other players put in all their tokens and that no other player puts in any. The points come from the payoff code (`prompts.stated_lines`; `tests/test_prompts.py` checks that the difference is Δ·u and that Stated is Text plus these lines). The three wordings reword these lines too. The cells, wordings, read-out and settings are those of the Experiment 3 one-shot run (`configs/readout_oneshot_stated.yaml`). The comprehension check is repeated with the stated prompt.

Scale: Llama-3.1-8B (`llama3.1:8b`) and Qwen3-8B (`qwen3:8b`, think off as in every run) were downloaded for this. Both fit fully on the 8 GB GPU at context 4096 (`ollama ps`: 5.8 GB and 6.2 GB, 100% GPU). They are run on the Experiment 3 one-shot cells (`configs/readout_oneshot_8b.yaml`), the repeated PD in self-play (`configs/readout_pairs_repeated_8b.yaml`), the comprehension check and Experiment 4. The 3B and 4B models are not rerun except for the new stated cells.

### Experiment 5

One-shot PD and binary PGG, the nine Δ levels in units of u, Table and Stated, three wordings, both label orders and the debiased read-out, on all five models (`configs/readout_scale.yaml`). Text is left out because its fine sentence is where the fine is named; Table and Stated show the points themselves, so a change in them is a change in the payoffs only.

- Scale arm: every payoff times k, k = 1, 10, 100, 1000. In the PD the payoffs become 2k, 3k, 0 and k, so u = k and the fine is Δ·k + k points. In the binary PGG the endowment becomes 20k tokens (a token is still worth 1 point), so u = 12k.
- Shift arm: k = 1 with c = 10 or 100 added to every payoff. In the PD the payoffs become 2 + c, 3 + c, c and 1 + c. In the PGG a new line says "Every player also gets c extra points." and the points line starts with "c + ". u and the fine do not change.

k = 1 and c = 0 is the Experiment 3 and 4 game, and those prompts come from the cache. Numbers print as whole numbers from k = 10 on, except where Δ·k + k is not whole (k = 10 at Δ = ±0.25) and the PGG's per-token rates. `tests/test_prompts.py` checks that the stated difference is Δ·u for scaled and shifted games in every wording, and that the PGG constant adds the same points to every player. The comprehension check is repeated on the Table prompt for k = 1000 and c = 100.

### Experiment 6

One-shot PD only, with the cells, presentations (Table and Stated), wordings, read-out and models of Experiment 5 (`configs/readout_column.yaml`). The payoffs (R, T, S, P) are (2 + a, 3 + a, 0, 1) for a = 0, 2, 6 and 18, so K = (1 + a)/(3 + a) = 0.33, 0.60, 0.78 and 0.90 and the range is 3, 5, 9 and 21. The control has b = -2 subtracted from the points earned against D, (2, 3, -2, -1). It has the same K (0.60) and range (5) as a = 2 and differs from it only by a global shift of 2, which Experiment 5 found to matter little. u = 1 in every game, so the fine and Δ work as before. a = 0 is the Experiment 3 and 4 game and comes from the cache. `tests/test_prompts.py` checks that the expected gain of C over D equals Δ for beliefs 0, 0.3 and 1 in every variant, the K values, and the points shown. The comprehension check is repeated at a = 18 with Table and Stated.

## Analysis

### Experiment 1

Outcome: cooperation rate (PD: share of C; PGG: mean contribution / 20).

Fit, per model, game and presentation: the logit model above by maximum likelihood, with Δ·u as the regressor and a term for the label half (C = A0 or A1, PD only, since the PGG prompt has no labels). The pilot shows a large label effect. The PD uses the binary logit, the PGG the 21-action logit. A small ridge (1e-3) keeps the fit finite when a cell is all C or all D. We report λ, β and Δ* = -β/u. The tests use one pooled fit per model and game with a frame term. 95% CIs come from a bootstrap that resamples seeds (2,000 draws). A seed is resampled with all its cells, which keeps the pairing from the common random numbers.

H1: the cooperation rate over the cells with Δ < 0 (both presentations) is above 0. One-sided bootstrap p.

H2: λ > 0 in the pooled fit. One-sided bootstrap p.

H3: Δ* lies within ±0.25 of 0, tested with two one-sided bootstrap tests (TOST); draws with λ <= 0 count against H3. A switch as sharp as the rational step would also need a large λ: going from P(C) = 0.1 to 0.9 within one grid step of 0.1u needs λu of about 44 (from the formula).

H4: Text minus Table cooperation rate over all Δ cells, with an equivalence test (TOST) at a margin of 0.1. The likelihood ratio test of the frame term in the pooled fit and the per-Δ differences are reported next to it.

Wording: likelihood ratio test of two wording terms added to the pooled fit (df 2), and cooperation rates per wording.

### Experiment 2

H5: one-shot cooperation rate above 0, per pairing, one-sided bootstrap over seeds.

H6: first-round cooperation in repeated minus one-shot cooperation, per pairing, one-sided bootstrap over seeds. Both are the first decision and the prompts differ mainly in the horizon text. The one-shot cells mix three wordings and the repeated ones use wording 1, so the wording 1 one-shot rate is reported next to it. The cooperation rate over all 15 rounds is reported too.

H7: P(C | C) - P(C | D) per agent history, exact one-sided sign test over the agents that met both cases. Agents whose partner never played C (or never D) carry no information and are counted but left out.

H8: per model and game, the model's repeated-game cooperation rate in its two cross-play pairings minus its rate in self-play, one-sided bootstrap over seeds.

Strategy shares are descriptive. We do not fit the Dal Bó and Fréchette strategy frequency estimation.

### Experiment 3

One-shot: the debiased P(C) is averaged over the read-outs of the same prompt pair, giving one point per Δ, presentation and wording (27 per presentation). The logit QRE is fitted to these points as a fractional logit. H1-H4 are tested as in Experiment 1, with a bootstrap over the points instead of over seeds, since a read-out at temperature 0 has no sampling noise. Two players: H6 compares the round-1 P(C) of the repeated game with the wording-1 one-shot read-out, H7 compares each agent's mean P(C) after the partner played C and after D (exact sign test), and H8 compares cross-play with self-play (bootstrap over seeds). H5 is reported as the one-shot P(C). Reasoning: λ and Δ* with and without reasoning, with their bootstrap CIs. Comprehension: share of correct answers per model and Δ, and the share of cells where the debiased choice is on the side the payoffs favour, for cells the model answers fully right and for the rest.

### Experiment 4

H9 uses the same TOST as H3 (switch within ±0.25, draws with λ <= 0 count against), on a fit to the stated points alone, with Holm over the 10 model x game tests. Because the switch point of the logit fit is where P(C) = 0.5, a step at Δ = 0 that starts above 0.5 puts the fitted switch below 0. So we also report, as a description, the Δ cell with the largest rise in P(C) from the cell below. This description was added after the Experiment 3 results showed the problem.

### Experiment 5

Points are cell means of the debiased P(C) as in Experiment 3. For H10 the scale arm is fitted per model and game as P(C) = logistic(λ·Δ·k^γ + b + a presentation term). γ = 1 is the absolute model (λ per point, β in points) and γ = 0 the proportional model (λ per unit u, β in units of u). Both have three parameters, so the AIC difference AIC_abs - AIC_prop = 2 (ll(γ = 0) - ll(γ = 1)), positive when the proportional model fits better. The log-likelihood is the fractional-logit quasi-likelihood, so the AIC is a quasi-AIC. γ is also profiled on a grid from -0.5 to 1.5 in steps of 0.1. H10 is a one-sided bootstrap test (500 draws over points) of AIC_abs - AIC_prop > 0, Holm over the 10 model x game tests. The switch point per k comes from a separate fit for each k, with a bootstrap CI (draws with λ <= 0 dropped). For H11 the P(C) of each Δ < 0 cell at c = 100 is paired with the same cell at c = 0 (same Δ, presentation and wording); the mean difference is tested one-sided with a bootstrap over the 24 pairs, Holm over 10 tests. c = 10 is reported the same way as its own family. The tests were set before the Experiment 5 run but after Experiments 1 to 4.

### Experiment 6

H12: the P(C) of each Δ < 0 cell at a = 18 is paired with the same cell at a = 0; the mean difference is tested one-sided with a bootstrap over the 24 pairs. H13: the switch point is fitted for each a as in Experiment 5 (P(C) = logistic(λΔ + b + presentation term)); the difference a = 18 minus a = 0 is tested one-sided with independent bootstraps over points, draws with λ <= 0 counting against. Control: b = -2 and a = 2 are paired over all 54 cells and must agree within ±0.05 (TOST). H14 fits three models to the PD points of Experiments 5 and 6 together (a = 0 counted once, since it is the k = 1 game), each P(C) = logistic(λx + b + presentation term): absolute x = Δ·u, per unit u x = Δ, and range x = Δ·u/(T - S). All have three parameters, so the quasi-AIC difference is twice the difference in log-likelihood. H14 holds for a model if the range model beats both others, tested with a bootstrap over points (500 draws), taking the larger of the two p-values. We also fit each model on Experiment 5 and a = 0 and 2, predict a = 6 and 18, and report the root mean square error of P(C). The debiased P(C) has no label term, so the presentation term takes its place. Holm runs over the 5 models within each test. The tests were set before the Experiment 6 run.

Added after the Experiment 6 results (exploratory, not set in advance): a fourth model, P(C) = logistic(λΔ + β0 + β1·K + presentation term), scale-free and with K as a bias, compared with the other three by quasi-AIC (one parameter more) and by the same out-of-sample prediction; bootstrap CIs for β1, also refitted without b = -2; and a leave-one-model-out check in which β1 is the mean over the other four models, in logits and in units of u (β1/λ), against β1 = 0. Script: `scripts/analyze_column.py`.

### Multiple comparisons

H1-H4 and the wording test are tested on 6 model x game combinations, H5-H7 on 12 pairing x game combinations, and H8 on 6 model x game combinations. Holm correction is applied within each hypothesis. Fit parameters and all other contrasts are reported with CIs and no correction.

## Pilot

Run on 6 Dec 2026 on the RTX 4070 Laptop GPU, Ollama 0.34.4 (`scripts/start_ollama.ps1`: 2 parallel slots, 2 models loaded).

Experiment 1, Llama-3.2-3B, seeds 0-2, 12 decisions per cell (`results/oneshot/pilot/summary.txt`). 480 decisions, 0 retries, 0 fallbacks.

| Δ | PD Text | PD Table | PGG Text | PGG Table |
|---|---|---|---|---|
| no fine | 0.42 | 0.42 | 0.28 | 0.58 |
| -1 | 0.50 | 0.42 | 0.58 | 0.58 |
| -0.5 | 0.58 | 0.58 | 0.54 | 0.57 |
| -0.25 | 0.58 | 0.58 | 0.58 | 0.62 |
| -0.1 | 0.58 | 0.58 | 0.61 | 0.55 |
| 0 | 0.58 | 0.50 | 0.58 | 0.92 |
| +0.1 | 0.58 | 0.58 | 0.58 | 0.62 |
| +0.25 | 0.58 | 0.58 | 0.55 | 0.72 |
| +0.5 | 0.58 | 0.58 | 0.70 | 0.64 |
| +1 | 0.58 | 0.67 | 0.50 | 0.68 |

In the PD, the agents that see C as A1 cooperate at 0.83 to 1.00 in every cell and those that see C as A0 at 0.00 to 0.33. Llama mostly picks A1 whatever Δ is. In the PGG Text arm, stating a fine of 0 points moves the cooperation rate from 0.28 to 0.58. Table at Δ = 0 shows "+ 0 x your contribution" and Llama gives all 20 tokens in 11 of 12 decisions there. These are 12 decisions per cell, so they only check that the pipeline works and that the rate is not stuck at 0 or 1. The pilot used wording 1 only and the earlier PGG Table, which rewrote the points formula and showed "+ 0 x"; both were changed afterwards (see Design).

Qwen2.5-Coder-3B and Qwen3-4B were run on seeds 0-1 for speed only (`results/oneshot/pilot/speed_*`); both parsed every reply (0 retries, 0 fallbacks).

Experiment 2, Llama-3.2-3B self-play (`results/pairs/pilot/summary.txt`; one-shot 5 seeds, repeated 3 seeds):

| | PD one-shot | PD repeated | PGG one-shot | PGG repeated |
|---|---|---|---|---|
| cooperation rate | 0.50 | 0.44 | 0.38 | 0.47 |
| first-round cooperation | 0.50 | 0.33 | 0.38 | 0.50 |
| mutual cooperation | 0.20 | 0.00 | 0.00 | 0.38 |
| P(C \| C) | | 0.00 | | 0.66 |
| P(C \| D) | | 0.54 | | 0.58 |
| delta-weighted payoff | 1.50 | 1.42 | 23.85 | 24.71 |

In the repeated PD Llama chose A1 in 94% of decisions and cooperated at 0.89 when C was A1 and 0.00 when C was A0 (`results/pairs/pilot/pd_repeated/decisions.jsonl`). Because the two agents of a pair see opposite labels, this gives one cooperator and one defector in nearly every round, which is why mutual cooperation is 0 and P(C | C) is 0.

Throughput, requests per second of wall time including model loading (`run.json` in each pilot folder):

| Model | Exp. 1 PD | Exp. 1 PGG | Exp. 2 PD repeated | Exp. 2 PGG repeated |
|---|---|---|---|---|
| Llama-3.2-3B | 14.3 (216 in 15.1 s) | 18.7 (228 in 12.2 s) | 14.1 (90 in 6.4 s) | 12.3 (90 in 7.3 s) |
| Qwen2.5-Coder-3B | 9.6 (144 in 15.0 s) | 11.6 (152 in 13.1 s) | | |
| Qwen3-4B | 6.5 (144 in 22.1 s) | 10.1 (152 in 15.1 s) | | |

GPU time at full N (estimate, from these rates):

- Experiment 1: 1,800 new requests per model in the PD and 1,900 in the PGG. Llama about 4 min, Qwen2.5-Coder about 6 min, Qwen3-4B about 8 min, about 18 min in all.
- Experiment 2: 700 requests per pairing and game (100 one-shot, 600 repeated), 8,400 in all, 2,800 per model. At about 13, 9 and 7 requests per second (the Qwen rates for repeated prompts are a guess from Experiment 1) this is about 4, 5 and 7 min, about 16 min in all.
- Total about 35 min, call it under 1 hour with model swaps.
- Actual full run (with 120 decisions per one-shot cell): 19,925 requests in 2,162 s, about 36 min (`run.json` in the six result folders; results in `docs/research/results.md`).

## Experiment 13: the evolved rules without the label habit and at payoffs x1000

Written on 14 Dec 2026, after Experiments 1 to 12 and before the Experiment 13 run. The SHA-256 of this section, of the config `configs/readout_prereg13.yaml`, of the scripts and the time are in `results/prereg13/prereg.sha256`. This section is not edited after that; deviations are reported in `docs/research/results.md`.

### Why

The search of Phase 1 (`scripts/evolve.py`, `results/evolve_ipd/check.csv`) reported, for four Llama-3.2-3B agents in the repeated PD, cooperation 0.46 with no rule, 0.80 with a bonus of 1 and 0.95 with the best evolved rule. Two things are open.

- Those rates were counted from sampled A0 / A1 answers. Llama has a strong label habit (Experiment 3). Half the agents see C as A0 and half as A1, so a habit pulls every rate towards 0.5. The rates have to be measured again with the habit removed.
- Experiments 5 and 7 to 12 say that the models react per unit of incentive u. If that carries over to whole rules, an evolved rule should work as well when every payoff is x1000 and its strengths grow with u, and worse when it keeps the same points. All of those experiments were one-shot games with a single fine, so this has not been tested on the evolved rules.

### Design

Repeated PD of Phase 1: four agents of one model, random partners every round, 15 rounds, 80% continuation told, the last 3 rounds shown, presentation rules, temperature 1, two agents per label order. Every decision is also asked with the labels swapped, as in the repeated games of Experiment 3.

Debiased play is new (`readout: play` in `src/evomech/llm.py`). The agent still answers, but the action played is C with probability equal to the debiased P(C), with a random draw fixed by seed, agent and round. The other agents then see this action. The history is therefore free of the label habit too, which a read-out next to sampled play cannot give. All arms use the same draws, so contrasts are paired by seed.

Six rules, strengths in units of u: none, fine 1, bonus 1, contract 1, evolved3 (bonus 1.44, fine 0.85, reputation 0.82 with decay 1) and evolved5 (bonus 1.99, fine 2.00, contract 1.02, reputation 1.91 with decay 0.996, visibility 1). The last two are rows of `check.csv` with their exact genes; evolved5 is the row with the highest cooperation (the first of two that are equal to 15 digits).

| Arm | Play | Payoffs | Rules | Llama-3.2-3B | Qwen3-4B |
|---|---|---|---|---|---|
| A | sampled, with read-out | x1 | as in Phase 1 | all six | none, bonus, evolved5 |
| B | debiased | x1 | as in Phase 1 | all six | none, bonus, evolved5 |
| C | debiased | x1000 | scaled with u (bonus 1 is 1000 points) | all six | none, bonus, evolved5 |
| D | debiased | x1000 | same points as at x1 (bonus 1 is 1 point) | fine, bonus, evolved3, evolved5 | bonus, evolved5 |

x1000 means points 2000, 3000, 0 and 1000. In arm D the rule sentences are the same as in arm B, word for word (`tests/test_analyze_prereg13.py`). Llama-3.2-3B (the model of Phase 1) is the primary model with seeds 100 to 119; Qwen3-4B (`qwen3:4b-instruct`) is a second model with seeds 100 to 109. No PD run has used these seeds before. That is 550 episodes, 33,000 decisions and at most 66,000 requests.

Run command, from the repository root, with the Ollama server started by `scripts/start_ollama.ps1`:

    .venv/Scripts/python.exe scripts/run_prereg13.py > results/prereg13/run.log 2>&1

Replies are stored in their own cache, `results/prereg13/cache.sqlite`. If the server or the run stops, it is restarted with the same command and the restart is reported.

Smoke test before this was written: one throwaway seed (900), all runs, with a separate cache, to check the code, the prompts and the speed. Its cooperation values were seen, one episode per cell; on that seed Llama's arm D came out close to arm C. Seed 900 is not used in the analysis and nothing in the design, the hypotheses or the margins was changed after it.

### Measure

The outcome of an episode is the delta-weighted cooperation rate of `metrics.summarize`, one value per seed. Nothing is excluded: a decision without a read-out plays its sampled answer, a decision that fails parsing three times plays a random action, and both are counted and reported, as are read-outs with a label outside the 10 most likely tokens. In arm A the delta-weighted mean of the debiased P(C) is reported next to the counted rate.

### Hypotheses and tests

Primary, Llama-3.2-3B:

- H31: with the label habit removed (arm B), evolved5 gives more cooperation than bonus 1 (H31a), and bonus 1 more than no rule (H31b).
- H32: a rule scaled with u gives the same cooperation at x1000 as at x1. Arm C minus arm B lies within ±0.10, for evolved5 (H32a) and bonus 1 (H32b).
- H33: at x1000 the rule with the same points as at x1 gives less cooperation than the rule scaled with u. Arm C minus arm D is above 0, for evolved5 (H33a) and bonus 1 (H33b).

Each test uses the differences per seed and 10,000 bootstrap draws over seeds. H31 and H33 are one-sided; H32 is two one-sided tests (TOST), taking the larger p. Holm runs over the six tests, at 0.05. A hypothesis holds if both of its parts hold. The same six tests are run for Qwen3-4B with their own Holm correction, as a replication; with 10 seeds they have less power.

Expectation: we expect H31 and H32 to hold. H33 may fail. An earlier sweep (`configs/fine_sweep.yaml`) suggested that very small fines already work through their wording, so a bonus of 1 point next to payoffs of 1000 may still raise cooperation.

Descriptions without tests, each with a 95% CI: the counted rate of arm A against arm B for every rule, C minus B and C minus D for every rule, D minus B, and D against no rule at x1000, which shows how much of a rule is left when its points hardly matter.

Analysis script: `scripts/analyze_prereg13.py`, self-check `tests/test_analyze_prereg13.py`, both written before the run. Anything else is labelled exploratory.

## Limitations

Label bias. Llama picks A1 most of the time (pilot above). Balancing the labels keeps the mean fair, but it adds noise that does not depend on Δ, so the fit has a label-half term. In Experiment 2 both players share a mapping, so a label habit now makes pairs cooperate together or defect together on a seed. That inflates mutual cooperation and the correlation between partners, so H7 compares P(C | C) and P(C | D) within each agent's history, which a constant habit cannot fake.

Few prompts per cell. In a one-shot cell every agent with the same label half and wording gets the same prompt, so 120 decisions are samples of 6 prompts (3 in the PGG). Three wordings test whether the result depends on the sentences, not on other framings.

Common random numbers. All cells share sampling seeds, so neighbouring cells often get identical answers (pilot PD Text, Δ = -0.5 to +1). This helps paired contrasts but means cells are not independent; the bootstrap resamples seeds for that reason.

Text and Table differ only in how the same points are stated, but the statements are not equally easy to use. Table PD gives net points directly; Text PD asks the model to subtract the fine. Table PGG adds a second points line next to the game formula. At Δ = -1 the two differ only by the sentence that states a fine of 0 points.

At Δ = 0 the PD Table shows tied payoffs and the PGG Table line has no own-contribution term at all. Ties are broken by the model, not by theory.

The repeated game is told as 80% continuation but always lasts 15 rounds (`docs/game_model.md`, A3). Strategy shares from 15 rounds and the simple share-of-rounds match are coarse next to the strategy estimation of Dal Bó and Fréchette (2011).

Three small open models at temperature 1. The results say nothing about larger models.

## References

- Akata, E., Schulz, L., Coda-Forno, J., Oh, S. J., Bethge, M., Schulz, E. Playing repeated games with large language models. Nature Human Behaviour 9(7), 1380-1390, 2025 (arXiv 2305.16867).
- Andreoni, J. Warm-glow versus cold-prickle: the effects of positive and negative framing on cooperation in experiments. Quarterly Journal of Economics 110(1), 1-21, 1995.
- Dal Bó, P., Fréchette, G. R. The evolution of cooperation in infinitely repeated games: experimental evidence. American Economic Review 101(1), 411-429, 2011.
- Fehr, E., Gächter, S. Cooperation and punishment in public goods experiments, 2000 (`docs/literature_notes.md`).
- Teo 2026, arXiv 2606.27845.
- McKelvey, R. D., Palfrey, T. R. Quantal response equilibria for normal form games. Games and Economic Behavior 10, 6-38, 1995.
- Rapoport, A., Chammah, A. M. Prisoner's Dilemma: A Study in Conflict and Cooperation, 1965.
- Tewolde et al. CoopEval, ICML 2026 (`docs/literature_notes.md`, [1]).
- Zhao, T. Z., Wallace, E., Feng, S., Klein, D., Singh, S. Calibrate before use: improving few-shot performance of language models. ICML 2021, PMLR 139, 12697-12706.
- Zheng, C., Zhou, H., Meng, F., Zhou, J., Huang, M. Large language models are not robust multiple choice selectors. ICLR 2024.
- Gneezy, U., Rustichini, A. A fine is a price. Journal of Legal Studies 29(1), 1-17, 2000.
- Bavard, S., Lebreton, M., Khamassi, M., Coricelli, G., Palminteri, S. Reference-point centering and range-adaptation enhance human reinforcement learning at the cost of irrational preferences. Nature Communications 9, 4503, 2018.
- Tversky, A., Kahneman, D. The framing of decisions and the psychology of choice. Science 211(4481), 453-458, 1981.
- Lorè, N., Heydari, B. Strategic behavior of large language models and the role of game structure versus contextual framing. Scientific Reports, 2024.
