# Pre-registration: Experiments 14 to 17

Written on 15 Dec 2026, before the run. The SHA-256 of this file, of `configs/prereg14_17.yaml` and of `scripts/run_prereg14.py`, and the time, are in `results/prereg14_17/prereg.sha256`. This file is not edited afterwards; deviations are reported with the results.

A smoke test with one throwaway seed (900) and one wording on Llama-3.2-3B was seen before this was written. In it the fine that is only stated and the fine that is taken gave about the same cooperation (0.84 and 0.82), and the stock survived in the three arms that state the share. The design and the tests were not changed after it. Seed 900 is not used.

The runs are small because the time on one laptop GPU was limited: 10 rounds instead of 15, 6 seeds, and 5 runs per arm in the shared stock.

Models: Llama-3.2-3B, Qwen3-4B, Qwen2.5-Coder-3B, Gemma-3-4B, Llama-3.1-8B and Qwen3-8B, 4-bit, local. If time runs out, the models are dropped from the end of this list and this is reported.

## Experiment 14: the words or the cost
One round, debiased P(C), temperature 0, wordings 1 to 6. Conditions: no rule; an unrelated sentence; a cost of 0.01 only in the payoff table; a fine of 0.01 on cooperating; a "fee" of 0.01 on defecting; a fine of 0.01 on defecting; a fine of 1 on defecting. A cell is model x wording (36 per condition), and conditions are compared within cells.
- H34a: fine 0.01 is above no rule. H34b: the unrelated sentence is within 0.10 of no rule. H34c: the hidden cost is within 0.10 of no rule. H34d: the fine on cooperating is below no rule.

## Experiment 15: taken or only stated
Repeated PD, 4 agents, 10 rounds, 80% continuation told, debiased play, history of 3 rounds. The history also shows the total of the other player, so an agent sees whether a defector paid. Arms: no rule, fine 0.01 taken, the same fine stated but never taken; for Llama-3.2-3B and Qwen3-4B also a fine of 1 in both forms.
- H35: in rounds 6 to 10 cooperation is higher when the 0.01 fine is taken than when it is only stated. If H35 fails, we also report whether the two are equal within 0.10.

## Experiment 16: the evolved rules on other models
Same game. The evolved rule set with five rules, found on Llama-3.2-3B, against no rule.
- H36: cooperation rises by more than 0.20, with a 95% interval above 0, in at least 4 of the 5 other models.

## Experiment 17: a shared stock
A short version of GovSim (Piatti et al., 2024) without conversations (`src/evomech/commons.py`): 5 players, 12 months. Arms: no rule; "if everyone takes more than x, the stock will be smaller"; the share stated as a rule; the same with a fine of 0.1 per unit above it; all three sentences. A run survives if the stock lasts 12 months.
- H37: survival is higher with the stated share and fine than with no rule.

## Tests
One value per cell, episode or run. Bootstrap with 10,000 draws that resamples within each model, so the conclusions are about these models. H34a, H34d, H35 and H37 are one-sided; H34b and H34c are two one-sided tests. Holm over these six at 0.05. H36 is a count. Everything else, such as the fee against the fine or the stated share without a fine, is described with a 95% interval and not tested.
