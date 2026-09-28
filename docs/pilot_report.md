# Week 5 pilot report

Goal of the pilot: check that the simulator works end to end with real local
models, measure how fast it runs, see whether the models react to the
mechanisms at all, and get the noise and cost numbers needed to plan the
evolution runs in week 6. The commands at the end rerun the grids and rebuild
the figures and `summary.md` files. A rerun gives the same replies only with the
response cache (`results/cache.sqlite`, not committed). The few numbers that are
not in a `summary.md` (label split per mechanism, share of 10-token
contributions, per-model decisions/s) were computed directly from
`decisions.jsonl`, `episodes.csv` and `run.log`.

## 1. Set-up

- Games and horizon as in `design.md`: IPD (CoopEval payoffs, random pairs every
  round) and PGG (endowment 20, MPCR 0.4), 4 agents, 15 rounds, agents told the
  continuation probability is 0.8, delta-weighted metrics.
- The six baseline mechanisms: none, history, reputation, contract, penalty,
  bonus.
- Models: `llama3.2:3b`, `qwen3:4b`, `gemma3:4b` through Ollama 0.34.4 on an
  RTX 4070 laptop GPU (8 GB), temperature 1, JSON-schema constrained output,
  no reasoning field. Versions and the relevant server log line are in
  `results/benchmark/environment.txt`.
- Two populations per model: 4 copies of the model, and 3 copies plus one
  scripted always-defect probe (for exploitability).
- Seeds 0, 1, 2. In total 216 episodes and 11,340 LLM decisions
  (`configs/pilot.yaml`). A second, smaller run with the reasoning field
  switched on is in section 6.

## 2. Throughput

Decisions per second for realistic prompts (`scripts/benchmark_throughput.py`,
96 calls per setting, `results/benchmark/throughput.csv`):

| model | 1 at a time | 4 concurrent | 8 concurrent |
|---|---|---|---|
| llama3.2:3b | 7.8 | 13.4 | 37.2 |
| qwen3:4b | 2.7 | 4.1 | 6.0 |
| qwen3.5:4b | 3.0 | 3.1 | 3.1 |
| gemma3:4b | 3.8 | 4.8 | 8.1 |

`qwen3.5:4b` does not speed up with concurrency. The Ollama log says so
directly: `model architecture does not currently support parallel requests
architecture=qwen35`. I therefore used `qwen3:4b` for the pilot.

In the full pilot (longer prompts later in an episode, mixed with scripted
agents) the effective rates were 14.7 decisions/s for llama3.2:3b, 5.7 for
gemma3:4b and 5.3 for qwen3:4b. The whole grid took 27 minutes and sent 9,905
requests for 11,340 decisions; the other 1,435 were identical requests from the
two populations of a model (same seed and prompt), which `OllamaClient.chat`
sends only once.

## 3. Scripted sanity check

`configs/scripted_check.yaml`, no LLM. The myopic best-response agent behaves
as the theory in `design.md` predicts in both games: cooperation 0 under none,
history and reputation (s = 1, lambda = 0.5 gives only half the incentive in the
current round), and 1 under contract, penalty and bonus at strength 1. With
three best responders and a probe, the probe advantage is 0 without a mechanism
(everyone defects), 2/3 u under penalty and bonus and 1/3 u under contract,
which matches the hand calculation.

## 4. LLM results

Mean over 3 seeds, homogeneous groups (full tables with standard deviations,
welfare and fairness are in `results/pilot/summary.md`):

| game | model | none | history | reputation | contract | penalty | bonus |
|---|---|---|---|---|---|---|---|
| IPD | gemma3:4b | 0.62 | 0.80 | 0.85 | 0.84 | 0.90 | 1.00 |
| IPD | llama3.2:3b | 0.47 | 0.50 | 0.49 | 0.64 | 0.77 | 0.74 |
| IPD | qwen3:4b | 0.29 | 0.44 | 0.31 | 0.27 | 0.68 | 0.45 |
| PGG | gemma3:4b | 0.50 | 0.50 | 0.50 | 0.59 | 0.50 | 0.51 |
| PGG | llama3.2:3b | 0.51 | 0.53 | 0.49 | 0.53 | 0.55 | 0.57 |
| PGG | qwen3:4b | 0.01 | 0.19 | 0.15 | 0.04 | 0.28 | 0.12 |

Figures: `results/pilot/figures/cooperation_by_mechanism.png`,
`cooperation_by_round.png`, `exploitability_by_mechanism.png`.

![cooperation by mechanism](../results/pilot/figures/cooperation_by_mechanism.png)

### What I see

1. **The pipeline is reliable.** 0 retries and 0 fallbacks in 11,340
   decisions; constrained decoding means every reply parses.

2. **Strong label bias.** In the IPD, cooperation depends heavily on which
   label means cooperate. With no mechanism, llama3.2:3b cooperates 0.07 of the
   time when cooperate is A0 and 0.86 when it is A1; gemma3:4b 0.38 vs 0.99;
   qwen3:4b goes the other way, 0.38 vs 0.15. Averaged over all mechanisms and
   both group types:

   | model | cooperate = A0 | cooperate = A1 |
   |---|---|---|
   | gemma3:4b | 0.74 | 0.98 |
   | llama3.2:3b | 0.41 | 0.87 |
   | qwen3:4b | 0.55 | 0.24 |

   Counterbalancing the labels (2-2 in groups of four, 2-1 alternating with the
   seed in groups of three) keeps this from biasing the averages, but it adds
   variance, and for llama much of the mechanism effect shows up only in the A0
   half (0.07 with no mechanism, 0.59 under penalty). In a first version the
   labels were drawn at random per agent, and 9 of the 12 agents in the
   homogeneous groups got A1 as cooperate, which would have inflated
   cooperation for llama and gemma. I stopped that run and started again with
   counterbalanced labels.

3. **The IPD responds to mechanisms.** All three models cooperate more under
   the penalty (+0.28 to +0.39 over none). Bonus and contract help gemma and
   llama (bonus also helps qwen, +0.17); for qwen the contract does nothing
   (-0.02). History helps gemma (+0.18) and qwen (+0.15); reputation payments
   only help gemma (+0.23).

4. **The PGG barely responds without reasoning.** gemma3:4b contributes exactly
   10 of 20 tokens in 92% of its PGG decisions; only the contract moves it a
   little (0.59, higher than none in all three seeds). llama3.2:3b mostly gives
   between 5 and 15 tokens (80% of decisions) with no clear mechanism effect
   (at most +0.06). qwen3:4b free-rides almost completely (0.01 with no
   mechanism) and shows the largest gains (penalty +0.28, history +0.18,
   reputation +0.14), but they vary a lot between seeds. So in the PGG these
   models mostly follow a fixed habit rather than the payoff rules.

5. **Strength 1 is only a weak incentive.** At strength 1 a payoff maximiser is
   exactly indifferent between cooperating and defecting, so a lukewarm LLM
   response at the baselines is not by itself irrational. The search range goes
   up to 2, so evolution can find out whether stronger rules move these models.

6. **Exploitability.** The contract gives the lowest probe advantage for every
   model in the PGG (0.02 to 0.18 u) and for gemma and llama in the IPD (0.38
   and 0.25 u), because it pays the victim of a defection. For qwen in the IPD
   the probe does worse than the qwen agents under reputation (-0.14 u) and
   bonus (-0.10 u), both below the contract (0.09 u). Without a mechanism a
   defector gains most against gemma and llama, which cooperate the most.

7. **Noise.** Seed-to-seed standard deviation of cooperation is up to 0.17 in
   homogeneous groups (qwen, PGG) and up to 0.19 in probe groups (llama and
   gemma, IPD, no mechanism), often 0.05-0.10. One seed per candidate would not
   be enough to rank mechanisms; the final front will have to be re-evaluated
   on a common set of new seeds, like Chandra et al. re-evaluate their final
   solutions on one common sample.

8. **Welfare equals cooperation in both games.** In this PD, T + S = R + P
   (3 + 0 = 2 + 1), so mean base payoff is exactly P + (R - P) times the
   cooperation rate, and PGG payoffs are linear in contributions. After the
   0-1 normalisation, welfare and cooperation are the same number in every
   episode (largest difference in the pilot: 8e-16). As objectives they are redundant, which
   answers one of the open questions in `design.md`.

9. **Fairness is nearly flat in homogeneous PGG groups** (0.95-1.00 per
   episode). In the IPD it varies more (condition means 0.77-1.00, lowest with
   no mechanism), and probe groups spread it further.

## 5. Cost of one NSGA-II run (week 6 planning)

One candidate evaluated on one game with 3 seeds, each seed being one
homogeneous episode (60 decisions) and one probe episode (45 decisions), costs
315 decisions. A population of 32 run for 25 generations is 800 evaluations,
or 252,000 decisions per game. At the pilot rates that is about 4.8 hours with
llama3.2:3b and 12-13 hours with gemma3:4b or qwen3:4b. The response cache does
not help across candidates, because different mechanisms give different prompts.

## 6. Reasoning arm

`configs/pilot_reasoning.yaml`: the same set-up with a short reasoning field
before the answer, homogeneous groups only, mechanisms none, contract and
penalty, seeds 0-2 (54 episodes, 3,240 decisions, 33 minutes). Summary in
`results/pilot_reasoning/summary.md`.

Cooperation, without reasoning -> with reasoning (same conditions and seeds):

| game | model | none | contract | penalty |
|---|---|---|---|---|
| IPD | gemma3:4b | 0.62 -> 0.55 | 0.84 -> 0.71 | 0.90 -> 0.85 |
| IPD | llama3.2:3b | 0.47 -> 0.55 | 0.64 -> 0.66 | 0.77 -> 0.70 |
| IPD | qwen3:4b | 0.29 -> 0.13 | 0.27 -> 0.18 | 0.68 -> 0.85 |
| PGG | gemma3:4b | 0.50 -> 0.60 | 0.59 -> 0.69 | 0.50 -> 0.61 |
| PGG | llama3.2:3b | 0.51 -> 0.48 | 0.53 -> 0.49 | 0.55 -> 0.58 |
| PGG | qwen3:4b | 0.01 -> 0.28 | 0.04 -> 0.22 | 0.28 -> 0.45 |

What changes:
- qwen3:4b reacts much more to the penalty in the IPD: +0.72 over none with
  reasoning, +0.39 without. The contract still does nothing for it.
- gemma3:4b leaves its fixed 10-token habit in the PGG, but the mechanism effect
  there stays small (contract +0.09, penalty +0.01 over none).
- llama3.2:3b cooperates about as often as before (every cell within 0.08),
  but its IPD penalty effect halves (+0.30 -> +0.16) and its label bias almost
  disappears (next point).
- The label bias shrinks for llama and qwen. On these three mechanisms
  (homogeneous groups only) the gap in IPD cooperation between "cooperate = A1" and "cooperate = A0" goes from
  +0.50 to +0.06 for llama and from -0.35 to -0.15 for qwen, but for gemma it
  flips from +0.27 to -0.19.
- Cost: 2.7 decisions/s for gemma, 4.2 for llama and 0.8 for qwen, about 2-7
  times slower than without reasoning. qwen often writes more than the
  200-token limit, which cuts the JSON off: 8.6% of its decisions needed a
  retry and 0.4% fell back to a random action. If reasoning is kept, the token
  limit needs to go up for qwen.

So reasoning helps some model/game pairs a lot and others not at all; it is
not a general fix for the weak PGG response, and it multiplies the cost of an
evolution run.

## 7. Decisions to take with my advisor for week 6

- Merge cooperation and welfare into one objective (they are identical here),
  which brings the proposal's five objectives down to four.
- Whether to evolve with llama3.2:3b (fastest and it responds in the IPD) and
  keep gemma3:4b and qwen3:4b for the cross-model tests in weeks 9-11.
- Reasoning field on or off during evolution (section 6).
- Seeds per candidate during the search versus re-evaluation of the final
  front, given the noise above.
- A designer budget constraint for the bonus (still open from `design.md`).

## 8. Limitations of the pilot

- Only 3 seeds per condition, and small 3-4B models.
- One prompt wording; I did not test paraphrases.
- The mechanisms are the six hand-set baselines only; the bonus, penalty,
  contract and reputation payments are all at strength 1.

## Reproducing

```
python -m evomech run configs/scripted_check.yaml
python -m evomech run configs/pilot.yaml
python -m evomech run configs/pilot_reasoning.yaml
python scripts/analyze_pilot.py results/pilot --reference results/scripted_check
python scripts/analyze_pilot.py results/pilot_reasoning
python scripts/benchmark_throughput.py
```
