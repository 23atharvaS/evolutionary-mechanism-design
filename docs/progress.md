# Project progress log

Evolutionary Mechanism Design for Stable Cooperation in LLM-Based Multi-Agent
Systems. Stevens 800A, advisor Prof. Cristina Comaniciu. 14-week plan from the
proposal. Mid-stage report due 24 Oct 2026.

## Where it started

The proposal asks whether the rules that keep LLM agents cooperating can be
found by an evolutionary search instead of being picked by hand. Agents play an
Iterated Prisoner's Dilemma (IPD) and a Public Goods Game (PGG), the rules
(bonus, fine, reputation, visibility, contract) are a vector of numbers, and
NSGA-II searches that vector for good trade-offs between cooperation, welfare,
fairness, exploitability and simplicity.

## Done so far

### Weeks 1-2: literature and design (28 Sep)
- `docs/literature_notes.md`: notes on the proposal references.
- `docs/design.md`: research questions, games, agent set-up, genome, metrics,
  baselines, models.
- Main choices: IPD payoffs R,T,S,P = 2,3,0,1 with new random pairs every round;
  PGG with 4 players, 20 tokens, 0.4 back per token; 15 rounds, agents told the
  game continues with probability 0.8, rounds weighted by 0.8^(t-1); rule
  strengths in units u of the one-round gain from defecting (u = 1 in the IPD,
  12 in the PGG); action labels A0/A1 swapped for half the agents.

### Weeks 3-5: simulator and pilot (28 Sep)
- `src/evomech`: games, mechanism genome and payments, scripted agents,
  prompts and answer parsing, Ollama client with a reply cache, episode runner,
  metrics, YAML experiment runner.
- Tests (now 85) and a scripted best-response check that matched the theory
  for every hand-picked rule.
- Throughput benchmark of the local models (llama3.2:3b, gemma3:4b, qwen3:4b).
- Pilot: 3 models x 6 hand-picked rules x 2 games x 3 seeds, 216 episodes,
  11,340 decisions, all replies readable. Write-up in `docs/pilot_report.md`.
- Findings:
  - In the IPD the fine raised cooperation for every model
    (Llama 0.47 to 0.77, Gemma 0.62 to 0.90, Qwen 0.29 to 0.68).
  - In the PGG the models barely reacted.
  - There is a strong A0/A1 label bias (Llama 0.41 vs 0.87).
  - Welfare equals cooperation in both games, so it was dropped as a
    separate objective.
- Reasoning arm (short reasoning field before the answer) run as a side test.

### Demos (12-13 Oct)
- `scripts/live_demo.py` (terminal) and `scripts/visual_demo.py` (browser page
  that shows each round, the text each player read and its reply).

### Preview search and extra experiments (13-20 Oct)
- `src/evomech/nsga2.py`: own NSGA-II (non-dominated sort, crowding distance,
  SBX, polynomial mutation, starting population, repair). Checked on Schaffer's
  problem.
- `scripts/evolve_demo.py`: small search on Llama, IPD, bonus/fine/contract
  only, 2 objectives.
  - Rechecked on new seeds, the best evolved rule reached 0.95 cooperation,
    against 0.81 for the best hand-picked rule.
  - The always-defect agent ended up earning less than the others under
    that rule.
- Fine sweep (`configs/fine_sweep.yaml`):
  - A fine of only 0.01 points raised Llama's cooperation from 0.49 to 0.66
    (p = 0.002), 57% of the gain of a fine of 2.
  - So the models react to a fine being mentioned more than to its size.
  - Because of this, any strength below 0.1 is switched off in the search.
- Mixed-model pilot (`configs/mixed_pilot.yaml`, `scripts/analyze_mixed.py`):
  2 copies each of two models, IPD, 45 episodes, 2,700 decisions.
  - Every model stayed within 0.06 of its single-model cooperation.
  - With no rule, Qwen out-earned its partners.
  - The fine pulled Qwen's cooperation up to about 0.7.
  - The contract did not stop Qwen from out-earning its partners.

### Mid-stage report (17-24 Oct)
- Figures in `docs/midterm/figures`. Report went from 9 pages, to 4, to the
  final 3-page IEEE version that follows the course requirements, with 7
  recent IEEE/ACM/ACL references.
- Advisor feedback on the 3-page version: more focused. For the final report
  she wants:
  - the games and their payoffs defined in the text
  - the metrics explained, especially the probe advantage
  - the experiments explained, e.g. how agents were grouped (IPD: 4 agents
    in 2 random pairs per round; PGG: all 4 together)

### Week 6: full search started (26 Oct)
- `mechanism.tidy()`:
  - cleans each genome before it is played: weak rules switched off,
    visibility made a whole level, decay reset when there is no reputation
  - this way equal rules are not played twice
- `scripts/evolve.py`: the full search.
  - Genome: all 6 genes.
  - 4 objectives: cooperation, fairness, exploitability, number of rules.
  - Model: Llama 3.2 3B.
  - Budget: population 32, 25 generations, 3 seeds per candidate.
  - The 6 hand-picked rules are in the first population.
  - The final front is rechecked on 5 new seeds.
  - Restartable from the reply cache.
- Full IPD run (26-27 Oct):
  - The first try was stopped after generation 2 because the laptop ran low
    on memory. It was restarted in a separate terminal and the finished part
    replayed from the cache.
  - 744 rules played in about 4.8 h. Output is in `results/evolve_ipd/`
    (`run.log`, `evaluated.csv`, `front.csv`, `check.csv`).
- IPD results on 5 new seeds (`check.csv`):

  | Rule | Rules on | Coop. | Exploit. |
  |---|---|---|---|
  | no rule (hand-picked) | 0 | 0.46 | +1.14 |
  | best hand-picked (bonus 1) | 1 | 0.80 | +0.60 |
  | fine 1 (hand-picked) | 1 | 0.77 | +0.60 |
  | contract 1.72 (evolved) | 1 | 0.78 | -0.49 |
  | fine 0.30, contract 1.29 (evolved) | 2 | 0.85 | -0.34 |
  | bonus 1.44, fine 0.85, reputation 0.82 (evolved) | 3 | 0.91 | -1.55 |
  | bonus 1.99, fine 2, contract 1.02, reputation 1.91, visibility 1 (evolved) | 5 | 0.95 | -6.03 |

- What this shows:
  - 24 of the 31 evolved rules beat every hand-picked rule on cooperation,
    and 25 of 31 leave the always-defect agent worse off than the LLM
    players, while every hand-picked rule lets it gain (+0.25 to +1.14).
  - With one rule, cooperation is about the same as the best hand-picked
    rule, but a stronger contract (1.7 instead of 1) turns a selfish gain
    into a loss.
  - Fine plus contract with 2 rules already reaches 0.85.
  - The top rules use big bonuses (close to 2). They work partly by paying
    agents to cooperate, which is why the bonus budget limit still matters.
  - Noise: bonus 1.02 (evolved) and bonus 1.00 (hand-picked) are almost the
    same rule but got 0.85 and 0.80, so differences below about 0.05 should
    not be read as real.

### Week 6-7: full search on the PGG (27 Oct)
- Same settings as the IPD run. 756 rules played in about 8.5 h. Output is in
  `results/evolve_pgg/`. Best cooperation stopped rising after generation 9
  (0.64).
- PGG results on 5 new seeds (`check.csv`):

  | Rule | Rules on | Coop. | Exploit. |
  |---|---|---|---|
  | no rule (hand-picked) | 0 | 0.52 | +0.86 |
  | best hand-picked (bonus 1) | 1 | 0.63 | +0.40 |
  | fine 1 (hand-picked) | 1 | 0.56 | +0.35 |
  | bonus 1.11, contract 0.42 (evolved) | 2 | 0.58 | -0.00 |
  | bonus 1.13, fine 0.56, reputation 0.71 (evolved) | 3 | 0.66 | -0.62 |
  | bonus 1.96, fine 1.86, contract 0.78, reputation 1.77, visibility 1 (evolved) | 5 | 0.67 | -3.61 |

- What this shows:
  - Cooperation in the PGG hardly moves. The best evolved rule reached 0.67
    against 0.63 for bonus 1, which is inside the noise. Only 10 of the 31
    evolved rules beat the best hand-picked one at all.
  - The gain is in protection from selfish agents: 27 of 31 evolved rules
    leave the always-defect agent worse off, while every hand-picked rule
    lets it gain (+0.20 to +0.86).
  - A 3-rule mix (bonus about 1.1, fine about 0.56, slow reputation) is as
    cooperative as the 5-rule ones, keeps fairness at 0.99, and is much
    weaker, so it is the most useful PGG result.
  - The same pattern as the IPD: the strongest rules use bonuses close to 2.

### Week 8: convergence, cost and figure (3 Nov)
- `scripts/analyze_search.py` works from the saved files, no new games.
  Figure in `docs/figures/search_results.png`, numbers with designer cost in
  `results/evolve_*/summary.csv`.
- Convergence (hypervolume of the best front so far, 4 objectives):
  - IPD: 0.241 at generation 0, 0.358 at generation 25, still +5.9% over
    the last 5 generations, so the IPD search had not finished improving.
  - PGG: 0.169 to 0.285, only +1.5% over the last 5, so it has levelled off.
- Designer cost (bonus paid minus fines taken, u per agent and round), worked
  out exactly from the saved cooperation as b*C - p*(1-C) and checked
  against the pilot logs:
  - IPD: hand-picked -0.23 to +0.80, evolved -0.12 to +1.78. The top rule
    (0.95 cooperation) pays 1.78 u per agent and round, almost as much as
    the 2 points of mutual cooperation itself.
  - PGG: hand-picked -0.44 to +0.63, evolved +0.44 to +0.93. Every evolved
    rule costs the designer money.
  - So the high cooperation partly comes from paying for it, and a budget
    limit is needed for a fair comparison.

## Pending

### Weeks 6-8: evolution
- [x] Finish the IPD run and look at the front (27 Oct, see above).
- [x] Run the same search on the PGG (27 Oct, see above).
- [ ] Decide on a budget limit for the bonus. It is still open in `design.md`.
      For now the designer cost is only logged.
- [x] Figures for the fronts and convergence check (3 Nov, see above).
- [ ] IPD search was still improving at generation 25: continue it to 40
      generations (the first 25 replay from the cache, about 3 h new).

### Weeks 9-11: evaluation
- [ ] Search baselines from `design.md`:
  - random search with the same number of evaluations
  - a single-objective GA on a weighted sum
- [ ] Compare evolved rules with the hand-picked ones on more seeds.
- [ ] Test the evolved rules on Gemma and Qwen, in mixed groups, and with
      selfish agents.
- [ ] Cross-game test: rules evolved on the IPD played in the PGG and the
      other way round.
- [ ] Control for the mention effect: put a rule's payoffs in the points table
      without naming the rule.

### Weeks 12-14: analysis and final report
- [ ] Analysis of the results and limitations (small models, one prompt
      wording, few seeds).
- [ ] Final report, including what the advisor asked for:
  - define both games and their payoffs
  - explain every metric, including the probe advantage
  - describe how agents are grouped in each experiment
