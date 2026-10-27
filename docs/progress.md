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
- Full IPD run launched (about 5 hours expected).
  Output: `results/evolve_ipd/` and `results/evolve_ipd.log`.

## Pending

### Weeks 6-8: evolution
- [ ] Finish the IPD run and look at the front: which rules survive, and how
      they compare with the hand-picked rules on the new seeds.
- [ ] Run the same search on the PGG (`--game pgg`).
- [ ] Decide on a budget limit for the bonus. It is still open in `design.md`.
      For now the designer cost is only logged.
- [ ] Figures for the fronts (4 objectives, so pairwise plots or a table).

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
