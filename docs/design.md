# Design document (weeks 1-2)

This fixes what gets built in weeks 3-5: research questions, games, agent set-up,
the mechanism genome, metrics, baselines and models. Choices are taken from the
proposal first, then from the references (see `literature_notes.md`). Where I
had to make a choice myself it is marked as such.

## 1. Research questions

- **RQ1.** Can multi-objective evolutionary search (NSGA-II) find cooperation
  mechanisms for LLM agents that match or Pareto-dominate fixed, manually
  designed baselines on cooperation, welfare, fairness, exploitability and
  simplicity?
- **RQ2.** What trade-offs between these objectives show up on the evolved
  Pareto front, and which mechanism parameters drive them?
- **RQ3.** Do evolved mechanisms generalise across games (IPD and PGG), across
  LLMs, and to agent populations that include selfish or mixed agents?

## 2. Games

Both games are played by n = 4 agents for T = 15 rounds.

**Iterated Prisoner's Dilemma.** Payoffs from CoopEval Table 1a: R=2, T=3, S=0,
P=1. Every round the 4 agents are split into 2 pairs uniformly at random
(CoopEval's Reputation setting), so an agent usually meets a different partner
and reputation information matters.

**Public Goods Game.** All 4 agents form one group. Each gets 20 tokens per round
and contributes an integer c_i in 0..20. Payoff is 20 - c_i + 0.4 * sum(c), i.e.
the pool is multiplied by 1.6 and split equally (Fehr and Gachter 2000).

**Horizon.** Following CoopEval Appendix C, agents are told that after each round
another round is played with probability delta = 0.8 and how many rounds they
have already played. The run itself is always T = 15 rounds and every per-round
average is weighted by delta^(t-1).

**Cooperation level.** To use one genome for both games, each action is mapped
to a cooperation level x in [0, 1]: x = 1 for C and 0 for D in the IPD, x = c/20
in the PGG.

**Incentive unit u.** The largest one-round gain from full defection over full
cooperation, holding the others fixed. IPD: u = max(T-R, P-S) = 1. PGG:
u = 20 * (1 - 0.4) = 12. Mechanism strengths are expressed in multiples of u, so
the same genome means the same thing in both games (needed for RQ3).

## 3. Agent set-up

As in the proposal: every agent gets the same neutral objective ("maximize your
own total points over the whole game"), the current game state and its own
interaction history. The LLM only returns an action; Python computes payoffs,
applies the mechanism, updates reputation and logs everything.

Prompt contents (see `src/evomech/prompts.py`):
- game rules with the full payoff table (IPD) or payoff formula (PGG),
- the active mechanism rules with the actual numbers (inactive rules are left
  out),
- continuation probability, rounds played, own total points, own reputation
  (when reputation is used), and whatever the visibility level allows about
  co-players,
- own last k = 3 rounds: own action, partner's action (IPD) or the group total
  (PGG), and the points broken down by source.

Decisions taken from CoopEval: neutral labels A0/A1 with no game names,
temperature 1, k = 3.

My own decisions:
- Which of A0/A1 means cooperate is counterbalanced: in every episode half of
  the LLM agents see A0 as the cooperative label and half see A1 (with three
  LLM agents the extra one alternates with the seed). A model's bias toward one
  label then cannot look like cooperation, and the label each agent had is
  logged so the bias can be measured. The reply format names both labels and
  gives no example number, so it does not hint at an answer.
- Output is forced to a JSON schema through Ollama's structured outputs:
  `{"action": "A0"|"A1"}` or `{"contribution": 0..20}`. A reply that still fails
  to parse is retried twice with a new seed and then replaced by a random
  action. Retries and fallbacks are logged.
- A `reasoning` switch adds a short free-text field before the action. It is off
  by default because the proposal has the LLM return only the action. The pilot
  has a smaller second run with it switched on, to check whether a missing
  reasoning step is why small models ignore the rules.

## 4. Mechanism genome

One candidate mechanism is the vector below (order is the genome order used by
NSGA-II, `mechanism.GENES`). The six genes are the ones listed in the proposal.

| Gene | Range | Effect in a round (agent i, level x_i, unit u) | Who pays |
|---|---|---|---|
| cooperation_bonus b | [0, 2] | +b * u * x_i | designer (outside money) |
| defection_penalty p | [0, 2] | -p * u * (1 - x_i) | agent; the fine leaves the system |
| reputation_strength s | [0, 2] | + s * u * n/(n-1) * (r_i - mean r) | zero-sum between all agents |
| reputation_decay lambda | [0.1, 1] | r_i <- (1 - lambda) r_i + lambda x_i, r starts at 0.5 | - |
| information_visibility v | {0, 1, 2} | 0: own history only; 1: + co-players' reputation scores; 2: + co-players' last k actions | - |
| contract_strength k | [0, 2] | agent receives k * u * x_i in total, drawn equally from the other members of its group | zero-sum within the group |

Notes:
- **Contract** uses CoopEval's contract form (receive X in total, drawn equally
  from the others), but the amount is set by the mechanism instead of being
  proposed and voted on by the agents. In a PD pair a cooperator facing a
  defector gets k*u from the defector; if both cooperate the payments cancel.
- **Reputation** is a score, not raw history, because the proposal has a
  reputation strength and decay. CoopEval shows raw history instead; raw
  history is what visibility level 2 adds. The payment uses the score after
  this round's update, so part of the incentive is immediate (lambda * s * u)
  and the rest arrives in later rounds. Summed over an undiscounted future the
  total incentive is s * u for any lambda.
- **Units.** At strength 1, bonus, penalty and contract each exactly cancel
  the one-round gain from defecting, so full cooperation becomes weakly
  dominant (checked in `tests/test_mechanism.py` and with the best-response
  agent in `tests/test_agents.py`). This is the textbook threshold and the
  natural "manual design" value.
- Bounds of [0, 2] allow up to twice that threshold. Visibility is an integer
  gene; `Mechanism.from_vector` rounds and clips.

**Order of a round.** Agents choose actions at the same time -> base payoffs ->
reputation update -> mechanism payments -> totals and logs.

## 5. Metrics

Per episode, with round weights w_t proportional to delta^(t-1):

- **Cooperation**: weighted mean of x over agents and rounds. An unweighted
  version is also logged.
- **Welfare**: weighted mean base-game payoff per agent-round, normalised so all
  defect = 0 and all cooperate = 1 (CoopEval normalisation). Only base payoffs
  count; bonuses and fines are transfers to and from the designer, and counting
  them would let a mechanism raise "welfare" just by paying agents.
- **Fairness**: 1 - Gini of the agents' total weighted payoffs including all
  transfers (what agents actually receive). If any total is negative (fines),
  totals are shifted so the lowest is 0 before computing Gini.
- **Exploitability**: measured in separate episodes where one agent is replaced
  by a scripted always-defect agent (the "probe"). Exploitability is the probe's
  weighted payoff per round minus the mean of the other agents, in units of u.
  Positive means the defector out-earns the other agents on average. This is a
  relative advantage, not the probe's own gain from defecting: it also counts
  the loss the defector causes the others, so against full cooperators it is
  still +2/3 u at the strength-1 penalty or bonus (+1/3 u for the contract,
  which compensates the victim). It reaches 0 at a penalty or bonus of 5/3, or
  a contract of 5/4.
- **Simplicity**: number of active rules (bonus, penalty, contract, reputation
  payments, visibility > 0), between 0 and 5. Lower is simpler.
- **Designer cost** (logged, not an objective in the proposal): weighted mean
  (bonus - fine) per agent-round in units of u.

LLM bookkeeping per episode: retry rate, fallback rate and mean latency.

## 6. Baselines

Manually designed mechanisms, mostly CoopEval's families mapped onto the genome:

| Name | Genes | Why |
|---|---|---|
| none | all zero, v = 0 | no-mechanism reference |
| history | v = 2 | CoopEval Reputation- (random partners, see their recent actions) |
| reputation | s = 1, lambda = 0.5, v = 1 | score-based reputation with payments |
| contract | k = 1 | CoopEval-style contract at the dominance threshold |
| penalty | p = 1 | textbook fine at the dominance threshold |
| bonus | b = 1 | textbook subsidy at the dominance threshold |

For the evolution and evaluation phases (weeks 6-11) two search baselines are
added: random search with the same number of evaluations, and a
single-objective GA on a weighted sum, to check whether the multi-objective
search itself adds value.

## 7. Models

Selection criteria: open weights, runs locally through Ollama on the available
GPU (RTX 4070 laptop, 8 GB), three different model families, and fast enough for
thousands of decisions.

Pilot models: `llama3.2:3b` (Meta), `qwen3:4b` (Alibaba), `gemma3:4b` (Google).
I first pulled `qwen3.5:4b`, but Ollama serves its architecture (`qwen35`) one
request at a time, so it stayed at about 3 decisions/s regardless of
concurrency; `qwen3:4b` batches normally. Measured throughput is in
`pilot_report.md`. Larger models (8-9B, 4-bit) are kept for the model
generalisation tests in weeks 9-11.

## 8. Open decisions for week 6

- **How many objectives.** The proposal lists five. NSGA-II is known to lose
  selection pressure with four or more objectives (Deb and Jain 2014). Options
  to discuss with my advisor: keep five and accept it, merge cooperation into
  welfare (they move together), treat simplicity as a constraint, or switch to
  NSGA-III.
- **Designer budget.** The bonus creates utility, which CoopEval's design
  principles rule out, and the fine destroys it. A mechanism that just pays
  everyone to cooperate would look good on cooperation. Designer cost is logged
  so it can become a constraint (constrained-domination, NSGA-II Section VI)
  once agreed.
- **Evaluation budget.** Episodes per candidate, population size and
  generations, based on the pilot's noise and throughput numbers.
