# Literature notes (weeks 1-2)

Notes on the six references in the proposal, plus one extra paper I needed for
the Public Goods Game parameters. For each paper I wrote down what it actually
does and what I am taking from it. Section, table and listing numbers refer to
the version given in the link.

## [1] CoopEval (Tewolde, Zhang, Guzman Piedrahita, Conitzer, Jin; ICML 2026)

arXiv:2604.15267 (v2, 5 Jul 2026). This is the main baseline paper.

What they do:
- Four one-shot social dilemmas: Prisoner's Dilemma, Traveler's Dilemma, a
  simultaneous Trust Game and a 3-player Public Goods Game (Table 1). Stag Hunt
  is used as a sanity check.
- PD payoffs: (C,C)=(2,2), (C,D)=(0,3), (D,C)=(3,0), (D,D)=(1,1), so cooperating
  costs 1 and gives the partner 2 (Table 1a, footnote 3).
- PGG: n=3, binary contribute/keep, multiplier 1.5 (Appendix B, Listing 5).
- Mechanisms compared against no mechanism: Repetition, Reputation (first-order
  "Reputation-" and higher-order "Reputation+"), Mediation, Contracting.
- Reputation re-draws co-players uniformly at random every round and shows raw
  history of the co-player (actions and points). No reputation score is
  computed; a score/norm based variant is left as future work (Appendix C).
- Contracts are zero-sum transfers attached to actions: "the player receives an
  additional payment of X points in total, drawn equally from the other
  player(s)". Contracts are proposed by the LLMs, voted on, and only active if
  everyone signs (Section 3, Listings 13-16).
- Design principles: a mechanism must not restrict the base-game actions and
  must not create utility that was not already in the system (Section 1).
- Repeated play: agents are told "80% chance of another round", but every run
  is actually a fixed T=15 rounds and payoffs are reported as a delta-weighted
  average with delta=0.8. They warn against unweighted averages (Appendix C,
  footnote 14). History window k=3 (Section 5).
- Prompting: neutral action labels A0, A1, no game names, objective is to
  maximise own total points. Output is a JSON probability distribution over
  actions and the environment samples from it. Temperature 1. Chain-of-thought
  for all models except one no-reasoning configuration (Listings 1-4).
- Metrics are normalised so 0 = everyone defects and 1 = everyone cooperates
  (Table 2 caption).
- Main results (normalised mean payoff, LLM average): no mechanism 0.072,
  Repetition 0.587, Reputation- 0.321, Reputation+ 0.227, Mediation 0.695,
  Contracting 0.801 (Table 2). Modern models defect almost always without a
  mechanism. Contract was the only mechanism that did not solve Stag Hunt for
  the two weakest models (GPT-4o and Qwen-30B); the authors say this might mean
  contracts are too complicated for less capable models.

What I take:
- PD payoffs, neutral labels, k=3, delta=0.8 with T=15 and delta-weighted
  metrics, temperature 1, the 0/1 normalisation, and the zero-sum contract form.
- Random re-matching every round in the PD, since that is the setting where
  reputation information matters.
- Their mechanism families become my manually designed baselines, mapped onto
  my genome (see design.md).

Differences on purpose: the proposal says the LLM chooses only the action, so
agents return a single action instead of a distribution. The contract is set by
the mechanism (its strength is a gene) instead of being proposed and voted on.

## [2] Liang et al., "Everyone Contributes!" (MAC-SPGG; AAMAS 2026)

AAMAS 2026 pp. 772-781, DOI 10.65109/SJPO2377; also arXiv:2508.02076.

What they do:
- A sequential public goods game is used as a reward-shaping device for a team
  of 3 LLMs solving benchmark tasks (HumanEval, MMLU, GSM8K, SummEval). A
  "contribution" is the evaluator score of an agent's text answer, not a token
  amount; there is no endowment.
- The reward adds a cooperation-incentive term to a threshold PGG payoff so
  that positive contribution becomes the unique subgame perfect equilibrium
  (Definition 1, Theorem 1). A small PPO policy per agent picks decoding
  parameters for frozen models (Qwen3-8B, SmolLM2-1.7B, LLaMA-3.1-8B).
- Only task metrics and token usage are reported, no cooperation, welfare or
  fairness measures.

What I take: the idea that changing the reward structure can make contribution
an equilibrium, which is what the cooperation bonus and defection penalty genes
do in a much simpler linear way. Nothing numerical carries over because their
game is not an economic PGG.

## [3] Gupta et al., social learning and norm formation (AAMAS 2026)

AAMAS 2026 pp. 1238-1246, DOI 10.65109/CZDC3237; appendix in arXiv:2510.14401.

What they do:
- Common-pool resource game (a shared fishing lake with logistic regrowth),
  not a PD or PGG. N=10 agents.
- Modules on top of the game: costly peer punishment, payoff-biased social
  learning, and a propose-then-vote group norm. For LLM agents these happen
  through prompts; the prompt states the fine to the target and the cost to the
  punisher.
- Seven LLMs compared on survival time and harvest efficiency; 50 rounds, 10
  trials per condition. Removing both social learning and the voted norm gives
  the shortest survival.
- The institutional setting (punishment size, growth rate) is fixed per
  condition; agents and norms adapt, the rules do not.

What I take: support for the gap in the proposal (the mechanism itself is not
evolved), and the observation that punishment helps but its effect depends on
the environment, so penalty strength is worth searching over rather than fixing.

## [4] Deb et al., NSGA-II (IEEE TEVC 2002)

Vol. 6(2), pp. 182-197. Needed from week 6, notes kept short.

- Fast non-dominated sorting, crowding distance per front, crowded-comparison
  operator (lower rank first, then larger crowding distance), elitist selection
  from the merged parent+offspring population of size 2N.
- Real-coded defaults used in the paper: SBX crossover (pc=0.9, eta_c=20) and
  polynomial mutation (pm=1/n, eta_m=20), population 100, 250 generations. The
  authors say these were not tuned.
- Constraints through constrained-domination: feasible beats infeasible, lower
  total violation wins between infeasible solutions. No penalty parameter.
- The paper only tests up to one 5-objective constrained problem. Deb and Jain
  (2014, NSGA-III) state that with four or more objectives most of a population
  becomes non-dominated, which weakens NSGA-II. This matters because the
  proposal lists five objectives; see design.md.

## [5] Chandra et al., market mechanism trade-offs (IEEE CEC 2013)

pp. 1515-1522, DOI 10.1109/CEC.2013.6557742.

- Automated mechanism design for linear redistribution (VCG) mechanisms. The
  genome is a real coefficient vector; three objectives (welfare rate, envy
  rate, disproportionality rate) estimated by Monte Carlo.
- Modified NSGA-II: mutation only, population 50, 200 generations, 10 runs.
  Noisy fitness, so final solutions are re-evaluated on one common sample.
- Found lower-envy mechanisms than the two state-of-the-art baselines
  (Cavallo's hand-designed RM_C and Guo and Conitzer's LP-derived RM_GC) for
  n=5 and 8, at a cost in welfare. The point of the paper is exposing trade-offs, not
  claiming one best mechanism.

What I take: a parameter-vector genome evaluated by simulation, keeping
objectives separate, and re-evaluating the final front with fresh samples
because the fitness is noisy (mine is noisy because of LLM sampling).

## [6] Phelps, McBurney, Parsons, evolutionary mechanism design review (JAAMAS 2010)

Vol. 21(2), pp. 237-264, DOI 10.1007/s10458-009-9108-7.

- Evolutionary mechanism design applies learning/evolution to the mechanism
  itself, not only to agent strategies.
- Co-evolving mechanisms and strategies can collapse into degenerate but stable
  outcomes. Treating design as sequential (announce the rules, agents respond)
  avoids that, but assumes the responding agents are a fair model of play.
- Results depend on the agents used to evaluate a mechanism, and a strategy
  that was not considered could exploit it.

What I take: the sequential set-up (a fixed agent population responds to each
candidate mechanism), and the reason to test evolved mechanisms against
selfish and mixed populations and other models (weeks 9-11).

## Extra: Fehr and Gachter (2000), "Cooperation and Punishment in Public Goods Experiments"

American Economic Review 90(4), 980-994. None of [1]-[3] uses a token-based
PGG with a choice of how much to give, which is what the proposal describes.
Fehr and Gachter use groups of n=4, an endowment of 20 tokens and a marginal
per capita return of 0.4 ("the endowment is given by y = 20, groups are of size
n = 4, the marginal payoff of the public good is fixed at a = 0.4"), which I use
as the PGG defaults.
