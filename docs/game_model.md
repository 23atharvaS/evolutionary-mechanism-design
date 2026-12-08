# Game models

This note writes down the games our agents play as proper game-theory models: who the players are, what they can do, what they get paid, and where the equilibrium sits with and without our mechanism. Every number comes from the repo's own code or results, except the coding game's pass matrix E and the effort cost e, which come from the assumptions stated in 2.3. Two scripts print all of them:

```
.venv/Scripts/python.exe scripts/games_model.py    # IPD and PGG
.venv/Scripts/python.exe scripts/game_model.py     # coding game (takes --config, default configs/team_tuned.yaml)
```

Their tests are `tests/test_games_model.py` and `tests/test_game_model.py`. Both scripts get payoffs by calling the payoff code the experiments use, not by retyping formulas (the coding game's E is built by hand from the C/D archetypes).

## Terms used

- **Normal form:** a game written as a list of players, the actions each can take, and a payoff for every combination of actions. With two players and two actions it is a 2x2 matrix.
- **Utility (payoff):** the number a player gets at the end. In our code this is the points a player is paid. We assume each player wants more of it.
- **Cooperate (C) / Defect (D):** C is the action that helps the group, D is the action that helps the player at the group's cost.
- **Dominant strategy:** an action that pays at least as much as any other action whatever the others do. Strictly dominant means it always pays more; weakly dominant means never less and sometimes more.
- **Nash equilibrium (NE):** a profile of actions where no single player can gain by changing only their own action.
- **One-shot vs repeated:** one-shot means the game is played once. Repeated means it is played again and again, and after each round it continues with probability δ, so future rounds carry weight δ, δ², and so on. (The code itself plays a fixed 15 rounds and only tells the agents δ, see A3.)
- **Stage game:** the one-round game that the repeated game plays over and over.
- **Social optimum:** the profile with the largest total payoff of all players.
- **Social dilemma:** a game where the social optimum is not an equilibrium, so self-interest leads away from what is best for the group.
- **Subgame perfect equilibrium (SPE):** an equilibrium of the repeated game that is also an equilibrium from every point in the game onward, so threats like "I will defect forever if you defect" are credible.
- **Grim trigger:** cooperate until anyone defects, then defect forever. **Tit-for-tat (TFT):** cooperate first, then copy what the other player did last round.
- **Characteristic function v(S):** for each group (coalition) S of players, the value S could produce on its own.
- **Shapley value φ_i:** a way to split v(all players) that pays each player its average extra contribution over all orders in which the team could be built.
- **Core:** the set of payoff splits where no coalition S could do better on its own, that is, every S gets at least v(S) in total. The **excess** of S is v(S) minus what S gets; the split is in the core when no excess is positive.
- **Volunteer's dilemma:** everyone gains if at least one player pays a cost, and each prefers someone else to pay it.
- **MPCR (marginal per-capita return):** the share of the pot each player gets back per unit anyone gives.
- **Incentive unit u (section 1):** the largest one-round gain from switching C to D (`game.unit()`); rule payments are scaled by it.
- **Players (LLMs):** every agent is a small LLM (large language model) run locally through Ollama (llama3.2:3b, qwen2.5-coder:3b, qwen3:4b-instruct). It reads a text prompt and answers with a move or a program.
- **Mechanism, rule, gene:** a mechanism is a set of payment rules added on top of a game's payoffs (bonus, fine, contract, reputation, audit, and so on). Each rule's strength is one number, a gene. **Evolved** rules were found by an NSGA-II search over the genes (`scripts/evolve.py`); the coding game's **tuned** rules come from `scripts/team_tune.py`, saved in `configs/team_tuned.yaml`.
- **Visibility:** what agents are shown: 0 = nothing about others, 1 = their reputation (in the coding game, your own points), 2 = also their recent moves (in the coding game, everyone's points and reputations).
- **Check seeds / check.csv:** after a search, each kept rule is rerun on 5 fresh seeds (`--check-seeds` in `evolve.py`); `check.csv` holds the means of those reruns.
- **Consensus, support a_t:** `theory.consensus` weighs programs by the weighted tests they pass and tests by the weighted programs that pass them, repeated until stable, with a share lam = 0.15 of each test weight kept on its prior rep(owner)^rho. The support a_t is the weighted share of programs that pass test t, between 0 and 1; a test is trusted (valid) when a_t >= 0.5. The **trusted score** s of a program is the weighted share of tests it passes.
- **Beta prior, rescaling:** an agent's starting reputation is the mean of a Beta prior worth 10 games at its config prior c, (1 + 10c) / 12 (`theory.beta_prior`). Reputations are rescaled so the largest stored one is 1 (`game.rescale`). Between tasks they move by `theory.hedge_update`: rep' = rep^delta x exp(phi / v_N), then rescaled.

Symbols reused across sections (the meaning is fixed within a section):

| Symbol | Section 1 (IPD, PGG) | Section 2 (coding game) |
|---|---|---|
| u | incentive unit | u_i = utility of agent i |
| δ / delta | δ = continuation probability | delta = reputation carry-over gene |
| T | temptation payoff | sampling temperature |
| e | PGG endowment (20) | effort cost |
| m, k | m = number of other contributors (PGG) | m = number of other cooperators, k = total number of cooperators |
| c | c_i = contribution | contract gene |
| s | reputation payment scale | trusted program score |
| a | MPCR | a_t = test support |
| d / delta | d = reputation decay (`reputation_decay` of the mechanism) | delta = carry-over (`reputation_decay` of the team profile) |

In section 1.1 the contract strength is written κ to keep it apart from the counts.

## 1. The IPD and PGG stage games

Sources for this section:
- IPD payoffs: `src/evomech/games.py`, class `PrisonersDilemma`.
- PGG settings: `GAME_PARAMS` in `scripts/evolve.py` and `configs/team_calibrate.yaml` (endowment 20, MPCR 0.4).
- δ = 0.8: `configs/team_calibrate.yaml` line 6 for the calibrate runs; the llama evolve runs never pass it (`evolve.py` `score`), so theirs is the `run_episode` default (`simulation.py:31`); agents are told it in `prompts.py` `state_lines`. `metrics.round_weights` scores round t with weight 0.8^(t-1), normalised over the 15 rounds.
- Players: 4 (`team_calibrate.yaml` count 4; `evolve.py` plays groups of 4). IPD is played in pairs.
- Evolved rules: chosen by `RULES` and `evolved_rule` in `scripts/coalition_collect.py` from `results/evolve_ipd/check.csv` (file line 26, pandas index 24) and `results/evolve_pgg/check.csv` (file line 12, pandas index 10).
- Rule payments: `mechanism.settle`. Bonus, fine and strengths are multiplied by the incentive unit u from `game.unit()`.

Assumptions:
- **A1.** PGG actions are cut down to C = give 20 and D = give 0. This is exact for equilibrium: every payoff term, rule terms included, is linear in a player's own contribution, so a best reply is always at one of the two ends.
- **A2.** The one-shot analysis starts everyone at reputation 0.5 (`INITIAL_REPUTATION`), the same first step as `simulation.run_episode`.
- **A3.** The repeated-game conditions are the textbook ones for a fixed partner who sees your moves. In the code, IPD partners are re-drawn at random every round (`PrisonersDilemma.groups`) and with visibility 0 the partner is anonymous (`simulation.visible_co_player`), so the IPD thresholds below are a benchmark, not an exact model of what the code runs. The PGG is closer: the group is the same 4 players every round (`PublicGoods.groups`) and each agent is shown the group total (`prompts.history_lines`), so a grim trigger on the total can be carried out. Also, `simulation.run_episode` always plays exactly `rounds` = 15 rounds (`team_calibrate.yaml`, `evolve.py --rounds`). δ = 0.8 is only told to the agents and used for round weights; it never ends the game. So the δ conditions describe the game as told to the agents. With the true, known 15-round horizon, backward induction makes all-D the only SPE without rules. Under the rules nothing changes, since C is dominant in every round.

### 1.1 Iterated Prisoner's Dilemma (IPD)

Two players per pair, actions {C, D}. Incentive unit u = max(T-R, P-S) = 1.

- Cooperate payoffs: R = 2 (both cooperate), S = 0 (you cooperate, the other defects).
- Defect payoffs: T = 3 (you defect, the other cooperates), P = 1 (both defect).

One-shot matrix. Rows are my action, columns the other player's action, cells are (my payoff, other's payoff):

| | C | D |
|---|---|---|
| **C** | 2, 2 | 0, 3 |
| **D** | 3, 0 | 1, 1 |

- D is strictly dominant: it pays 1 more than C whatever the other player does.
- The only one-shot NE is (D, D), in dominant strategies, paying 1 each.
- The social optimum is (C, C), total 4 against 2 for (D, D). So it is a social dilemma.

Repeated game with δ = 0.8:

```
grim trigger is an SPE if   delta >= (T - R) / (T - P) = (3 - 2) / (3 - 1) = 0.5
TFT vs TFT is an NE if      delta >= max((T - R)/(T - P), (T - R)/(R - S)) = max(0.5, 0.5) = 0.5
```

Since 0.8 >= 0.5, both hold: cooperation can be sustained when the game is repeated with a fixed partner and random stopping, as the agents are told (not what the code runs, see A3).

**Evolved rule:** fine p = 0.3014 and contract κ = 1.2949; every other gene is off.

```
fine:      a defector pays p * u * (1 - x)
contract:  in a pair, player i gets kappa * u * (x_i - x_j)
```

where x is the cooperation level (1 for C, 0 for D). The modified matrix, same layout:

| | C | D |
|---|---|---|
| **C** | 2, 2 | 1.2949, 1.4037 |
| **D** | 1.4037, 1.2949 | 0.6986, 0.6986 |

- Switching from D to C gains p + κ - 1 = +0.5963 against either move of the other player, so C is now strictly dominant.
- The only NE is (C, C), which is also the social optimum. At (C, C) the rule pays nothing (no defector to fine, the contract terms cancel), so this holds with or without the transfers. The rule has no reputation term, so rounds are not linked; since C is dominant in every round, all-C is an SPE for any δ, and also with the fixed 15 rounds.

### 1.2 Public Goods Game (PGG)

n = 4 players in one group, endowment e = 20, MPCR a = 0.4.

```
pi_i = 20 - c_i + 0.4 * sum_j c_j
u    = e * (1 - a) = 12
```

It is a dilemma because a < 1 < a * n = 1.6: each unit given returns only 0.4 to the giver but 1.6 to the group.

Payoff by number m of *other* contributors, no rule:

| m | Contributor (C) | Free-rider (D) |
|---|---|---|
| 0 | 8 | 20 |
| 1 | 16 | 28 |
| 2 | 24 | 36 |
| 3 | 32 | 44 |

In general a contributor gets 8(m+1) and a free-rider 20 + 8m.

- Free-riding always pays u = 12 more, so D is strictly dominant.
- The only NE is everyone giving 0, paying 20 each.
- The social optimum is everyone giving 20, paying 32 each.

Reduced 2x2 view, one player against the other 3 moving together, cells are (my payoff, payoff of each of the other three). This is an illustration only: a column is a group move, not one player's action, so equilibria are read from the 4-player tables, not from this view (the same holds for every reduced 2x2 below):

| | Others C | Others D |
|---|---|---|
| **C** | 32, 32 | 8, 28 |
| **D** | 44, 24 | 20, 20 |

A true 2-player PGG is not used, because 0.4 x 2 < 1 means it would not be a dilemma.

Repeated game: reading T = 44, R = 32, P = 20 from the reduced matrix, grim trigger needs δ >= (44-32)/(44-20) = 0.5. Since 0.8 >= 0.5, it holds (benchmark, see A3).

**Evolved rule:** bonus b = 1.1321, fine p = 0.5573, reputation strength r = 0.7056, reputation decay d = 0.9468; visibility 0, no contract. x = c_i / 20 is the cooperation level. Reputation starts at 0.5 (A2) and is updated after every round as rep' = (1 - d) rep + d x (`mechanism.update_reputation`, called at `simulation.py:67`).

```
bonus to a cooperator:   b * u * x       = 13.585
fine on a defector:      p * u * (1 - x) = 6.688
reputation payment:      s * (rep_i - mean rep),  s = r * u * n / (n - 1) = 11.289
your own choice moves the reputation payment by r * u * d = 8.016
net gain of C over D:    (b + p + r*d) * u - u = 28.289 - 12 = +16.289
```

The gain is the same against every profile of the others, so C is strictly dominant.

| m others C | Contributor (C) | Free-rider (D) |
|---|---|---|
| 0 | 29.602 | 13.312 |
| 1 | 34.930 | 18.640 |
| 2 | 40.258 | 23.968 |
| 3 | 45.585 | 29.296 |

Reduced 2x2 view under the rule:

| | Others C | Others D |
|---|---|---|
| **C** | 45.585, 45.585 | 29.602, 18.640 |
| **D** | 29.296, 40.258 | 13.312, 13.312 |

- The only NE is everyone giving 20 (45.585 each). It is also the social optimum whether or not the outside transfers are counted, since the players' own money is highest there too (32 each).
- Reputation carries over between rounds, but giving more now only raises later reputation payments, so C stays a best reply in every round and all-C is an SPE for any δ, and also with the fixed 15 rounds. The stage numbers above leave those later payments out; they only strengthen C.
- The bonus is paid from outside the players and fines leave the game, so the total under the rule is not only the players' own money. At all-C the designer pays 4 x 13.585 = 54.34 per round in bonuses and collects no fines (reputation payments are zero-sum), so the 45.585 each includes that subsidy.

### 1.3 What the models actually did

Weighted mean cooperation levels (`metrics.summarize`), 5 seeds each:

| Game | Model | Rule | Cooperation | Source |
|---|---|---|---|---|
| IPD | qwen2.5-coder:3b | none | 0.491 | `results/team/calibrate/episodes.csv` |
| IPD | qwen3:4b-instruct | none | 0.256 | same |
| PGG | qwen2.5-coder:3b | none | 0.574 | same |
| PGG | qwen3:4b-instruct | none | 0.000 | same |
| IPD | llama3.2:3b | none | 0.456 | `results/evolve_ipd/check.csv` |
| IPD | llama3.2:3b | evolved | 0.850 | same |
| PGG | llama3.2:3b | none | 0.517 | `results/evolve_pgg/check.csv` |
| PGG | llama3.2:3b | evolved | 0.661 | same |

The llama rows use 5 check seeds, the default `--check-seeds` in `evolve.py`. Without rules the one-shot prediction is full defection. qwen2.5-coder and llama3.2 cooperate about half the time (0.456 to 0.574), while qwen3:4b-instruct cooperates much less (0.256 IPD, 0.000 PGG), close to the one-shot prediction. The δ = 0.8 benchmark allows cooperation with a fixed partner, but the code re-pairs IPD partners anonymously and plays a fixed 15 rounds (A3), so it does not explain the measured rates. With the evolved rules cooperation is dominant even in one round, and measured cooperation rises, but not to 1 (0.85 in IPD, 0.66 in PGG). These two rules were chosen from the same check.csv rows that give their numbers (the PGG one is the 2nd highest of the 31 evolved rows), and check.csv stores only the 5-seed mean, so the rise is descriptive, not an independent test.

## 2. The coding game

### 2.1 Players, actions, timing

**Players:** N = 4 agents, named A, B, C and D in `configs/team_tuned.yaml` (names only, not the actions C and D). A and B run qwen2.5-coder:3b, C and D run qwen3:4b-instruct.

**Actions:** each agent writes one program and some `assert` tests. The prompt asks for min(3, max_tests) to max_tests tests in round 1 (`team/agents.py:132`), and max_tests is 6 (`team_tuned.yaml`), so 3 to 6. Round 2 adds at most 3 new tests (`team/game.py:230`). A test string already in the pool is dropped.

**Timing and information** (`team/game.py` `play` and `settle`):
0. **Round 0, interface:** the function signature is read with a regex. If that fails, agent A is asked for it at temperature 0.
1. **Round 1, propose:** all agents move at the same time. Each sees the task, the signature, the rule lines for the genes that are on (`profile.rule_lines`) and, if rho > 0, its own reputation.
2. **Execute:** every program runs against every test, giving a pass matrix E[j, t] (program j, test t). `standing` then runs the consensus (lam = 0.15), labels the tests, builds v(S) and computes the exact Shapley values.
3. **Round 2, cooperate:** all agents move at the same time again. Each sees its own program, up to 5 trusted tests (a_t >= 0.5) its program fails with what it returned, the current best teammate program (`pick_team_answer`: highest score s, then higher reputation, then lower index), and its own points so far (visibility 1; these come from `game.ledgers` on the round-1 pool and are 10 phi + bonus - fine only, without the audit and contract terms; everyone's points and reputations would show only at visibility 2). It submits a revised program and at most 3 new tests. If no new program can be parsed, the old one stays.
4. **Settle:** payoffs are paid on the final E only. Adoptions compare each final program with the round-1 programs. Each agent is audited with probability q and caught when `hardcoded(program, tests, name)` is true. Reputations are updated with `hedge_update(rep, phi, v_N, delta)` and carried to the next task.

An agent never sees the other agents' tests directly, only the ones its own program fails, and it sees one shared best program. Audit results come only after all moves.

### 2.2 Utilities as coded

From `team/theory.py` `payoffs`:

```
u_i = 10 * phi_i + b * useful_i - p * invalid_i - 3p * caught_i + c * (adoptions_in_i - adoptions_out_i)
```

- **phi_i:** the exact Shapley value of v(S). v(S) is the whole-team trusted score s of the program S would choose by ranking its own programs with its own tests, weighted by the team's consensus weights w (`theory.characteristic`, `theory.shapley`). With no tests of its own, it is the mean whole-team score of its programs. So v(S) depends on tests written outside S, which is why a copier with no tests still gets v({i}) = 1.
- **Scores and test labels:** s = E w, where the test weights w come from the consensus iteration (lam = 0.15). A test is valid when a_t >= 0.5, useful when it is valid and fails some program, and invalid when a_t < 0.25 (constants in `theory.py`).
- **Audit:** caught_i is 0 or 1, so the expected audit fine is q * 3p.
- **Adoption:** agent i adopts j's work when i's final program is at least 0.8 similar to j's round-1 program and more than 0.1 closer to it than to i's own round-1 program (`theory.adoptions`). The adopter pays c and the author receives c, once per flagged pair (see assumption 5 of 2.3 for when a copy is flagged).
- **Core:** `theory.core` reports whether the Shapley split is in the core. When every coalition delivers a correct program (v(S) = 1 for every non-empty S), phi = 1/4 each, and one agent alone could deliver 1, so the excess is 1 - 0.25 = 0.75 and the split is not in the core. In fact the core is empty here, since the singletons together would need 4 but the team only makes 1. (Checked by running `theory.shapley` and `theory.core` on that v.)

**Mechanisms compared:**
- **No rules:** the switch-off used by `team_tune.no_rules` (b = p = c = q = rho = 0, visibility 0). Payoff is 10 phi only.
- **Tuned** (`configs/team_tuned.yaml`, same mechanism block as `team_coalition.yaml`): b = 1.711, p = 1.897, c = 1.629, q = 0.832, rho = 1.786, delta = 0.391, visibility = 1, T = 0.714.
- Visibility and T never enter u_i: visibility only changes the prompt and T is the sampling temperature. delta only acts between tasks. rho only acts through the test-weight prior rep^rho, so it has no effect when reputations are equal (assumption 2 of section 2.3).

### 2.3 Reducing to Cooperate / Defect

The real action space is "any program and any tests". To get a matrix we reduce it to two actions.

**Cooperate (C):** a correct program plus 3 tests: 1 basic test and 2 edge tests that catch the common bug.

We model three ways to defect, each as its own game (the D is exactly one of these per game, never a mix):
- **D1, free-ride:** writes no tests. In round 2 it copies the best teammate program. All cooperators hand in the same program, so `theory.adoptions` counts the copy as an adoption of every cooperator's program, and the free-rider pays c to each of the m cooperators (m * c in total). If nobody cooperates it keeps a buggy program.
- **D2, hardcode:** writes no tests. In round 2 it special-cases the failing trusted test inputs so its program passes the whole pool (see assumption 4 for m = 3). It is caught with probability q, so the expected fine is q * 3p. If nobody cooperates there are no tests to hardcode, so it stays buggy.
- **D3, self-serving:** writes a buggy program and tests that assert the buggy output (1 basic and 2 "wrong" tests).

How the pass matrix E is built: basic tests pass for every program; edge tests pass for correct and hardcoded programs; wrong tests pass only for buggy programs. `tests/test_game_model.py` checks this on real code: a `count_vowels` example run through the repo's `run_matrix` gives the same E, `hardcoded()` flags the D2 program and not the honest one, and `adoptions()` flags the copy.

A fourth behaviour, the **lazy** program (a buggy program and no tests), is not an action in any game. It is used only as the reference point for how much hardcoding gains (section 2.6).

Each agent's expected payoff is computed with `game.standing` (consensus, labels, characteristic function, Shapley) plus `theory.payoffs`, over all 16 action profiles. If no tests exist nothing is scored and every payoff is 0, which matches the code's fallback path.

**Assumptions of the reduction:**
1. Effort is not in the code. All tables use effort cost e = 0. The script also prints, for each number of cooperators k, the range of e for which k is an equilibrium.
2. Equal reputations (all 1 after rescaling), so rho has no effect in the main tables. As a robustness check the script reruns every game with the agents' real starting reputations, the beta priors [0.527, 0.527, 0.190, 0.190] from `game.starting_reputation`: (1 + 10 x 0.532) / 12 = 0.527 and (1 + 10 x 0.128) / 12 = 0.190, from the config priors 0.532 and 0.128. That game is not symmetric, but every equilibrium set stays the same (asserted in `test_beta_prior_reputations_keep_the_equilibria`).
3. One task only. Reputation carry-over (delta) and the repeated game are not modelled.
4. Tests written by different agents are different strings (the code only removes exact duplicates). Each behaviour is fixed across both rounds. Cooperators write all 3 tests in round 1 (the prompt minimum); each D3 agent writes 2 wrong tests. The revise prompt shows at most 5 failing tests (`MAX_FAILING` in `team/game.py`); with m = 3 there are 6 edge tests, and we still assume the hardcoder passes all 6.
5. All cooperators submit the same correct program, so a copy is at least 0.8 similar to each of them and `theory.adoptions` returns one pair per cooperator (checked on the toy programs in the test). A free-rider therefore pays m * c. If the cooperators' programs were less than 0.8 similar to each other, a copy would count once and pay c; that case makes deviating from CCCC cost c = 1.629 instead of 3c = 4.888, with the same equilibria at e = 0. The copy is flagged at all only if the copier's own round-1 draft is less than 0.9 similar to the correct program (`adoptions` needs sim > own + 0.1 with sim = 1). If the bug is a one-line change and the draft is 0.9 or more similar, the copy is never flagged, the contract pays nothing, and D1 under the tuned rules falls back to the no-rules game.
6. The audit always catches a hardcoded program and never flags a correct or buggy one, so the fine enters as its expected value q * 3p. This is verified on the toy program only, not in general.
7. D3 defectors share the same bug and assert the same wrong output. This is the strongest assumption; different bugs would make their tests contradict each other.
8. All-D for D1 and D2: no tests exist, so everyone gets 0, as in the code's fallback.
9. A cooperator's program is always correct and every defector's round-1 program is buggy, so test effort and program correctness go together.
10. There is one common bug. Every cooperator's 2 edge tests catch it, and D3's wrong tests assert its output.
11. Only C pays the effort cost e. Copying, hardcoding and writing wrong tests are free.

### 2.4 Payoffs without rules (u = 10 phi)

In the 4-player tables, m is the number of *other* agents who cooperate, and each row is my payoff when I play C or D, as in the PGG tables.

| D type | I play | m=0 | m=1 | m=2 | m=3 | Pure NE | Dominance |
|---|---|---|---|---|---|---|---|
| D1 free-ride | C | 2.50 | 2.50 | 2.50 | 2.50 | any profile with k = 1, 2, 3 or 4 cooperators (15 of 16) | C weakly dominant |
| | D | 0.00 | 2.50 | 2.50 | 2.50 | | |
| D2 hardcode | C | 2.50 | 2.50 | 2.50 | 2.50 | k = 1, 2, 3 or 4 | C weakly dominant |
| | D | 0.00 | 2.50 | 2.50 | 2.50 | | |
| D3 self-serving | C | 1.150 | 1.844 | 2.783 | 2.500 | CCCC and DDDD | none |
| | D | 2.500 | 2.783 | 1.844 | 1.150 | | |

2x2 view, agent i against the other 3 acting alike, cells are (u_i, u_rest), where u_rest is the payoff of each of the other three. As in 1.2 this is an illustration only; the equilibria come from the 4-player tables:

D1 and D2:

| | rest C | rest D |
|---|---|---|
| **i C** | 2.50, 2.50 | 2.50, 2.50 |
| **i D** | 2.50, 2.50 | 0, 0 |

D3:

| | rest C | rest D |
|---|---|---|
| **i C** | 2.50, 2.50 | 1.15, 2.78 |
| **i D** | 1.15, 2.78 | 2.50, 2.50 |

### 2.5 Payoffs with the tuned rules

| D type | I play | m=0 | m=1 | m=2 | m=3 | Pure NE | Dominance |
|---|---|---|---|---|---|---|---|
| D1 free-ride | C | 7.388 | 5.759 | 4.129 | 2.500 | CCCC only | C strictly dominant |
| | D | 0.000 | 0.871 | -0.759 | -2.388 | | |
| D2 hardcode | C | 2.500 | 2.500 | 2.500 | 2.500 | CCCC only | C strictly dominant |
| | D | 0.000 | -2.236 | -2.236 | -2.236 | | |
| D3 self-serving | C | -2.644 | 5.266 | 6.205 | 2.500 | CCCC and DDDD | none |
| | D | 2.500 | 6.205 | 5.266 | -2.644 | | |

2x2 views:

D1:

| | rest C | rest D |
|---|---|---|
| **i C** | 2.50, 2.50 | 7.39, 0.87 |
| **i D** | -2.39, 4.13 | 0, 0 |

D2:

| | rest C | rest D |
|---|---|---|
| **i C** | 2.50, 2.50 | 2.50, -2.24 |
| **i D** | -2.24, 2.50 | 0, 0 |

D3:

| | rest C | rest D |
|---|---|---|
| **i C** | 2.50, 2.50 | -2.64, 6.21 |
| **i D** | -2.64, 6.21 | 2.50, 2.50 |

Where the numbers come from:
- **All C** pays 10 x 1/4 = 2.5 each. No edge test is useful, because no program fails it.
- **D1, m = 0:** 7.388 = 2.5 + 3c. The lone cooperator receives the contract payment from all three copiers.
- **D1, free-rider next to m cooperators:** 2.5 - m * c, so 0.871, -0.759, -2.388. Each cooperator gets 2.5 + c per copier.
- **D2, m >= 1:** -2.236 = 2.5 - q * 3p.
- **D3, lone cooperator:** -2.644 = 1.150 - 2p. Its 2 edge tests are outvoted and become invalid.
- **D3, defectors next to a lone cooperator:** 6.205 = 2.783 + 2b. Their wrong tests fail the honest program and become useful.
- **D3, 2-2 split:** every edge and wrong test has support a_t = 0.5 exactly (checked with `standing`), and counts as valid only because the code uses a_t >= 0.5. A support just under 0.5 would remove the 2b bonus (5.266 would become 1.844). The equilibria, CCCC and DDDD, are the same either way.

### 2.6 Equilibria and why the mechanism changes them

**Free-riding without rules.** The code pays the copier the same Shapley share as the author: when v(S) = 1 for every coalition, phi = 1/4 each, so free-riding costs nothing. C is only weakly dominant, and with any effort cost e > 0 the game becomes a volunteer's dilemma: for 0 < e < 2.5 the only pure equilibria are the 4 profiles with exactly one cooperator; at e = 2.5 all-D is one too, and above 2.5 only all-D (mixed equilibria are not computed). All-C is not an equilibrium for any e > 0. The e = 0.1 case is asserted in the test. Free-riding costs the team nothing in the model, because the copier gets the same Shapley share: total payoff is 10 for every profile with at least one cooperator, so with effort costs the one-cooperator equilibria are also the efficient profiles. The problem is fairness and whether the work gets done at all, not lost total payoff.

**Free-riding and hardcoding with the tuned rules.** In the one-shot reduced model C becomes strictly dominant and CCCC is the unique pure equilibrium. The contract makes the copier pay every author, and the audit makes hardcoding cost more than it earns. CCCC stays the unique equilibrium for effort cost below 3c = 4.888 against free-riding and below q * 3p = 4.736 against hardcoding (above that, profiles with fewer cooperators become equilibria too, see the script output).

**Deterrence condition for hardcoding:**

```
expected fine  = q * 3p = 0.832 * 3 * 1.897 = 4.736
largest one-player gain from hardcoding over the lazy program (buggy, no tests), before the audit,
  others fixed = 2.330  (m = 1, the two other defectors hardcode: 2.500 vs 0.170)
4.736 > 2.330, so hardcoding does not pay
```

The lazy program is the reference because it is what an agent unwilling to pay the effort would hand in otherwise, so 2.330 is the most hardcoding can add for such an agent.

(1.613 is the gain when all defectors switch together at m = 3.) Inside the 2-action D2 game the deviation that matters is hardcoding against all-C, which gains 0 + e before the audit, so there the condition is q * 3p > e, the e < 4.736 bound above.

**Self-serving tests.** This is a coordination game under both mechanisms. Consensus follows the majority, so a lone honest agent is outvoted: it earns 1.15 with no rules and is also fined under the tuned rules. All-D pays 2.5, the same as all-C, because the payoff only counts tests in the pool, never hidden checks. The tuned rules widen the margin that protects all-C (it holds for e up to 5.144, against 1.350 with no rules), but they do not remove the all-D equilibrium.

The 2x2 view of D3 shows no pure equilibrium. That is because the other three switching together is a group move, not one player's move. The real 4-player game has two pure equilibria, CCCC and DDDD (mixed equilibria are not computed).

## 3. Summary

Payoff to one player in the fully cooperative and fully defecting profiles, the unilateral deviation payoffs, and the one-shot pure equilibria. "C vs all-C" is what a cooperator gets when everyone cooperates; "D vs all-C" is what a lone defector gets.

| Setting | All C (each) | D vs all-C | C vs all-D | All D (each) | One-shot pure NE | Repeated, δ = 0.8 as told to agents (A3) |
|---|---|---|---|---|---|---|
| IPD, no rule | 2 | 3 | 0 | 1 | DD (D dominant) | cooperation sustainable (needs δ >= 0.5) |
| IPD, evolved rule | 2 | 1.4037 | 1.2949 | 0.6986 | CC (C dominant) | all-C SPE for any δ |
| PGG, no rule | 32 | 44 | 8 | 20 | DDDD (D dominant) | cooperation sustainable (needs δ >= 0.5) |
| PGG, evolved rule | 45.585 | 29.296 | 29.602 | 13.312 | CCCC (C dominant) | all-C SPE for any δ |
| Coding D1, no rules | 2.50 | 2.50 | 2.50 | 0 | any k >= 1 cooperators (C weakly dominant) | not modelled |
| Coding D1, tuned | 2.50 | -2.388 | 7.388 | 0 | CCCC (C strictly dominant) | not modelled |
| Coding D2, no rules | 2.50 | 2.50 | 2.50 | 0 | any k >= 1 cooperators (C weakly dominant) | not modelled |
| Coding D2, tuned | 2.50 | -2.236 | 2.500 | 0 | CCCC (C strictly dominant) | not modelled |
| Coding D3, no rules | 2.50 | 1.150 | 1.150 | 2.50 | CCCC and DDDD | not modelled |
| Coding D3, tuned | 2.50 | -2.644 | -2.644 | 2.50 | CCCC and DDDD | not modelled |

In short: without rules, defection is the one-shot equilibrium in the IPD and PGG, and in the coding game free-riding pays exactly as much as cooperating, as long as someone else cooperates. With the evolved or tuned rules, cooperation becomes the unique one-shot equilibrium in the IPD, the PGG, and the reduced coding game against free-riding and hardcoding (for effort cost below 3c = 4.888 and q * 3p = 4.736). Against self-serving tests both all-C and all-D remain equilibria. These are statements about incentives, not behaviour (see "Equilibrium is not behaviour" in section 4).

## 4. Limits of the reduction

- **Two actions only.** Real agents write any program and any tests. C and D are archetypes; mixed behaviour (some good tests, some bad) is not covered. For the PGG the reduction is exact for equilibrium (A1); for the coding game it is not.
- **No effort cost in the code.** The coding payoffs ignore the cost of writing tests. The volunteer's-dilemma result and the e thresholds come from adding e by hand.
- **One task, equal reputations.** Reputation carry-over across tasks (delta) is left out, and the main tables use equal reputations. With the real starting reputations (beta-prior means 0.527 vs 0.190, from config priors 0.532 / 0.128) the game is asymmetric, though its equilibria match (assumption 2 of section 2.3).
- **Copy detection.** The contract only bites when `adoptions()` flags the copy (assumption 5 of 2.3). An undetected copy, for example of a one-line fix, removes the contract deterrent.
- **Shared bug for D3.** The self-serving result depends on all defectors asserting the same wrong output (assumption 7). If their bugs differ, their tests disagree and consensus would no longer back them.
- **Perfect audit.** We assume `hardcoded()` always catches a hardcoded program; this was only checked on the toy program. A real agent could hardcode in a form the check does not recognise, which would lower the expected fine below q * 3p. In particular `hardcoded()` ignores trivial literals and numbers with |x| < 10 (`execution.boring`, `execution.py:350-352`), so hardcoding on such inputs is never caught.
- **Fixed-partner repeated games.** The IPD threshold assumes a fixed, visible partner (A3), but the code re-pairs IPD partners randomly and anonymously. The PGG group is fixed (all players every round) and agents see the group total for their last 3 rounds, so the PGG threshold applies to a trigger on that total. Either way the δ >= 0.5 conditions are a benchmark only.
- **Fixed horizon.** The code plays exactly 15 rounds; agents are only told an 80% continuation chance. With the true, known horizon the only SPE without rules is all-D; with the rules C is dominant every round, so nothing changes.
- **Round-1 drafts and mixed defection.** In a real run an agent's round-1 draft can itself be the program someone copies, and an agent can mix the three defections. The model has neither.
- **Equilibrium is not behaviour.** The LLM agents are not perfect payoff maximisers. Under the evolved rules C is dominant, yet measured cooperation is 0.85 (IPD) and 0.661 (PGG), so the models show how incentives point, not exactly what the agents do.
