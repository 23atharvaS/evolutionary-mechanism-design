# Coalition: cooperating coding agents

## What it is and why

The main project asks whether rules found by evolutionary search can make LLM
agents cooperate in social dilemmas (the prisoner's dilemma and the public
goods game). `coalition` takes the same idea to a setting where
cooperation is worth something real: several small local coding models work on
one coding task at the same time. The name comes from game theory, where a
coalition is a group of players that agree to cooperate.

A team of coders has the same dilemma as the games. Writing good tests and
sharing working code helps the team, but costs the writer effort and helps the
others more than the writer. Copying a teammate's code or writing tests that
only fit your own (wrong) code is the cheap move. So the team plays under game
rules: every member is paid by how much it added to the team (Shapley value),
earns a bonus for tests that catch real mistakes, is fined for tests that
contradict the team's best code, may be audited for code that special-cases
the tests, pays a teammate when it builds on their code (contract), and carries
a reputation from task to task.

The strength of each rule is not picked by hand. It is searched with the
project's NSGA-II (a genetic algorithm that trades off several goals at once) on
HumanEval+ tasks (164 short Python function tasks with extra hidden test
inputs), and the
starting reputations come from how each base model played the project's games.
Later, the weights of the models were fine-tuned on their own replies that the
rules paid well. A first result said the qwen3 fine-tune hurt, but that came
from a bug in how the weights were converted for Ollama, not from the training.
With the conversion fixed, neither fine-tune changes the pass share in a way we
can measure. The default team runs fine-tuned weights for all four agents (see
"Fine-tuning the weights" and Results).

## One session

One user prompt is one session:

1. **Interface.** If the prompt has a `def name(...)` line, that is the
   signature. Otherwise agent A is asked for one. Every agent uses the same
   name, so every test applies to every program.
2. **Propose.** All agents answer at once (streamed side by side): one
   function and 3 to 6 `assert` tests.
3. **Execute.** Every program runs against every test in a sandbox. This gives
   a pass matrix `E[p, t]` (1 if program p passes test t).
4. **Cooperate.** Each agent sees the trusted tests its code fails (with what
   it returned), the best code so far (shared with the team) and, depending on
   visibility, its points or everyone's points and reputation. It answers with a
   revised function and up to 3 new tests.
5. **Execute again, then settle.** The team answer is the program with the
   highest score. Points, the core check and the new reputations are computed.

## How to run

```
powershell -ExecutionPolicy Bypass -File scripts/start_ollama.ps1   # Ollama with 2 streams per model
coalition "def count_vowels(s: str) -> int: count the vowels in s"   # live view
coalition --plain --agents A,B -f task.txt                           # plain lines, two agents
coalition                                                            # ask for tasks in a loop
```

`start_ollama.ps1` also sets `LLAMA_ARG_CACHE_RAM=1024`. llama.cpp keeps old
prompts in RAM (8 GB per model by default) and a long tuning run filled the
machine this way. If Ollama was started some other way, stop it and restart it
with that variable set.

`coalition` uses the first config that exists: `configs/team_models.yaml`,
`configs/team_tuned.yaml`, `configs/team.yaml` (or `--config`). Other options:
`--rounds`, `--save`, `--no-update` (do not change reputations), `--seed`.

Since late morning on 1 Dec 2026 `configs/team_models.yaml` is a copy of
`configs/team_coalition.yaml`: A and B run the fine-tuned coder
(`coalition-coder`), C and D run the fine-tuned qwen3 (`coalition-qwen3`),
both converted with the fixed pipeline, and the tuned rules are sent in the
prompt, the same way the models saw them in training (`system_in_model: false`).
See Results for why. Earlier defaults are kept: `configs/team_ft_coder.yaml`
(fine-tuned coder A and B, base qwen3 C and D, the default from the early
morning of 1 Dec) and `configs/team_models_baked.yaml` (fine-tuned models with
the rules baked into each model's system message).

Tuning pipeline, in order:

```
python -m evomech run configs/team_calibrate.yaml   # base models play the two games with no rule
python scripts/team_priors.py                       # cooperation rates -> priors in configs/team.yaml
python scripts/team_tune.py --dry                   # smoke test: 1 task, 2 genomes
python scripts/team_tune.py                         # NSGA-II, 8 tuning tasks, population 8, 3 generations
python scripts/team_eval.py --legacy --n 30         # first held-out comparison, 30 tasks
python scripts/coalition_collect.py                 # training data: 150 MBPP+ sessions and the two games
.venv-train/Scripts/python.exe scripts/coalition_train.py --model coder   # QLoRA fine-tune (Ollama stopped)
.venv-train/Scripts/python.exe scripts/coalition_merge.py --model coder   # merge, Q4_K_M GGUF, import into Ollama
python scripts/team_build_models.py --bases "qwen2.5-coder:3b=coalition-coder-3b,qwen3:4b-instruct=coalition-qwen3-4b" --save configs/team_models_baked.yaml
                                                    # older setup: rules baked into each model's system message
python scripts/team_eval.py --coalition configs/team_models_baked.yaml   # final comparison, 51 held-out tasks x seeds 0,1
python scripts/team_eval.py --conditions coalition --coalition configs/team_ft_coder.yaml --out results/team/eval_ftcoder
.venv-train/Scripts/python.exe scripts/coalition_merge.py --model coder --name coalition-coder-3b --ollama-name coalition-coder   # fixed conversion, see "The conversion bug"
.venv-train/Scripts/python.exe scripts/coalition_merge.py --model qwen3 --name coalition-qwen3-4b-light --ollama-name coalition-qwen3
python scripts/team_eval.py --conditions solo-base,solo-tuned --tuned qwen2.5-coder:3b=coalition-coder,qwen3:4b-instruct=coalition-qwen3 --out results/team/eval_v2_tuned
python scripts/team_eval.py --conditions coalition --coalition configs/team_coalition.yaml --out results/team/eval_v2_team
```

- `team_tune.py` writes `results/team/split.json` (tuning and held-out task
  ids), logs every genome to `results/team/tune/evaluated.csv` as it finishes
  (a stopped run picks up from it), writes `front.csv` and saves the chosen
  profile to `configs/team_tuned.yaml` (highest pass share, then lowest cost,
  then highest cooperation). Options: `--tasks`, `--pop`, `--gens`, `--seed`,
  `--quality-n`.
- `team_eval.py` writes `per_task.csv`, `summary.csv` and `comparisons.csv`
  to `results/team/eval_final` (or `--out`) and prints a markdown table. With
  `--legacy` it plays the first 30-task eval into `results/team/eval`. Options:
  `--tasks`, `--seeds`, `--conditions`, `--profile`, `--coalition`, `--tuned`,
  `--dry` (2 tasks).
- `team_build_models.py` writes `models/team/<name>.Modelfile`, runs
  `ollama create coalition-<name>` for each agent and writes
  `configs/team_models.yaml` unless `--save` names another file. `--dry` only
  writes the Modelfiles. Without `--save` it replaces the current default
  (the all fine-tuned team), so pass `--save configs/team_models_baked.yaml`
  to rebuild the older baked setup.

All model replies are cached in SQLite, so running a script again only calls
the models for new prompts. Rough times on the 8 GB laptop GPU: one session
about 30 s, one tuning genome about 4 to 5 min (8 tasks), the full search about
2 to 3 h, the held-out comparison about 45 min.

## The maths

The same game written as a formal game-theory model (players, actions,
payoffs, equilibrium with and without the rules) is in `docs/game_model.md`.

Notation: n agents, programs p, tests t, `E[p, t]` in {0, 1}, `rep[i]` the
reputation of agent i, `owner(t)` the agent that wrote test t first.

**Consensus (which tests and programs to trust).** Programs and tests vote for
each other, like CodeT or HITS. The test prior is
`pi_t = rep[owner(t)] ^ rho`, normalised to sum 1 (`rho` is the reputation
strength, `rho = 0` gives equal weights). Start with `w = pi` and repeat until
nothing changes (at most 200 times):

```
q = normalise(E w)                                  program weights
w = (1 - lam) * normalise(E^T q) + lam * pi          test weights, lam = 0.15
```

The fixed point gives the program score `s_p = sum_t w_t E[p, t]` (in [0, 1])
and the test support `a_t = sum_p q_p E[p, t]`. A test is valid if
`a_t >= 0.5`, invalid if `a_t < 0.25`, and useful if it is valid and fails at
least one program (it catches a mistake).

**Characteristic function.** For a coalition S, take the programs of S and the
tests written by S. S picks its program with its own tests
(`g_p = sum over S's tests of w_t E[p, t]`, ties split evenly) and is judged by
the full trusted pool:

```
v(S) = mean of s_p over the programs of S with the highest g_p
v(S) = mean of s_p over the programs of S        if S wrote no tests
v(empty) = 0,  v(N) = max_p s_p  (the team answer's score)
```

**Shapley value.** Exact over all 2^n coalitions:

```
phi_i = sum over S not containing i of  |S|! (n - |S| - 1)! / n!  *  (v(S + i) - v(S))
```

so `sum_i phi_i = v(N)`: the team's score is split by average marginal
contribution.

**Core.** The excess of a coalition is `e(S) = v(S) - sum_{i in S} phi_i`. The
split is stable (in the core) when no proper coalition has a positive excess.
Otherwise the coalition with the largest excess "would rather work alone". The
CLI explains this in one line. Most often several members solved the task on
their own (they are substitutes), so one of them alone is worth its full score
while Shapley splits the credit for the shared answer between them.

**Payoffs** (one point is a tenth of a perfect team score):

```
u_i = 10 phi_i + b useful_i - p invalid_i - 3p caught_i + contract_in_i - contract_out_i
```

Agent i adopted agent j's code when its final program is at least 80 percent
similar to j's first program and more than 10 points closer to it than to its
own first program (difflib ratio, comments removed). Each adoption moves c
points from i to j. The designer cost is bonuses paid minus fines collected.

**Deterrence.** Each final program is audited with probability q. A program
that special-cases the test inputs is caught and pays `3p`. The expected fine
is `q * 3p`, so cheating does not pay when `q * 3p` is larger than what the
cheat can add, which is at most `10 * (gain in phi_i)` points. With the default
`q = 0.3`, `p = 1` the expected fine is 0.9 points.

**Beta priors from the games.** An agent seen for the first time starts with
the mean of a Beta prior worth k = 10 games played at its base model's
cooperation rate c (from the no-rule iterated prisoner's dilemma, IPD, and
public goods game, PGG):

```
r_0 = (1 + k c) / (2 + k)
```

Measured (`results/team/calibrate`, 4 copies of each model, 5 seeds):

| model | IPD | PGG | mean c | r_0 |
|---|---|---|---|---|
| qwen2.5-coder:3b | 0.491 | 0.574 | 0.532 | 0.527 |
| qwen3:4b-instruct | 0.256 | 0.000 | 0.128 | 0.190 |

**Reputation across sessions (discounted Hedge).** After each session

```
r_i <- r_i ^ delta * exp(eta * phi_i / v(N)),   eta = 1,  delta = reputation decay
```

then every stored reputation (also of members that sat out) is divided by the
largest one. Old evidence fades with delta, and members who add more to the
team gain weight for their tests.

## What "tuned" means

The genome is `bonus, fine, contract, reputation_strength, reputation_decay,
visibility, audit, temperature`. Rules weaker than 0.1 are switched off. NSGA-II
minimises three objectives on 8 tuning tasks played as one repeated game:

1. minus the share of tasks whose team answer passes every hidden check
   (HumanEval+ inputs and the first 100 quality inputs);
2. minus the cooperation index, `(share of written tests that are useful +
   adoptions per agent) / 2`, averaged over tasks;
3. the designer cost per task.

The first population holds the hand-set profile from `configs/team.yaml` and a
profile with no rule at all.

"Tuned" means only this: the rule strengths, visibility and the sampling
temperature are chosen by evolutionary search. The chosen profile is then
either sent in each prompt (the default) or baked into Ollama models (a
Modelfile per agent with the temperature, context size and a system message,
the fixed instruction a chat model reads before every prompt, holding the team
rules; `configs/team_models_baked.yaml`). **In this step the model weights
are not changed.** Models built on the same base share one loaded copy on the
GPU. Changing the weights is a separate, later step (next section). One naming
exception: in the result tables `solo-tuned` means a fine-tuned model playing
alone with no rules.

## Fine-tuning the weights

**Why.** The tuned rules only reach a model as text in its prompt. The next
step was to train the models on their own replies that the rules paid well, so
the behaviour the rules reward is in the weights and not only in the prompt.

**What was kept** (`scripts/coalition_collect.py`, `results/team/train_data/`,
`results/team/finetune/collect.log`). This is payoff-filtered behaviour
cloning: the base models play, and the model is trained to copy only its own
good replies (behaviour cloning means training on examples of the wanted
behaviour). Two sources: the coding game under the tuned rules, and the two
games under the best rules from the earlier IPD and PGG searches
(`results/evolve_ipd/check.csv`, `results/evolve_pgg/check.csv`):

- the coding game on 150 MBPP+ tasks (a separate set of short Python tasks, not HumanEval, so no eval task is in the
  training data), with 2 agents per model and 2 rounds, so 600 replies per
  model. A reply was kept when the agent's final program passed every hidden
  check, its payoff was at least the session mean, it wrote no invalid test
  and it was not caught by the audit;
- prisoner's dilemma and public goods game episodes (6 seeds each, 4 copies of
  one model). A decision was kept when the agent's payoff was at least the
  episode mean and the episode cooperation rate was at least 0.5.

| base model | coding kept | game decisions kept | used in training |
|---|---|---|---|
| qwen2.5-coder:3b | 146 of 600 (0.24) | 315 of 720 | 146 coding + 48 game |
| qwen3:4b-instruct | 243 of 600 (0.41) | 525 of 720 | 243 coding + 81 game |

Game rows are capped at a quarter of the examples, so coding stays the main
data.

**Training** (`scripts/coalition_train.py`, `models/lora/*/train_log.json`).
QLoRA: the base model is loaded in 4-bit and only small added matrices are
trained (rank 16, under 1 percent of the weights). These added matrices are
called a LoRA adapter. 2 epochs, learning rate
1e-4, and the loss is counted only on the reply. `scripts/coalition_merge.py`
then merges the added matrices into the base, writes a GGUF file (the weight
format Ollama reads) quantized to Q4_K_M (about 4 bits per weight) and imports it into Ollama as `coalition-coder-3b` or
`coalition-qwen3-4b`. Eval loss is the training loss on rows held out from
training, lower is better.

| model | train / eval rows | steps | train loss | eval loss before -> after |
|---|---|---|---|---|
| coalition-coder-3b | 175 / 19 | 44 | 0.107 | 0.127 -> 0.104 |
| coalition-qwen3-4b (first) | 291 / 32 | 74 | 0.085 | 0.249 -> 0.050 |
| coalition-qwen3-4b-gentle | 250 / 28 | 64 | 0.093 | 0.208 -> 0.079 |
| coalition-qwen3-4b-light | 250 / 28 | 32 | 0.145 | 0.208 -> 0.117 |
| coalition-qwen3-4b-control (learning rate 0) | 250 / 28 | 1 | 0.204 | 0.208 -> 0.208 |
| coalition-coder-3b-control (learning rate 0) | 173 / 19 | 1 | 0.187 | 0.167 -> 0.167 |

**The first eval loss was leaky.** The first split shuffled rows, not tasks.
Each task gives several kept replies (two agents, two rounds), so most held-out
rows had a near copy in training: 19 of the 21 qwen3 coding eval rows shared a
task with a training row. The drop from 0.249 to 0.050 mostly measured recall
of those tasks, not learning. The coder was trained with the same row split,
so its eval loss is not a clean held-out number either. The split now keeps
every task on one side and drops exact duplicate rows (45 for qwen3).

**What went wrong with qwen3 (history, overturned later the same day, see "The
conversion bug").** The first fine-tuned qwen3 passed fewer
HumanEval+ runs alone than base qwen3 (5 won, 22 lost, p = 0.002, see
Results). Reading the 22 lost runs found no format failures. The tuned
model writes shorter code, often leaves out `from typing import List` (7 of the
22 losses were a NameError from that) or simplifies the logic. Its kept
training replies were short MBPP answers (median 94 characters of code, not
counting tests), which may be why it learned to write short code. This is only
a likely reason: the coder's kept code was even shorter (median 66 characters)
and the coder did not get worse.

**Gentle retrain.** qwen3 was trained again with the task split, duplicates
dropped, half the learning rate (5e-5) and the checkpoint with the lowest eval
loss kept (it was the last one, step 64). It was still worse than base qwen3
alone (5 won, 24 lost, p = 0.001, `results/team/eval_gentle`). A third, light
retrain (`coalition-qwen3-4b-light`: task split, duplicates dropped, 1 epoch,
learning rate 2e-5, best checkpoint, which was the last one, step 32) was worse
too (2 won, 19 lost, p < 0.001, `results/team/eval_light`). At that point the
default team dropped the fine-tuned qwen3. The next paragraph shows that all
three of these losses came from the conversion, not from the training.

**The conversion bug.** A fine-tune that hurts three times in a row, however
gently it is trained, made us test the pipeline itself. The control is a LoRA
adapter trained with learning rate 0, so it leaves the weights exactly as they
were, and it goes through the same merge, GGUF, Q4_K_M and Ollama import path
as a real fine-tune. If the pipeline were neutral, the control would play like
Ollama's own `qwen3:4b-instruct`. It did not: `coalition-qwen3-4b-control`
passed 3 runs that the base failed and failed 21 that the base passed
(p < 0.001, `results/team/eval_control`), the same drop as the real
fine-tunes. Against this control, the first, gentle and light qwen3 fine-tunes
were neutral (11 won 13 lost, 9 won 12 lost, 6 won 6 lost, p 0.84, 0.66 and
1.0). The cause was the quantization step. A Q4_K_M file stores most weight
tensors in 4 bits (Q4_K) and some `attn_v` and `ffn_down` tensors (attention
value and feed-forward output matrices) in 6 bits (Q6_K). Ollama's own blobs (the model files Ollama stores)
choose a different set of layers for the 6 bits than `llama-quantize` (the llama.cpp tool that does the
4-bit conversion) does by default. For qwen3, 16 of 398 tensors had a different type than in the base
blob (8 moved up to Q6_K, 8 moved down), and for the coder 30 of 434 (15 each
way). The metadata, the tensor names and the dequantisation error (how far the
stored weights are from the original ones) were the same, so nothing looked wrong until the control was played. The fix, in
`scripts/coalition_merge.py`: the type of every tensor is read from the base
blob and passed to `llama-quantize` as a `--tensor-type-file`, and
`--ollama-name` imports the result under a new name. The rebuilt models
(`coalition-coder`, `coalition-qwen3`, `coalition-coder-control`,
`coalition-qwen3-control`) have 0 tensors with a different type than their
base, and the two new controls now play like the base models (coder 8 won 7
lost, qwen3 4 won 5 lost, both p = 1.0). So the "qwen3 fine-tune hurts" result
above was a conversion artefact, the earlier coder results
(`coalition-coder-3b`) were also on the old conversion, and the short training
answers explain at most a small part of anything. Results has the numbers with
the fixed conversion.

## Sandbox limits

Programs and tests come from models, so they run in a child process
(`python -I`, fresh temp folder, 10 s per program, the whole process tree is
killed on timeout). The child removes the socket module and installs an audit
hook that blocks starting processes, `os.system`, sockets, deleting or
renaming files, writing outside its temp folder, ctypes, `_winapi` and frame
inspection. The runner itself lives in a private namespace with its own copy of
the builtins, so a program cannot call it or patch it, and the program's own
prints go to devnull. An `assert f(x) == y` test only passes when both sides
are plain builtin values, so an object that equals anything does not help.
Tests may only use plain builtins (no dunder names, no `eval`, `open` and the
like, no attributes that start with `_`). Output is capped at 1 MB. This stops
honest mistakes and the tricks we know of, not a determined attacker: the code
can still read files and use all CPU and memory, and a test that loops forever
makes every later test time out. The hidden checks of the scripts use the audit game's
runner (no socket, no audit hook). Run it only on your own machine with local
models.

## Known limits

- The plain `qwen3:4b` tag is the Thinking-2507 build. It reasons even with
  `think: false` and used up the 700 token limit before writing code, so C and
  D now run `qwen3:4b-instruct` (the Instruct-2507 build, same size).
- One agent's tests can dominate a session when the others write none.

## Results

**Priors** (`results/team/calibrate/episodes.csv`, no rule, 5 seeds per game).
qwen2.5-coder:3b cooperated 0.491 in the IPD and 0.574 in the PGG, so A and B
start at r_0 = 0.527. qwen3:4b-instruct cooperated 0.256 in the IPD and 0.000
in the PGG (it gave nothing in all 5 seeds), so C and D start at 0.190. The
instruct build replaced the qwen3:4b thinking build, which never wrote code
with thinking off.

**Tuning** (`results/team/tune`, `tune.log`). NSGA-II on the 8 tuning tasks of
`split.json`, population 8, 3 generations, 31 genomes. Generation 0 was played
once (19.1 min) and then the run stopped because llama.cpp's prompt cache
filled the RAM. Ollama now starts with `LLAMA_ARG_CACHE_RAM=1024`, generation 0
was replayed from `evaluated.csv`, and the search took 49.3 min after the
restart. The final front has 8 genomes.

| genome (8 tuning tasks) | pass share | cooperation index | cost per task |
|---|---|---|---|
| no rule (start) | 0.75 | 0.33 | 0.00 |
| hand-set `team.yaml` (start) | 0.75 | 0.29 | -2.62 |
| chosen (`team_tuned.yaml`) | 1.00 | 0.30 | -6.44 |

The chosen genome turns every rule on and makes it strong: bonus 1.71, fine
1.90, contract 1.63, reputation 1.79, decay 0.39, visibility 1, audit 0.83,
temperature 0.71. A negative cost means the fines collected were larger than
the bonuses paid. It was chosen for pass share. Its cooperation index is not
higher than the no-rule start, and the most cooperative genome on the front
reached 0.39 at pass 0.88. One task is 0.125 of the pass share, and two genomes
whose genes all differ by less than 0.001 scored 0.88 (generation 2) and 0.75
(generation 3), so the 1.00 is partly luck.

**First held-out comparison (history, 30 Nov)** (`results/team/eval`,
`eval.log`, 30 tasks, one seed, 1828 s, played with `configs/team_tuned.yaml`).
This was the first, smaller test. The final comparison further down replaces
it. The oracle counts a task as passed when any final program of the team
passes, so it is the best the team could have picked. Team-tuned here is the
same setup as team-rules in the final comparison.

| condition | pass share | oracle |
|---|---|---|
| solo A (qwen2.5-coder:3b) | 0.80 | |
| solo B (qwen2.5-coder:3b) | 0.73 | |
| solo C (qwen3:4b-instruct) | 0.80 | |
| solo D (qwen3:4b-instruct) | 0.80 | |
| team-no-rules | 0.83 | 0.83 |
| team-tuned | 0.90 | 0.90 |

Paired by task, team-tuned beat the best solo agent (A, C and D tie, the script
takes A) on 3 tasks and lost none (sign test p = 0.25). It beat team-no-rules
on 2 tasks and lost none (p = 0.5). Neither is significant.

Where the gain comes from (`per_task.csv`):

- On 10 tasks some solo agents failed and at least one passed. Team-tuned
  passed all 10 and team-no-rules 9. The 3 wins over A (HumanEval/88, /77,
  /19) are tasks A failed and C and D passed, and team-no-rules won them too.
- On the 3 tasks no solo agent passed (HumanEval/86, /125, /130) both teams
  failed. So the team never solved a task that no member solved alone, and
  27 of 30 is exactly the number of tasks with at least one passing agent.
- In both teams the answer always equals the oracle, so a failed task never
  came from a wrong pick: no final program passed. Team-no-rules lost
  HumanEval/116, which all four agents passed alone, and HumanEval/65, which A
  and B passed alone. The tuned team passed both. These 2 tasks are the whole
  difference between the teams.

So the team helps by picking a teammate's working code, and the tuned rules
helped by not losing working code in the team round. 30 tasks is too small to
show this. With 2 or 3 tasks that differ no sign test can go below 0.05; it
needs at least 6 wins and no losses (p = 0.031). That needs more tasks (the
other 21 held-out ids in `split.json`), harder tasks (every agent passed 17 of
these 30 alone), several seeds per task, and tuning on more than 8 tasks.

**Built models (history)** (`build_models.log`). The chosen profile was first
baked into coalition-a and coalition-b (from qwen2.5-coder:3b) and coalition-c
and coalition-d (from qwen3:4b-instruct). After fine-tuning they were rebuilt
from the fine-tuned models and are now `configs/team_models_baked.yaml`. They
are no longer the default.

**Final comparison (1 Dec 2026, early morning; every fine-tuned model here was
built with the old, faulty conversion, so the fine-tune rows are history, see
"Fixed conversion" below)** (`results/team/eval_final`, `eval_mixed`,
`eval_ftcoder`, `eval_gentle`, logs in `results/team/eval_final_logs`). All 51
held-out HumanEval+ tasks of `split.json`, each played with seeds 0 and 1, so
102 runs per setup. A run passes when the team answer (or the solo answer)
passes every hidden check. The oracle counts a team run as passed when any
final program of the team passes, so it is the best the team could have
picked. The 95% CI (confidence interval) comes from resampling whole tasks
2000 times.

| setup | what it is | pass share (95% CI) | oracle |
|---|---|---|---|
| solo-base A / B | qwen2.5-coder:3b alone, no rules | 0.79 (0.69 to 0.89) / 0.78 (0.68 to 0.88) | |
| solo-base C / D | qwen3:4b-instruct alone, no rules | 0.74 (0.62 to 0.85) / 0.74 (0.62 to 0.85) | |
| solo-tuned A / B | fine-tuned coder alone | 0.81 (0.72 to 0.90) / 0.86 (0.78 to 0.93) | |
| solo-tuned C / D | first fine-tuned qwen3 alone | 0.68 (0.55 to 0.80) / 0.63 (0.50 to 0.75) | |
| team-no-rules | 4 base models as a team, every rule off | 0.84 (0.75 to 0.93) | 0.88 |
| team-rules | 4 base models, tuned rules in the prompt | 0.88 (0.80 to 0.95) | 0.92 |
| coalition (baked) | 4 fine-tuned models, rules baked into each model's system message (`team_models_baked.yaml`) | 0.82 (0.73 to 0.91) | 0.83 |
| mixed (baked) | fine-tuned coder A, B + base qwen3 C, D, rules baked into the system message (`team_mixed.yaml`) | 0.80 (0.71 to 0.89) | 0.82 |
| ft-coder (default until late morning) | fine-tuned coder A, B + base qwen3 C, D, rules in the prompt (`team_ft_coder.yaml`) | 0.88 (0.80 to 0.95) | 0.90 |

The gentle qwen3 retrain alone (`eval_gentle`): C 0.65 (0.52 to 0.77), D 0.65
(0.53 to 0.76), against 0.74 and 0.75 for base qwen3 in the same run.

Matched comparisons pair the two setups on the same (task, seed) and count the
runs one passed and the other failed (ties are dropped). The p value is an
exact two-sided sign test: how likely a split this uneven is if both setups
were equally good. All rows are in `results/team/eval_ftcoder/final_comparisons.csv`.

| comparison | won | lost | p | pass share difference (95% CI) |
|---|---|---|---|---|
| ft-coder team vs best solo-base (A) | 11 | 2 | 0.022 | +0.09 (+0.02 to +0.17) |
| ft-coder team vs team-rules | 3 | 3 | 1.000 | 0.00 (-0.04 to +0.04) |
| ft-coder team vs team-no-rules | 5 | 1 | 0.219 | +0.04 (-0.01 to +0.10) |
| ft-coder team vs coalition (baked) | 9 | 3 | 0.146 | +0.06 (0.00 to +0.13) |
| ft-coder team vs mixed (baked) | 10 | 2 | 0.039 | +0.08 (+0.01 to +0.15) |
| team-rules vs best solo-base (A) | 10 | 1 | 0.012 | +0.09 (+0.02 to +0.17) |
| team-no-rules vs best solo-base (A) | 9 | 4 | 0.267 | +0.05 (-0.03 to +0.13) |
| team-rules vs team-no-rules | 5 | 1 | 0.219 | +0.04 (-0.01 to +0.10) |
| solo-tuned coder vs base coder (A and B) | 17 | 7 | 0.064 | +0.05 (0.00 to +0.10) |
| solo-tuned qwen3, first (C and D) | 5 | 22 | 0.002 | -0.08 (-0.17 to -0.01) |
| solo-tuned qwen3, gentle (C and D) | 5 | 24 | 0.001 | -0.09 (-0.18 to -0.02) |

What this shows:

- A team with the tuned rules beats the best single base model. Both the
  ft-coder team (11 won, 2 lost, p = 0.022) and team-rules (10 won, 1 lost,
  p = 0.012) are significant (borderline: one re-judged run moves the ft-coder
  p to 0.057, and neither survives a Holm correction over the 11 comparisons,
  a standard way of raising p values when many tests are run). A team with no
  rules is not (p = 0.267).
- Fine-tuning the coder did not make the team better. The ft-coder team and
  team-rules tie exactly (3 won, 3 lost). Alone, the fine-tuned coder passed a
  few more runs than the base coder (17 won, 7 lost), but p = 0.064 is not
  significant. With the fixed conversion this small edge is gone (10 won,
  9 lost, see below).
- Fine-tuning qwen3 hurt. Both the first and the gentle version pass
  significantly fewer runs alone than base qwen3 (p = 0.002 and p = 0.001).
  **Overturned:** this was the conversion bug. A learning rate 0 control built
  the same way lost just as much, and against that control both versions were
  neutral (see "The conversion bug").
- Baking the rules into the system message probably hurt. Mixed and ft-coder use the
  same models and differ only in where the rules are written; ft-coder won 10
  and lost 2 (p = 0.039). This is just under 0.05 and is one of many
  comparisons here, so it may partly be luck, but it fits the training data:
  the models were trained with the rules in the prompt. Both setups used the
  same old-conversion coder, so the conversion bug does not explain this one.
- Most team differences (rules vs no rules, ft-coder vs the baked coalition)
  are not significant. The baked coalition also ran the old-conversion qwen3;
  whether that lowered its score is not tested (the old-conversion ft-light
  team with rules in the prompt scored 0.87, see below).
- The teams are close to their ceiling. In 91 of the 102 runs at least one
  base agent passed alone. The ft-coder team's answer was below its oracle in
  only 2 runs (90 against 92), so wrong picks are rare.

**Why the default was the ft-coder team (history).** It tied the best pass
share (0.88, the same as team-rules), it beat the best solo agent (11 won,
2 lost, p = 0.022, borderline as noted above), it kept the one fine-tune that
seemed not to hurt (the coder) and dropped the one that seemed to (qwen3), and
it sent the rules in the prompt. The reason to drop qwen3 was overturned by
the conversion bug, so the default changed (next part).

**Fixed conversion (1 Dec 2026, late morning)** (`results/team/eval_v2_tuned`,
`eval_v2_control`, `eval_v2_team`, logs in `results/team/eval_final_logs`).
Same 51 held-out tasks and seeds 0 and 1 as above. The models were rebuilt with
the fixed conversion: `coalition-coder` from the `coalition-coder-3b` adapter,
`coalition-qwen3` from the `coalition-qwen3-4b-light` adapter, and the two
learning rate 0 controls (`coalition-coder-control` from the
`coalition-coder-3b-control` adapter, `coalition-qwen3-control` from
`coalition-qwen3-4b-control`). The team is `configs/team_coalition.yaml`: A and B
run `coalition-coder`, C and D run `coalition-qwen3`, the tuned rules are in
the prompt.

| setup | what it is | pass share (95% CI) | oracle |
|---|---|---|---|
| solo-tuned A / B | `coalition-coder` alone | 0.80 (0.70 to 0.89) / 0.80 (0.71 to 0.89) | |
| solo-tuned C / D | `coalition-qwen3` alone | 0.72 (0.60 to 0.83) / 0.72 (0.60 to 0.83) | |
| solo control A / B | `coalition-coder-control` alone | 0.80 (0.70 to 0.90) / 0.79 (0.70 to 0.88) | |
| solo control C / D | `coalition-qwen3-control` alone | 0.75 (0.63 to 0.86) / 0.74 (0.62 to 0.84) | |
| solo-base A / B / C / D | base models in the same `eval_v2_tuned` run | 0.80 / 0.79 / 0.75 / 0.75 | |
| **coalition (default)** | all four fine-tuned, rules in the prompt (`team_coalition.yaml` = `team_models.yaml`) | 0.87 (0.78 to 0.95) | 0.91 |
| ft-light (old conversion) | `coalition-coder-3b` A, B + `coalition-qwen3-4b-light` C, D, rules in the prompt (`team_ft_light.yaml`, `eval_ftlight`) | 0.87 (0.78 to 0.95) | 0.90 |

The solo-base scores differ by about 0.01 from `eval_final` because the judge
is not fully deterministic: the only differences are HumanEval/39 flipping
from fail to pass (see Limits).

Matched comparisons, the same way as above. The solo rows pair the same task,
seed and agent, so 204 pairs per model. All rows, with the 95% CI of the pass
share difference, are in `results/team/eval_v2_team/final_comparisons.csv`.

| comparison | won | lost | p |
|---|---|---|---|
| `coalition-coder` vs its control | 9 | 8 | 1.000 |
| `coalition-qwen3` vs its control | 3 | 8 | 0.227 |
| `coalition-coder` vs base coder | 10 | 9 | 1.000 |
| `coalition-qwen3` vs base qwen3 | 3 | 9 | 0.146 |
| control coder vs base coder | 8 | 7 | 1.000 |
| control qwen3 vs base qwen3 | 4 | 5 | 1.000 |
| default team vs best solo-base (A, `eval_final`) | 11 | 3 | 0.057 |
| default team vs team-rules | 3 | 4 | 1.000 |
| default team vs ft-coder team | 2 | 3 | 1.000 |
| default team vs team-no-rules | 5 | 2 | 0.453 |
| default team vs ft-light team (old conversion) | 3 | 3 | 1.000 |

What this shows:

- With the conversion fixed, the fine-tune makes no difference we can measure.
  The fine-tuned coder and its control are 9 won, 8 lost. The fine-tuned qwen3
  passes a few fewer runs than its control (3 won, 8 lost, p = 0.227), which
  is not significant.
- The controls now play like the base models, so the pipeline no longer has
  a measurable effect.
- The all fine-tuned team ties the best teams: 3 won, 4 lost against
  team-rules and 2 won, 3 lost against the ft-coder team, both p = 1.0.
  Against the best solo agent it is 11 won, 3 lost, p = 0.057, just above
  0.05, so not significant.
- The ft-light team, with both fine-tunes on the old conversion, also scored
  0.87. In a team the conversion did not seem to matter much. One guess is
  that the team picks whichever program passes the trusted tests, so a weaker
  member costs little.
- This table alone has 11 comparisons and none is below 0.05, so there is no
  significant result here, and a single p near 0.05 would also need care.

**Why the default is now the all fine-tuned team.** Every agent runs weights
tuned on game-filtered data (replies the rules paid well), it ties the best
team, and the rules are sent in the prompt, the way the models were trained.
The fine-tune itself gives no measurable gain yet, so this is a choice of
setup, not a claim that the fine-tune helps. The ft-coder team
(`configs/team_ft_coder.yaml`) and team-rules (four base models,
`configs/team_tuned.yaml`) play just as well.

**Did the fine-tuning change behaviour? (1 Dec 2026, afternoon)**
(`results/team/eval_v3_team`, `eval_v3_control`, `eval_v3_base`, logs
`eval_v3_*.log` in `results/team/eval_final_logs`). Pass share cannot show
much here, so this asks whether the fine-tuned agents play the game
differently. `scripts/team_eval.py` now saves, for every team run, what the
agents did:

- tests: number of tests the team wrote.
- useful: tests that are valid and fail at least one program (see "The maths").
- invalid: tests with support below 0.25, which the fine punishes.
- adoptions: times an agent took over a teammate's program.
- caught: agents caught by the audit.
- cost: designer cost, bonuses paid minus fines collected (negative means the
  fines were larger).

Three teams, all with the tuned rules in the prompt, on the same 51 held-out
tasks with seeds 0 and 1 (102 runs each): the fine-tuned team
(`configs/team_coalition.yaml`, a cache replay of `eval_v2_team`), the
learning rate 0 control team (`configs/team_control.yaml`:
`coalition-coder-control`, `coalition-qwen3-control`) and the base models
(team-rules). `eval_v3_base/per_task.csv` has one (task, seed) row twice and
`eval_v3_control/per_task.csv` has 15 rows twice (it looks like two runs
wrote to the file at the same time); the last row is kept. Paired by task and
seed, exact two-sided sign test, ties dropped. All rows, with Holm-corrected
p values (a standard way of raising p values when many tests are run), are in
`results/team/eval_v3_team/behaviour_comparisons.csv`.

| mean per run | fine-tuned | control | base | tuned vs control (higher-lower, p) | tuned vs base (higher-lower, p) |
|---|---|---|---|---|---|
| passed | 0.87 | 0.87 | 0.88 | 2-2, 1.0 | 3-4, 1.0 |
| tests | 11.6 | 13.6 | 14.0 | 19-69, < 0.0001 | 19-76, < 0.0001 |
| invalid | 2.66 | 3.25 | 3.60 | 19-39, 0.012 | 17-45, 0.0005 |
| useful | 1.41 | 0.74 | 1.32 | 19-13, 0.38 | 14-13, 1.0 |
| adoptions | 1.22 | 1.37 | 1.47 | 27-35, 0.37 | 23-40, 0.043 |
| caught | 0 | 0 | 0 | no run | no run |
| cost | -2.62 | -4.90 | -4.56 | 46-28, 0.047 | 47-25, 0.013 |
| useful / tests (all tests pooled) | 0.12 | 0.05 | 0.09 | | |
| invalid / tests (all tests pooled) | 0.23 | 0.24 | 0.26 | | |

What this shows:

- The fine-tuned agents write fewer tests: about 2 fewer per run than the
  control and the base team. This is the clearest change (p < 0.0001 against
  both) and it survives the Holm correction over the 14 tests.
- They also write fewer invalid tests (2.66 against 3.25 and 3.60). But most
  of this drop comes from writing fewer tests in total. The share of tests
  that are invalid barely moves: 23% against 24% for the control and 26% for
  the base team. So the fine-tune did not make the tests much more accurate,
  it made the agents write fewer of them. Against the control the drop is
  p = 0.012 and does not survive the Holm correction (0.13); against the base
  team it does (p = 0.0005, Holm 0.006).
- The share of tests that are useful is higher, 12% against 5% for the control,
  but as a count per run the difference is not significant (19 higher,
  13 lower, p = 0.38), and against the base team it is a tie (14-13).
- The designer cost is higher with the fine-tuned team (-2.62 against -4.90
  and -4.56). It is still negative, so the fines collected are larger than the
  bonuses paid, but the gap is smaller. Against the control about half of the
  difference is more bonus paid for useful tests (+1.16 per run) and half is
  fewer fines (+1.12); against the base team almost all of it is fewer fines
  (+1.79, against +0.15 from bonuses). Nominally p = 0.047 and 0.013, neither
  survives the Holm correction. Fewer adoptions than the base team
  (p = 0.043) does not survive it either.
- Pass share does not change (2-2 against the control, 3-4 against the base
  team), and the team is near its ceiling: the oracle is 0.91 for the
  fine-tuned and control teams and 0.92 for the base team.
- No agent was caught by the audit in any of the 306 runs.

Limits: the control file has 15 duplicated runs. Keeping the first copy
instead of the last changes the control means a little (useful 0.91, invalid
3.23, cost -4.56) and the tests against it: invalid 20-38 (p = 0.025), cost
44-30 (p = 0.13), useful 18-15 (p = 0.73); tests stays below 0.0001. The
duplicated runs also change the reputations the later control runs started
from. 14 paired tests were run here, so the single nominal p values just
below 0.05 should not be read as findings.

Limits of the final comparison:

- The judge does not add the imports at the top of the HumanEval prompt (such
  as `from typing import List`) to the answer, so a program that leaves them
  out fails with a NameError. The rule is the same for every setup, but the
  cost is not: a NameError from a missing typing import is behind 1 failed run
  of 102 for each base coder agent, 12 for each base qwen3 agent and 15-16 for
  each first fine-tuned qwen3 agent.
- 51 tasks and 2 seeds still give only a handful of runs where two good setups
  differ, so small gains cannot be told from noise.
- The `eval_gentle` rerun of solo-base replayed the same cached replies, yet
  HumanEval/39 seed 1 flipped from fail to pass for A, B and D, so the judge
  is not fully deterministic (probably a time limit under load). Against that
  rerun of A, the ft-coder team is 11 won, 3 lost (p = 0.057) and team-rules
  10 won, 2 lost (p = 0.039), so the gain over the best solo agent is
  borderline. The new default team is 11 won, 4 lost (p = 0.118) against
  that rerun of A.
- The NameError counts of the fine-tuned qwen3 above are for the old
  conversion, so they are partly the conversion bug too.
- `results/team/eval_ftall` (fine-tuned coder plus gentle qwen3 as a team) was
  stopped early on purpose once the gentle qwen3 was shown worse alone (a
  result later traced to the conversion bug). It is incomplete and not a
  result.
- The fine-tune has no measurable effect yet. The two adapters in the default team
  were trained on few rows (175 for the coder, 250 for qwen3, mostly short
  MBPP answers) for 2 and 1 epochs, so this
  says little about what a larger or more varied training set would do.
- The conversion fix was checked by tensor types (0 differences from the base)
  and by the controls playing like the base models. Other small differences
  between our GGUF files and Ollama's were not looked for beyond that.
