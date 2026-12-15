# Evolutionary Mechanism Design for Stable Cooperation in LLM-Based Multi-Agent Systems

Research project (Stevens Institute of Technology, advisor: Prof. Cristina Comaniciu).

LLM agents repeatedly play an Iterated Prisoner's Dilemma and a Public Goods
Game. The cooperation rules (bonus, penalty, reputation, information visibility,
contract) are encoded as a parameter vector, and NSGA-II searches it for
mechanisms that balance cooperation, fairness, exploitability and simplicity.
A second part of the project tests in one-shot games what in the payoffs the
models respond to (`docs/research/paper.md`).

## Status

| Weeks | Phase | State |
|---|---|---|
| 1-2 | Literature and design | done: `docs/literature_notes.md`, `docs/design.md` |
| 3-5 | Simulation framework | done: `src/evomech`, tests, benchmark and pilot (`docs/pilot_report.md`) |
| 6-8 | Evolution layer (NSGA-II) | IPD and PGG searches done (`results/evolve_ipd`, `results/evolve_pgg`); bonus budget still open |
| 9-11 | Evaluation | Experiments 1 to 17 done (`docs/research/results.md`); open items in `docs/progress.md` |
| 12-14 | Analysis and write-up | paper on the one-shot and payoff scale experiments (1 to 12): `docs/research/paper.md` |

There are also two side studies with coding models: the audit game
(`docs/progress.md`) and the coding team (`docs/team.md`).

## Layout

```
src/evomech/
  games.py        IPD and PGG payoff logic
  mechanism.py    mechanism genome, baselines, payment rules, reputation
  agents.py       observations and scripted agents (incl. myopic best response)
  prompts.py      prompt text, JSON schema and answer parsing
  llm.py          async Ollama client with response cache, LLM agent
  simulation.py   one episode: matching, decisions, payoffs, logging
  metrics.py      cooperation, welfare, fairness, exploitability, simplicity
  experiment.py   runs a grid of episodes from a YAML config
  nsga2.py        NSGA-II
  commons.py      shared stock game (experiment 17)
  audit_game.py, sandbox.py   audit game side study
  team/           coding team side study
configs/          experiment configs
scripts/          searches, analysis, figures and demos
tests/            pytest tests
docs/             design, game model, literature notes, pilot report, progress log
docs/research/    plan, pre-registrations, results and paper
results/          run outputs: per-episode metrics, per-decision logs, figures
```

## Setup

Python 3.11+ and a local [Ollama](https://ollama.com) server.

```
python -m venv .venv
source .venv/bin/activate       # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

Models used so far:

```
ollama pull llama3.2:3b
ollama pull qwen3:4b
ollama pull qwen3:4b-instruct  # coding team and experiments in docs/research
ollama pull gemma3:4b
ollama pull llama3.1:8b    # experiments in docs/research
ollama pull qwen3:8b       # experiments in docs/research
ollama pull qwen3.5:4b     # only used by the throughput benchmark
ollama pull qwen2.5-coder:3b   # audit game, coding team and experiments in docs/research
ollama pull qwen2.5-coder:7b   # audit game, second pilot
```

Ollama only batches requests when it has parallel slots, so start it with
`OLLAMA_NUM_PARALLEL=8` (the runner sends up to `max_concurrency` requests at once).

## Running

```
python -m evomech run configs/scripted_check.yaml   # no LLM, a few seconds
python -m evomech run configs/pilot.yaml            # week 5 pilot, about 30 min on an 8 GB GPU
python -m evomech run configs/pilot_reasoning.yaml  # smaller grid with a reasoning field, about 35 min
python scripts/analyze_pilot.py results/pilot --reference results/scripted_check
python scripts/analyze_pilot.py results/pilot_reasoning
python -m evomech run configs/mixed_pilot.yaml      # two models per group (IPD), about 40 min
python scripts/analyze_mixed.py                     # per-model results of the mixed groups
python scripts/benchmark_throughput.py              # decisions per second per model
python scripts/report_figures.py                    # figures for the midterm report -> docs/midterm/figures
python scripts/live_demo.py                         # live game: no mechanism vs a fine for defecting
python scripts/visual_demo.py                       # same in the browser at localhost:8000, one round per click
python scripts/evolve_demo.py                       # small NSGA-II preview: evolved vs hand-picked rules, about 10 min
python scripts/evolve.py --game ipd                 # full search: 6 genes, 4 objectives, about 5 h per game
python scripts/analyze_search.py                    # convergence, designer cost and figure for both searches
python scripts/search_demo.py                       # visual demo: replay of the search, the program picks a rule, live game, formulas
python scripts/audit_tasks.py                       # audit game: picks 60 tasks from HumanEval+
python scripts/run_audit_game.py --pilot            # audit game pilot, C0 and C2 on seeds 100-119, qwen2.5-coder:3b, about 8 min
python scripts/run_audit_game.py --config configs/audit_game_7b.yaml --pilot   # same pilot on qwen2.5-coder:7b, about 15 min
python scripts/analyze_audit_game.py results/audit_game/p0                     # per-cell rates and docs/figures/audit_game.png
```

The audit game needs HumanEval+ (EvalPlus v0.1.10), which is not in the repo;
put it at `data/humaneval_plus/HumanEvalPlus.jsonl.gz`.

The pre-registered experiments 7 to 12 in `docs/research` each have one config and
one analysis script, for example:

```
python -m evomech run configs/readout_prereg12.yaml
python scripts/analyze_prereg12.py
python scripts/run_prereg14.py        # experiments 14 to 17: words, enforcement, other models, shared stock; about an hour
python scripts/analyze_prereg14.py
```

`scripts/live_demo.py` plays one game with four copies of a model twice, first
without a mechanism and then with one, and prints every round as it happens
(`--game pgg`, `--model`, `--mechanism`, `--rounds`, `--show-prompt` to see
what player 1 is told).

Each run writes `episodes.csv` (one row of metrics per episode), `rounds.jsonl`
(cooperation per round), `decisions.jsonl` (every decision, including the raw
model reply) and `run.json` (config and timing). LLM replies are cached in
SQLite keyed on model, prompt, schema and sampling options, so re-running a
config only calls the model for new prompts.

## Coding team

`coalition` runs several local coding models on one task at the same time under
game rules (Shapley pay, bonus, fine, audit, contract, reputation) whose
strengths are tuned with NSGA-II. By default (`configs/team_models.yaml`, a
copy of `configs/team_coalition.yaml`) A and B run a fine-tuned
qwen2.5-coder:3b (`coalition-coder`), C and D run a fine-tuned
qwen3:4b-instruct (`coalition-qwen3`), and the tuned rules are sent in the
prompt. On 51 held-out HumanEval+ tasks with 2 seeds this team passes 0.87 of
the runs, about the same as the best team of base models (0.88; 3 won, 4 lost,
p = 1.0). Against the best single model it won 11 and lost 3 (p = 0.057, not
significant). The
fine-tune itself shows no measurable gain: an earlier result that the qwen3
fine-tune hurt came from a bug in converting the weights for Ollama, now fixed
in `scripts/coalition_merge.py`. Details and results are in `docs/team.md`.

The fine-tuned models are not in the repo and have to be built first
(`docs/team.md`). `coalition --config configs/team_tuned.yaml` runs the same
rules on the base models.

```
powershell -ExecutionPolicy Bypass -File scripts/start_ollama.ps1
coalition "def count_vowels(s: str) -> int: count the vowels in s"
python -m evomech run configs/team_calibrate.yaml   # base models play the games with no rule
python scripts/team_priors.py                       # cooperation rates -> starting reputations
python scripts/team_tune.py                         # NSGA-II on 8 HumanEval+ tasks
python scripts/team_eval.py                         # held-out: solo, teams with and without rules, coalition
python scripts/coalition_collect.py                 # training data for the fine-tune (train and merge steps in docs/team.md)
python scripts/team_build_models.py --bases "qwen2.5-coder:3b=coalition-coder-3b,qwen3:4b-instruct=coalition-qwen3-4b" --save configs/team_models_baked.yaml   # older setup: rules baked into the fine-tuned models
```
