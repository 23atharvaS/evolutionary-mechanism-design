# Evolutionary Mechanism Design for Stable Cooperation in LLM-Based Multi-Agent Systems

Research project (Stevens Institute of Technology, advisor: Prof. Cristina Comaniciu).

LLM agents repeatedly play an Iterated Prisoner's Dilemma and a Public Goods
Game. The cooperation rules (bonus, penalty, reputation, information visibility,
contract) are encoded as a parameter vector so that they can later be searched
with NSGA-II for mechanisms that balance cooperation, welfare, fairness,
exploitability and simplicity.

## Status

| Weeks | Phase | State |
|---|---|---|
| 1-2 | Literature and design | done: `docs/literature_notes.md`, `docs/design.md` |
| 3-5 | Simulation framework | done: `src/evomech`, tests, benchmark and pilot (`docs/pilot_report.md`) |
| 6-8 | Evolution layer (NSGA-II) | IPD and PGG searches done (`results/evolve_ipd`, `results/evolve_pgg`); figures and bonus budget left |
| 9-11 | Evaluation | |
| 12-14 | Analysis and write-up | |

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
configs/          experiment configs
scripts/          throughput benchmark, pilot analysis
docs/             literature notes, design document, pilot report, progress log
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
ollama pull gemma3:4b
ollama pull qwen3.5:4b     # only used by the throughput benchmark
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
