import asyncio
import json

import httpx
import pandas as pd

from evomech import experiment
from evomech.agents import AlwaysDefect
from evomech.llm import LLMAgent, OllamaClient


def scripted_config(out):
    return {
        "output": str(out),
        "rounds": 3,
        "seeds": [0, 1],
        "games": {"ipd": {}, "pgg": {"endowment": 10}},
        "mechanisms": ["none", "penalty"],
        "populations": {
            "br": [{"type": "best_response", "count": 4}],
            "br+probe": [{"type": "best_response", "count": 3}, {"type": "always_defect", "count": 1, "role": "probe"}],
        },
    }


def test_grid_writes_all_outputs(tmp_path):
    cfg = scripted_config(tmp_path)
    df = asyncio.run(experiment.run_grid(cfg, tmp_path, log=lambda _: None))
    assert len(df) == 2 * 2 * 2 * 2
    saved = pd.read_csv(tmp_path / "episodes.csv")
    assert len(saved) == 16 and set(saved["mechanism"]) == {"none", "penalty"}
    with open(tmp_path / "decisions.jsonl") as f:
        assert sum(1 for _ in f) == 16 * 4 * 3
    with open(tmp_path / "rounds.jsonl") as f:
        assert all(len(json.loads(line)["cooperation"]) == 3 for line in f)
    penalty = saved[(saved["mechanism"] == "penalty") & (saved["population"] == "br")]
    assert (penalty["cooperation"] == 1).all()
    assert json.loads((tmp_path / "run.json").read_text())["episodes"] == 16


def test_labels_are_counterbalanced():
    four = experiment.build_agents([{"type": "llm", "model": "m", "count": 4}], 0, None, {})
    assert sorted(a.labels["C"] for a in four) == ["A0", "A0", "A1", "A1"]
    for seed in (0, 1):
        spec = [{"type": "llm", "model": "m", "count": 3}, {"type": "always_defect", "role": "probe"}]
        agents = experiment.build_agents(spec, seed, None, {})
        labels = [a.labels["C"] for a in agents if isinstance(a, LLMAgent)]
        assert sorted(labels) == (["A0", "A0", "A1"] if seed == 0 else ["A0", "A1", "A1"])
        assert isinstance(agents[-1], AlwaysDefect)
    fixed = experiment.build_agents([{"type": "llm", "model": "m", "count": 2}], 1, None, {"balance_labels": False})
    assert [a.labels["C"] for a in fixed] == ["A0", "A0"]


def test_models_are_run_one_after_another(tmp_path, monkeypatch):
    order = []

    def handler(request):
        body = json.loads(request.content)
        order.append(body["model"])
        return httpx.Response(200, json={"message": {"content": '{"contribution": 5}'}})

    monkeypatch.setattr(experiment, "OllamaClient",
                        lambda **kw: OllamaClient(transport=httpx.MockTransport(handler)))
    cfg = {
        "rounds": 2, "seeds": [0, 1],
        "games": {"pgg": {}}, "mechanisms": ["none", "bonus"],
        "populations": {
            "b": [{"type": "llm", "model": "model-b", "count": 4}],
            "a": [{"type": "llm", "model": "model-a", "count": 4}],
        },
    }
    asyncio.run(experiment.run_grid(cfg, tmp_path, log=lambda _: None))
    switches = sum(1 for x, y in zip(order, order[1:]) if x != y)
    assert switches == 1 and order[0] == "model-a"


def test_episode_labels_and_wordings():
    pair = [{"type": "llm", "model": "a", "count": 1}, {"type": "llm", "model": "b", "count": 1}]
    cfg = {"balance_labels": "episode", "wordings": 3}
    for seed in range(6):
        agents = experiment.build_agents(pair, seed, None, cfg)
        assert {a.labels["C"] for a in agents} == {"A0" if seed % 2 == 0 else "A1"}
        assert {a.wording for a in agents} == {seed % 3 + 1}
    assert {a.wording for a in experiment.build_agents(pair, 5, None, {})} == {1}
