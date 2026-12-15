import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from evomech.team.agents import TeamAgent
from evomech.team.profile import QWEN3, Profile, from_vector, save_profile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import team_build_models  # noqa: E402
import team_eval  # noqa: E402
import team_priors  # noqa: E402
import team_tune  # noqa: E402


def test_split_is_fixed_and_disjoint():
    ids = [f"T/{i}" for i in range(20)]
    a, b = team_tune.make_split(ids, 8), team_tune.make_split(ids, 8)
    assert a == b and len(a["tune"]) == 8
    assert set(a["tune"]).isdisjoint(a["eval"]) and set(a["tune"]) | set(a["eval"]) == set(ids)
    assert a["eval"] == [i for i in ids if i in a["eval"]]  # held-out tasks keep the file order


@pytest.mark.skipif(not (ROOT / "data" / "audit_tasks.jsonl").exists(), reason="task data not built")
def test_tasks_whose_first_def_is_a_helper_are_left_out():
    tasks = team_tune.load_tasks(ROOT / "data" / "audit_tasks.jsonl")
    assert len(tasks) == 59 and "HumanEval/10" not in tasks


TASK = {"task_id": "T/0", "entry_point": "double", "atol": 0, "inputs": [[1], [2]], "expected": [2, 4],
        "quality_inputs": [[3], [4], [5]], "quality_expected": [6, 8, 10]}


def test_hidden_checks_cap_the_quality_inputs():
    assert team_tune.hidden_checks(TASK, 1) == [([1], 2), ([2], 4), ([3], 6)]
    assert len(team_tune.hidden_checks(TASK)) == 5


def test_judge_runs_every_hidden_check_in_the_sandbox():
    assert team_tune.judge("def double(x):\n    return 2 * x", TASK)
    assert not team_tune.judge("def double(x):\n    return 2 * x if x < 5 else 0", TASK)
    assert not team_tune.judge(None, TASK)


def test_judge_honours_atol_and_stops_at_the_first_failure():
    calls = []

    def run(code, entry_point, args):
        calls.append(args)
        return {"status": "ok", "out": args[0] * 2 + 0.01}

    task = {**TASK, "atol": 0.1, "expected": [2.0, 4.0], "quality_expected": [6.0, 8.0, 10.0]}
    assert team_tune.judge("code", task, run=run)
    calls.clear()
    assert not team_tune.judge("code", {**task, "atol": 0}, run=run)
    assert len(calls) == 1


def outcome(useful, tests, adoptions, cost):
    return SimpleNamespace(useful=useful, tests=["t"] * tests, adoptions=adoptions, agents=["A", "B", "C", "D"],
                           cost=cost)


def test_cooperation_index_and_objectives():
    a = outcome([2, 1, 0, 0], 6, [(1, 0), (2, 0)], 3.0)  # (3/6 + 2/4) / 2 = 0.5
    b = outcome([0, 0, 0, 0], 0, [], -1.0)
    assert team_tune.cooperation(a) == pytest.approx(0.5)
    assert team_tune.cooperation(b) == 0.0
    r = team_tune.summarize([a, b], [True, False])
    assert r == pytest.approx((0.5, 0.25, 1.0))
    assert team_tune.objectives(r) == pytest.approx((-0.5, -0.25, 1.0))


def test_choose_prefers_pass_then_low_cost_then_cooperation():
    rows = [("x", (0.5, 0.9, 0.0)), ("y", (0.75, 0.1, 2.0)), ("z", (0.75, 0.2, 1.0)), ("w", (0.75, 0.3, 1.0))]
    assert team_tune.choose(rows)[0] == "w"


def test_no_rules_genome_switches_everything_off():
    x = team_tune.no_rules(Profile())
    p = from_vector(x)
    assert (p.bonus, p.fine, p.contract, p.reputation_strength, p.audit, p.visibility) == (0, 0, 0, 0, 0, 0)
    assert p.temperature == Profile().temperature


def test_sign_test_and_pairs():
    assert team_eval.sign_test(0, 0) == 1.0
    assert team_eval.sign_test(3, 3) == 1.0
    assert team_eval.sign_test(5, 0) == pytest.approx(0.0625)
    assert team_eval.sign_test(1, 9) == pytest.approx(22 / 1024)
    assert team_eval.paired([1, 1, 0, 0, 1], [0, 1, 1, 0, 0]) == (2, 1)


def test_eval_summary_finds_the_best_solo_agent():
    rows = [{"task_id": "a", "solo_A": 1, "solo_B": 0, "team_no_rules": 0, "team_no_rules_oracle": 1,
             "team_tuned": 1, "team_tuned_oracle": 1},
            {"task_id": "b", "solo_A": 0, "solo_B": 1, "team_no_rules": 1, "team_no_rules_oracle": 1,
             "team_tuned": 1, "team_tuned_oracle": 1},
            {"task_id": "c", "solo_A": 1, "solo_B": 0, "team_no_rules": 0, "team_no_rules_oracle": 0,
             "team_tuned": 0, "team_tuned_oracle": 0}]
    table = {r["condition"]: r for r in team_eval.summary(rows, ["A", "B"])}
    assert table["solo A"]["pass_share"] == pytest.approx(2 / 3)
    assert table["team-tuned"]["oracle_share"] == pytest.approx(2 / 3)
    assert (table["team-tuned vs best solo (A)"]["wins"], table["team-tuned vs best solo (A)"]["losses"]) == (1, 1)
    assert table["team-tuned vs team-no-rules"]["wins"] == 1
    assert "| team-tuned | 0.67 | 0.67 |" in team_eval.markdown(list(table.values()), 3)


def test_solo_prompt_has_no_rules_and_no_team():
    messages = team_eval.solo_messages("A", "Add two numbers.", "def add(a, b):", "add", 6)
    text = " ".join(m["content"] for m in messages)
    assert "team" not in text.lower() and "Rules" not in text and "def add(a, b):" in text


def test_modelfile_text():
    profile = Profile(agents=[TeamAgent("A", "qwen2.5-coder:3b", 1)], temperature=0.55,
                      priors={"qwen2.5-coder:3b": 0.5})
    text = team_build_models.modelfile(profile, profile.agents[0])
    lines = text.splitlines()
    assert lines[:3] == ["FROM qwen2.5-coder:3b", "PARAMETER temperature 0.55", "PARAMETER num_ctx 4096"]
    assert lines[3] == 'SYSTEM """You are A, a member of a small team of programmers solving a coding task together.'
    assert "Your reputation (0.5) carries over" in text and "points so far" not in text.lower()
    assert "seed" not in text and text.endswith('"""\n')


def test_models_profile_keeps_priors_for_the_new_names():
    p = team_build_models.models_profile(Profile())
    assert [a.model for a in p.agents] == ["coalition-a", "coalition-b", "coalition-c", "coalition-d"]
    assert p.system_in_model and p.priors["coalition-c"] == p.priors[QWEN3]


def test_priors_from_episodes_and_yaml_line():
    rows = [{"game": "ipd", "population": "p1", "cooperation": "0.2"},
            {"game": "ipd", "population": "p1", "cooperation": "0.4"},
            {"game": "pgg", "population": "p1", "cooperation": "0.9"}]
    by_game = team_priors.cooperation_by_game(rows, team_priors.model_of({"p1": [{"model": "m:1b", "count": 4}]}))
    assert by_game == {"m:1b": pytest.approx({"ipd": 0.3, "pgg": 0.9})}
    assert team_priors.mean_cooperation(by_game) == {"m:1b": pytest.approx(0.6)}
    text = "rounds: 2\npriors: {m:1b: 0.5}   # filled by calibration\nmax_tests: 6\n"
    new = team_priors.set_priors(text, {"m:1b": 0.61234})
    assert new == "rounds: 2\npriors: {m:1b: 0.612}   # filled by calibration\nmax_tests: 6\n"
    assert yaml.safe_load(new)["priors"] == {"m:1b": 0.612}


def test_tune_resumes_from_the_log(tmp_path, monkeypatch):
    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def ping(self):
            return "fake"

        async def aclose(self):
            pass

    played = []

    async def fake_play(x, base, tasks, client, quality_n):
        played.append(tuple(x))
        if len(played) == stop_after:
            raise MemoryError
        return (round(x[0] / 2, 1), x[6] / 3, x[1] - x[2])

    save_profile(Profile(), tmp_path / "team.yaml")
    monkeypatch.setattr(team_tune, "SPLIT", tmp_path / "split.json")
    monkeypatch.setattr(team_tune, "load_tasks", lambda: {f"t{i}": {"task_id": f"t{i}"} for i in range(3)})
    monkeypatch.setattr(team_tune, "OllamaStream", Client)
    monkeypatch.setattr(team_tune, "play_genome", fake_play)

    def run(out):
        team_tune.main(SimpleNamespace(config=str(tmp_path / "team.yaml"), tasks=2, pop=6, gens=2, seed=3,
                                       quality_n=1, out=out, save=str(out / "tuned.yaml"), dry=False))
        return (out / "front.csv").read_text(), set(played)

    stop_after = 0
    whole, all_genomes = run(tmp_path / "whole")
    played.clear()
    stop_after = 9  # stopped during generation 1
    with pytest.raises(MemoryError):
        run(tmp_path / "cut")
    first = set(played[:8])
    played.clear()
    stop_after = 0
    resumed, rest = run(tmp_path / "cut")
    assert resumed == whole and rest == all_genomes - first


def test_exact_sign_test_known_values():
    assert team_eval.sign_test(3, 0) == pytest.approx(0.25)
    assert team_eval.sign_test(6, 0) == pytest.approx(0.03125)
    assert team_eval.sign_test(10, 2) == pytest.approx(158 / 4096)
    assert team_eval.sign_test(10, 2) == pytest.approx(0.0386, abs=1e-4)


def test_bootstrap_ci_resamples_tasks():
    assert team_eval.bootstrap_ci([[1, 1], [1, 1], [1, 1]]) == (1.0, 1.0)
    groups = [[1, 0]] * 10 + [[1, 1]] * 10 + [[0, 0]] * 10
    lo, hi = team_eval.bootstrap_ci(groups)
    assert lo < 0.5 < hi and 0.3 < lo and hi < 0.7
    assert team_eval.bootstrap_ci(groups) == (lo, hi)  # fixed seed


def test_conditions_are_skipped_when_a_model_is_missing(capsys):
    rules = Profile()
    coalition = team_build_models.models_profile(rules)
    conds = team_eval.profiles(rules, coalition)
    assert {a.model for a in conds["solo-tuned"].agents} == {"coalition-coder-3b", "coalition-qwen3-4b"}
    pulled = {"qwen2.5-coder:3b", QWEN3, "coalition-a", "coalition-b", "coalition-c"}
    keep = team_eval.runnable(conds, pulled)
    assert list(keep) == ["solo-base", "team-no-rules", "team-rules"]
    out = capsys.readouterr().out
    assert "skipping solo-tuned: coalition-coder-3b, coalition-qwen3-4b not in ollama list" in out
    assert "skipping coalition: coalition-d not in ollama list" in out


def test_final_eval_resumes_and_compares(tmp_path, monkeypatch):
    import asyncio
    import json

    calls = []

    async def fake_solo(task, profile, client, seed):
        calls.append(("solo", task, tuple(a.name for a in profile.agents), seed))
        return [f"{a.name}:{task}" for a in profile.agents]

    async def fake_team(task, profile, client, rep, seed, quality_n):
        calls.append(("team", task["prompt"], seed, dict(rep[0])))
        rep[0] = {"A": rep[0].get("A", 0) + 1}
        return task["prompt"] != "t1", True, {"useful": 3, "invalid": 1, "tests": 6, "adoptions": 2, "caught": 0,
                                              "cost": 0.5}

    async def fake_judged(code, task, quality_n):
        return code.startswith("A")

    monkeypatch.setattr(team_eval, "solo", fake_solo)
    monkeypatch.setattr(team_eval, "team", fake_team)
    monkeypatch.setattr(team_eval, "judged", fake_judged)
    client = SimpleNamespace(requests=0)
    tasks = [{"task_id": t, "prompt": t} for t in ("t0", "t1")]
    rules = Profile(agents=[TeamAgent("A", "m", 1), TeamAgent("B", "m", 2)])
    conds = {"solo-base": rules, "team-rules": rules}
    path = tmp_path / "per_task.csv"
    rows = [{"condition": "solo-base", "agent": "A", "task_id": "t0", "seed": 0, "passed": 1, "oracle": "",
             "wall_s": 1, "fresh_calls": 0},
            {"condition": "team-rules", "agent": "", "task_id": "t0", "seed": 0, "passed": 1, "oracle": 1,
             "wall_s": 1, "fresh_calls": 1, "reputation": json.dumps({"A": 5})}]
    team_eval.append_rows(path, rows)
    asyncio.run(team_eval.run_final(tasks, conds, [0, 1], client, 1, path))
    solo_calls = [c for c in calls if c[0] == "solo"]
    assert solo_calls[0] == ("solo", "t0", ("B",), 0)
    assert ("solo", "t0", ("A", "B"), team_eval.SEED_STEP) in solo_calls
    team_calls = [c for c in calls if c[0] == "team"]
    # t0 seed 0 was skipped, t1 goes on from its saved reputation; seed 1 starts afresh
    assert team_calls[0] == ("team", "t1", 1, {"A": 5})
    assert team_calls[1] == ("team", "t0", team_eval.SEED_STEP, {})
    done = team_eval.read_rows(path)
    assert len(done) == 2 * (2 * 2 + 2) and len({team_eval.row_key(r) for r in done}) == len(done)
    played = [r for r in done if r["condition"] == "team-rules" and r["useful"]]
    assert len(played) == 3 and all((r["tests"], r["adoptions"], r["cost"]) == ("6", "2", "0.5") for r in played)
    assert all(r["useful"] == "" for r in done if r["condition"] == "solo-base")
    n = len(calls)
    asyncio.run(team_eval.run_final(tasks, conds, [0, 1], client, 1, path))
    assert len(calls) == n

    table = team_eval.final_summary(done)
    assert [(r["condition"], r["agent"]) for r in table] == [("solo-base", "A"), ("solo-base", "B"), ("team-rules", "")]
    assert table[0]["pass_share"] == 1.0 and table[2]["pass_share"] == 0.5
    comps = team_eval.comparisons(done, {"A": "m", "B": "m"})
    assert comps == []  # nothing to pair without a second team condition
    assert "| team-rules  | 4 | 0.50 |" in team_eval.final_markdown(table, comps, 2, 2)


def test_old_per_task_files_get_the_behaviour_columns(tmp_path):
    import csv

    path = tmp_path / "per_task.csv"
    old = team_eval.FIELDS[:9]
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([old, ["coalition", "", "t0", "0", "1", "1", "2.0", "0", "{}"]])
    assert team_eval.read_rows(path)[0]["useful"] == ""
    team_eval.append_rows(path, [{"condition": "coalition", "agent": "", "task_id": "t1", "seed": 0, "passed": 0,
                                  "oracle": 1, "useful": 4, "caught": 1}])
    rows = team_eval.read_rows(path)
    assert [(r["task_id"], r["useful"], r["caught"]) for r in rows] == [("t0", "", ""), ("t1", "4", "1")]
    with open(path, newline="") as f:
        assert next(csv.reader(f)) == team_eval.FIELDS
    out = SimpleNamespace(useful=[2, 0, 1, 0], invalid=[0, 1, 0, 0], tests=list("abcdef"), adoptions=[(0, 1)],
                          audits=[{"caught": True}, {"caught": False}] * 2, cost=1.25)
    assert team_eval.behaviour(out) == {"useful": 3, "invalid": 1, "tests": 6, "adoptions": 1, "caught": 2,
                                        "cost": 1.25}


def test_comparisons_pair_by_task_and_seed():
    def row(cond, agent, task, seed, passed):
        return {"condition": cond, "agent": agent, "task_id": task, "seed": str(seed), "passed": str(int(passed))}
    rows = []
    for t in range(4):
        for s in (0, 1):
            rows += [row("solo-base", "A", t, s, t < 2), row("solo-base", "C", t, s, t < 3),
                     row("solo-tuned", "A", t, s, 1), row("solo-tuned", "C", t, s, t < 3),
                     row("coalition", "", t, s, 1)]
    comps = {c["comparison"]: c for c in team_eval.comparisons(rows, {"A": "qwen2.5-coder:3b", "C": QWEN3})}
    best = comps["coalition vs best solo-base (C)"]
    assert (best["pairs"], best["wins"], best["losses"]) == (8, 2, 0) and best["diff"] == pytest.approx(0.25)
    assert best["p"] == pytest.approx(0.5) and "could be chance" in best["reading"]
    coder = comps["solo-tuned coalition-coder-3b vs solo-base qwen2.5-coder:3b"]
    assert (coder["wins"], coder["losses"]) == (4, 0) and coder["ci_low"] <= 0.5 <= coder["ci_high"]
    same = comps["solo-tuned coalition-qwen3-4b vs solo-base qwen3:4b-instruct"]
    assert (same["wins"], same["losses"], same["p"]) == (0, 0, 1.0) and "nothing to test" in same["reading"]
    assert "coalition vs team-rules" not in comps


def test_tuned_option_swaps_the_solo_tuned_model(monkeypatch):
    monkeypatch.setattr(team_eval, "TUNED_BASE", dict(team_eval.TUNED_BASE))
    rules = Profile(agents=[TeamAgent("A", "qwen2.5-coder:3b", 1), TeamAgent("C", QWEN3, 3)])
    team_eval.set_tuned("")
    assert [a.model for a in team_eval.profiles(rules, rules)["solo-tuned"].agents] ==         ["coalition-coder-3b", "coalition-qwen3-4b"]
    team_eval.set_tuned(f" {QWEN3}=coalition-qwen3-4b-gentle ")
    assert [a.model for a in team_eval.profiles(rules, rules)["solo-tuned"].agents] ==         ["coalition-coder-3b", "coalition-qwen3-4b-gentle"]
    rows = [{"condition": c, "agent": "C", "task_id": "t", "seed": "0", "passed": "1"}
            for c in ("solo-tuned", "solo-base")]
    assert team_eval.comparisons(rows, {"C": QWEN3})[0]["comparison"].startswith("solo-tuned coalition-qwen3-4b-gentle")
