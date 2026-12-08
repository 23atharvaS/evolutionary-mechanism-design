import json
from dataclasses import replace

from evomech.team import cli
from evomech.team.profile import QWEN3, Profile, save_profile
from test_team_game import ROUND1, ROUND2, FakeClient


def config(tmp_path, **changes):
    path = tmp_path / "team.yaml"
    save_profile(replace(Profile(reputation_file=str(tmp_path / "rep.json")), **changes), path)
    return str(path)


def test_plain_run_prints_answer_and_saves(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "make_client", lambda profile: FakeClient([ROUND1, ROUND2]))
    out = tmp_path / "s" / "t.json"
    code = cli.main(["--plain", "--no-update", "--save", str(out), "--config", config(tmp_path), "Add two numbers."])
    printed = capsys.readouterr().out
    assert code == 0
    assert "team answer by" in printed and "def add" in printed
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["signature"] == "def add(a: int, b: int) -> int:" and data["team_answer"]["agent"] in "ABC"
    assert data["core_note"] in " ".join(printed.split())  # rich wraps long lines
    assert not (tmp_path / "rep.json").exists()


def test_live_run_updates_reputation(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "make_client", lambda profile: FakeClient([ROUND1, ROUND2]))
    code = cli.main(["--save", str(tmp_path / "t.json"), "--config", config(tmp_path), "Add two numbers."])
    assert code == 0 and "team answer by" in capsys.readouterr().out
    rep = json.loads((tmp_path / "rep.json").read_text(encoding="utf-8"))
    assert set(rep) == set("ABCD") and max(rep.values()) == 1.0


def test_ollama_down_exits_1(tmp_path, monkeypatch, capsys):
    class Down(FakeClient):
        async def ping(self):
            return None

    monkeypatch.setattr(cli, "make_client", lambda profile: Down([]))
    assert cli.main(["--plain", "--config", config(tmp_path), "x"]) == 1
    assert "start_ollama.ps1" in capsys.readouterr().out


def test_screen_grid_follows_width():
    for width, panels_per_row in ((200, 4), (100, 2)):
        console = cli.Console(width=width, height=30, record=True)
        screen = cli.Screen(console, Profile())
        for i in range(40):
            screen.add("C", 1, f"line {i}\n")
        console.print(screen)
        text = console.export_text()
        assert f"C  {QWEN3}  round 1  40 tok" in text and "line 39" in text and "line 0\n" not in text
        assert text.splitlines()[1].count(" tok") == panels_per_row


def test_missing_model_exits_1(tmp_path, monkeypatch, capsys):
    class Missing(FakeClient):
        async def models(self):
            return {"qwen2.5-coder:3b"}

    monkeypatch.setattr(cli, "make_client", lambda profile: Missing([]))
    assert cli.main(["--plain", "--config", config(tmp_path), "x"]) == 1
    assert f"model {QWEN3} is not pulled, run: ollama pull {QWEN3}" in capsys.readouterr().out


def test_matrix_table_shows_marks_and_brackets_at_80_columns():
    import numpy as np
    tests = ["assert f('[/i]') == 1", "assert f(['x[i]', 'b']) == 'x[i]'"]
    console = cli.Console(width=80, record=True)
    console.print(cli.matrix_table(list("ABCD"), 1, np.array([[1, 0]] * 4), tests, ["A", "B"], ["p"] * 4,
                                   [0.5] * 4, [0.5, 0.5], [1.0, 0.0]))
    text = console.export_text()
    assert "[/i]" in text and "x[i]" in text
    assert text.count("✓") == 4 and text.count("✗") == 4
