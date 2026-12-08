"""coalition: type a coding task and watch the team solve it under the game rules."""

import argparse
import asyncio
import json
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

from rich.console import Console, Group
from rich.live import Live
from rich.markup import escape
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from ..prompts import fmt
from .agents import OllamaStream
from .game import load_reputation, play, rescale, save_reputation
from .profile import load_profile, with_agents

CONFIGS = ("configs/team_models.yaml", "configs/team_tuned.yaml", "configs/team.yaml")
START = ("Ollama is not answering at {host}. Start it with:\n"
         "  powershell -ExecutionPolicy Bypass -File scripts/start_ollama.ps1")
MISSING = "model {model} is not pulled, run: ollama pull {model}"


def make_client(profile):
    return OllamaStream(profile.host, num_ctx=profile.num_ctx)


def default_config():
    return next((c for c in CONFIGS if Path(c).exists()), CONFIGS[-1])


class Screen:
    """The live view: the phase and the streaming text of every agent."""

    def __init__(self, console, profile):
        self.console = console
        self.phase = "starting"
        self.models = {a.name: a.model for a in profile.agents}
        self.text = {a.name: "" for a in profile.agents}
        self.tokens = dict.fromkeys(self.text, 0)
        self.round = dict.fromkeys(self.text, 0)

    def add(self, agent, round, piece):
        if round != self.round[agent]:
            self.round[agent], self.text[agent], self.tokens[agent] = round, "", 0
        self.text[agent] += piece
        self.tokens[agent] += 1

    def panel(self, name, height):
        lines = self.text[name].splitlines()[-(height - 2):]
        title = f"{name}  {self.models[name]}  round {self.round[name]}  {self.tokens[name]} tok"
        body = Text("\n".join(lines), no_wrap=True, overflow="ellipsis")
        return Panel(body, title=title, title_align="left", height=height)

    def __rich__(self):
        names = list(self.text)
        cols = len(names) if self.console.width >= 160 else min(2, len(names))
        rows = -(-len(names) // cols)
        height = max(6, (self.console.height - 2) // rows)
        grid = Table.grid(expand=True)
        for _ in range(cols):
            grid.add_column(ratio=1)
        panels = [self.panel(n, height) for n in names]
        for r in range(rows):
            grid.add_row(*panels[r * cols:(r + 1) * cols])
        return Group(Text(f"phase: {self.phase}", style="bold cyan"), grid)


def matrix_table(names, round, E, tests, owners, programs, s, w, a):
    table = Table(title=f"round {round}: who passes which test", title_justify="left")
    # only the test column may wrap, so on a narrow terminal it gives up width before the pass/fail marks do
    for col in ("#", "owner", "weight", "support"):
        table.add_column(col, no_wrap=True, min_width=len(col))
    table.add_column("test", max_width=60)
    for name in names:
        table.add_column(name, justify="center", min_width=4, no_wrap=True)
    for t, test in enumerate(tests):
        marks = ["-" if programs[p] is None else "[green]✓" if E[p, t] else "[red]✗" for p in range(len(names))]
        table.add_row(str(t + 1), owners[t], fmt(w[t]), fmt(a[t]), escape(test), *marks)
    table.add_row("", "", "", "", "[bold]score s", *[fmt(x) for x in s])
    return table


def settlement_table(out):
    table = Table(title="settlement (points)", title_justify="left")
    for col in ("agent", "model", "useful/invalid", "s", "phi", "bonus", "fines", "contract", "audit", "payoff",
                "reputation"):
        table.add_column(col, no_wrap=col in ("agent", "payoff"))
    for i, name in enumerate(out.agents):
        row = out.payoffs[i]
        audit = "caught" if out.audits[i]["caught"] else "checked" if out.audits[i]["checked"] else ""
        rep = f"{fmt(out.reputation_before[name])} -> {fmt(out.reputation_after[name])}"
        table.add_row(name, out.models[i], f"{out.useful[i]}/{out.invalid[i]}", fmt(out.s[i]), fmt(out.phi[i]),
                      fmt(row["bonus"]), fmt(-row["fine"] - row["audit"]), fmt(row["contract"]), audit,
                      f"[bold]{fmt(row['total'])}", rep)
    return table


def handler(console, screen, names):
    def on_event(kind, **d):
        if kind == "token":
            if screen:
                screen.add(**d)
        elif kind == "phase":
            if screen:
                screen.phase = d["name"]
            else:
                console.print(f"[bold cyan]== {d['name']}")
        elif kind == "agent_done" and not screen:
            what = "a program" if d["program"] else "no program"
            console.print(f"{d['agent']} round {d['round']}: {what}, {len(d['tests'])} new tests")
        elif kind == "matrix":
            console.print(matrix_table(names, **d))
    return on_event


def show_result(console, out, wall):
    console.print(settlement_table(out))
    console.print(out.core_note)
    answer = out.team_answer
    title = f"team answer by {answer['agent']}, score {fmt(answer['s'])}"
    console.print(Panel(Syntax(answer["code"], "python"), title=title, title_align="left"))
    console.print(f"signature {escape(out.signature)}   wall time {wall:.1f} s")


async def session(task, profile, client, args, console):
    rep = load_reputation(profile.reputation_file)
    names = [a.name for a in profile.agents]
    start = time.perf_counter()
    if args.plain:
        out = await play(task, profile, client, rep, handler(console, None, names), args.seed)
    else:
        screen = Screen(console, profile)
        with Live(screen, console=console, refresh_per_second=8, transient=True):
            out = await play(task, profile, client, rep, handler(console, screen, names), args.seed)
    wall = time.perf_counter() - start
    # saved before anything is printed, so a printing error cannot lose the run
    path = Path(args.save or f"results/team/sessions/{datetime.now():%Y%m%d-%H%M%S-%f}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    transcript = {"time": datetime.now().isoformat(timespec="seconds"), "seed": args.seed, "wall": wall,
                  "profile": asdict(profile), **out.to_dict()}
    path.write_text(json.dumps(transcript, indent=2), encoding="utf-8")
    if not args.no_update:
        # shortcut: reload so a session that ended meanwhile keeps its update; a lock file would close the last gap
        fresh = load_reputation(profile.reputation_file)
        fresh.update({n: out.reputation_after[n] for n in out.agents})
        save_reputation(profile.reputation_file, rescale(fresh))
    show_result(console, out, wall)
    console.print(f"transcript saved to {path}")
    return out


async def run(args, task, console):
    profile = load_profile(args.config)
    if args.agents:
        profile = with_agents(profile, args.agents.split(","))
    if args.rounds:
        profile = replace(profile, rounds=args.rounds)
    client = make_client(profile)
    try:
        version = await client.ping()
        if version is None:
            console.print(START.format(host=profile.host))
            return 1
        pulled = await client.models()
        missing = sorted({a.model for a in profile.agents if a.model not in pulled})
        if missing:
            for model in missing:
                console.print(MISSING.format(model=model))
            return 1
        team = ", ".join(f"{a.name} {a.model}" for a in profile.agents)
        console.print(f"Ollama {version}, config {args.config}, team {team}")
        if task:
            await session(task, profile, client, args, console)
            return 0
        while True:
            try:
                task = (await asyncio.to_thread(input, "task> ")).strip()
            except EOFError:
                break
            if task in ("", "exit", "quit"):
                break
            await session(task, profile, client, args, console)
        return 0
    finally:
        await client.aclose()


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="coalition", description="Local coding agents that cooperate under game rules.")
    parser.add_argument("prompt", nargs="*", help="the coding task (none: ask in a loop)")
    parser.add_argument("-f", "--file", help="read the task from a file")
    parser.add_argument("--config", default=None, help="team profile YAML")
    parser.add_argument("--rounds", type=int, help="1 propose round plus rounds-1 cooperate rounds")
    parser.add_argument("--agents", help="comma list of agents to play, e.g. A,C")
    parser.add_argument("--plain", action="store_true", help="print events line by line, no live view")
    parser.add_argument("--save", help="transcript JSON path (default results/team/sessions/<time>.json)")
    parser.add_argument("--no-update", action="store_true", help="do not change reputations")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    args.config = args.config or default_config()
    task = Path(args.file).read_text(encoding="utf-8") if args.file else " ".join(args.prompt)
    return asyncio.run(run(args, task.strip(), Console()))
