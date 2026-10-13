"""Visual live demo in the browser.

Four copies of a local model play the Prisoner's Dilemma, first without rules
and then with one, and the page shows every round slowly: pairs, each model's
own short reason, its choice and the points. Decisions are real model calls.

    python scripts/visual_demo.py        then open http://localhost:8000
"""

import asyncio
import csv
import json
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx

from evomech.experiment import build_agents
from evomech.games import make_game
from evomech.llm import OllamaClient
from evomech.mechanism import BASELINES, Mechanism
from evomech.prompts import build_messages
from evomech.simulation import run_episode

PAGE = Path(__file__).with_name("visual_demo.html")
SEARCH = Path(__file__).resolve().parents[1] / "results" / "evolve_demo"
OLLAMA = "http://127.0.0.1:11434"
MODELS = {"llama3.2:3b", "qwen3:4b", "gemma3:4b"}
# demo only: a fine of 2 makes sharing strictly better (at the baseline strength of 1 it is a tie)
RULES = {**BASELINES, "penalty": Mechanism(defection_penalty=2.0)}


class KeepPrompt:
    """Wraps an agent and stores the text it was given, so the page can show it."""

    def __init__(self, agent):
        self.agent = agent
        self.name, self.role = agent.name, agent.role

    async def act(self, obs):
        choice = await self.agent.act(obs)
        system, user = build_messages(obs, self.agent.labels, self.agent.reasoning)
        choice.info["prompt"] = system["content"] + "\n\n" + user["content"]
        return choice


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            body = PAGE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif url.path == "/run":
            self.run_game(parse_qs(url.query))
        elif url.path == "/search":
            self.search_results()
        else:
            self.send_error(404)

    def event(self, data):
        self.wfile.write(f"data: {json.dumps(data)}\n\n".encode())
        self.wfile.flush()

    def search_results(self):
        # results of scripts/evolve_demo.py; the page only shows them
        try:
            with open(SEARCH / "check.csv", newline="") as f:
                rows = list(csv.DictReader(f))
            with open(SEARCH / "evaluated.csv", newline="") as f:
                tried = sum(1 for r in csv.DictReader(f) if r["source"] == "nsga2")
        except FileNotFoundError:
            self.send_error(404, "Run scripts/evolve_demo.py first")
            return
        body = json.dumps({"rows": rows, "tried": tried}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def run_game(self, q):
        mech = q.get("mechanism", ["none"])[0]
        model = q.get("model", ["llama3.2:3b"])[0]
        if mech not in RULES or model not in MODELS:
            self.send_error(400)
            return
        reasoning = q.get("reasoning", ["1"])[0] == "1"
        rounds = max(1, min(15, int(q.get("rounds", ["10"])[0])))
        seed = int(q.get("seed", ["0"])[0])

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        def on_round(t, groups, rows):
            self.event({"type": "round", "round": t, "groups": groups, "players": [{
                "id": r["agent_id"], "action": r["action"], "payoff": r["payoff"], "base": r["base"],
                "fine": r["penalty"], "bonus": r["bonus"], "contract": r["contract"],
                "coopLabel": r.get("coop_label"), "raw": r.get("raw", ""), "prompt": r.get("prompt", ""),
            } for r in rows]})

        async def play():
            # no cache: every decision is a fresh model call
            client = OllamaClient(host=OLLAMA)
            try:
                agents = build_agents([{"type": "llm", "model": model, "count": 4}], seed, client,
                                      {"temperature": 1.0, "reasoning": reasoning})
                agents = [KeepPrompt(a) for a in agents]
                await run_episode(make_game("ipd"), RULES[mech], agents, rounds=rounds, seed=seed,
                                  on_round=on_round)
            finally:
                await client.aclose()

        try:
            asyncio.run(play())
            self.event({"type": "done"})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # the page was closed or restarted mid-game
        except Exception as exc:
            self.event({"type": "error", "message": str(exc)})


def main():
    try:
        tags = httpx.get(f"{OLLAMA}/api/tags", timeout=5).json()
    except httpx.HTTPError:
        sys.exit("Ollama is not running. Start it first (see README).")
    installed = {m["name"] for m in tags.get("models", [])}
    if "llama3.2:3b" not in installed:
        sys.exit("Model llama3.2:3b is not installed. Run: ollama pull llama3.2:3b")

    server = ThreadingHTTPServer(("127.0.0.1", 8000), Handler)
    print("Visual demo at http://localhost:8000  (Ctrl+C to stop)")
    webbrowser.open("http://localhost:8000")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
