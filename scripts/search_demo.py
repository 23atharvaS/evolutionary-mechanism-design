"""Visual demo of the rule search, in the same style as visual_demo.py.

The page first replays the saved NSGA-II run on the Prisoner's Dilemma
(results/evolve_ipd), generation by generation: which rule sets were tried and
which were kept. Then the program picks a rule from the final set by itself,
and four copies of a local model play it live, first without rules and then
with the picked rule, like in visual_demo.py. The formulas are listed under it.

    python scripts/search_demo.py        then open http://localhost:8001
"""

import json
import sys
import webbrowser
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
import pandas as pd

from analyze_search import convergence, designer_cost, objectives
from evomech import nsga2
from evomech.mechanism import BOUNDS, GENES, Mechanism
from visual_demo import MODELS, OLLAMA, Handler

PAGE = Path(__file__).with_name("search_demo.html")
RES = Path(__file__).resolve().parents[1] / "results" / "evolve_ipd"
POP = 32


def rule(r):
    return {"genes": [float(r[g]) for g in GENES], "coop": r.cooperation, "fair": r.fairness,
            "gain": r.exploitability, "rules": int(r.rules), "cost": float(designer_cost(r))}


def replay():
    """Rebuild every generation of the saved run: what was tried, what was kept."""
    ev = pd.read_csv(RES / "evaluated.csv")
    gen = ev.source.str[3:].astype(int).to_numpy()
    objs = [tuple(o) for o in objectives(ev)]
    hv = convergence(ev)
    pop, out = [], []
    for g in range(gen.max() + 1):
        new = [i for i in range(len(ev)) if gen[i] == g]
        cand = pop + new
        pop = [cand[k] for k in nsga2.select_survivors([objs[i] for i in cand], POP)]
        front = [pop[k] for k in nsga2.non_dominated_sort([objs[i] for i in pop])[0]]
        out.append({"gen": g, "tried": new, "kept": pop, "front": front, "hv": hv[g]})
    final = {tuple(ev.loc[i, list(GENES)]) for i in out[-1]["front"]}
    saved = {tuple(r) for r in pd.read_csv(RES / "front.csv")[list(GENES)].itertuples(index=False)}
    assert final == saved, "replay does not match the saved front"
    return {"rules": [rule(r) for _, r in ev.iterrows()], "generations": out}


def final_set():
    s = pd.read_csv(RES / "summary.csv")
    rows = [dict(rule(r), source="hand-picked" if r.source != "evolved" else "evolved") for _, r in s.iterrows()]
    evolved = [r for r in rows if r["source"] == "evolved"]
    # the program's pick: the most cooperative evolved rule that costs the designer nothing
    pick = max((r for r in evolved if r["cost"] <= 0), key=lambda r: r["coop"])
    return {"rows": rows, "pick": rows.index(pick)}


class SearchHandler(Handler):
    def send_json(self, data):
        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            body = PAGE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif url.path == "/search":
            self.send_json(SEARCH)
        elif url.path == "/final":
            self.send_json(FINAL)
        elif url.path == "/play":
            self.play(parse_qs(url.query))
        else:
            self.send_error(404)

    def play(self, q):
        model = q.get("model", ["llama3.2:3b"])[0]
        try:
            genes = [float(v) for v in q["genes"][0].split(",")]
            if len(genes) != len(GENES) or model not in MODELS:
                raise ValueError
            for g, v in zip(GENES, genes):
                lo, hi = BOUNDS[g]
                if not lo <= v <= hi:
                    raise ValueError
        except (KeyError, ValueError):
            self.send_error(400)
            return
        rounds = max(1, min(15, int(q.get("rounds", ["10"])[0])))
        self.stream(Mechanism.from_vector(genes), model, True, rounds, int(q.get("seed", ["0"])[0]))


def main():
    global SEARCH, FINAL
    try:
        httpx.get(f"{OLLAMA}/api/tags", timeout=5)
    except httpx.HTTPError:
        sys.exit("Ollama is not running. Start it first (see README).")
    print("Rebuilding the saved search run...")
    SEARCH, FINAL = replay(), final_set()
    server = ThreadingHTTPServer(("127.0.0.1", 8001), SearchHandler)
    print("Search demo at http://localhost:8001  (Ctrl+C to stop)")
    webbrowser.open("http://localhost:8001")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
