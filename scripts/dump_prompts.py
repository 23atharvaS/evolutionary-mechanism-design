"""Write the round-1 and round-3 prompts of every named-vs-paid cell to results/named_vs_paid/prompts.txt.

No model is needed: a stand-in picks a random allowed reply. Every number a
prompt states about points (table cell, formula term, rule amount, history
amount, total so far) is checked against what settle pays, on every seed and
round of each config. Cells with the same prompts as an earlier cell are
listed once. A summary of "+0"/"-0", rounded numbers and unchecked lines is
printed and added at the end of the file.

    python scripts/dump_prompts.py
"""

import argparse
import asyncio
import json
import random
import re
from collections import Counter
from pathlib import Path

from evomech.experiment import build_agents, episode_grid, load_config
from evomech.games import make_game
from evomech.llm import Reply
from evomech.mechanism import resolve
from evomech.prompts import build_messages
from evomech.simulation import run_episode

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ["nvp_ipd_rules", "nvp_ipd_compiled", "nvp_pgg_rules", "nvp_pgg_compiled", "nvp_controls_ipd",
           "nvp_controls_pgg", "nvp_evolved_ipd", "nvp_evolved_pgg", "number_one"]
# evolved strengths are raw floats shown with 2 decimals
LOOSE = {"nvp_evolved_ipd", "nvp_evolved_pgg"}
# pays amounts like -0.00333 per round, shown as "-0", and totals like 20.39667
LOOSE_HISTORY = {("nvp_pgg_rules", "placebo_contract")}
N = r"(-?\d+(?:\.\d+)?)"
A = r"(A[01])"


class Stand:
    def __init__(self):
        self.sent = []

    async def chat(self, model, messages, schema, temperature, seed, max_tokens):
        self.sent.append(messages)
        field = schema["required"][-1]
        return Reply(json.dumps({field: random.Random(seed).choice(schema["properties"][field]["enum"])}), 0.0, True)


def ipd_points(g, amounts, me, them):
    b, p, f, k = amounts
    x, y = g.level(me), g.level(them)
    mine, theirs = g.payoffs([me, them])
    return (mine + b * x - p * (1 - x) - f * x + k * (x - y),
            theirs + b * y - p * (1 - y) - f * y + k * (y - x))


def pgg_formula(g, amounts, n):
    b, p, f, k = amounts
    e = g.endowment
    return e - p, g.mpcr - 1 + (b + p - f + k) / e, g.mpcr - k / (e * (n - 1))


def close(a, b):
    return abs(a - b) < 1e-9


def check_paid(obs, amounts):
    """The exact values used below are what settle paid in the episode."""
    g, n = obs.game, obs.n_agents
    b, p, f, k = amounts
    for h in obs.history:
        if g.name == "ipd":
            x, y = g.level(h["action"]), g.level(h["co_actions"][0])
            assert close(h["payoff"], ipd_points(g, amounts, h["action"], h["co_actions"][0])[0])
        else:
            e, c, o = g.endowment, h["action"], sum(h["co_actions"])
            cc, a, bb = pgg_formula(g, amounts, n)
            assert close(h["payoff"], cc + a * c + bb * o)
            x, y = c / e, o / (e * (n - 1))
        assert close(h["bonus"], b * x) and close(h["penalty"], p * (1 - x) + f * x)
        assert close(h["contract"], k * (x - y))


def stated(text, obs, labels, presentation):
    """Every number the prompt states about points as (what, shown, exact), the lines left unchecked, and the
    history lines whose shown parts do not add up to the shown total."""
    g, m, n = obs.game, obs.mechanism, obs.n_agents
    assert not m.uses_reputation and m.reputation_strength == 0
    u, ipd = g.unit(), g.name == "ipd"
    amounts = (m.cooperation_bonus * u, m.defection_penalty * u, m.cooperation_fine * u, m.contract_strength * u)
    b, p, f, k = amounts if ipd else [x / g.endowment for x in amounts]
    net = presentation != "rules"
    inv = {v: a for a, v in labels.items()}
    hist = {h["round"]: h for h in obs.history}
    out, unchecked, gaps, rules = [], [], [], 0
    check_paid(obs, amounts)
    for line in text.splitlines():
        if r := re.fullmatch(rf"- You choose {A} and the other player chooses {A}: you get {N}, they get {N}\.", line):
            me, them = inv[r[1]], inv[r[2]]
            want = ipd_points(g, amounts, me, them) if net else g.payoffs([me, them])
            out += [("table", float(r[3]), want[0]), ("table", float(r[4]), want[1])]
        elif r := re.fullmatch(rf"Your points each round are: {N} ([+-]) {N} x your contribution ([+-]) {N} x "
                               r"\(total contribution of the other players\)\.", line):
            c, a, bb = pgg_formula(g, amounts, n)
            out += [("formula C", float(r[1]), c), ("formula a", float(r[2] + r[3]), a),
                    ("formula b", float(r[4] + r[5]), bb)]
        elif r := re.fullmatch(rf"The pool is multiplied by {N} and split equally among all (\d+) players\. "
                               r"Tokens you keep are worth 1 point each\.", line):
            out.append(("pool multiplier", float(r[1]), g.mpcr * n))
        elif r := re.fullmatch(rf"So your points from the game each round are: \({N} - your contribution\) \+ {N} x "
                               r"\(total contribution of all players\)\.", line):
            out += [("endowment", float(r[1]), g.endowment), ("mpcr", float(r[2]), g.mpcr)]
        elif r := re.fullmatch(rf"Whenever you choose {A}, you receive a bonus of {N} points\.", line):
            assert inv[r[1]] == "C"
            out.append(("bonus", float(r[2]), b))
            rules += 1
        elif r := re.fullmatch(rf"Whenever you choose {A}, you pay a fine of {N} points\.", line):
            out.append(("fine", float(r[2]), p) if inv[r[1]] == "D" else ("reversed fine", float(r[2]), f))
            rules += 1
        elif r := re.fullmatch(rf"A contract is in place: a player who chooses {A} receives an extra {N} points, "
                               rf"paid by the other player\. If both choose {A}, the two payments cancel out\.", line):
            assert inv[r[1]] == inv[r[3]] == "C"
            out.append(("contract", float(r[2]), k))
            rules += 1
        elif r := re.fullmatch(rf"You receive a bonus of {N} points for every token you contribute\.", line):
            out.append(("bonus", float(r[1]), b))
            rules += 1
        elif r := re.fullmatch(rf"You pay a fine of {N} points for every token you (keep|contribute)\.", line):
            out.append(("fine", float(r[1]), p) if r[2] == "keep" else ("reversed fine", float(r[1]), f))
            rules += 1
        elif r := re.fullmatch(rf"A contract is in place: for every token a player contributes, that player receives "
                               rf"an extra {N} points, paid in equal shares by the other (\d+) players\.", line):
            assert int(r[2]) == n - 1
            out.append(("contract", float(r[1]), k))
            rules += 1
        elif r := re.fullmatch(rf"You have already played (\d+) round\(s\)\. Your total points so far: {N}\.", line):
            assert int(r[1]) == obs.round - 1
            out.append(("total so far", float(r[2]), obs.total_payoff))
        elif r := re.fullmatch(rf"- Round (\d+): (.*)\. Points: (.*); total {N}\.", line):
            h = hist[int(r[1])]
            if ipd:
                did = f"you chose {labels[h['action']]}, the other player chose {labels[h['co_actions'][0]]}"
            else:
                did = f"you contributed {h['action']}, all players together contributed {h['action'] + sum(h['co_actions'])}"
            assert r[2] == did
            parts = [x.rsplit(" ", 1) for x in r[3].split(", ")]
            want = {"game": h["payoff"]} if net else {"game": h["base"], "bonus": h["bonus"], "fine": -h["penalty"],
                                                      "contract": h["contract"]}
            names = ["game"] if net else ["game"] + ["bonus"] * (b > 0) + ["fine"] * (p > 0 or f > 0) + ["contract"] * (k > 0)
            assert [name for name, _ in parts] == names, line
            out += [(f"history {name}", float(v), want[name]) for name, v in parts]
            out.append(("history total", float(r[4]), h["payoff"]))
            if abs(sum(float(v) for _, v in parts) - float(r[4])) > 1e-6:
                gaps.append(line)
        elif re.search(r"\d", re.sub(r"\bA[01]\b", "", line)):
            unchecked.append(line)
    if presentation == "compiled":
        assert not re.search(r"\b(bonus|fine|contract)\b", text, re.IGNORECASE) and "Additional rules" not in text
    assert rules == (0 if presentation == "compiled" else sum(x > 0 for x in amounts)), text
    assert ("These points already include the rule below." in text) == (presentation == "rules-net" and rules > 0)
    return out, unchecked, gaps


def render(messages):
    return "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in messages)


async def play(cfg, job):
    stand = Stand()
    game = make_game(job["game"], **job["game_params"])
    agents = build_agents(job["population_spec"], job["seed"], stand, cfg.get("llm", {}))
    seen = []
    for agent in agents:
        def record(obs, agent=agent, act=agent.act):
            seen.append((agent, obs))
            return act(obs)
        agent.act = record
    await run_episode(game, resolve(job["mechanism_spec"]), agents, rounds=cfg.get("rounds", 15),
                      continuation=cfg.get("continuation", 0.8), seed=job["seed"],
                      history_window=cfg.get("history_window", 3))
    prompts = []
    for agent, obs in seen:
        labels = agent.labels if game.name == "ipd" else {}
        messages = build_messages(obs, labels, agent.reasoning, agent.presentation)
        assert messages in stand.sent
        prompts.append((agent, obs, labels, messages))
    return prompts


def main(args):
    blocks, shown_once = [], {}
    zeros, rounded, unchecked, bonus_shown, gaps = Counter(), {}, Counter(), Counter(), {}
    n_prompts = n_numbers = 0
    for name in CONFIGS:
        cfg = load_config(ROOT / "configs" / f"{name}.yaml")
        for job in episode_grid(cfg):
            cell = f"{name} | {job['game']} | {job['mechanism']} | {job['population']}"
            hist_loose = name in LOOSE or (name, job["mechanism"]) in LOOSE_HISTORY
            prompts = asyncio.run(play(cfg, job))
            for agent, obs, labels, messages in prompts:
                text = messages[1]["content"]
                numbers, lines, sums = stated(text, obs, labels, agent.presentation)
                gaps.setdefault((name, job["mechanism"], job["population"]), []).extend(sums)
                for what, shown, exact in numbers:
                    hist = what.startswith("history") or what == "total so far"
                    tol = 0.005 if name in LOOSE or (hist and hist_loose) else 1e-6
                    assert abs(shown - exact) <= tol + 1e-9, f"{cell} seed {job['seed']}: {what} shown {shown}, paid {exact}"
                    if abs(shown - exact) > 1e-6:
                        rounded.setdefault((name, job["mechanism"], what), []).append((shown, exact))
                    if name == "number_one" and what == "bonus":
                        bonus_shown[(job["mechanism"], shown)] += 1
                    if name == "number_one" and what == "table":
                        assert shown not in (1, 1.5)
                for word, token in re.findall(r"(\w+) ([+-] ?0)(?![\d.])", text):
                    zeros[(name, job["mechanism"], f"{word} {token}")] += 1
                unchecked.update(re.sub(r"\d+", "#", line) for line in lines)
                n_prompts += 1
                n_numbers += len(numbers)
            if job["seed"] != cfg["seeds"][0]:
                continue
            body = []
            for coop in ("A0", "A1"):
                agent = next(a for a, *_ in prompts if a.labels["C"] == coop)
                for agent_, obs, labels, messages in prompts:
                    if agent_ is agent and obs.round in (1, 3):
                        half = f"C = {coop}" if labels else f"label half {coop}, no labels in the PGG"
                        body.append(f"----- round {obs.round}, player {obs.agent_id + 1} ({half}) -----\n" + render(messages))
            body = "\n\n".join(body)
            head = f"{'=' * 20} {cell} | seed {job['seed']} {'=' * 20}"
            if body in shown_once:
                blocks.append(f"{head}\nsame prompts as: {shown_once[body]}")
            else:
                shown_once[body] = cell
                blocks.append(f"{head}\n{body}")

    summary = [f"Checked {n_numbers} stated numbers in {n_prompts} prompts, every seed and round of {len(CONFIGS)} configs.",
               "", "Tokens +0 / -0 (config, rule, text: prompts):"]
    summary += [f"  {c} {m}: '{t}' x {k}" for (c, m, t), k in sorted(zeros.items())] or ["  none"]
    summary += ["", "Shown numbers that differ from the paid value by more than 1e-6 (rounded to 2 decimals):"]
    for (c, m, what), pairs in sorted(rounded.items()):
        worst = max(pairs, key=lambda s: abs(s[0] - s[1]))
        summary.append(f"  {c} {m} {what}: {len(pairs)} times, largest gap shown {worst[0]:g} vs paid {worst[1]:.6g}")
    if not rounded:
        summary.append("  none")
    summary += ["", "History lines whose shown parts do not add up to the shown total (config, rule, population):"]
    summary += [f"  {c} {m} {pop}: {len(lines)} lines, e.g. '{lines[0]}'"
                for (c, m, pop), lines in sorted(gaps.items()) if lines] or ["  none"]
    summary += ["", "number_one bonus shown (rule: amount x prompts):"]
    summary += [f"  {m}: {s:g} x {k}" for (m, s), k in sorted(bonus_shown.items())]
    summary += ["", "Lines with digits that state no points (digits as #):"]
    summary += [f"  {line}" for line in sorted(unchecked)]
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n\n".join(blocks) + "\n\n\n" + "=" * 20 + " summary " + "=" * 20 + "\n" + "\n".join(summary) + "\n",
                    encoding="utf-8")
    print("\n".join(summary))
    print(f"saved {path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "results" / "named_vs_paid" / "prompts.txt"))
    main(p.parse_args())
