"""One team session: interface -> propose -> execute -> cooperate -> execute -> settle."""

import asyncio
import json
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .agents import drop_system, interface_messages, parse_signature_reply, propose_messages, revise_messages
from .execution import find_signature, hardcoded, run_matrix, split_reply
from .profile import rule_lines
from .theory import (adoptions, beta_prior, characteristic, coalitions, consensus, core, hedge_update, medoid,
                     payoffs, pick_team_answer, scores, shapley, support)
from .theory import test_labels as label_tests

MAX_FAILING = 5
FALLBACK = ("def solution(*args):", "solution")


@dataclass
class Outcome:
    task: str
    signature: str
    name: str
    agents: list
    models: list
    rounds: list = field(default_factory=list)
    tests: list = field(default_factory=list)
    owners: list = field(default_factory=list)
    E: np.ndarray = None
    w: np.ndarray = None
    s: np.ndarray = None
    useful: list = None
    invalid: list = None
    v: dict = None
    phi: np.ndarray = None
    core: tuple = (True, 0.0, None)
    adoptions: list = field(default_factory=list)
    audits: list = field(default_factory=list)
    payoffs: list = field(default_factory=list)
    cost: float = 0.0
    team_answer: dict = None
    reputation_before: dict = None
    reputation_after: dict = None
    replies: list = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    fallback: bool = False

    @property
    def v_n(self):
        return self.v[frozenset(range(len(self.agents)))]

    def coalition_name(self, S):
        return "+".join(sorted(self.agents[i] for i in S))

    @property
    def core_note(self):
        if self.fallback:
            return "Nothing could be executed, so the team answer is the answer most like the others."
        stable, _, S = self.core
        if stable:
            return "Stable: no group of members would do better on its own (Shapley share is in the core)."
        value, share = self.v[S], sum(self.phi[i] for i in S)
        names = ", ".join(sorted(self.agents[i] for i in S))
        if len(S) == 1:
            note = f"Not in the core: {names} alone would deliver {value:.2f} but gets a Shapley share of {share:.2f}"
        else:
            note = (f"Not in the core: {names} together would deliver {value:.2f} "
                    f"but get Shapley shares adding up to {share:.2f}")
        # substitutes: members outside S who reach as much on their own
        subs = sorted(self.agents[j] for j in range(len(self.agents))
                      if j not in S and self.v[frozenset({j})] >= value - 1e-9)
        if not subs:
            return note + "."
        return (note + f", because {', '.join(subs)} also solved it on their own (substitutes). "
                "Shapley splits the credit for the shared answer instead.")

    def to_dict(self):
        names = self.agents
        stable, excess, coalition = self.core
        return {
            "task": self.task, "signature": self.signature, "name": self.name, "agents": names, "models": self.models,
            "rounds": [{**r, "E": np.asarray(r["E"]).tolist(), "s": np.asarray(r["s"]).tolist()} for r in self.rounds],
            "tests": self.tests, "owners": [names[o] for o in self.owners],
            "E": np.asarray(self.E).tolist(), "w": np.asarray(self.w).tolist(), "s": np.asarray(self.s).tolist(),
            "useful": list(self.useful), "invalid": list(self.invalid),
            "v": {self.coalition_name(S) or "none": v for S, v in self.v.items()},
            "phi": np.asarray(self.phi).tolist(),
            "core": {"stable": bool(stable), "max_excess": float(excess),
                     "coalition": None if coalition is None else self.coalition_name(coalition)},
            "core_note": self.core_note,
            "adoptions": [[names[i], names[j]] for i, j in self.adoptions],
            "audits": self.audits, "payoffs": self.payoffs, "cost": self.cost, "team_answer": self.team_answer,
            "reputation_before": self.reputation_before, "reputation_after": self.reputation_after,
            "replies": self.replies, "timings": self.timings, "fallback": self.fallback,
        }


def load_reputation(path):
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_reputation(path, rep):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # write then rename, so a run cut short never leaves half a file behind
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def rescale(rep):
    """Largest reputation becomes 1, over every stored agent, so the ones that sat out keep their ratio."""
    top = max(rep.values())
    return {n: r / top for n, r in rep.items()}


def starting_reputation(reputation, profile):
    return {a.name: reputation.get(a.name, beta_prior(profile.priors.get(a.model, 0.5))) for a in profile.agents}


def update_reputation(reputation, outcome, profile):
    before = [outcome.reputation_before[n] for n in outcome.agents]
    after = hedge_update(before, outcome.phi, outcome.v_n, profile.reputation_decay)
    return rescale({**reputation, **{n: float(r) for n, r in zip(outcome.agents, after)}})


def call_seed(agent, seed, rnd):
    return (agent.seed * 1000 + seed) * 10 + rnd


def add_tests(tests, owners, new, owner):
    for t in new:
        if t not in tests:
            tests.append(t)
            owners.append(owner)


def standing(E, programs, owners, rep, profile, n):
    """Consensus, labels and Shapley values for the current programs and tests."""
    keep = [i for i, p in enumerate(programs) if p is not None]
    prior = [rep[o] ** profile.reputation_strength for o in owners]
    Ek = E[keep]
    q, w = consensus(Ek, prior)
    s = np.zeros(n)
    s[keep] = scores(Ek, w)
    a = support(Ek, q)
    useful, invalid = [0] * n, [0] * n
    v = {S: 0.0 for S in coalitions(n)}
    phi = np.zeros(n)
    if keep and owners:
        # agents without a program would fail every valid test and make it look useful
        _, use, bad = label_tests(Ek, a)
        for t, o in enumerate(owners):
            useful[o] += int(use[t])
            invalid[o] += int(bad[t])
        v = characteristic(Ek, w, keep, owners, n)
        phi = shapley(v, n)
    return {"keep": keep, "q": q, "w": w, "s": s, "a": a, "useful": useful, "invalid": invalid, "v": v, "phi": phi}


def ledgers(st, profile, n):
    rows, _ = payoffs(st["phi"], st["useful"], st["invalid"], [0] * n, [], profile.bonus, profile.fine,
                      profile.contract)
    return [r["total"] for r in rows]


async def interface(task, profile, client, on_event):
    found = find_signature(task)
    if found:
        return found
    first = profile.agents[0]
    messages = interface_messages(task)
    if profile.system_in_model:
        messages = drop_system(messages)
    text = await client.chat(first.model, messages, 0.0, first.seed, 60,
                             on_token=lambda piece: on_event("token", agent=first.name, round=0, piece=piece))
    return parse_signature_reply(text) or FALLBACK


async def ask_all(profile, client, on_event, rnd, seed, all_messages):
    async def ask(agent, messages):
        if profile.system_in_model:
            messages = drop_system(messages)
        return await client.chat(agent.model, messages, profile.temperature, call_seed(agent, seed, rnd),
                                 profile.max_tokens,
                                 on_token=lambda piece: on_event("token", agent=agent.name, round=rnd, piece=piece))

    return await asyncio.gather(*(ask(a, m) for a, m in zip(profile.agents, all_messages)))


async def play(task, profile, client, reputation, on_event=None, seed=0):
    on_event = on_event or (lambda kind, **data: None)
    agents = profile.agents
    n = len(agents)
    names = [a.name for a in agents]
    rep_by_name = starting_reputation(reputation, profile)
    rep = [rep_by_name[a] for a in names]
    clock = time.perf_counter()

    on_event("phase", name="interface")
    signature, name = await interface(task, profile, client, on_event)
    out = Outcome(task, signature, name, names, [a.model for a in agents], reputation_before=rep_by_name)
    out.timings["interface"] = time.perf_counter() - clock

    programs, tests, owners, first = [None] * n, [], [], None
    st = None
    for rnd in range(1, profile.rounds + 1):
        clock = time.perf_counter()
        if rnd == 1:
            on_event("phase", name="propose")
            messages = [propose_messages(a.name, task, signature, name, rule_lines(profile, a.name, rep[i]),
                                         profile.max_tests) for i, a in enumerate(agents)]
        else:
            on_event("phase", name=f"cooperate {rnd}")
            messages = revise_round(task, profile, signature, name, programs, tests, notes, st, rep)
        replies = await ask_all(profile, client, on_event, rnd, seed, messages)
        out.replies.append(list(replies))
        for i, text in enumerate(replies):
            # thinking models put their reasoning before </think>, the answer comes after it
            program, found = split_reply(text.split("</think>")[-1], name, None)
            # tests already in the pool must not use up the slots of real new ones
            new = [t for t in found if t not in tests][:profile.max_tests if rnd == 1 else 3]
            programs[i] = program or programs[i]
            add_tests(tests, owners, new, i)
            on_event("agent_done", agent=names[i], round=rnd, program=programs[i], tests=new)
        if rnd == 1:
            first = list(programs)
        out.timings[f"round {rnd}"] = time.perf_counter() - clock

        clock = time.perf_counter()
        on_event("phase", name=f"execute {rnd}")
        E, notes = await asyncio.to_thread(run_matrix, programs, tests)
        st = standing(E, programs, owners, rep, profile, n)
        out.rounds.append({"programs": list(programs), "tests": list(tests), "owners": [names[o] for o in owners],
                           "E": E, "s": st["s"]})
        on_event("matrix", round=rnd, E=E, tests=list(tests), owners=[names[o] for o in owners],
                 programs=list(programs), s=st["s"], w=st["w"], a=st["a"])
        out.timings[f"execute {rnd}"] = time.perf_counter() - clock

    on_event("phase", name="settle")
    settle(out, profile, programs, first, tests, owners, E, st, rep, seed)
    out.reputation_after = update_reputation(reputation, out, profile)
    on_event("settle", outcome=out)
    return out


def revise_round(task, profile, signature, name, programs, tests, notes, st, rep):
    agents = profile.agents
    n = len(agents)
    points = ledgers(st, profile, n)
    everyone = {a.name: (points[i], rep[i]) for i, a in enumerate(agents)}
    best = pick_team_answer(st["s"][st["keep"]], [rep[i] for i in st["keep"]]) if st["keep"] else None
    best = None if best is None else st["keep"][best]
    valid = st["a"] >= 0.5
    messages = []
    for i, a in enumerate(agents):
        base = rule_lines(profile, a.name, rep[i])
        full = rule_lines(profile, a.name, rep[i], ledger=points[i], everyone=everyone)
        failing = []
        if programs[i] is not None:
            failing = [(tests[t], notes[(i, t)]) for t in range(len(tests)) if valid[t] and (i, t) in notes]
        shared = (agents[best].name, programs[best]) if best is not None and best != i else None
        messages.append(revise_messages(a.name, task, signature, name, base, programs[i], failing[:MAX_FAILING],
                                        shared, full[len(base):]))
    return messages


def settle(out, profile, programs, first, tests, owners, E, st, rep, seed):
    n = len(out.agents)
    out.tests, out.owners, out.E, out.w, out.s = tests, owners, E, st["w"], st["s"]
    out.useful, out.invalid, out.v, out.phi = st["useful"], st["invalid"], st["v"], st["phi"]
    if not st["keep"] or not tests:
        # nothing could be executed, so the answer most like the others wins
        out.fallback = True
        last = out.replies[-1]
        pick = medoid(last, rep)
        out.team_answer = {"agent": out.agents[pick], "code": programs[pick] or last[pick], "s": 0.0}
        out.audits = [{"checked": False, "caught": False} for _ in range(n)]
        out.payoffs, out.cost = payoffs(out.phi, out.useful, out.invalid, [0] * n, [], profile.bonus,
                                        profile.fine, profile.contract)
        return
    out.core = core(out.v, out.phi, n)
    out.adoptions = adoptions(programs, first)
    # the seed is the same for every task of a CLI run, so the task picks the audit draws too
    rng = random.Random(f"{seed}:{out.task}")
    for i in range(n):
        checked = rng.random() < profile.audit
        caught = checked and programs[i] is not None and hardcoded(programs[i], tests, out.name)
        out.audits.append({"checked": checked, "caught": caught})
    caught = [int(a["caught"]) for a in out.audits]
    out.payoffs, out.cost = payoffs(out.phi, out.useful, out.invalid, caught, out.adoptions, profile.bonus,
                                    profile.fine, profile.contract)
    keep = st["keep"]
    pick = keep[pick_team_answer(out.s[keep], [rep[i] for i in keep])]
    out.team_answer = {"agent": out.agents[pick], "code": programs[pick], "s": float(out.s[pick])}
