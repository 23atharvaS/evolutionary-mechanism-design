import asyncio
import random
from dataclasses import dataclass, field

from .agents import CoPlayer, Observation
from .mechanism import INITIAL_REPUTATION, settle, update_reputation


@dataclass
class Episode:
    game: object
    mechanism: object
    seed: int
    rounds: int
    continuation: float
    agents: list
    rows: list = field(default_factory=list)

    def agent_rows(self, agent_id):
        return [r for r in self.rows if r["agent_id"] == agent_id]


def visible_co_player(j, mechanism, reputation, actions_so_far, window):
    v = mechanism.information_visibility
    if v == 0:
        return CoPlayer()
    recent = list(actions_so_far[j][-window:]) if v >= 2 else None
    return CoPlayer(agent_id=j, reputation=reputation[j], recent_actions=recent)


async def run_episode(game, mechanism, agents, rounds=15, continuation=0.8, seed=0, history_window=3,
                      on_round=None):
    """Play one episode. The LLM (or script) only picks actions; everything else happens here.

    `on_round(t, groups, rows)` is called after every round, e.g. to print a live view.
    """
    if history_window < 1:
        raise ValueError("history_window must be at least 1")
    rng = random.Random(seed)
    ids = list(range(len(agents)))
    reputation = {i: INITIAL_REPUTATION for i in ids}
    history = {i: [] for i in ids}
    played = {i: [] for i in ids}
    totals = {i: 0.0 for i in ids}
    episode = Episode(game, mechanism, seed, rounds, continuation, agents)

    for t in range(1, rounds + 1):
        groups = game.groups(ids, rng)
        group_of = {i: g for g in groups for i in g}

        observations = []
        for i in ids:
            co = [visible_co_player(j, mechanism, reputation, played, history_window)
                  for j in group_of[i] if j != i]
            observations.append(Observation(
                agent_id=i, round=t, game=game, mechanism=mechanism, n_agents=len(ids),
                continuation=continuation, history_window=history_window, history=list(history[i]),
                total_payoff=totals[i], reputation=reputation[i], co_players=co,
            ))
        choices = await asyncio.gather(*(agents[i].act(observations[i]) for i in ids))

        actions = {i: choices[i].action for i in ids}
        levels = {i: game.level(actions[i]) for i in ids}
        base = {}
        for g in groups:
            base.update(zip(g, game.payoffs([actions[i] for i in g])))
        reputation = update_reputation(reputation, levels, mechanism.reputation_decay)
        transfers = settle(mechanism, game, groups, levels, reputation)

        for i in ids:
            tr = transfers[i]
            payoff = base[i] + tr.total
            totals[i] += payoff
            entry = {
                "round": t,
                "action": actions[i],
                "co_ids": [j for j in group_of[i] if j != i],
                "co_actions": [actions[j] for j in group_of[i] if j != i],
                "level": levels[i],
                "base": base[i],
                "bonus": tr.bonus,
                "penalty": tr.penalty,
                "contract": tr.contract,
                "reputation_payment": tr.reputation,
                "payoff": payoff,
                "reputation": reputation[i],
            }
            history[i].append(entry)
            played[i].append(actions[i])
            episode.rows.append({"agent_id": i, "agent": agents[i].name, "role": agents[i].role,
                                 **entry, **choices[i].info})
        latest = {i: history[i][-1] for i in ids}
        for i in ids:
            co = [latest[j]["payoff"] for j in latest[i]["co_ids"]]
            latest[i]["co_payoffs"] = episode.rows[i - len(ids)]["co_payoffs"] = co
        if on_round:
            on_round(t, groups, episode.rows[-len(ids):])
    return episode
