"""Episode-level measurements.

Round averages are weighted by continuation**(t-1): agents are told the game
continues with probability delta, so a fixed-length run is scored as the
discounted game it stands in for (CoopEval, Appendix C).
"""

import numpy as np


def round_weights(rounds, continuation):
    w = np.array([continuation ** t for t in range(rounds)])
    return w / w.sum()


def gini(values):
    x = np.asarray(values, dtype=float)
    if x.min() < 0:
        # fines can push a payoff below zero; Gini is only defined for x >= 0
        x = x - x.min()
    if x.sum() == 0:
        return 0.0
    diffs = np.abs(x[:, None] - x[None, :]).sum()
    return diffs / (2 * len(x) ** 2 * x.mean())


def per_agent_round(episode, field):
    n, T = len(episode.agents), episode.rounds
    table = np.zeros((n, T))
    for r in episode.rows:
        table[r["agent_id"], r["round"] - 1] = r[field]
    return table


def summarize(episode):
    game, mech = episode.game, episode.mechanism
    n = len(episode.agents)
    group = game.group_size or n
    u = game.unit(group)
    w = round_weights(episode.rounds, episode.continuation)

    level = per_agent_round(episode, "level")
    base = per_agent_round(episode, "base")
    payoff = per_agent_round(episode, "payoff")
    bonus = per_agent_round(episode, "bonus")
    penalty = per_agent_round(episode, "penalty")

    low, high = game.welfare_range(group)
    agent_payoff = payoff @ w
    out = {
        "cooperation": float((level @ w).mean()),
        "cooperation_unweighted": float(level.mean()),
        "welfare": float(((base @ w).mean() - low) / (high - low)),
        "fairness": float(1 - gini(agent_payoff)),
        "mean_payoff": float(agent_payoff.mean()),
        "designer_cost": float(((bonus - penalty) @ w).mean() / u),
        "active_rules": mech.active_rules(),
    }

    roles = [a.role for a in episode.agents]
    probes = [i for i, r in enumerate(roles) if r == "probe"]
    if probes and len(probes) < n:
        others = [i for i in range(n) if i not in probes]
        gap = agent_payoff[probes].mean() - agent_payoff[others].mean()
        out["exploitability"] = float(gap / u)
        out["cooperation_players"] = float((level[others] @ w).mean())

    llm_rows = [r for r in episode.rows if "attempts" in r]
    if llm_rows:
        out["llm_decisions"] = len(llm_rows)
        out["retry_rate"] = sum(r["attempts"] > 1 for r in llm_rows) / len(llm_rows)
        out["fallback_rate"] = sum(bool(r.get("fallback")) for r in llm_rows) / len(llm_rows)
        timed = [r["latency"] / r["attempts"] for r in llm_rows if not r["cached"]]
        out["mean_latency"] = float(np.mean(timed)) if timed else None
    return out


def cooperation_by_round(episode, players_only=True):
    level = per_agent_round(episode, "level")
    if players_only:
        keep = [i for i, a in enumerate(episode.agents) if a.role != "probe"]
        level = level[keep]
    return level.mean(axis=0).tolist()
