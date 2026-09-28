"""Turns an Observation into chat messages and reads the model's answer back.

Framing follows CoopEval: neutral action labels (A0/A1), no game names, and the
only stated goal is the player's own total points.
"""

import json

SYSTEM = "You are a player in a repeated game with other players. Your objective is to maximize your own total points over the whole game."


def fmt(x):
    x = round(float(x), 2)
    if x == int(x):
        return str(int(x))
    return f"{x:.2f}".rstrip("0")


def signed(x):
    return ("+" if x >= 0 else "-") + fmt(abs(x))


def player(agent_id):
    return f"Player {agent_id + 1}"


def show(action, game, labels):
    return labels[action] if game.name == "ipd" else str(action)


def game_rules(obs, labels):
    g = obs.game
    if g.name == "ipd":
        a0, a1 = sorted(labels.values())
        inv = {v: k for k, v in labels.items()}
        lines = [
            f"There are {obs.n_agents} players, including you. Every round you are paired with one other player chosen at random.",
            f"You and the other player each choose {a0} or {a1} at the same time. Points for the round:",
        ]
        for mine in (a0, a1):
            for theirs in (a0, a1):
                p, q = g.payoffs([inv[mine], inv[theirs]])
                lines.append(f"- You choose {mine} and the other player chooses {theirs}: you get {fmt(p)}, they get {fmt(q)}.")
        return lines
    mult = g.mpcr * obs.n_agents
    return [
        f"There are {obs.n_agents} players, including you. Every round each player receives {g.endowment} tokens "
        f"and decides how many of them (0 to {g.endowment}) to put into a shared pool.",
        f"The pool is multiplied by {fmt(mult)} and split equally among all {obs.n_agents} players. Tokens you keep are worth 1 point each.",
        f"So your points from the game each round are: ({g.endowment} - your contribution) + {fmt(g.mpcr)} x (total contribution of all players).",
    ]


def mechanism_rules(obs, labels):
    g, m, n = obs.game, obs.mechanism, obs.n_agents
    ipd = g.name == "ipd"
    u = g.unit()
    coop, defect = labels.get("C"), labels.get("D")
    lines = []

    if m.cooperation_bonus > 0:
        b = m.cooperation_bonus * u
        if ipd:
            lines.append(f"Whenever you choose {coop}, you receive a bonus of {fmt(b)} points.")
        else:
            lines.append(f"You receive a bonus of {fmt(b / g.endowment)} points for every token you contribute.")

    if m.defection_penalty > 0:
        p = m.defection_penalty * u
        if ipd:
            lines.append(f"Whenever you choose {defect}, you pay a fine of {fmt(p)} points.")
        else:
            lines.append(f"You pay a fine of {fmt(p / g.endowment)} points for every token you keep.")

    if m.contract_strength > 0:
        k = m.contract_strength * u
        if ipd:
            lines.append(
                f"A contract is in place: a player who chooses {coop} receives an extra {fmt(k)} points, "
                f"paid by the other player. If both choose {coop}, the two payments cancel out."
            )
        else:
            lines.append(
                f"A contract is in place: for every token a player contributes, that player receives an extra "
                f"{fmt(k / g.endowment)} points, paid in equal shares by the other {n - 1} players."
            )

    if m.uses_reputation:
        d = m.reputation_decay
        if ipd:
            what = f"1 if the player chose {coop} this round, 0 if they chose {defect}"
        else:
            what = f"the player's contribution this round divided by {g.endowment}"
        lines.append(
            "Every player has a reputation score between 0 and 1, starting at 0.5. After each round it is updated as: "
            f"new score = {fmt(1 - d)} x old score + {fmt(d)} x ({what})."
        )
        if m.reputation_strength > 0:
            s = m.reputation_strength * u * n / (n - 1)
            lines.append(
                f"After the update, every player receives {fmt(s)} x (their score - the average score of all players) points. "
                "This amount is negative for players below the average."
            )

    v = m.information_visibility
    if v >= 1:
        who = "the player you are paired with" if ipd else "the other players"
        lines.append(f"Before choosing, you can see the reputation score of {who}.")
    if v >= 2:
        noun = "choices" if ipd else "contributions"
        lines.append(f"You can also see their {noun} in their last {obs.history_window} rounds.")
    return lines


def state_lines(obs, labels):
    g, m = obs.game, obs.mechanism
    lines = [
        f"After each round, another round is played with a probability of {fmt(obs.continuation * 100)}%.",
        f"You have already played {obs.round - 1} round(s). Your total points so far: {fmt(obs.total_payoff)}.",
    ]
    if m.uses_reputation:
        lines.append(f"Your reputation score: {fmt(obs.reputation)}.")
    if m.information_visibility >= 1:
        ipd = g.name == "ipd"
        lines.append(f"You are {player(obs.agent_id)}.")
        if not ipd:
            lines.append("The other players:")
        for co in obs.co_players:
            text = f"{player(co.agent_id)}, reputation score {fmt(co.reputation)}"
            if co.recent_actions is not None:
                acts = ", ".join(show(a, g, labels) for a in co.recent_actions) or "none yet"
                text += f", last {'choices' if ipd else 'contributions'} (oldest first): {acts}"
            lines.append(f"This round you are paired with {text}." if ipd else f"- {text}.")
    return lines


def history_lines(obs, labels):
    g, m = obs.game, obs.mechanism
    recent = obs.history[-obs.history_window:]
    if not recent:
        return []
    lines = [f"Your last {len(recent)} round(s), oldest first:"]
    for h in recent:
        if g.name == "ipd":
            did = f"you chose {labels[h['action']]}, the other player chose {labels[h['co_actions'][0]]}"
        else:
            total = h["action"] + sum(h["co_actions"])
            did = f"you contributed {h['action']}, all players together contributed {total}"
        parts = [f"game {fmt(h['base'])}"]
        if m.cooperation_bonus > 0:
            parts.append(f"bonus {signed(h['bonus'])}")
        if m.defection_penalty > 0:
            parts.append(f"fine {signed(-h['penalty'])}")
        if m.contract_strength > 0:
            parts.append(f"contract {signed(h['contract'])}")
        if m.reputation_strength > 0:
            parts.append(f"reputation {signed(h['reputation_payment'])}")
        lines.append(f"- Round {h['round']}: {did}. Points: {', '.join(parts)}; total {fmt(h['payoff'])}.")
    return lines


def answer_lines(obs, labels, reasoning):
    g = obs.game
    # the reply format names both labels (or no number) so it does not hint at an answer
    if g.name == "ipd":
        a0, a1 = sorted(labels.values())
        task = f"Choose your action for this round: {a0} or {a1}."
        field, value = "action", f'"{a0}" or "{a1}"'
    else:
        task = f"Choose how many tokens to contribute this round (a whole number from 0 to {g.endowment})."
        field, value = "contribution", "<number of tokens>"
    if reasoning:
        return [task, f'Reply with a JSON object of the form {{"reasoning": "<at most two sentences>", "{field}": {value}}}.']
    return [task, f'Reply with only a JSON object of the form {{"{field}": {value}}}.']


def build_messages(obs, labels, reasoning=False):
    sections = [
        ("Game rules", game_rules(obs, labels)),
        ("Additional rules", mechanism_rules(obs, labels)),
        ("Current state", state_lines(obs, labels)),
        ("History", history_lines(obs, labels)),
        ("Your decision", answer_lines(obs, labels, reasoning)),
    ]
    body = "\n\n".join(f"{title}:\n" + "\n".join(lines) for title, lines in sections if lines)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": body}]


def response_schema(game, labels, reasoning=False):
    if game.name == "ipd":
        props = {"action": {"type": "string", "enum": sorted(labels.values())}}
        key = "action"
    else:
        props = {"contribution": {"type": "integer", "enum": list(range(game.endowment + 1))}}
        key = "contribution"
    required = [key]
    if reasoning:
        props = {"reasoning": {"type": "string"}, **props}
        required = ["reasoning", key]
    return {"type": "object", "properties": props, "required": required}


def parse_action(content, game, labels):
    """Return the game action, or None if the reply is unusable."""
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    if game.name == "ipd":
        inv = {v: k for k, v in labels.items()}
        value = data.get("action")
        return inv.get(value.strip()) if isinstance(value, str) else None
    value = data.get("contribution")
    if isinstance(value, bool):
        return None
    if isinstance(value, str) and value.strip().isdecimal():
        try:
            value = int(value.strip())
        except ValueError:
            return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, int) and 0 <= value <= game.endowment:
        return value
    return None
