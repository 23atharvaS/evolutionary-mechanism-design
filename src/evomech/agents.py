from dataclasses import dataclass, field

from .mechanism import settle, update_reputation


@dataclass
class CoPlayer:
    agent_id: int | None = None
    reputation: float | None = None
    recent_actions: list | None = None


@dataclass
class Observation:
    agent_id: int
    round: int
    game: object
    mechanism: object
    n_agents: int
    continuation: float
    history_window: int
    history: list
    total_payoff: float
    reputation: float
    co_players: list


@dataclass
class Choice:
    action: object
    info: dict = field(default_factory=dict)


class ScriptedAgent:
    kind = "scripted"

    def __init__(self, role="player"):
        self.role = role

    @property
    def name(self):
        return type(self).__name__

    def decide(self, obs):
        raise NotImplementedError

    async def act(self, obs):
        return Choice(self.decide(obs))


class AlwaysCooperate(ScriptedAgent):
    def decide(self, obs):
        return obs.game.full_cooperation


class AlwaysDefect(ScriptedAgent):
    def decide(self, obs):
        return obs.game.full_defection


class Reciprocator(ScriptedAgent):
    """Tit-for-tat in the PD, conditional cooperation in the PGG."""

    def decide(self, obs):
        game = obs.game
        if not obs.history:
            return game.full_cooperation
        last = obs.history[-1]["co_actions"]
        if game.name == "ipd":
            return last[0]
        return round(sum(last) / len(last))


class MyopicBestResponse(ScriptedAgent):
    """Selfish one-step optimiser: best reply to co-players repeating last round.

    It knows the full payoff rules, so it is the reference point for what a
    purely self-interested player should do under a given mechanism.
    """

    def decide(self, obs):
        game = obs.game
        me = obs.agent_id
        if obs.history:
            expected = obs.history[-1]["co_actions"]
        else:
            expected = [game.full_cooperation] * len(obs.co_players)
        others = [-(k + 1) for k in range(len(expected))]
        group = [me] + others

        best, best_value = None, None
        for action in game.actions:
            acts = [action] + list(expected)
            levels = {i: game.level(a) for i, a in zip(group, acts)}
            base = game.payoffs(acts)[0]
            rep = update_reputation({i: obs.reputation for i in group}, levels,
                                    obs.mechanism.reputation_decay)
            value = base + settle(obs.mechanism, game, [group], levels, rep)[me].total
            # ties go to the more cooperative action
            if best is None or value > best_value + 1e-9 or (
                abs(value - best_value) <= 1e-9 and game.level(action) > game.level(best)
            ):
                best, best_value = action, value
        return best


SCRIPTED = {
    "always_cooperate": AlwaysCooperate,
    "always_defect": AlwaysDefect,
    "reciprocator": Reciprocator,
    "best_response": MyopicBestResponse,
}
