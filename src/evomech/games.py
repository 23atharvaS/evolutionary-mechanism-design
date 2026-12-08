import random
from dataclasses import dataclass


@dataclass(frozen=True)
class PrisonersDilemma:
    """Two-player dilemma, re-paired at random every round.

    Default payoffs are the ones used by CoopEval (Tewolde et al., 2026, Table 1a).
    """

    reward: float = 2.0
    temptation: float = 3.0
    sucker: float = 0.0
    punishment: float = 1.0

    name = "ipd"
    group_size = 2

    def __post_init__(self):
        if not (self.temptation > self.reward > self.punishment > self.sucker):
            raise ValueError("need T > R > P > S for a prisoner's dilemma")

    @property
    def actions(self):
        return ["C", "D"]

    @property
    def full_cooperation(self):
        return "C"

    @property
    def full_defection(self):
        return "D"

    def level(self, action):
        return 1.0 if action == "C" else 0.0

    def groups(self, ids, rng: random.Random):
        ids = list(ids)
        if len(ids) % 2:
            raise ValueError("the prisoner's dilemma needs an even number of agents")
        rng.shuffle(ids)
        return [ids[i:i + 2] for i in range(0, len(ids), 2)]

    def payoffs(self, actions):
        a, b = actions
        table = {
            ("C", "C"): (self.reward, self.reward),
            ("C", "D"): (self.sucker, self.temptation),
            ("D", "C"): (self.temptation, self.sucker),
            ("D", "D"): (self.punishment, self.punishment),
        }
        return list(table[(a, b)])

    def unit(self):
        # largest one-round gain from switching C -> D
        return max(self.temptation - self.reward, self.punishment - self.sucker)

    def welfare_range(self, group_size=2):
        return self.punishment, self.reward


@dataclass(frozen=True)
class PublicGoods:
    """Linear public goods game with the whole population as one group.

    Defaults follow Fehr & Gachter (2000): endowment 20, MPCR 0.4 (groups of 4).
    """

    endowment: int = 20
    mpcr: float = 0.4
    # binary: give all or nothing, chosen with labels like the PD (as in CoopEval's PGG)
    binary: bool = False
    # base: points every player gets whatever is played (Experiment 5 shift arm)
    base: float = 0.0

    name = "pgg"
    group_size = None

    def __post_init__(self):
        if not 0 < self.mpcr < 1:
            raise ValueError("mpcr must be in (0, 1) for a social dilemma")

    @property
    def actions(self):
        return [0, self.endowment] if self.binary else list(range(self.endowment + 1))

    @property
    def full_cooperation(self):
        return self.endowment

    @property
    def full_defection(self):
        return 0

    def level(self, action):
        return action / self.endowment

    def groups(self, ids, rng: random.Random):
        return [list(ids)]

    def payoffs(self, actions):
        pool = sum(actions)
        return [self.base + self.endowment - c + self.mpcr * pool for c in actions]

    def unit(self):
        return self.endowment * (1 - self.mpcr)

    def welfare_range(self, group_size):
        return self.base + self.endowment, self.base + self.endowment * self.mpcr * group_size


GAMES = {"ipd": PrisonersDilemma, "pgg": PublicGoods}


def make_game(name, **params):
    return GAMES[name](**params)
