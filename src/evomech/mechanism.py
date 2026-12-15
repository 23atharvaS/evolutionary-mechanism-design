from dataclasses import dataclass, replace

# Order matters: this is the genome layout NSGA-II will work on.
GENES = (
    "cooperation_bonus",
    "defection_penalty",
    "reputation_strength",
    "reputation_decay",
    "information_visibility",
    "contract_strength",
)

BOUNDS = {
    "cooperation_bonus": (0.0, 2.0),
    "defection_penalty": (0.0, 2.0),
    "reputation_strength": (0.0, 2.0),
    "reputation_decay": (0.1, 1.0),
    "information_visibility": (0, 2),
    "contract_strength": (0.0, 2.0),
}

INITIAL_REPUTATION = 0.5


@dataclass(frozen=True)
class Mechanism:
    """One candidate set of cooperation rules.

    Bonus, penalty and the two strengths are in units of the game's incentive
    unit u (see unit() in games.py), so a value of 1 cancels the one-round gain
    from defecting.
    """

    cooperation_bonus: float = 0.0
    defection_penalty: float = 0.0
    reputation_strength: float = 0.0
    reputation_decay: float = 0.5
    information_visibility: int = 0
    contract_strength: float = 0.0
    # not a gene: a fine for cooperating, used only as a reversed placebo
    cooperation_fine: float = 0.0
    # not genes either, used in Experiments 14 to 16:
    enforced: bool = True  # False: the fine is stated in the prompt but never taken
    show_other_points: bool = False  # the history also shows the total points of the other player
    payment_word: str = "fine"
    note: str = ""  # an extra sentence that changes no points

    def __post_init__(self):
        for gene in GENES:
            lo, hi = BOUNDS[gene]
            value = getattr(self, gene)
            if not lo <= value <= hi:
                raise ValueError(f"{gene}={value} outside [{lo}, {hi}]")
        if int(self.information_visibility) != self.information_visibility:
            raise ValueError("information_visibility must be an integer level")
        if self.cooperation_fine < 0:
            raise ValueError("cooperation_fine must be >= 0")

    @classmethod
    def from_vector(cls, values):
        genes = {}
        for gene, value in zip(GENES, values, strict=True):
            lo, hi = BOUNDS[gene]
            value = min(max(float(value), lo), hi)
            genes[gene] = int(round(value)) if gene == "information_visibility" else value
        return cls(**genes)

    def to_vector(self):
        return [float(getattr(self, gene)) for gene in GENES]

    @property
    def uses_reputation(self):
        return self.reputation_strength > 0 or self.information_visibility >= 1

    def active_rules(self):
        """Simplicity measure: how many separate rules the mechanism switches on."""
        return sum([
            self.cooperation_bonus > 0,
            self.defection_penalty > 0,
            self.contract_strength > 0,
            self.reputation_strength > 0,
            self.information_visibility > 0,
        ])


OFF_BELOW = 0.1
SWITCHES = ("cooperation_bonus", "defection_penalty", "reputation_strength", "contract_strength")


def tidy(values):
    """Clean a genome before it is played, so that rules that act the same look the same.

    Strengths below OFF_BELOW are switched off (tiny fines worked through their
    wording, not their payoffs, see configs/fine_sweep.yaml), visibility becomes
    a whole level, and decay goes back to its default when there is no reputation.
    """
    m = Mechanism.from_vector([0.0 if g in SWITCHES and v < OFF_BELOW else v for g, v in zip(GENES, values)])
    if not m.uses_reputation:
        m = replace(m, reputation_decay=Mechanism.reputation_decay)
    return m.to_vector()


BASELINES = {
    "none": Mechanism(),
    "history": Mechanism(information_visibility=2),
    "reputation": Mechanism(reputation_strength=1.0, reputation_decay=0.5, information_visibility=1),
    "contract": Mechanism(contract_strength=1.0),
    "penalty": Mechanism(defection_penalty=1.0),
    "bonus": Mechanism(cooperation_bonus=1.0),
}


def resolve(spec):
    if isinstance(spec, Mechanism):
        return spec
    if isinstance(spec, str):
        return BASELINES[spec]
    return Mechanism(**spec)


@dataclass
class Transfers:
    bonus: float = 0.0
    penalty: float = 0.0
    contract: float = 0.0
    reputation: float = 0.0

    @property
    def total(self):
        return self.bonus - self.penalty + self.contract + self.reputation


def update_reputation(reputation, levels, decay):
    return {i: (1 - decay) * reputation[i] + decay * levels[i] for i in reputation}


def settle(mechanism, game, groups, levels, reputation):
    """Mechanism payments for one round.

    `levels` are cooperation levels in [0, 1] and `reputation` is the score after
    this round's update. Bonuses come from outside the agents and penalties leave
    the system; contract and reputation payments are zero-sum between agents.
    """
    out = {i: Transfers() for i in levels}
    n = len(levels)
    mean_rep = sum(reputation.values()) / n

    u = game.unit()
    k = mechanism.contract_strength * u
    s = mechanism.reputation_strength * u * n / (n - 1) if n > 1 else 0.0
    for group in groups:
        m = len(group)
        for i in group:
            x = levels[i]
            out[i].bonus = mechanism.cooperation_bonus * u * x
            if mechanism.enforced:
                out[i].penalty = mechanism.defection_penalty * u * (1 - x) + mechanism.cooperation_fine * u * x
            if k and m > 1:
                # CoopEval-style contract: a player receives k * x in total,
                # drawn equally from the other members of its group
                paid_to_others = sum(k * levels[j] for j in group if j != i) / (m - 1)
                out[i].contract = k * x - paid_to_others
            if s:
                out[i].reputation = s * (reputation[i] - mean_rep)
    return out
