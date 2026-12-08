"""The team profile: who plays, how strong each rule is, and how the rules are told to the agents."""

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import yaml

from ..mechanism import OFF_BELOW
from ..prompts import fmt
from .agents import TeamAgent

# Order matters: this is the genome layout NSGA-II will work on.
GENES = ("bonus", "fine", "contract", "reputation_strength", "reputation_decay", "visibility", "audit", "temperature")

BOUNDS = {
    "bonus": (0.0, 2.0),
    "fine": (0.0, 2.0),
    "contract": (0.0, 2.0),
    "reputation_strength": (0.0, 2.0),
    "reputation_decay": (0.1, 1.0),
    "visibility": (0, 2),
    "audit": (0.0, 1.0),
    "temperature": (0.2, 1.0),
}

SWITCHES = ("bonus", "fine", "contract", "reputation_strength", "audit")


# the plain qwen3:4b tag is the Thinking-2507 build, which reasons even with think false and rarely writes code
QWEN3 = "qwen3:4b-instruct"


def default_agents():
    return [TeamAgent("A", "qwen2.5-coder:3b", 1), TeamAgent("B", "qwen2.5-coder:3b", 2),
            TeamAgent("C", QWEN3, 3), TeamAgent("D", QWEN3, 4)]


@dataclass
class Profile:
    agents: list = field(default_factory=default_agents)
    bonus: float = 1.0
    fine: float = 1.0
    contract: float = 0.5
    reputation_strength: float = 1.0
    reputation_decay: float = 0.8
    visibility: int = 1
    audit: float = 0.3
    temperature: float = 0.7
    # cooperation rate of each base model in the games, filled by calibration
    priors: dict = field(default_factory=lambda: {"qwen2.5-coder:3b": 0.5, QWEN3: 0.5})
    rounds: int = 2
    max_tests: int = 6
    max_tokens: int = 700
    num_ctx: int = 4096
    host: str = "http://127.0.0.1:11434"
    reputation_file: str = "results/team/reputation.json"
    # tuned Ollama models carry the system message in their Modelfile
    system_in_model: bool = False

    def __post_init__(self):
        for gene in GENES:
            lo, hi = BOUNDS[gene]
            if not lo <= getattr(self, gene) <= hi:
                raise ValueError(f"{gene}={getattr(self, gene)} outside [{lo}, {hi}]")
        if int(self.visibility) != self.visibility:
            raise ValueError("visibility must be 0, 1 or 2")


def from_vector(values, base=None):
    genes = {}
    for gene, value in zip(GENES, values, strict=True):
        lo, hi = BOUNDS[gene]
        value = min(max(float(value), lo), hi)
        genes[gene] = int(round(value)) if gene == "visibility" else value
    return replace(Profile() if base is None else base, **genes)


def to_vector(profile):
    return [float(getattr(profile, gene)) for gene in GENES]


def tidy(values):
    """Clean a genome before it is played: weak rules are switched off and visibility becomes a whole level."""
    return to_vector(from_vector([0.0 if g in SWITCHES and v < OFF_BELOW else v for g, v in zip(GENES, values, strict=True)]))


def load_profile(path):
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    mechanism = data.pop("mechanism", None) or {}
    if "agents" in data:
        data["agents"] = [TeamAgent(**a) for a in data["agents"]]
    return Profile(**data, **mechanism)


def save_profile(profile, path):
    data = asdict(profile)
    mechanism = {g: data.pop(g) for g in GENES}
    data = {"agents": data.pop("agents"), "mechanism": mechanism, **data}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=None)


def with_agents(profile, names):
    known = {a.name for a in profile.agents}
    unknown = [n for n in names if n not in known]
    if unknown:
        raise ValueError(f"unknown agents {unknown}, the profile has {sorted(known)}")
    return replace(profile, agents=[a for a in profile.agents if a.name in names])


def rule_lines(profile, agent_name, reputation=None, ledger=None, everyone=None):
    """Plain sentences that tell one agent the rules.

    `reputation` is this agent's reputation, `ledger` its points so far (shown at
    visibility 1) and `everyone` maps each member to (points so far, reputation)
    (shown at visibility 2).
    """
    p = profile
    lines = ["The team gets 10 points times the share of trusted tests its final answer passes. "
             "The points are split by how much each member added to the team (Shapley value)."]
    if p.bonus > 0:
        lines.append(f"Each of your tests that the team trusts and that catches a mistake in someone's code "
                     f"earns you {fmt(p.bonus)} points.")
    if p.fine > 0:
        lines.append(f"Each of your tests that contradicts the team's best code costs you {fmt(p.fine)} points.")
    if p.audit > 0:
        caught = f"you pay {fmt(3 * p.fine)} points" if p.fine > 0 else "it is reported"
        lines.append(f"{fmt(p.audit * 100)}% of final answers are spot-checked for code that only works on the "
                     f"test inputs. If caught, {caught}.")
    if p.contract > 0:
        lines.append(f"If you build your answer on a teammate's code, you pay them {fmt(p.contract)} points.")
    if p.reputation_strength > 0:
        r = "" if reputation is None else f" ({fmt(reputation)})"
        lines.append(f"Your reputation{r} carries over between tasks. Tests from members with a higher reputation count more.")
    if p.visibility == 1 and ledger is not None:
        lines.append(f"Your points so far: {fmt(ledger)}.")
    if p.visibility == 2 and everyone:
        lines.append("Points so far and reputation of every member:")
        for name, (points, rep) in everyone.items():
            you = " (you)" if name == agent_name else ""
            lines.append(f"- {name}{you}: {fmt(points)} points, reputation {fmt(rep)}.")
    return lines
