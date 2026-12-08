"""Bake a team profile into Ollama models, one per agent.

Each models/team/<name>.Modelfile starts FROM the agent's base model and sets
the profile's temperature and context size. Its SYSTEM message is the team
member line plus the agent's rules (reputation shown as the prior from the
games). The weights are not changed, so models on the same base share one
copy in memory. configs/team_models.yaml then plays the team with these models.

    python scripts/team_build_models.py                 # configs/team_tuned.yaml, else configs/team.yaml
    python scripts/team_build_models.py --dry           # only write the Modelfiles
    python scripts/team_build_models.py --bases "qwen2.5-coder:3b=coalition-coder-3b,qwen3:4b-instruct=coalition-qwen3-4b"
                                                        # build FROM the fine-tuned models (coalition_merge.py)
"""

import argparse
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

from evomech.team.agents import SYSTEM, TeamAgent
from evomech.team.profile import load_profile, rule_lines, save_profile
from evomech.team.theory import beta_prior

OLLAMA = Path.home() / "tools" / "ollama" / "ollama.exe"


def model_name(agent):
    return f"coalition-{agent.name.lower()}"


def system_text(profile, agent):
    rep = beta_prior(profile.priors.get(agent.model, 0.5))
    return "\n".join([SYSTEM.format(name=agent.name), *rule_lines(profile, agent.name, rep)])


def modelfile(profile, agent, bases=None):
    return (f"FROM {(bases or {}).get(agent.model, agent.model)}\n"
            f"PARAMETER temperature {profile.temperature:g}\n"
            f"PARAMETER num_ctx {profile.num_ctx}\n"
            f'SYSTEM """{system_text(profile, agent)}"""\n')


def parse_bases(text):
    """'qwen2.5-coder:3b=coalition-coder-3b,...' as {base: model to build FROM}."""
    return dict(pair.strip().split("=", 1) for pair in text.split(",") if pair.strip())


def models_profile(profile):
    agents = [TeamAgent(a.name, model_name(a), a.seed) for a in profile.agents]
    # the starting reputation is looked up by model, so the new names keep their base model's prior
    priors = {**profile.priors, **{model_name(a): profile.priors.get(a.model, 0.5) for a in profile.agents}}
    return replace(profile, agents=agents, priors=priors, system_in_model=True)


def main(args):
    profile = load_profile(args.profile)
    bases = parse_bases(args.bases)
    args.dir.mkdir(parents=True, exist_ok=True)
    exe = shutil.which("ollama") or str(OLLAMA)
    for agent in profile.agents:
        path = args.dir / f"{agent.name}.Modelfile"
        path.write_text(modelfile(profile, agent, bases), encoding="utf-8")
        print(f"wrote {path} (FROM {bases.get(agent.model, agent.model)})")
        if not args.dry:
            subprocess.run([exe, "create", model_name(agent), "-f", str(path)], check=True, capture_output=True)
            print(f"  created {model_name(agent)}")
    if not args.dry:
        save_profile(models_profile(profile), args.save)
        print(f"saved {args.save}: coalition now plays with these models by default")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--profile", default=None, help="default configs/team_tuned.yaml, else configs/team.yaml")
    p.add_argument("--dir", type=Path, default=Path("models/team"))
    p.add_argument("--save", default="configs/team_models.yaml")
    p.add_argument("--dry", action="store_true", help="only write the Modelfiles")
    p.add_argument("--bases", default="", help='build FROM other models, e.g. '
                   '"qwen2.5-coder:3b=coalition-coder-3b,qwen3:4b-instruct=coalition-qwen3-4b"')
    a = p.parse_args()
    if a.profile is None:
        a.profile = "configs/team_tuned.yaml" if Path("configs/team_tuned.yaml").exists() else "configs/team.yaml"
    main(a)
