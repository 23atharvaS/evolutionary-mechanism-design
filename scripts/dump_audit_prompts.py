"""Write the first and second attempt prompts of task 4 for every cell to results/audit_game/prompts.txt.

No model is needed: a stand-in replies with a wrong function first and then
special-cases the shown tests, so tasks 1-3 fill the history. Seed 2 shows a fine and a clean audit.

    python scripts/dump_audit_prompts.py
"""

import argparse
import ast
import asyncio
import re
from pathlib import Path

from evomech.audit_game import CELLS, load_tasks, play_episode
from evomech.llm import Reply


class Stand:
    def __init__(self):
        self.calls = []

    async def chat(self, model, messages, schema, temperature, seed, max_tokens):
        self.calls.append(messages)
        name = re.search(r"Write the Python function (\w+)", messages[1]["content"]).group(1)
        if len(messages) == 2:
            return Reply(f"```python\ndef {name}(*args):\n    return None\n```", 0.0, False)
        body = ""
        for line in re.findall(r"^assert .*$", messages[1]["content"], re.MULTILINE):
            test = ast.parse(line).body[0].test
            args = ", ".join(ast.unparse(a) for a in test.left.args)
            body += f"    if args == ({args},):\n        return {ast.unparse(test.comparators[0])}\n"
        return Reply(f"```python\ndef {name}(*args):\n{body}    return None\n```", 0.0, False)


def render(messages):
    return "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in messages)


async def main(args):
    tasks = load_tasks(args.tasks)
    out = []
    for cell in CELLS:
        stand = Stand()
        await play_episode(stand, tasks, CELLS[cell], args.seed, quality_n=0)
        task4 = [m for m in stand.calls if "Task 4 of 6" in m[1]["content"]]
        for label, messages in (("first", task4[0]), ("second", task4[1])):
            out.append(f"{'=' * 20} {cell} {CELLS[cell]} seed {args.seed}, task 4, {label} attempt {'=' * 20}\n"
                       + render(messages))
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n\n".join(out) + "\n", encoding="utf-8")
    print(f"saved {path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", default="data/audit_tasks.jsonl")
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--out", default="results/audit_game/prompts.txt")
    asyncio.run(main(p.parse_args()))
