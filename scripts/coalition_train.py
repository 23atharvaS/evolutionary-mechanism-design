"""QLoRA fine-tuning of one base model on the kept rows from coalition_collect.py.

The coding replies of the matching Ollama base are the main data. Kept game
decisions of the same base are mixed in, at most 25% of the examples. The loss
is only on the reply tokens. Run it with .venv-train and with Ollama stopped,
because the GPU has no room for both.

    .venv-train/Scripts/python.exe scripts/coalition_train.py --model coder --max-steps 5   # smoke test
    .venv-train/Scripts/python.exe scripts/coalition_train.py --model qwen3
"""

import argparse
import json
import math
import random
import sys
import urllib.request
from pathlib import Path

MODELS = {
    "coder": {"hf": "Qwen2.5-Coder-3B-Instruct", "base": "qwen2.5-coder:3b", "name": "coalition-coder-3b"},
    "qwen3": {"hf": "Qwen3-4B-Instruct-2507", "base": "qwen3:4b-instruct", "name": "coalition-qwen3-4b"},
}
GAME_SHARE = 0.25
MAX_LEN = 1536
EVAL_SHARE = 0.1
SEED = 0


def load_rows(folder, base):
    """Kept coding rows and kept game rows of one Ollama base model."""
    coding, games = [], []
    for path in sorted(Path(folder).glob("*.jsonl")):
        for line in open(path, encoding="utf-8"):
            row = json.loads(line) if line.strip() else None
            if row and row["keep"] and row["model"] == base:
                (coding if row["source"] == "coding" else games).append(row)
    return coding, games


def mix(coding, games, share=GAME_SHARE, seed=SEED):
    """All coding rows plus as many game rows as keep the game share at or below `share`."""
    rng = random.Random(seed)
    n_games = min(len(games), math.floor(len(coding) * share / (1 - share)))
    rows = coding + rng.sample(games, n_games)
    rng.shuffle(rows)
    return rows


def encode(tokenizer, messages, reply, max_len=MAX_LEN):
    """input_ids and labels with -100 on everything before the reply, or None if too long or the template does not split."""
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": reply}], tokenize=False)
    if not full.startswith(prompt):
        return None
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    if ids[:len(prompt_ids)] != prompt_ids or len(ids) > max_len:
        return None
    return {"input_ids": ids, "labels": [-100] * len(prompt_ids) + ids[len(prompt_ids):]}


def build_examples(tokenizer, rows, max_len=MAX_LEN):
    examples, dropped = [], {"too_long": 0, "template": 0}
    for row in rows:
        ex = encode(tokenizer, row["messages"], row["reply"], max_len)
        if ex is None:
            # encode with no length limit tells the two reasons apart
            dropped["too_long" if encode(tokenizer, row["messages"], row["reply"], 10**9) else "template"] += 1
        else:
            examples.append(ex)
    return examples, dropped


def group(row, i):
    """Coding rows group by task, game rows by episode, anything else stays alone."""
    if row.get("task_id"):
        return row["task_id"]
    return f"{row['source']}/{row['seed']}" if "seed" in row else i


def split(rows, share=EVAL_SHARE, seed=SEED):
    """Train and eval rows with every task on one side only, after dropping exact (messages, reply) duplicates."""
    seen, unique = set(), []
    for row in rows:
        key = json.dumps([row["messages"], row["reply"]], sort_keys=True)
        if key not in seen:
            seen.add(key)
            unique.append(row)
    groups = {}
    for i, row in enumerate(unique):
        groups.setdefault(group(row, i), []).append(row)
    keys = sorted(groups, key=str)
    random.Random(seed).shuffle(keys)
    want, held = max(1, round(len(unique) * share)), []
    while len(keys) > 1 and len(held) < want:
        held += groups[keys.pop()]
    return [r for k in keys for r in groups[k]], held, len(rows) - len(unique)


def ollama_running(host="http://127.0.0.1:11434"):
    try:
        urllib.request.urlopen(f"{host}/api/version", timeout=2)
        return True
    except OSError:
        return False


def main(args):
    if ollama_running():
        sys.exit("Ollama holds the GPU. Stop it first: Stop-Process -Name ollama,llama-server "
                 "(start it again later with scripts/start_ollama.ps1)")
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DataCollatorForSeq2Seq,
                              EarlyStoppingCallback, Trainer, TrainingArguments, set_seed)

    spec = {**MODELS[args.model], "name": args.name or MODELS[args.model]["name"]}
    hf_dir, out_dir = Path("models/hf") / spec["hf"], Path("models/lora") / spec["name"]
    set_seed(SEED)
    coding, games = load_rows(args.data, spec["base"])
    rows = mix(coding, games)
    if not rows:
        sys.exit(f"no kept coding rows for {spec['base']} in {args.data}")
    tokenizer = AutoTokenizer.from_pretrained(hf_dir)
    train_rows, held_rows, dupes = split(rows)
    train, dropped = build_examples(tokenizer, train_rows)
    held, dropped_held = build_examples(tokenizer, held_rows)
    dropped = {k: dropped[k] + dropped_held[k] for k in dropped}
    n_games = sum(r["source"] != "coding" for r in rows)
    print(f"{spec['base']}: {len(coding)} kept coding rows, {len(games)} kept game rows, used {len(rows) - n_games} "
          f"coding + {n_games} game; dropped {dupes} duplicates, {dropped['too_long']} longer than {MAX_LEN} tokens, "
          f"{dropped['template']} that did not split at the reply; train {len(train)}, eval {len(held)}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        hf_dir, dtype=torch.bfloat16, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True))
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            activation_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear",
                                             task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    accum = 8
    per_epoch = math.ceil(len(train) / accum)
    steps = args.max_steps if args.max_steps > 0 else math.ceil(per_epoch * args.epochs)
    every = max(1, min(per_epoch, steps) // 4)  # eval and save each quarter epoch
    best = "steps" if held else "no"
    targs = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"), per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=accum, learning_rate=args.lr, lr_scheduler_type="cosine",
        warmup_steps=max(1, round(0.03 * steps)), num_train_epochs=args.epochs, max_steps=args.max_steps,
        bf16=True, activation_checkpointing=True, activation_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1 if args.max_steps > 0 else 5, eval_strategy=best, save_strategy=best, eval_steps=every,
        save_steps=every, save_total_limit=2, load_best_model_at_end=bool(held), metric_for_best_model="eval_loss",
        greater_is_better=False, report_to="none", seed=SEED, data_seed=SEED, dataloader_pin_memory=False)
    trainer = Trainer(model=model, args=targs, train_dataset=train, eval_dataset=held,
                      data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100),
                      processing_class=tokenizer,
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=3)] if held else None)
    eval_before = trainer.evaluate()["eval_loss"] if held else None
    result = trainer.train()
    curve = [{"step": h["step"], "epoch": h["epoch"], "eval_loss": h["eval_loss"]}
             for h in trainer.state.log_history if "eval_loss" in h]
    eval_after = trainer.evaluate()["eval_loss"] if held else None  # the best checkpoint, loaded at the end
    print(f"train loss {result.training_loss:.4f}  eval loss before {eval_before}  best {eval_after} "
          f"from {trainer.state.best_model_checkpoint}")

    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    log = {"model": args.model, **spec, "data": str(args.data), "kept_coding": len(coding), "kept_games": len(games),
           "used_coding": len(rows) - n_games, "used_games": n_games, "duplicates": dupes, "dropped": dropped,
           "train": len(train), "eval": len(held), "lr": args.lr, "epochs": args.epochs, "max_steps": args.max_steps,
           "steps": result.global_step,
           "train_loss": result.training_loss, "eval_loss_before": eval_before, "eval_loss_after": eval_after,
           "best_checkpoint": trainer.state.best_model_checkpoint, "eval_curve": curve,
           "history": trainer.state.log_history}
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"saved the adapter and train_log.json in {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(MODELS), required=True)
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--max-steps", type=int, default=-1, help="stop after this many optimizer steps (smoke tests)")
    p.add_argument("--data", type=Path, default=Path("results/team/train_data"))
    p.add_argument("--name", help="output name instead of the default, for smoke runs")
    main(p.parse_args())
