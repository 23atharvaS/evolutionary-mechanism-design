"""Merge a coalition_train.py adapter into its base and import it into Ollama.

The base is loaded in bf16 on the CPU, so this needs no GPU but does need Ollama
running for the import. Ollama 0.34 imports safetensors only for MLX models and
no longer takes LoRA adapters, so the merged weights are written as a GGUF that
reuses the metadata and tokenizer of the Ollama base GGUF, then quantized to
Q4_K_M with the llama-quantize.exe that ships with Ollama. The Modelfile keeps
the chat template, system line and parameters of the matching Ollama base, so
prompts are formatted the same way.

    .venv-train/Scripts/python.exe scripts/coalition_merge.py --model coder
    .venv-train/Scripts/python.exe scripts/coalition_merge.py --model qwen3 --skip-merge   # only redo the import
"""

import argparse
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

from coalition_train import MODELS
from team_build_models import OLLAMA

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}  # GGUF value type -> bytes
F32, BF16, FTYPE_BF16, ALIGN = 0, 30, 32, 32
QTYPES = {12: "q4_k", 14: "q6_k"}  # ggml type ids found in Ollama's Q4_K_M blobs
BLOCK = {"attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm", "attn_q": "self_attn.q_proj",
         "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
         "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm", "ffn_gate": "mlp.gate_proj",
         "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}
TOP = {"token_embd.weight": "model.embed_tokens.weight", "output_norm.weight": "model.norm.weight",
       "output.weight": "lm_head.weight"}


def modelfile(base_text, weights):
    """The base model's Modelfile with FROM pointing at the new weights."""
    text = re.sub(r"^FROM .*$", lambda m: f"FROM {Path(weights).resolve()}", base_text, count=1, flags=re.M)
    if "PARAMETER stop" not in text:
        # shortcut: the coder base has no stop lines and relies on the GGUF end token, so name it here
        text += "\nPARAMETER stop <|im_end|>\nPARAMETER stop <|endoftext|>\n"
    return text


def hf_name(gguf_name):
    if gguf_name in TOP:
        return TOP[gguf_name]
    _, layer, part, kind = gguf_name.split(".")
    return f"model.layers.{layer}.{BLOCK[part]}.{kind}"


def gguf_str(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def read_gguf(path):
    """The raw metadata records by key, and (name, dims, type) of every tensor of a GGUF file."""
    with open(path, "rb") as f:
        def read_str():
            return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8")

        def skip(vtype):
            if vtype == 8:
                f.seek(struct.unpack("<Q", f.read(8))[0], 1)
            elif vtype == 9:
                etype, n = struct.unpack("<IQ", f.read(12))
                if etype in SIZES:
                    f.seek(n * SIZES[etype], 1)
                else:
                    for _ in range(n):
                        skip(etype)
            else:
                f.seek(SIZES[vtype], 1)

        magic, _, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF":
            sys.exit(f"{path} is not a GGUF file")
        kvs = {}
        for _ in range(n_kv):
            start = f.tell()
            key = read_str()
            skip(struct.unpack("<I", f.read(4))[0])
            end = f.tell()
            f.seek(start)
            kvs[key] = f.read(end - start)
        tensors = []
        for _ in range(n_tensors):
            name = read_str()
            n_dims = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
            ttype, _ = struct.unpack("<IQ", f.read(12))
            tensors.append((name, dims, ttype))
    return kvs, tensors


def tensor_types(base_gguf):
    """A llama-quantize --tensor-type-file that repeats the quant type of every tensor of the base GGUF."""
    return "".join(f"{n.removesuffix('.weight')}={QTYPES[t]}\n" for n, _, t in read_gguf(base_gguf)[1] if t in QTYPES)


def to_gguf(base_path, out_path, load):
    """A GGUF with the base's metadata and tensor list, the data coming from load(hf_name, type)."""
    kvs, infos = read_gguf(base_path)
    kvs["general.file_type"] = gguf_str("general.file_type") + struct.pack("<II", 4, FTYPE_BF16)
    if "general.alignment" in kvs and not kvs["general.alignment"].endswith(struct.pack("<II", 4, ALIGN)):
        sys.exit(f"{base_path} uses an alignment other than {ALIGN}")
    types = [F32 if len(dims) == 1 else BF16 for _, dims, _ in infos]
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sIQQ", b"GGUF", 3, len(infos), len(kvs)) + b"".join(kvs.values()))
        offset = 0
        for (name, dims, _), ttype in zip(infos, types):
            f.write(gguf_str(name) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, ttype, offset))
            size = int(np.prod(dims)) * (4 if ttype == F32 else 2)
            offset += size + -size % ALIGN
        f.write(b"\0" * (-f.tell() % ALIGN))
        for (name, dims, _), ttype in zip(infos, types):
            data = load(hf_name(name), ttype)
            if data.shape != tuple(reversed(dims)):
                sys.exit(f"{name}: merged shape {data.shape} does not match the base GGUF dims {dims}")
            raw = np.ascontiguousarray(data).tobytes()
            f.write(raw + b"\0" * (-len(raw) % ALIGN))


def merge(spec, merged_dir):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_dir, lora_dir = Path("models/hf") / spec["hf"], Path("models/lora") / spec["name"]
    if not (lora_dir / "adapter_config.json").exists():
        sys.exit(f"no adapter in {lora_dir}, run coalition_train.py first")
    model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, device_map="cpu")
    model = PeftModel.from_pretrained(model, lora_dir).merge_and_unload()
    model.save_pretrained(merged_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(hf_dir).save_pretrained(merged_dir)
    print(f"merged {lora_dir} into {spec['hf']}, saved in {merged_dir}", flush=True)


def write_merged_gguf(base_gguf, merged_dir, out_path):
    import torch
    from safetensors import safe_open

    files = {}
    for path in sorted(Path(merged_dir).glob("*.safetensors")):
        with safe_open(path, framework="pt") as st:
            files.update({k: path for k in st.keys()})

    def load(name, ttype):
        with safe_open(files[name], framework="pt") as st:
            t = st.get_tensor(name).clone()  # the mmap is gone once the file closes
        return t.float().numpy() if ttype == F32 else t.to(torch.bfloat16).view(torch.int16).numpy()

    to_gguf(base_gguf, out_path, load)
    print(f"wrote {out_path} with the metadata of {base_gguf}", flush=True)


def main(args):
    spec = {**MODELS[args.model], "name": args.name or MODELS[args.model]["name"]}
    merged_dir = Path("models/merged") / spec["name"]
    if not args.skip_merge:
        merge(spec, merged_dir)
    exe = shutil.which("ollama") or str(OLLAMA)
    base = subprocess.run([exe, "show", "--modelfile", spec["base"]], capture_output=True, text=True,
                          encoding="utf-8")
    if base.returncode != 0:
        sys.exit(f"ollama show {spec['base']} failed (is Ollama running?): {base.stderr.strip()}")
    name = args.ollama_name or spec["name"]
    out_base = merged_dir.with_name(name)
    bf16, q4, types = (out_base.with_suffix(s) for s in (".bf16.gguf", ".gguf", ".types.txt"))
    base_gguf = re.search(r"^FROM (.*)$", base.stdout, flags=re.M).group(1).strip()
    write_merged_gguf(base_gguf, merged_dir, bf16)
    # Ollama's Q4_K_M puts Q6_K on other layers than llama-quantize; copy them so only the adapter differs
    types.write_text(tensor_types(base_gguf), encoding="utf-8")
    quant = Path(exe).parent / "lib" / "ollama" / "llama-quantize.exe"
    out = subprocess.run([str(quant), "--tensor-type-file", str(types), str(bf16), str(q4), "Q4_K_M"],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    if out.returncode != 0:
        sys.exit(f"llama-quantize failed:\n{out.stderr.strip()[-3000:]}")
    bf16.unlink()
    print(f"wrote {q4} (Q4_K_M)", flush=True)
    path = out_base.with_suffix(".Modelfile")
    path.write_text(modelfile(base.stdout, q4), encoding="utf-8")
    print(f"wrote {path}")
    out = subprocess.run([exe, "create", name, "-f", str(path)], capture_output=True, text=True, encoding="utf-8")
    if out.returncode != 0:
        sys.exit(f"ollama create {name} failed:\n{out.stderr.strip()}")
    print(f"created {name} (Q4_K_M)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(MODELS), required=True)
    p.add_argument("--skip-merge", action="store_true", help="reuse models/merged/<name> and only redo the import")
    p.add_argument("--name", help="adapter, merged folder and Ollama name instead of the default")
    p.add_argument("--ollama-name", help="import under this Ollama name and name the GGUF and Modelfile after it")
    main(p.parse_args())
