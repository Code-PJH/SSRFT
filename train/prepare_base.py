"""Prepare an independent, text-only-facing copy of a Base checkpoint."""

import argparse
import json
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer, GenerationConfig


def read_config(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_config(path, config):
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare(base, instruct, output):
    base_tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    instruct_tokenizer = AutoTokenizer.from_pretrained(instruct, local_files_only=True)
    if not base_tokenizer.chat_template:
        base_tokenizer.chat_template = instruct_tokenizer.chat_template
    if not base_tokenizer.chat_template:
        raise ValueError(f"No chat template available for {base}")

    base_config = read_config(base / "config.json")
    instruct_config = read_config(instruct / "config.json")
    base_generation = read_config(base / "generation_config.json")
    instruct_generation = read_config(instruct / "generation_config.json")
    eos = instruct_generation.get("eos_token_id", instruct_config.get("eos_token_id"))
    if eos is None:
        eos = instruct_config.get("text_config", {}).get("eos_token_id", instruct_tokenizer.eos_token_id)

    for token_id in set(([eos] if isinstance(eos, int) else eos) + [instruct_tokenizer.eos_token_id]):
        if base_tokenizer.convert_ids_to_tokens(token_id) != instruct_tokenizer.convert_ids_to_tokens(token_id):
            raise ValueError(f"Unmatched EOS vocabulary at token ID {token_id}")
    base_tokenizer.eos_token = instruct_tokenizer.eos_token
    base_config["eos_token_id"] = instruct_config.get("eos_token_id", eos)
    if "text_config" in base_config:
        base_config["text_config"]["eos_token_id"] = instruct_config.get("text_config", {}).get("eos_token_id", eos)
    old_eos = base_generation.get("eos_token_id")
    base_generation["eos_token_id"] = eos

    output.mkdir(parents=True, exist_ok=True)
    for path in base.iterdir():
        if path.is_file() and (
            path.name.endswith(".safetensors") or path.name.endswith(".safetensors.index.json")
        ):
            target = output / path.name
            if not target.is_symlink():
                target.symlink_to(path.resolve())
            if target.resolve() != path.resolve():
                raise ValueError(f"Unexpected model link {target}")
    save_config(output / "config.json", base_config)
    generation_path = output / "generation_config.json"
    if (base / "generation_config.json").is_file():
        save_config(generation_path, base_generation)
    else:
        inferred = GenerationConfig.from_model_config(AutoConfig.from_pretrained(output, local_files_only=True))
        if inferred.eos_token_id != eos:
            save_config(generation_path, base_generation)
        elif generation_path.is_file():
            if read_config(generation_path) != base_generation:
                raise ValueError(f"Unexpected existing generation config: {generation_path}")
            generation_path.unlink()
    base_tokenizer.save_pretrained(output)
    print(f"{base.name}: tokenizer EOS={base_tokenizer.eos_token_id}, generation EOS {old_eos} -> {eos}")


def check(path):
    from train.train import tokenize_example

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    if (path / "generation_config.json").is_file():
        generation = GenerationConfig.from_pretrained(path, local_files_only=True)
    else:
        generation = GenerationConfig.from_model_config(config)
    messages = [
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": "Name a fruit."},
        {"role": "assistant", "content": "Apple."},
        {"role": "user", "content": "Name a color."},
        {"role": "assistant", "content": "Green."},
    ]
    tokens = tokenize_example({"messages": messages}, tokenizer, 2048)
    answer = tokenizer.decode([token for token in tokens["labels"] if token != -100])
    if not all(word in answer for word in ("Apple", "Green")) or "Name a" in answer:
        raise ValueError(f"Unexpected assistant token mask for {path.name}")
    print(f"{path.name}: {config.model_type}, tokenizer EOS={tokenizer.eos_token_id}, generation EOS={generation.eos_token_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("base", type=Path)
    for name in ("instruct", "output"):
        parser.add_argument(name, type=Path, nargs="?")
    args = parser.parse_args()
    if args.check:
        check(args.base)
    else:
        if args.instruct is None or args.output is None:
            parser.error("prepare requires base, instruct, and output paths")
        prepare(args.base, args.instruct, args.output)
