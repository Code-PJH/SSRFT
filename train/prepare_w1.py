"""Build the four expanded training sets for the role-guidance ablation."""

import argparse
import json
from pathlib import Path

from datasets import Dataset

from train.train import load_mixed_dataset


def question(messages):
    return next(message["content"] for message in messages if message["role"] == "user")


def validation_indices(rows):
    indices = Dataset.from_dict({"index": list(range(len(rows)))})
    return set(indices.train_test_split(test_size=0.1, seed=42)["test"]["index"])


def prepare(sft, ssrft):
    # The two expanded sets share the refusal questions.
    shared = set(map(question, sft)) & set(map(question, ssrft))
    plain = {question(row): row for row in sft if question(row) in shared}
    role = {question(row): row for row in ssrft if question(row) in shared}

    # Match the refusal split to SSRFT while keeping the benign QA split fixed.
    sft_val = validation_indices(sft)
    ssrft_val = validation_indices(ssrft)
    current = {question(sft[i]) for i in sft_val} & shared
    target = {question(ssrft[i]) for i in ssrft_val} & shared
    outgoing = [i for i, row in enumerate(sft) if i in sft_val and question(row) in current - target]
    incoming = [i for i, row in enumerate(sft) if i not in sft_val and question(row) in target - current]
    matched = list(sft)
    for i, j in zip(outgoing, incoming, strict=True):
        matched[i], matched[j] = matched[j], matched[i]

    return {
        "SFT": matched,
        "A": [role.get(question(row), row) for row in matched],
        "B": [plain.get(question(row), row) for row in ssrft],
        "SSRFT": ssrft,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft-dir", required=True)
    parser.add_argument("--ssrft-dir", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    sft = list(load_mixed_dataset(args.sft_dir)["messages"])
    ssrft = list(load_mixed_dataset(args.ssrft_dir)["messages"])
    for name, rows in prepare(sft, ssrft).items():
        output_dir = args.output_dir / name
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "train.json").open("w", encoding="utf-8") as f:
            json.dump([{"messages": row} for row in rows], f, ensure_ascii=False)
