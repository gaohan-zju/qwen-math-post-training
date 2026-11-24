"""Read preference pairs and reuse the SFT response-token boundary."""

import hashlib
import json
from pathlib import Path

from tokenize_sft import IGNORE_INDEX, encode_sample

ROOT = Path(__file__).resolve().parent
MAX_TOKENS = 512
MODEL_SHA256 = "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"
TOKENIZER_SHA256 = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(4 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def load_pairs(data_dir):
    path = data_dir / "train.jsonl"
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    if digest(path) != manifest["pairs_sha256"]:
        raise ValueError("Training pairs differ from the manifest.")
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != manifest["pairs"] or len({row["source_line"] for row in rows}) != len(rows):
        raise ValueError("Unexpected pair count or duplicate source lines.")
    return rows, manifest


def encode_pair(tokenizer, row):
    prompt = {"role": "user", "content": row["prompt"]}
    options = tuple(encode_sample(tokenizer, {"messages": [prompt, {"role": "assistant", "content": row[key]}]})
                    for key in ("chosen", "rejected"))
    prefixes = [[token for token, label in zip(features["input_ids"], features["labels"])
                 if label == IGNORE_INDEX] for features in options]
    if prefixes[0] != prefixes[1]:
        raise ValueError("Chosen and rejected must have the same tokenized prompt.")
    return options
