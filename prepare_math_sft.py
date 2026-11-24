"""Build a GSM8K SFT set disjoint from the packaged GRPO and probe prompts."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re

from math_data import ROOT, SYSTEM, digest, final_answer, read_set
from tokenize_sft import IGNORE_INDEX, encode_sample
from train_grpo import TOKENIZER_SHA256

SAMPLE_COUNT = 512
MAX_TOKENS = 512
MAX_ANSWER_TOKENS = 224
SEED = 64


def key(text):
    return " ".join(text.split()).casefold()


def prepare(source, model_dir, output, sample_count=SAMPLE_COUNT):
    from transformers import AutoTokenizer

    if sample_count < 1:
        raise ValueError("Requested SFT sample count must be positive.")
    train, manifest = read_set(ROOT / "data", "train")
    probe, _ = read_set(ROOT / "data", "probe")
    if digest(source) != manifest["source_sha256"] or digest(model_dir / "tokenizer.json") != TOKENIZER_SHA256:
        raise ValueError("Use the pinned GSM8K raw train file and Qwen tokenizer.")
    excluded = {key(row["question"]) for row in train + probe}
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    with source.open(encoding="utf-8") as file:
        pool = [(number, json.loads(line)) for number, line in enumerate(file, 1)]
    random.Random(SEED).shuffle(pool)
    chosen = []
    filtered = Counter()
    for number, row in pool:
        question = row["question"].strip()
        if key(question) in excluded:
            filtered["overlap"] += 1
            continue
        answer = re.sub(r"<<[^>\n]+>>", "", row["answer"]).strip()
        if final_answer(answer) is None:
            filtered["invalid_answer"] += 1
            continue
        sample = {"id": f"gsm8k-train-{number:05d}", "messages": [{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": question}, {"role": "assistant", "content": answer}]}
        features = encode_sample(tokenizer, sample)
        count = sum(label != IGNORE_INDEX for label in features["labels"])
        if len(features["labels"]) > MAX_TOKENS or count > MAX_ANSWER_TOKENS:
            filtered["too_long"] += 1
            continue
        chosen.append(sample)
        excluded.add(key(question))
        if len(chosen) == sample_count:
            break
    if len(chosen) != sample_count:
        raise ValueError("Insufficient eligible SFT training examples.")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "train.jsonl"
    path.write_bytes("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in chosen).encode("utf-8"))
    info = {"dataset": "GSM8K", "split": "train", "source": manifest["source"], "revision": manifest["revision"],
            "source_sha256": manifest["source_sha256"], "tokenizer_sha256": TOKENIZER_SHA256,
            "excluded_sets": manifest["sets"], "license": "MIT", "seed": SEED, "count": len(chosen),
            "max_tokens": MAX_TOKENS, "max_answer_tokens": MAX_ANSWER_TOKENS,
            "train_sha256": digest(path), "filtered_before_quota": dict(filtered)}
    (output / "manifest.json").write_bytes((json.dumps(info, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", default=ROOT / "math_sft", type=Path)
    parser.add_argument("--count", default=SAMPLE_COUNT, type=int)
    args = parser.parse_args()
    prepare(args.source, args.model_dir, args.output, args.count)
