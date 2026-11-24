"""Export official HelpSteer2 validation pairs under the DPO training filters."""

import argparse
import gzip
import json
from pathlib import Path
import unicodedata

from prepare_preferences import FILENAME, REPO, REVISION, SOURCE_SHA256, TOPICS, make_pair
from preference_data import MAX_TOKENS, TOKENIZER_SHA256, digest, encode_pair


def prompt_key(prompt):
    return " ".join(unicodedata.normalize("NFKC", prompt).split()).casefold()


def prepare(source, model_dir, output):
    from transformers import AutoTokenizer

    if digest(source) != SOURCE_SHA256 or digest(model_dir / "tokenizer.json") != TOKENIZER_SHA256:
        raise ValueError("Use the pinned HelpSteer2 source and Qwen tokenizer.")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    with gzip.open(source, "rt", encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    seen = {prompt_key(row["prompt"]) for row in rows if row["split"] == "train"}
    held_out = []
    for number, row in enumerate(rows, 1):
        pair = make_pair(number, row, split="val", require_topic=False)
        if pair is None:
            continue
        key = prompt_key(pair["prompt"])
        if key in seen or any(len(encoded["input_ids"]) > MAX_TOKENS for encoded in encode_pair(tokenizer, pair)):
            continue
        held_out.append({**pair, "within_training_topics": bool(TOPICS.search(pair["prompt"]))})
        seen.add(key)
    if not held_out:
        raise ValueError("No eligible official validation pairs.")

    output.mkdir(parents=True, exist_ok=True)
    path = output / "pairs.jsonl"
    path.write_bytes("".join(json.dumps(pair, ensure_ascii=False) + "\n" for pair in held_out).encode("utf-8"))
    manifest = {"source": REPO, "revision": REVISION, "file": FILENAME, "split": "val", "license": "CC-BY-4.0",
                "source_sha256": SOURCE_SHA256, "pairs_sha256": digest(path), "pairs": len(held_out),
                "official_validation_rows": sum(row["split"] == "val" for row in rows),
                "within_training_topics": sum(row["within_training_topics"] for row in held_out),
                "exclusion": "all official train prompts, normalized with NFKC, whitespace and case folding",
                "minimum_absolute_strength": 2, "max_sequence_tokens": MAX_TOKENS,
                "tokenizer_sha256": TOKENIZER_SHA256}
    (output / "manifest.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.model_dir, args.output)
