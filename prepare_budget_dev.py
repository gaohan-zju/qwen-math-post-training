"""Freeze an in-domain validation set outside the recorded SFT and GRPO inputs."""

import argparse
import json
from pathlib import Path
import random

from math_data import digest, final_answer
from prepare_holdout import normalize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    project_manifest = json.loads((args.project / "data/manifest.json").read_text(encoding="utf-8"))
    source_sha = digest(args.source)
    if source_sha != project_manifest["source_sha256"]:
        raise ValueError("Expected the pinned official training file.")
    exclusion_files = ("data/train.jsonl", "data/probe.jsonl", "math_sft/train.jsonl", "math_sft_2048/train.jsonl")
    blocked_ids, blocked_text = set(), set()
    for name in exclusion_files:
        path = args.project / name
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                blocked_ids.add(row["id"])
                question = row["question"] if "question" in row else next(
                    message["content"] for message in row["messages"] if message["role"] == "user"
                )
                blocked_text.add(normalize(question))
    blocked_count = len(blocked_ids)
    candidates = []
    with args.source.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            key = normalize(row["question"])
            identifier = f"gsm8k-train-{number:05d}"
            answer = final_answer(row["answer"])
            if identifier in blocked_ids or key in blocked_text or not key or answer is None:
                continue
            blocked_text.add(key)
            candidates.append({"id": identifier, "question": row["question"].strip(), "answer": str(answer)})
    validation_seed = 20261202
    selected = random.Random(validation_seed).sample(candidates, 256)
    directory = Path(__file__).resolve().parent / "budget_dev"
    directory.mkdir(exist_ok=True)
    pairs = directory / "pairs.jsonl"
    pairs.write_bytes("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected).encode("utf-8"))
    manifest = {
        "source": project_manifest["source"],
        "revision": project_manifest["revision"],
        "source_split": "official train",
        "license": project_manifest["license"],
        "source_sha256": source_sha,
        "exclusions_sha256": {name: digest(args.project / name) for name in exclusion_files},
        "excluded_unique_ids": blocked_count,
        "eligible": len(candidates),
        "seed": validation_seed,
        "count": len(selected),
        "pairs_sha256": digest(pairs),
    }
    (directory / "manifest.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
