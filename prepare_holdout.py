"""Build the fixed GSM8K held-out sample used to verify the training runs."""

import argparse
import json
from pathlib import Path
import random

from math_data import ROOT, UPSTREAM, digest, final_answer

REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"
TRAIN_SHA256 = "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"
TEST_SHA256 = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
OFFICIAL_TEST_SIZE = 1319
SUBSET_SIZE = 128
SEED = 2026


def normalize(question):
    return " ".join(question.split()).casefold()


def prepare(train_path, test_path, output, exclude=None, seed=SEED, subset_size=SUBSET_SIZE):
    if digest(train_path) != TRAIN_SHA256 or digest(test_path) != TEST_SHA256:
        raise ValueError("Use the pinned upstream train and test files.")
    with train_path.open(encoding="utf-8") as file:
        seen = {normalize(json.loads(line)["question"]) for line in file}
    if exclude is not None:
        with exclude.open(encoding="utf-8") as file:
            seen.update(normalize(json.loads(line)["question"]) for line in file)
    rows, count = [], 0
    with test_path.open(encoding="utf-8") as file:
        for count, line in enumerate(file, 1):
            item = json.loads(line)
            key = normalize(item["question"])
            answer = final_answer(item["answer"])
            if key and key not in seen and answer is not None:
                rows.append({"id": f"gsm8k-test-{count:05d}", "question": item["question"].strip(),
                             "answer": str(answer)})
                seen.add(key)
    if count != OFFICIAL_TEST_SIZE or not rows or (subset_size is not None and len(rows) < subset_size):
        raise ValueError("Expected the official GSM8K test set.")
    random.Random(seed).shuffle(rows)
    selected = rows[:subset_size]
    output.mkdir(parents=True, exist_ok=True)
    jsonl = output / "pairs.jsonl"
    jsonl.write_bytes("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected).encode("utf-8"))
    manifest = {"source": UPSTREAM, "revision": REVISION, "license": "MIT", "split": "test",
                "source_file": "grade_school_math/data/test.jsonl", "source_sha256": TEST_SHA256,
                "exclusion_train_sha256": TRAIN_SHA256, "eligible": len(rows),
                "seed": seed, "count": len(selected), "pairs_sha256": digest(jsonl)}
    if exclude is not None:
        manifest["excluded_holdout_sha256"] = digest(exclude)
    (output / "manifest.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "holdout")
    parser.add_argument("--exclude", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--all", action="store_true", help="Use every eligible row after exclusions.")
    args = parser.parse_args()
    prepare(args.train, args.test, args.output, args.exclude, args.seed, None if args.all else SUBSET_SIZE)
