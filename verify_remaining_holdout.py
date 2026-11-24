"""Compare all six fixed GSM8K checkpoints on the remaining official test rows."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import verify_scaling as evaluator
from prepare_holdout import OFFICIAL_TEST_SIZE, REVISION, TEST_SHA256, TRAIN_SHA256, normalize
from verify_grpo import paired, read, write


DATA = Path(__file__).resolve().parent / "remaining_holdout"
PREVIOUS = ("holdout", "confirm", "scaling_holdout")


def load_remaining(root, data=DATA):
    excluded, previous_ids, previous_questions = [], set(), set()
    for name in PREVIOUS:
        directory = root / name
        old_manifest = read(directory / "manifest.json")
        raw = (directory / "pairs.jsonl").read_bytes()
        if hashlib.sha256(raw).hexdigest() != old_manifest["pairs_sha256"]:
            raise ValueError(f"Previously evaluated rows differ from their manifest: {directory}")
        excluded.append(raw)
        for line in raw.splitlines():
            row = json.loads(line)
            previous_ids.add(row["id"])
            previous_questions.add(normalize(row["question"]))

    manifest = read(data / "manifest.json")
    raw = (data / "pairs.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    expected = OFFICIAL_TEST_SIZE - len(previous_ids)
    ids = {row["id"] for row in rows}
    questions = {normalize(row["question"]) for row in rows}
    if (manifest["split"] != "test" or manifest["revision"] != REVISION
            or manifest["source_sha256"] != TEST_SHA256 or manifest["exclusion_train_sha256"] != TRAIN_SHA256
            or manifest["excluded_holdout_sha256"] != hashlib.sha256(b"".join(excluded)).hexdigest()
            or manifest["pairs_sha256"] != hashlib.sha256(raw).hexdigest()
            or not (len(rows) == len(ids) == len(questions) == manifest["eligible"] == manifest["count"] == expected)
            or ids & previous_ids or questions & previous_questions):
        raise ValueError("Remaining test rows fail the pinned source, coverage or overlap checks.")
    return rows, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, default=evaluator.ROOT / "runs/gsm8k-remaining-holdout")
    args = parser.parse_args()

    evaluator.FAMILIES[2048][2]["sft2048_grpo43"] = ("math-sft-1024-grpo-64-seed43", 43)
    _, _, weights, _ = evaluator.build_plan(evaluator.ROOT)
    previous = evaluator.ROOT / "runs/scaling-holdout-128-seed43"
    for label, order in weights.items():
        if read(previous / f"{label}.json")["weight_order"] != order:
            raise ValueError(f"Checkpoint differs from the original 128-question comparison: {label}")
    evaluator.load_holdout = load_remaining
    sys.argv = [str(evaluator.__file__), "--model-dir", str(args.model_dir), "--run-dir", str(args.run_dir)]
    evaluator.main()

    path = args.run_dir / "summary.json"
    summary = read(path)
    predictions = {label: read(args.run_dir / f"{label}.json") for label in summary["checkpoint_metrics"]}
    for key, first, second in (
        ("sft2048_to_grpo43", "sft2048", "sft2048_grpo43"),
        ("grpo2048_seed42_to_43", "sft2048_grpo42", "sft2048_grpo43"),
        ("grpo512_to_grpo2048_seed43", "sft512_grpo43", "sft2048_grpo43"),
    ):
        summary["comparisons"][key] = paired(predictions[first]["examples"], predictions[second]["examples"])
    summary["weight_order"] = {label: record["weight_order"] for label, record in predictions.items()}
    write(path, summary)

    print(json.dumps({
        "summary_file": str(path),
        "checkpoint_metrics": summary["checkpoint_metrics"],
        "paired_counts": {key: {"delta_correct": report["delta_correct"], "fixed": len(report["fixed"]),
                                "regressed": len(report["regressed"])}
                          for key, report in summary["comparisons"].items()},
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
