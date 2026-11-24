"""Add one GRPO seed to the completed 2,048-example SFT comparison."""

import argparse
import json
import os
from pathlib import Path
from shutil import copyfile
import sys

from run_scaling import run_stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"

    import peft
    import torch
    import transformers
    import verify_scaling as evaluator

    root = evaluator.ROOT
    model = args.model_dir.resolve()
    original = root / "runs/scaling-holdout-128"
    comparison = root / "runs/scaling-holdout-128-seed43"
    run_name = "math-sft-1024-grpo-64-seed43"
    candidate = "sft2048_grpo43"

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use the existing BF16 CUDA environment.")
    if (evaluator.digest(model / "model.safetensors") != evaluator.WEIGHTS_SHA256
            or evaluator.digest(model / "tokenizer.json") != evaluator.TOKENIZER_SHA256):
        raise ValueError("Use the pinned Qwen checkpoint.")

    _, _, hashes, _ = evaluator.build_plan(root)
    rows, manifest = evaluator.load_holdout(root)
    ids = [row["id"] for row in rows]
    previous = evaluator.read(original / "summary.json")
    protocol = previous["protocol"]
    runtime = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
               "transformers": transformers.__version__, "peft": peft.__version__}
    if any(protocol[key] != version for key, version in runtime.items()):
        raise ValueError("Use the same GPU and Python package versions as the original evaluation.")
    if (protocol["holdout"] != manifest
            or protocol["evaluator_sha256"] != evaluator.digest(Path(evaluator.__file__))
            or protocol["scorer_sha256"] != evaluator.digest(root / "math_data.py")
            or protocol["generation_sha256"] != evaluator.digest(root / "verify_grpo.py")):
        raise ValueError("The original evaluation protocol differs from the existing scripts or holdout.")

    comparison.mkdir(parents=True, exist_ok=True)
    for label, weights in hashes.items():
        source = original / f"{label}.json"
        target = comparison / source.name
        cached = evaluator.read(source)
        if (cached["protocol"] != protocol or cached["weight_order"] != weights
                or [row["id"] for row in cached["examples"]] != ids
                or evaluator.score(cached["examples"]) != previous["checkpoint_metrics"][label]):
            raise ValueError(f"The cached baseline is inconsistent: {source}")
        if not target.exists() or target.read_bytes() != source.read_bytes():
            copyfile(source, target)

    run_stage(run_name, "train", 64, 43, [
        "train_grpo.py", "train", "--model-dir", str(model), "--sft-run", "runs/math-sft-1024",
        "--answer-format", "explicit", "--max-prompts", "256", "--steps", "64", "--seed", "43",
    ])
    evaluator.FAMILIES[2048][2][candidate] = (run_name, 43)
    sys.argv = [str(evaluator.__file__), "--model-dir", str(model), "--run-dir", str(comparison),
                "--batch-size", str(protocol["batch_size"])]
    evaluator.main()

    summary_path = comparison / "summary.json"
    summary = evaluator.read(summary_path)
    examples = evaluator.read(comparison / f"{candidate}.json")["examples"]
    comparisons = {}
    for baseline in ("sft2048", "sft2048_grpo42"):
        before = evaluator.read(comparison / f"{baseline}.json")["examples"]
        comparisons[f"{baseline}_to_seed43"] = evaluator.paired(before, examples)
    summary["comparisons"].update(comparisons)
    evaluator.write(summary_path, summary)
    print(json.dumps({
        "summary_file": str(summary_path),
        "checkpoint_metrics": {name: summary["checkpoint_metrics"][name]
                               for name in ("sft2048", "sft2048_grpo42", candidate)},
        "paired": {name: {"delta_correct": pair["delta_correct"], "fixed": len(pair["fixed"]),
                          "regressed": len(pair["regressed"])} for name, pair in comparisons.items()},
        "seed43_cost": summary["training_costs"][candidate],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
