"""Run the second GRPO seed, larger SFT budget, and matched confirmation set."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

from math_data import ROOT, digest


def completed(path, stage, steps, seed):
    try:
        report = json.loads((path / "report.json").read_text(encoding="utf-8"))
        count_key = "steps" if stage == "math-sft" else "updates"
        return (report["stage"] == stage and report["seed"] == seed and report[count_key] == steps
                and report["changed_adapter_tensors"] > 0 and report["checkpoints"][str(steps)]
                == digest(path / f"step-{steps}" / "adapter_model.safetensors"))
    except (OSError, ValueError, KeyError):
        return False


def run_stage(name, stage, steps, seed, command):
    path = ROOT / "runs" / name
    if completed(path, stage, steps, seed):
        print(f"Using completed run {path}", flush=True)
        return
    if path.exists():
        time_stamp = datetime.now().strftime("%Y%m%dT%H%M%S%f")
        preserved = path.with_name(f"{path.name}.incomplete.{time_stamp}")
        path.rename(preserved)
        print(f"Preserved partial run at {preserved}", flush=True)
    subprocess.run([sys.executable, "-u", *command, "--run-dir", str(path)], cwd=ROOT, check=True)
    if not completed(path, stage, steps, seed):
        raise RuntimeError(f"Expected a complete run at {path}.")


def main():
    import peft
    import torch
    import transformers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/qwen2.5-1.5b-instruct")
    args = parser.parse_args()
    model_dir = args.model_dir.resolve()
    for path in (ROOT / "runs/math-sft-256/report.json", ROOT / "runs/math-sft-grpo-64/report.json",
                 ROOT / "math_sft/train.jsonl", ROOT / "math_sft_2048/train.jsonl",
                 ROOT / "scaling_holdout/pairs.jsonl", model_dir / "model.safetensors"):
        if not path.is_file():
            parser.error(f"Required file is missing: {path}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use the existing BF16 CUDA environment.")
    os.environ["HF_HUB_OFFLINE"] = "1"

    grpo = ["train_grpo.py", "train", "--model-dir", str(model_dir), "--answer-format", "explicit",
            "--max-prompts", "256", "--steps", "64"]
    run_stage("math-sft-grpo-64-seed43", "train", 64, 43,
              [*grpo, "--sft-run", "runs/math-sft-256", "--seed", "43"])
    run_stage("math-sft-1024", "math-sft", 1024, 42,
              ["train_math_sft.py", "--model-dir", str(model_dir), "--data-dir", "math_sft_2048",
               "--steps", "1024", "--samples-per-step", "2", "--lr", "1e-4", "--seed", "42"])
    run_stage("math-sft-1024-grpo-64", "train", 64, 42,
              [*grpo, "--sft-run", "runs/math-sft-1024", "--seed", "42"])
    subprocess.run([sys.executable, "-u", "verify_scaling.py", "--model-dir", str(model_dir)], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
