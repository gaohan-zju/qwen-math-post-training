"""Run two fixed-seed GRPO budget comparisons from the verified 2,048-example SFT start."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys

import peft
import torch
import transformers

from math_data import ROOT, SYSTEM, digest, read_set
from train_grpo import MODEL, REVISION, TOKENIZER_SHA256, WEIGHTS_SHA256, clean_unloaded_model, merge_math_sft
from verify_grpo import generate, paired, read, score, write
from verify_math_chain import verify_reference


SEEDS = (42, 43)
STEPS = (64, 128, 256)
PROMPT_LIMIT = 512
BATCH_SIZE = 8
TOKEN_LIMIT = 256
SETTINGS = {"lr": 5e-6, "beta": 0.02, "clip": 0.2, "updates_per_group": 2,
            "lora_rank": 8, "lora_alpha": 16, "lora_targets": ["q_proj", "v_proj"]}
PUBLISHED_SFT_SHA256 = "2ef2d85eddea905967b20333cfbbc92641589313802392f559fb08af3153daba"
PREVIOUS_STEP64 = {
    42: "fd4fc8dab46a16553b2ca2930cae246f3260d71894153bd2d04d8c51154b531d",
    43: "10c1eed4e1b968d5cd3b710d3ef589fec2f42f71bfec08d044c0aceeb3329adf",
}


def lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def input_checks(model, sft):
    _, dataset = read_set(ROOT / "data", "train")
    sft_report = read(sft / "report.json")
    sft_weight = sft / "step-1024/adapter_model.safetensors"
    sha = digest(sft_weight)
    dev = read(ROOT / "budget_dev/manifest.json")
    expected_hashes = dev["exclusions_sha256"]
    if (sft_report["stage"] != "math-sft" or sft_report["steps"] != 1024
            or sft_report["samples_seen"] != 2048 or sft_report["model_sha256"] != WEIGHTS_SHA256
            or sft_report["checkpoints"]["1024"] != sha
            or sft_report["dataset"]["source_sha256"] != dataset["source_sha256"]
            or sft_report["dataset"]["excluded_sets"] != dataset["sets"]
            or sft_report["dataset"]["train_sha256"] != expected_hashes["math_sft_2048/train.jsonl"]
            or sft_report["seed"] != 42 or sft_report["lr"] != 1e-4 or sft_report["samples_per_step"] != 2):
        raise ValueError("Expected the 2,048-example SFT recipe and its exact training set.")
    for name in ("data/train.jsonl", "data/probe.jsonl"):
        if digest(ROOT / name) != expected_hashes[name]:
            raise ValueError(f"Validation exclusion mismatch for {name}.")
    if (digest(model / "model.safetensors") != WEIGHTS_SHA256
            or digest(model / "tokenizer.json") != TOKENIZER_SHA256):
        raise ValueError("Expected the pinned Qwen2.5-1.5B-Instruct weights and tokenizer.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA device is required.")
    print(f"Matches published SFT checkpoint: {sha == PUBLISHED_SFT_SHA256}", flush=True)
    return dataset, sha


def train(args, seed, dataset, sft_sha):
    runs = sorted(args.output.glob(f"train-seed-{seed}-attempt-*"))
    for directory in reversed(runs):
        report_file = directory / "report.json"
        if report_file.is_file() and read(report_file)["updates"] == STEPS[-1]:
            print(f"Using completed run {directory}", flush=True)
            break
    else:
        directory = args.output / f"train-seed-{seed}-attempt-{len(runs) + 1:02d}"
        command = [
            sys.executable, "-u", str(ROOT / "train_grpo.py"), "train",
            "--model-dir", str(args.model_dir), "--sft-run", str(args.sft_run),
            "--run-dir", str(directory), "--seed", str(seed), "--steps", str(STEPS[-1]),
            "--max-prompts", str(PROMPT_LIMIT), "--answer-format", "explicit",
            "--save-steps", "8", "32", *(str(step) for step in STEPS[:-1]),
        ]
        log = directory.with_suffix(".log")
        print(f"Starting seed {seed} | {log}", flush=True)
        with log.open("a", encoding="utf-8") as stream, subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace",
        ) as process:
            for line in process.stdout:
                stream.write(line)
                stream.flush()
                print(line, end="", flush=True)
            if process.wait():
                raise RuntimeError(f"Seed {seed} stopped before completing. See {log}.")
    report = read(directory / "report.json")
    expected = {"stage": "train", "seed": seed, "updates": STEPS[-1],
                "requested_updates": STEPS[-1], "dataset": dataset,
                "model_sha256": WEIGHTS_SHA256, "group_size": 4,
                "max_prompts": PROMPT_LIMIT, "max_new_tokens": TOKEN_LIMIT,
                "answer_format": "explicit", "settings": SETTINGS}
    if (any(report[key] != value for key, value in expected.items())
            or report["initial_math_sft"]["adapter_sha256"] != sft_sha):
        raise ValueError(f"Run {directory} does not match the fixed protocol.")
    paths = {}
    for step in STEPS:
        adapter = directory / f"step-{step}"
        actual_sha = digest(adapter / "adapter_model.safetensors")
        if actual_sha != report["checkpoints"][str(step)]:
            raise ValueError(f"Checkpoint hash mismatch: {adapter}")
        paths[step] = (adapter, actual_sha)
    return directory, report, paths


def training_diagnostics(run_dir, report):
    groups = lines(run_dir / "groups.jsonl")
    updates = lines(run_dir / "steps.jsonl")
    if (len(groups) != report["rollouts"]["groups"]
            or [row["step"] for row in updates] != list(range(1, STEPS[-1] + 1))):
        raise ValueError("Incomplete or inconsistent rollout and optimizer logs.")
    spans = {}
    previous_step = previous_group = 0
    for step in STEPS:
        end_group = updates[step - 1]["group"]
        block = groups[previous_group:end_group]
        optimizer_steps = updates[previous_step:step]
        rewards = [reward for row in block for reward in row["rewards"]]
        spans[f"{previous_step + 1}-{step}"] = {
            "groups": len(block),
            "mixed_fraction": sum(row["kind"] == "mixed" for row in block) / len(block),
            "mean_reward": mean(rewards),
            "mean_sample_kl": mean(row["mean_sample_kl"] for row in optimizer_steps),
            "max_sample_kl": max(row["mean_sample_kl"] for row in optimizer_steps),
            "completion_tokens": sum(item["tokens"] for row in block for item in row["completions"]),
        }
        previous_step, previous_group = step, end_group
    return {"run": str(run_dir), "total_seconds": report["seconds"], "checkpoints": report["checkpoints"],
            "step64_matches_previous": report["checkpoints"]["64"] == PREVIOUS_STEP64[report["seed"]],
            "rollouts": report["rollouts"], "spans": spans}


def evaluate(args, dataset, sft_sha, paths, split, selected_steps):
    directory = ROOT / split
    manifest = read(directory / "manifest.json")
    pairs = directory / "pairs.jsonl"
    rows = lines(pairs)
    ids = [row["id"] for row in rows]
    if len(ids) != manifest["count"] or len(ids) != len(set(ids)) or digest(pairs) != manifest["pairs_sha256"]:
        raise ValueError(f"Unexpected validation or test rows in {directory}.")
    protocol = {"model": MODEL, "revision": REVISION, "model_sha256": WEIGHTS_SHA256,
                "tokenizer_sha256": TOKENIZER_SHA256, "holdout": manifest,
                "prompt_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest(),
                "scorer_sha256": digest(ROOT / "math_data.py"),
                "generation_sha256": digest(ROOT / "verify_grpo.py"),
                "SFT_sha256": sft_sha, "batch_size": BATCH_SIZE, "max_new_tokens": TOKEN_LIMIT,
                "decoding": "greedy", "torch": torch.__version__, "dtype": "torch.bfloat16",
                "gpu": torch.cuda.get_device_name(0), "peft": peft.__version__,
                "transformers": transformers.__version__}
    candidates = {"sft2048": (None, None)}
    for seed in SEEDS:
        for step in selected_steps:
            candidates[f"seed{seed}-step{step}"] = paths[seed][step]
    split_output = args.output / split
    split_output.mkdir(exist_ok=True)
    predictions = {}
    for label, (_, checkpoint_sha) in candidates.items():
        path = split_output / f"{label}.json"
        if path.is_file():
            cached = read(path)
            if (cached["protocol"] != protocol or cached["adapter_sha256"] != checkpoint_sha
                    or [row["id"] for row in cached["examples"]] != ids):
                raise ValueError(f"Cannot reuse {path}: prediction metadata differs.")
            predictions[label] = cached["examples"]
    if len(predictions) < len(candidates):
        device = torch.device("cuda:0")
        tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
        tokenizer.padding_side = "left"
        config = transformers.AutoConfig.from_pretrained(args.model_dir, local_files_only=True)
        if not config.use_sliding_window:
            config.sliding_window = None
        model = transformers.AutoModelForCausalLM.from_pretrained(
            args.model_dir, config=config, local_files_only=True, use_safetensors=True,
            torch_dtype=torch.bfloat16, attn_implementation="eager",
        ).to(device)
        merged, start = merge_math_sft(model, args.sft_run, dataset)
        merged.eval()
        if start["adapter_sha256"] != sft_sha:
            raise ValueError("SFT merge produced an unexpected checkpoint identity.")
        reference = verify_reference(merged, tokenizer, device, None)
        for label, (adapter, checkpoint_sha) in candidates.items():
            if label in predictions:
                continue
            policy = merged
            if adapter is not None:
                policy = peft.PeftModel.from_pretrained(merged, adapter, adapter_name="warm", local_files_only=True)
                policy.eval()
                verify_reference(policy, tokenizer, device, reference)
            examples = generate(policy, tokenizer, rows, BATCH_SIZE, TOKEN_LIMIT, device, label)
            write(split_output / f"{label}.json",
                  {"protocol": protocol, "adapter_sha256": checkpoint_sha, "examples": examples})
            predictions[label] = examples
            if adapter is not None:
                merged = clean_unloaded_model(policy.unload()).eval()
                del policy
    summary = {"protocol": protocol, "checkpoint_metrics": {label: score(predictions[label]) for label in candidates},
               "vs_sft": {label: paired(predictions["sft2048"], predictions[label])
                          for label in candidates if label != "sft2048"},
               "vs_step64": {f"seed{seed}-step{step}": paired(predictions[f"seed{seed}-step64"],
                                                           predictions[f"seed{seed}-step{step}"])
                             for seed in SEEDS for step in selected_steps
                             if step != 64 and 64 in selected_steps}}
    write(split_output / "summary.json", summary)
    print(f"{split} scores: {json.dumps(summary['checkpoint_metrics'])}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--sft-run", type=Path, default=ROOT / "runs/math-sft-1024")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/grpo-update-budget-v1")
    args = parser.parse_args()
    args.model_dir, args.sft_run, args.output = (path.resolve() for path in (args.model_dir, args.sft_run, args.output))
    print(f"Checking published SFT start and model: {args.sft_run} | {args.model_dir}", flush=True)
    dataset, sft_sha = input_checks(args.model_dir, args.sft_run)
    args.output.mkdir(parents=True, exist_ok=True)
    training, paths = {}, {}
    for seed in SEEDS:
        directory, report, paths[seed] = train(args, seed, dataset, sft_sha)
        training[str(seed)] = training_diagnostics(directory, report)
        write(args.output / "training-summary.json", training)
    validation = evaluate(args, dataset, sft_sha, paths, "budget_dev", STEPS)
    # Keep this test comparison fixed in advance and evaluate both last checkpoints.
    final = evaluate(args, dataset, sft_sha, paths, "remaining_holdout", (64, 256))
    write(args.output / "summary.json",
          {"sft_start_matches_published": sft_sha == PUBLISHED_SFT_SHA256,
           "training": training, "validation": validation, "fixed_test": final})
    print(f"Completed: {args.output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
