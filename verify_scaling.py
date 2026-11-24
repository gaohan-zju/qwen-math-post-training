"""Validate the seed and SFT-budget runs on one fresh GSM8K confirmation set."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from math_data import ROOT, SYSTEM, digest
from train_grpo import MODEL, REVISION, TOKENIZER_SHA256, WEIGHTS_SHA256, clean_unloaded_model, merge_math_sft
from verify_grpo import generate, paired, read, score, write
from verify_math_chain import verify_reference

FAMILIES = {
    512: ("math-sft-256", "sft512", {"sft512_grpo42": ("math-sft-grpo-64", 42),
                                     "sft512_grpo43": ("math-sft-grpo-64-seed43", 43)}),
    2048: ("math-sft-1024", "sft2048", {"sft2048_grpo42": ("math-sft-1024-grpo-64", 42)}),
}


def checkpoint(path, step, report):
    directory = path / f"step-{step}"
    sha = digest(directory / "adapter_model.safetensors")
    if (report["model_sha256"] != WEIGHTS_SHA256 or report["changed_adapter_tensors"] < 1
            or sha != report["checkpoints"][str(step)]):
        raise ValueError(f"Unexpected checkpoint or training report at {path}.")
    return directory, sha


def build_plan(root):
    runs = root / "runs"
    baseline = read(runs / "math-sft-grpo-64/report.json")
    common_rl = {key: baseline[key] for key in ("dataset", "group_size", "answer_format", "max_new_tokens",
                                              "max_prompts", "settings", "requested_updates", "updates", "dtype")}
    if (common_rl["answer_format"] != "explicit" or common_rl["updates"] != 64
            or common_rl["requested_updates"] != 64 or common_rl["dtype"] != "torch.bfloat16"):
        raise ValueError("Expected the recorded 64-update explicit GRPO recipe.")
    plans, costs, hashes = [], {}, {}
    common_sft = None
    small_data = (root / "math_sft/train.jsonl").read_bytes()
    if not (root / "math_sft_2048/train.jsonl").read_bytes().startswith(small_data):
        raise ValueError("The expanded SFT set must contain the exact original 512 rows.")
    for size, (run_name, label, grpo_runs) in FAMILIES.items():
        sft_path = runs / run_name
        sft = read(sft_path / "report.json")
        data_dir = root / ("math_sft" if size == 512 else "math_sft_2048")
        current_sft = {key: sft[key] for key in ("seed", "lr", "samples_per_step", "dtype", "model_sha256")}
        if common_sft is None:
            common_sft = current_sft
        if (sft["stage"] != "math-sft" or current_sft != common_sft or sft["seed"] != 42
                or sft["steps"] != size // 2 or sft["samples_per_step"] != 2 or sft["samples_seen"] != size
                or sft["dataset"] != read(data_dir / "manifest.json")
                or sft["dataset"]["train_sha256"] != digest(data_dir / "train.jsonl")):
            raise ValueError(f"Unexpected math SFT budget or training data at {sft_path}.")
        _, sft_sha = checkpoint(sft_path, sft["steps"], sft)
        start = {"adapter_sha256": sft_sha, "steps": sft["steps"], "samples_seen": size,
                 "train_sha256": sft["dataset"]["train_sha256"], "merged_dtype": "torch.bfloat16"}
        hashes[label] = [sft_sha]
        costs[label] = {"sft_samples": size, "sft_updates": sft["steps"], "sft_seconds": sft["seconds"],
                        "sft_peak_allocated_mib": sft["peak_allocated_mib"]}
        candidates = {}
        for grpo_label, (grpo_name, seed) in grpo_runs.items():
            path = runs / grpo_name
            report = read(path / "report.json")
            if (report["stage"] != "train" or report["seed"] != seed or report["initial_math_sft"] != start
                    or {key: report[key] for key in common_rl} != common_rl):
                raise ValueError(f"Unexpected GRPO recipe, seed, or SFT start at {path}.")
            adapter, sha = checkpoint(path, 64, report)
            hashes[grpo_label] = [sft_sha, sha]
            candidates[grpo_label] = adapter
            rollout = report["rollouts"]
            costs[grpo_label] = {**costs[label], "grpo_seed": seed, "grpo_updates": report["updates"],
                                 "grpo_seconds": report["seconds"], "grpo_groups": rollout["groups"],
                                 "grpo_mixed_groups": rollout["mixed"], "grpo_answers": rollout["total_answers"],
                                 "grpo_mean_completion_tokens": rollout["mean_completion_tokens"],
                                 "grpo_peak_allocated_mib": report["peak_allocated_mib"],
                                 "total_training_seconds": round(sft["seconds"] + report["seconds"], 2)}
        plans.append((label, sft_path, start, candidates))
    return plans, costs, hashes, common_rl["dataset"]


def load_holdout(root):
    data = root / "scaling_holdout"
    manifest = read(data / "manifest.json")
    previous = hashlib.sha256((root / "holdout/pairs.jsonl").read_bytes()
                              + (root / "confirm/pairs.jsonl").read_bytes()).hexdigest()
    if digest(data / "pairs.jsonl") != manifest["pairs_sha256"] or previous != manifest["excluded_holdout_sha256"]:
        raise ValueError("The new or previously used holdout files differ from the expected hashes.")
    with (data / "pairs.jsonl").open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    if len(rows) != manifest["count"] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Unexpected number of holdout rows or duplicate IDs.")
    return rows, manifest


def main():
    import peft
    import transformers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/scaling-holdout-128")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use the existing BF16 CUDA environment.")
    if (digest(args.model_dir / "model.safetensors") != WEIGHTS_SHA256
            or digest(args.model_dir / "tokenizer.json") != TOKENIZER_SHA256):
        raise ValueError("Use the pinned Qwen checkpoint.")
    plans, costs, hashes, dataset = build_plan(ROOT)
    rows, manifest = load_holdout(ROOT)
    ids = [row["id"] for row in rows]
    device = torch.device("cuda:0")
    limit = 256
    protocol = {"model": MODEL, "revision": REVISION, "model_sha256": WEIGHTS_SHA256,
                "tokenizer_sha256": TOKENIZER_SHA256, "prompt_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest(),
                "holdout": manifest, "evaluator_sha256": digest(Path(__file__)),
                "scorer_sha256": digest(ROOT / "math_data.py"), "generation_sha256": digest(ROOT / "verify_grpo.py"),
                "max_new_tokens": limit, "batch_size": args.batch_size, "decoding": "greedy",
                "dtype": "torch.bfloat16", "gpu": torch.cuda.get_device_name(device),
                "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}
    args.run_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for label, order in hashes.items():
        path = args.run_dir / f"{label}.json"
        if path.is_file():
            existing = read(path)
            if (existing["protocol"] != protocol or existing["weight_order"] != order
                    or [row["id"] for row in existing["examples"]] != ids):
                raise ValueError(f"Existing {path} belongs to a different protocol or checkpoint.")
            results[label] = existing["examples"]
            print(f"Using existing {path}", flush=True)

    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    tokenizer.padding_side = "left"

    def evaluate(label, model):
        examples = generate(model, tokenizer, rows, args.batch_size, limit, device, label)
        write(args.run_dir / f"{label}.json", {"protocol": protocol, "weight_order": hashes[label], "examples": examples})
        results[label] = examples

    for label, sft_path, expected_start, candidates in plans:
        if all(name in results for name in (label, *candidates)):
            continue
        config = transformers.AutoConfig.from_pretrained(args.model_dir, local_files_only=True)
        if not config.use_sliding_window:
            config.sliding_window = None
        model = transformers.AutoModelForCausalLM.from_pretrained(
            args.model_dir, config=config, local_files_only=True, use_safetensors=True,
            torch_dtype=torch.bfloat16, attn_implementation="eager",
        ).to(device)
        merged, start = merge_math_sft(model, sft_path, dataset)
        if start != expected_start:
            raise ValueError("Merged SFT provenance differs from the recorded GRPO start.")
        merged.eval()
        reference = verify_reference(merged, tokenizer, device, None)
        if label not in results:
            evaluate(label, merged)
        for name, adapter_path in candidates.items():
            if name in results:
                continue
            warm = peft.PeftModel.from_pretrained(merged, adapter_path, adapter_name="warm", local_files_only=True)
            warm.eval()
            verify_reference(warm, tokenizer, device, reference)
            evaluate(name, warm)
            merged = clean_unloaded_model(warm.unload()).eval()
            del warm
        del model, merged, reference

    comparisons = (("sft512_to_grpo42", "sft512", "sft512_grpo42"),
                   ("sft512_to_grpo43", "sft512", "sft512_grpo43"),
                   ("grpo_seed42_to_43", "sft512_grpo42", "sft512_grpo43"),
                   ("sft512_to_sft2048", "sft512", "sft2048"),
                   ("sft2048_to_grpo42", "sft2048", "sft2048_grpo42"),
                   ("grpo512_to_grpo2048", "sft512_grpo42", "sft2048_grpo42"))
    summary = {"protocol": protocol, "checkpoint_metrics": {name: score(results[name]) for name in hashes},
               "comparisons": {name: paired(results[first], results[second]) for name, first, second in comparisons},
               "training_costs": costs}
    write(args.run_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
