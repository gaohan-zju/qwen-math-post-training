"""Check base, direct GRPO, math SFT, and SFT-to-GRPO on fresh GSM8K questions."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from math_data import ROOT, SYSTEM, digest
from train_grpo import MODEL, REVISION, TOKENIZER_SHA256, WEIGHTS_SHA256, clean_unloaded_model, merge_math_sft
from verify_grpo import check_pair, generate, paired, read, score, write


def warm_checkpoint(sft_path, cold_path, warm_path):
    sft, cold, warm = (read(path / "report.json") for path in (sft_path, cold_path, warm_path))
    keys = ("dataset", "seed", "settings", "group_size", "max_new_tokens", "max_prompts", "requested_updates",
            "updates", "answer_format", "model_sha256")
    if any(cold[key] != warm[key] for key in keys) or warm["answer_format"] != "explicit" or warm["updates"] != 64:
        raise ValueError("The direct and warm GRPO runs differ in another training setting.")
    start = warm["initial_math_sft"]
    sft_step = str(sft["steps"])
    sft_weights = sft_path / f"step-{sft_step}" / "adapter_model.safetensors"
    warm_weights = warm_path / "step-64" / "adapter_model.safetensors"
    if (sft["stage"] != "math-sft" or sft["model_sha256"] != WEIGHTS_SHA256
            or warm["stage"] != "train" or warm["model_sha256"] != WEIGHTS_SHA256
            or sft["checkpoints"][sft_step] != start["adapter_sha256"]
            or digest(sft_weights) != start["adapter_sha256"] or start["steps"] != sft["steps"]
            or start["samples_seen"] != sft["samples_seen"] or start["merged_dtype"] != "torch.bfloat16"
            or start["train_sha256"] != sft["dataset"]["train_sha256"]
            or digest(warm_weights) != warm["checkpoints"]["64"]):
        raise ValueError("The SFT checkpoint or warm GRPO weights fail provenance checks.")
    return warm_weights.parent, warm["checkpoints"]["64"], start, warm["dataset"]


def verify_reference(model, tokenizer, device, before):
    batch = tokenizer("Check the frozen SFT start.", return_tensors="pt").to(device)
    with torch.inference_mode():
        if before is None:
            return model(**batch, use_cache=False, logits_to_keep=1).logits
        if set(model.peft_config) != {"warm"}:
            raise RuntimeError("Expected exactly one live GRPO adapter after attaching it.")
        with model.disable_adapter():
            disabled = model(**batch, use_cache=False, logits_to_keep=1).logits
        if not torch.equal(disabled, before):
            raise RuntimeError("Disabling the GRPO adapter did not restore the merged SFT logits.")
    print("Verified one live GRPO adapter and exact restoration of the SFT reference logits.", flush=True)


def main():
    import peft
    import transformers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--run-dir", default=ROOT / "runs/math-chain-confirm-128", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Use a positive batch size.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use the existing BF16 CUDA environment.")
    if (digest(args.model_dir / "model.safetensors") != WEIGHTS_SHA256
            or digest(args.model_dir / "tokenizer.json") != TOKENIZER_SHA256):
        raise ValueError("Use the pinned Qwen checkpoint.")
    direct = ROOT / "runs/grpo-64-explicit"
    sft = ROOT / "runs/math-sft-256"
    cold_path, cold_sha = check_pair({"strict": ROOT / "runs/grpo-64", "explicit": direct})["explicit"]
    warm_path, warm_sha, start, dataset = warm_checkpoint(sft, direct, ROOT / "runs/math-sft-grpo-64")
    holdout_path = ROOT / "confirm/pairs.jsonl"
    manifest = read(ROOT / "confirm/manifest.json")
    if (digest(holdout_path) != manifest["pairs_sha256"]
            or digest(ROOT / "holdout/pairs.jsonl") != manifest["excluded_holdout_sha256"]):
        raise ValueError("Unexpected confirmation set or original holdout hash.")
    with holdout_path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    ids = [row["id"] for row in rows]
    if len(ids) != manifest["count"] or len(set(ids)) != len(ids):
        raise ValueError("Unexpected confirmation count or duplicate IDs.")

    args.run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    limit = 256
    protocol = {"model": MODEL, "revision": REVISION, "model_sha256": WEIGHTS_SHA256,
                "tokenizer_sha256": TOKENIZER_SHA256, "prompt_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest(),
                "scorer_sha256": digest(ROOT / "math_data.py"), "generation_sha256": digest(ROOT / "verify_grpo.py"),
                "evaluator_sha256": digest(Path(__file__)), "holdout": manifest, "decoding": "greedy",
                "max_new_tokens": limit, "batch_size": args.batch_size, "dtype": "torch.bfloat16",
                "gpu": torch.cuda.get_device_name(device), "torch": torch.__version__,
                "transformers": transformers.__version__, "peft": peft.__version__}
    hashes = {"base": [], "direct_grpo": [cold_sha], "math_sft": [start["adapter_sha256"]],
              "sft_grpo": [start["adapter_sha256"], warm_sha]}
    results = {}

    def record(label, model, tokenizer):
        if label in results:
            return
        examples = generate(model, tokenizer, rows, args.batch_size, limit, device, label)
        result = {"protocol": protocol, "weight_order": hashes[label], "examples": examples}
        if label == "sft_grpo":
            result["reference_logits_verified"] = True
        write(args.run_dir / f"{label}.json", result)
        results[label] = examples

    for label, weights in hashes.items():
        path = args.run_dir / f"{label}.json"
        if path.is_file():
            previous = read(path)
            if (previous["protocol"] != protocol or previous["weight_order"] != weights
                    or [row["id"] for row in previous["examples"]] != ids
                    or (label == "sft_grpo" and not previous.get("reference_logits_verified"))):
                raise ValueError(f"Existing {path} uses a different protocol or checkpoints.")
            results[label] = previous["examples"]
    if len(results) < len(hashes):
        config = transformers.AutoConfig.from_pretrained(args.model_dir, local_files_only=True)
        if not config.use_sliding_window:
            config.sliding_window = None
        base = transformers.AutoModelForCausalLM.from_pretrained(
            args.model_dir, config=config, local_files_only=True, use_safetensors=True,
            torch_dtype=torch.bfloat16, attn_implementation="eager",
        ).to(device)
        base.eval()
        tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
        tokenizer.padding_side = "left"
        record("base", base, tokenizer)
        if "direct_grpo" not in results:
            direct_model = peft.PeftModel.from_pretrained(base, cold_path, adapter_name="direct", local_files_only=True)
            direct_model.eval()
            record("direct_grpo", direct_model, tokenizer)
            base = clean_unloaded_model(direct_model.unload())
            del direct_model
        if "math_sft" not in results or "sft_grpo" not in results:
            merged, actual_start = merge_math_sft(base, sft, dataset)
            if actual_start != start:
                raise ValueError("Merged SFT provenance differs from the saved warm run.")
            merged.eval()
            reference_logits = verify_reference(merged, tokenizer, device, None)
            record("math_sft", merged, tokenizer)
            warm = peft.PeftModel.from_pretrained(merged, warm_path, adapter_name="warm", local_files_only=True)
            warm.eval()
            verify_reference(warm, tokenizer, device, reference_logits)
            record("sft_grpo", warm, tokenizer)
    summary = {"protocol": protocol, "reference_logits_verified": True,
               "checkpoint_metrics": {label: score(results[label]) for label in hashes},
               "base_to_direct_grpo": paired(results["base"], results["direct_grpo"]),
               "base_to_math_sft": paired(results["base"], results["math_sft"]),
               "math_sft_to_sft_grpo": paired(results["math_sft"], results["sft_grpo"]),
               "direct_to_sft_grpo": paired(results["direct_grpo"], results["sft_grpo"])}
    write(args.run_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
