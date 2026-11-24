"""Compare the frozen base and the fixed step-128 DPO adapter on official validation pairs."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

import torch

from preference_data import MAX_TOKENS, MODEL_REVISION, MODEL_SHA256, ROOT, TOKENIZER_SHA256, digest, encode_pair, load_pairs
from train_dpo import pair_stats, sequence_logps


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(rows):
    def correct(row, model):
        return row[f"{model}_chosen"] > row[f"{model}_rejected"]

    fixed = [row["source_line"] for row in rows if not correct(row, "reference") and correct(row, "policy")]
    regressed = [row["source_line"] for row in rows if correct(row, "reference") and not correct(row, "policy")]
    return {"pairs": len(rows),
            "base_prefers_chosen": sum(correct(row, "reference") for row in rows),
            "dpo_prefers_chosen": sum(correct(row, "policy") for row in rows),
            "fixed": fixed, "regressed": regressed, "delta_correct": len(fixed) - len(regressed),
            "positive_relative_margin": sum(row["margin"] > 0 for row in rows),
            "mean_relative_margin": mean(row["margin"] for row in rows),
            "base_mean_dpo_loss": math.log(2), "dpo_mean_loss": mean(row["loss"] for row in rows)}


@torch.inference_mode()
def evaluate(model, tokenizer, rows, beta, device):
    cases = []
    for row in rows:
        pair = encode_pair(tokenizer, row)
        if any(len(item["labels"]) > MAX_TOKENS for item in pair):
            raise ValueError(f"Validation pair exceeds the sequence limit: {row['source_line']}")
        with model.disable_adapter():
            reference = sequence_logps(model, pair, tokenizer.pad_token_id, device)
        policy = sequence_logps(model, pair, tokenizer.pad_token_id, device)
        stats = pair_stats(policy, reference, beta)
        if not all(math.isfinite(value) for value in stats.values()):
            raise ValueError(f"Non-finite preference score: {row['source_line']}")
        cases.append({"source_line": row["source_line"], "within_training_topics": row["within_training_topics"], **stats})
    return cases


def main():
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--dpo-run", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "validation_pairs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    training = read(args.dpo_run / "training.json")
    train_rows, train_manifest = load_pairs(ROOT / "data")
    adapter = args.dpo_run / "step-128"
    weights = digest(adapter / "adapter_model.safetensors")
    if (training["steps"] != 128 or training["pairs_seen"] != len(train_rows)
            or training["model_sha256"] != MODEL_SHA256 or training["model_revision"] != MODEL_REVISION
            or training["training_data"] != train_manifest or training["checkpoints"]["128"] != weights):
        raise ValueError("Use the recorded 128-update DPO checkpoint and its training data.")
    path = args.data_dir / "pairs.jsonl"
    manifest = read(args.data_dir / "manifest.json")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    ids = {row["source_line"] for row in rows}
    if (manifest["split"] != "val" or manifest["source_sha256"] != train_manifest["source_sha256"]
            or manifest["revision"] != train_manifest["revision"] or digest(path) != manifest["pairs_sha256"]
            or not (0 < len(rows) == len(ids) == manifest["pairs"])
            or sum(row["within_training_topics"] for row in rows) != manifest["within_training_topics"]
            or ids.intersection(row["source_line"] for row in train_rows)):
        raise ValueError("Validation data fails its source or split checks.")
    if (digest(args.model_dir / "model.safetensors") != MODEL_SHA256
            or digest(args.model_dir / "tokenizer.json") != TOKENIZER_SHA256):
        raise ValueError("Use the pinned Qwen checkpoint and tokenizer.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The evaluation requires a CUDA GPU with BF16 support.")

    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    config = AutoConfig.from_pretrained(args.model_dir, local_files_only=True)
    if not config.use_sliding_window:
        config.sliding_window = None
    base = AutoModelForCausalLM.from_pretrained(
        args.model_dir, config=config, local_files_only=True, use_safetensors=True,
        torch_dtype=torch.bfloat16, attn_implementation="eager",
    ).to(device)
    model = PeftModel.from_pretrained(base, adapter, local_files_only=True).eval()
    cases = evaluate(model, tokenizer, rows, training["beta"], device)
    in_topic = [row for row in cases if row["within_training_topics"]]
    metrics = {"all_validation_pairs": summarize(cases),
               "within_training_topics": summarize(in_topic) if in_topic else {"pairs": 0}}
    report = {"protocol": {"model_revision": MODEL_REVISION, "model_sha256": MODEL_SHA256,
                           "tokenizer_sha256": TOKENIZER_SHA256, "adapter_sha256": weights, "DPO_step": 128,
                           "beta": training["beta"], "dtype": "torch.bfloat16", "attention": "eager",
                           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(device), "data": manifest},
              "metrics": metrics, "pairs": cases}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({"report_file": str(args.output), "metrics": metrics}, indent=2), flush=True)


if __name__ == "__main__":
    main()
