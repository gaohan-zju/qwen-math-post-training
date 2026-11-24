"""Train a math SFT adapter on disjoint GSM8K solutions before GRPO."""

import argparse
import json
from pathlib import Path
import random
from time import perf_counter

import torch

from math_data import ROOT, SYSTEM, digest
from tokenize_sft import IGNORE_INDEX, encode_sample
from train_grpo import MODEL, REVISION, TARGETS, TOKENIZER_SHA256, WEIGHTS_SHA256


def read_training(tokenizer, seed, data=ROOT / "math_sft"):
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    path = data / "train.jsonl"
    if digest(path) != manifest["train_sha256"]:
        raise ValueError("Unexpected math SFT data hash.")
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    if len(rows) != manifest["count"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Unexpected SFT dataset count or duplicate IDs.")
    random.Random(seed).shuffle(rows)
    encoded = []
    for row in rows:
        if row["messages"][0] != {"role": "system", "content": SYSTEM}:
            raise ValueError("SFT and GRPO prompts must use the same instructions.")
        batch = encode_sample(tokenizer, row)
        count = sum(token != IGNORE_INDEX for token in batch["labels"])
        if len(batch["labels"]) > manifest["max_tokens"] or count > manifest["max_answer_tokens"]:
            raise ValueError(f"Unexpected SFT sequence length at {row['id']}.")
        encoded.append((row["id"], batch, count))
    return encoded, manifest


def sample_loss(model, features, device):
    batch = {name: torch.tensor([values], dtype=torch.long, device=device) for name, values in features.items()}
    return model(**batch, use_cache=False).loss


def train(model, rows, manifest, args, device):
    trainable = {name: item for name, item in model.named_parameters() if item.requires_grad}
    initial = {name: weight.detach().cpu().clone() for name, weight in trainable.items()}
    optimizer = torch.optim.AdamW(trainable.values(), lr=args.lr, weight_decay=0.0)
    model.print_trainable_parameters()
    args.run_dir.mkdir(parents=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    with torch.no_grad():
        model.eval()
        probe_before = sample_loss(model, rows[0][1], device).item()
    model.train()
    checkpoints = {}
    with (args.run_dir / "steps.jsonl").open("w", encoding="utf-8") as stream:
        for step in range(1, args.steps + 1):
            start = (step - 1) * args.samples_per_step
            group = rows[start:start + args.samples_per_step]
            tokens = sum(row[2] for row in group)
            accumulated = 0.0
            optimizer.zero_grad(set_to_none=True)
            for _, features, count in group:
                loss = sample_loss(model, features, device) * (count / tokens)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite SFT loss at step {step}.")
                loss.backward()
                accumulated += loss.item()
            norm = torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0, error_if_nonfinite=True).item()
            optimizer.step()
            print(json.dumps({"step": step, "sample_ids": [row[0] for row in group], "loss": accumulated,
                              "supervised_tokens": tokens, "grad_norm": norm}), file=stream, flush=True)
            if step == 1 or step % 32 == 0 or step == args.steps:
                print(f"SFT step {step}/{args.steps} | loss={accumulated:.4f} | grad_norm={norm:.4f}", flush=True)
            if step in {64, 128, args.steps}:
                path = args.run_dir / f"step-{step}"
                model.save_pretrained(path, safe_serialization=True)
                checkpoints[str(step)] = digest(path / "adapter_model.safetensors")
    with torch.no_grad():
        model.eval()
        probe_after = sample_loss(model, rows[0][1], device).item()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    changed = sum(not torch.equal(weight.detach().cpu(), initial[name]) for name, weight in trainable.items())
    report = {"stage": "math-sft", "dataset": manifest, "model": MODEL, "model_revision": REVISION,
              "model_sha256": WEIGHTS_SHA256, "seed": args.seed, "lr": args.lr, "steps": args.steps,
              "samples_per_step": args.samples_per_step, "samples_seen": args.steps * args.samples_per_step,
              "changed_adapter_tensors": changed, "checkpoints": checkpoints,
              "training_sample_probe": {"id": rows[0][0], "before_loss": probe_before, "after_loss": probe_after},
              "dtype": str(next(model.parameters()).dtype), "seconds": round(perf_counter() - started, 2),
              "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 1024 ** 2, 2)
              if device.type == "cuda" else None}
    (args.run_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if not changed:
        raise SystemExit("No adapter tensors changed.")


def main():
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "math_sft")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/math-sft-256")
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--samples-per-step", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.steps < 1 or args.samples_per_step < 1 or not 0 < args.lr < float("inf") or args.run_dir.exists():
        parser.error("Use valid training parameters and a fresh run directory.")
    if (digest(args.model_dir / "tokenizer.json") != TOKENIZER_SHA256
            or digest(args.model_dir / "model.safetensors") != WEIGHTS_SHA256):
        raise ValueError("Use the pinned Qwen2.5-1.5B checkpoint.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Run with the existing BF16 CUDA environment.")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    rows, manifest = read_training(tokenizer, args.seed, args.data_dir)
    if args.steps * args.samples_per_step > len(rows):
        parser.error("The requested steps consume more than the bundled samples.")
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    config = AutoConfig.from_pretrained(args.model_dir, local_files_only=True)
    if not config.use_sliding_window:
        config.sliding_window = None
    base = AutoModelForCausalLM.from_pretrained(
        args.model_dir, config=config, local_files_only=True, use_safetensors=True,
        torch_dtype=torch.bfloat16, attn_implementation="eager",
    ).to(device)
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.0,
                                          target_modules=TARGETS))
    train(model, rows, manifest, args, device)


if __name__ == "__main__":
    main()
