"""Inspect public preference pairs or train a Qwen LoRA with the DPO loss."""

import argparse
import json
import math
from pathlib import Path
import random
from time import perf_counter

import torch
import torch.nn.functional as F

from preference_data import (IGNORE_INDEX, MAX_TOKENS, MODEL_REVISION, MODEL_SHA256,
                             ROOT, TOKENIZER_SHA256, digest, encode_pair, load_pairs)


def sequence_logps(model, pair, pad_id, device):
    """Return summed log-probabilities for chosen and rejected answer tokens."""
    width = max(len(item["input_ids"]) for item in pair)
    batch = {}
    for key, pad in (("input_ids", pad_id), ("attention_mask", 0), ("labels", IGNORE_INDEX)):
        batch[key] = torch.tensor([item[key] + [pad] * (width - len(item[key])) for item in pair],
                                  dtype=torch.long, device=device)
    labels = batch.pop("labels")[:, 1:]
    logits = model(**batch, use_cache=False).logits[:, :-1]
    nll = F.cross_entropy(logits.float().transpose(1, 2), labels,
                          ignore_index=IGNORE_INDEX, reduction="none")
    return -nll.sum(dim=-1)


def preference_loss(policy, reference, beta):
    margin = (policy[0] - policy[1]) - (reference[0] - reference[1])
    return -F.logsigmoid(beta * margin), margin


def pair_stats(policy, reference, beta):
    loss, margin = preference_loss(policy, reference, beta)
    return {"policy_chosen": policy[0].item(), "policy_rejected": policy[1].item(),
            "reference_chosen": reference[0].item(), "reference_rejected": reference[1].item(),
            "margin": margin.item(), "loss": loss.item()}


def train(model, pairs, pad_id, args, manifest, device):
    trainable = {name: param for name, param in model.named_parameters() if param.requires_grad}
    before_weights = {name: param.detach().cpu().clone() for name, param in trainable.items()}
    optimizer = torch.optim.AdamW(trainable.values(), lr=args.lr, weight_decay=0.0)
    args.run_dir.mkdir(parents=True)
    model.print_trainable_parameters()
    snapshots = {8, 64, args.steps}
    logs = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    with (args.run_dir / "steps.jsonl").open("w", encoding="utf-8") as log_file:
        for step in range(1, args.steps + 1):
            offset = (step - 1) * args.pairs_per_step
            loss_sum = margin_sum = 0.0
            source_lines = []
            optimizer.zero_grad(set_to_none=True)
            for row, pair in pairs[offset:offset + args.pairs_per_step]:
                model.eval()
                with torch.no_grad(), model.disable_adapter():
                    reference = sequence_logps(model, pair, pad_id, device)
                model.train()
                policy = sequence_logps(model, pair, pad_id, device)
                loss, margin = preference_loss(policy, reference, args.beta)
                value = loss.item()
                if not math.isfinite(value):
                    raise RuntimeError(f"Non-finite DPO loss at step {step}.")
                if step == 1 and not source_lines:
                    probe_before = pair_stats(policy.detach(), reference, args.beta)
                    probe_reference = reference
                (loss / args.pairs_per_step).backward()
                source_lines.append(row["source_line"])
                loss_sum += value
                margin_sum += margin.item()
            norm = torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            item = {"step": step, "pair_source_lines": source_lines, "loss": loss_sum / args.pairs_per_step,
                    "margin": margin_sum / args.pairs_per_step, "grad_norm": norm.item()}
            logs.append(item)
            print(json.dumps(item), file=log_file, flush=True)
            if step == 1 or step % 8 == 0 or step == args.steps:
                print(f"step {step}/{args.steps} | dpo_loss={item['loss']:.4f} | margin={item['margin']:+.4f} "
                      f"| grad_norm={item['grad_norm']:.4f}", flush=True)
            if step in snapshots:
                model.save_pretrained(args.run_dir / f"step-{step}", safe_serialization=True)

    model.eval()
    with torch.no_grad():
        probe_policy = sequence_logps(model, pairs[0][1], pad_id, device)
    changed = sum(not torch.equal(param.detach().cpu(), before_weights[name]) for name, param in trainable.items())
    if not changed:
        raise RuntimeError("Optimizer completed without updating any adapter tensors.")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    report = {
        "model": "Qwen/Qwen2.5-1.5B-Instruct", "model_revision": MODEL_REVISION,
        "model_sha256": MODEL_SHA256, "reference": "same frozen base, LoRA disabled",
        "training_data": manifest, "seed": args.seed, "steps": args.steps,
        "pairs_per_step": args.pairs_per_step, "pairs_seen": len(pairs), "lr": args.lr, "beta": args.beta,
        "rank": 8, "alpha": 16, "target_modules": ["q_proj", "v_proj"], "max_tokens": MAX_TOKENS,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "dtype": str(next(model.parameters()).dtype), "torch_version": torch.__version__,
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 2)
        if device.type == "cuda" else None,
        "seconds": round(perf_counter() - started, 2), "changed_adapter_tensors": changed,
        "trainable_parameters": sum(param.numel() for param in trainable.values()),
        "checkpoints": {str(step): digest(args.run_dir / f"step-{step}" / "adapter_model.safetensors")
                        for step in sorted(snapshots) if step <= args.steps},
        "training_pair_probe": {"source_line": pairs[0][0]["source_line"], "before": probe_before,
                                "after": pair_stats(probe_policy, probe_reference, args.beta)},
        "mean_logged_loss": sum(item["loss"] for item in logs) / len(logs),
    }
    (args.run_dir / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def main():
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inspect", "train"))
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/dpo-128")
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--pairs-per-step", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if digest(args.model_dir / "tokenizer.json") != TOKENIZER_SHA256:
        raise ValueError("Unexpected Qwen tokenizer.")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    rows, manifest = load_pairs(ROOT / "data")
    random.Random(args.seed).shuffle(rows)
    if args.stage == "inspect":
        pair = encode_pair(tokenizer, rows[0])
        print(json.dumps(rows[0], ensure_ascii=False, indent=2))
        for name, item in zip(("chosen", "rejected"), pair):
            first = next(i for i, label in enumerate(item["labels"]) if label != IGNORE_INDEX)
            print(f"{name}: {len(item['labels'])} tokens, {len(item['labels']) - first} supervised. "
                  f"logits[{first - 1}] predicts labels[{first}].")
        return

    total = args.steps * args.pairs_per_step
    if (args.steps < 1 or args.pairs_per_step < 1 or total > len(rows)
            or any(not math.isfinite(value) or value <= 0 for value in (args.lr, args.beta))):
        parser.error("Choose positive training settings and use at most the available number of pairs.")
    if args.run_dir.exists():
        parser.error(f"Output directory exists: {args.run_dir}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU with BF16 support is required.")
    if digest(args.model_dir / "model.safetensors") != MODEL_SHA256:
        raise ValueError("Unexpected model weights. Use the pinned Qwen2.5-1.5B-Instruct checkpoint.")
    pairs = [(row, encode_pair(tokenizer, row)) for row in rows[:total]]
    if any(len(item["input_ids"]) > MAX_TOKENS for _, pair in pairs for item in pair):
        raise ValueError("At least one sequence exceeds the bundled data limit.")

    from peft import LoraConfig, get_peft_model

    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    config = AutoConfig.from_pretrained(args.model_dir, local_files_only=True)
    if not config.use_sliding_window:
        config.sliding_window = None
    base = AutoModelForCausalLM.from_pretrained(
        args.model_dir, config=config, local_files_only=True, use_safetensors=True,
        torch_dtype=torch.bfloat16, attn_implementation="eager",
    ).to(device)
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                                          lora_dropout=0.0, target_modules=["q_proj", "v_proj"]))
    train(model, pairs, tokenizer.pad_token_id, args, manifest, device)


if __name__ == "__main__":
    main()
