"""Run offline Qwen LoRA rollouts and outcome-supervised GRPO updates."""

import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
from fractions import Fraction
import json
import math
from pathlib import Path
import random
from time import perf_counter

import torch
import torch.nn.functional as F

from math_data import ANSWER_PARSERS, ROOT, SYSTEM, digest, read_set

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
WEIGHTS_SHA256 = "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"
TOKENIZER_SHA256 = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
TARGETS = ["q_proj", "v_proj"]


def group_advantages(rewards):
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((reward - mean) ** 2 for reward in rewards) / len(rewards))
    return [(reward - mean) / std for reward in rewards] if std else [0.0] * len(rewards)


@torch.no_grad()
def rollout(model, tokenizer, question, args, device):
    from transformers import GenerationConfig

    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt = tokenizer(rendered, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos)
    settings = GenerationConfig(
        do_sample=True, temperature=1.0, top_k=0, top_p=1.0, use_cache=True,
        max_new_tokens=args.max_new_tokens, num_return_sequences=args.group_size,
        eos_token_id=eos, pad_token_id=tokenizer.pad_token_id, bos_token_id=tokenizer.bos_token_id,
    )
    generated = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                               generation_config=settings, use_model_defaults=False)
    completions = []
    for sequence in generated[:, prompt.shape[1]:]:
        tokens = sequence.tolist()
        end = next((i for i, token in enumerate(tokens) if token in stops), None)
        active = sequence if end is None else sequence[:end + 1]
        text = tokenizer.decode(active.tolist(), skip_special_tokens=True)
        completions.append((active, text, end is None and len(active) == args.max_new_tokens))
    return prompt, completions


def token_logps(model, prompt, completion):
    whole = torch.cat((prompt, completion.unsqueeze(0)), dim=1)
    # Keep the previous position for the first completion token and omit the unscored last logit.
    logits = model(input_ids=whole, use_cache=False, logits_to_keep=completion.numel() + 1).logits[0, :-1]
    return -F.cross_entropy(logits.float(), completion, reduction="none")


def completion_loss(policy, old, reference, advantage, epsilon, beta):
    ratio = (policy - old).exp()
    clipped = ratio.clamp(1.0 - epsilon, 1.0 + epsilon)
    gain = torch.minimum(ratio * advantage, clipped * advantage)
    ref_delta = reference - policy
    kl = torch.expm1(ref_delta) - ref_delta
    return (beta * kl - gain).mean(), kl.detach(), ratio.detach().ne(clipped.detach())


def write_line(stream, row):
    print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)


class PhaseTimer:
    def __init__(self, enabled, device):
        self.enabled = enabled
        self.device = device
        self.seconds = Counter()
        self.calls = Counter()

    def phase(self, name, gpu=True):
        return self.measure(name, gpu) if self.enabled else nullcontext()

    @contextmanager
    def measure(self, name, gpu):
        if gpu and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        started = perf_counter()
        try:
            yield
        finally:
            if gpu and self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            self.seconds[name] += perf_counter() - started
            self.calls[name] += 1

    def report(self, wall_seconds, rollout_tokens):
        return {"method": "wall clock with CUDA synchronization at timed GPU boundaries",
                "phases": {name: {"seconds": round(seconds, 6), "calls": self.calls[name],
                                  "wall_fraction": round(seconds / wall_seconds, 6)}
                           for name, seconds in self.seconds.items()},
                "unattributed_seconds": round(max(0.0, wall_seconds - sum(self.seconds.values())), 6),
                "rollout_tokens": rollout_tokens,
                "rollout_tokens_per_second": round(rollout_tokens / self.seconds["rollout"], 2)}


def clean_unloaded_model(model):
    from peft.tuners.tuners_utils import BaseTunerLayer
    from peft.utils.other import AuxiliaryTrainingWrapper

    if (getattr(model, "_hf_peft_config_loaded", False)
            or any(isinstance(layer, (BaseTunerLayer, AuxiliaryTrainingWrapper)) for layer in model.modules())):
        raise RuntimeError("PEFT adapter layers are still attached to the model.")
    # PEFT 0.15.2 leaves this metadata on the base module after unloading its layers.
    model.__dict__.pop("peft_config", None)
    return model


def summarize(tally, group_size):
    groups = sum(tally[key] for key in ("all_wrong", "mixed", "all_correct"))
    samples = groups * group_size
    return {"groups": groups, "all_wrong": tally["all_wrong"], "mixed": tally["mixed"],
            "all_correct": tally["all_correct"], "mixed_fraction": tally["mixed"] / groups,
            "parsed_answers": tally["parsed"], "correct_answers": tally["correct"],
            "truncated_answers": tally["truncated"], "total_answers": samples,
            "mean_completion_tokens": tally["tokens"] / samples}


def merge_math_sft(model, run_dir, manifest):
    from peft import PeftModel

    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    step = str(report["steps"])
    adapter = run_dir / f"step-{step}"
    weight_sha = digest(adapter / "adapter_model.safetensors")
    data = report["dataset"]
    if (report["stage"] != "math-sft" or report["model_sha256"] != WEIGHTS_SHA256
            or report["changed_adapter_tensors"] < 1 or weight_sha != report["checkpoints"][step]
            or data["source_sha256"] != manifest["source_sha256"] or data["excluded_sets"] != manifest["sets"]
            or data["tokenizer_sha256"] != TOKENIZER_SHA256):
        raise ValueError("The SFT adapter or its data provenance does not match this experiment.")
    merged = clean_unloaded_model(
        PeftModel.from_pretrained(model, adapter, local_files_only=True).merge_and_unload(safe_merge=True)
    )
    return merged, {"adapter_sha256": weight_sha, "steps": report["steps"], "samples_seen": report["samples_seen"],
                    "train_sha256": data["train_sha256"], "merged_dtype": str(next(merged.parameters()).dtype)}


def run(model, tokenizer, rows, manifest, args, device, sft_start=None):
    training = args.stage == "train"
    parse_answer = ANSWER_PARSERS[args.answer_format]
    trainable = {name: item for name, item in model.named_parameters() if item.requires_grad} if training else {}
    original = {name: item.detach().cpu().clone() for name, item in trainable.items()}
    optimizer = torch.optim.AdamW(trainable.values(), lr=args.lr, weight_decay=0.0) if training else None
    if training:
        model.print_trainable_parameters()
    model.eval()  # Dropout stays off while sampling, recomputing log probabilities, and differentiating.
    args.run_dir.mkdir(parents=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    timer = PhaseTimer(getattr(args, "profile", False), device)
    started = perf_counter()
    tally, checkpoints = Counter(), {}
    step = 0
    example = None
    with (args.run_dir / "groups.jsonl").open("w", encoding="utf-8") as groups, \
         (args.run_dir / "steps.jsonl").open("w", encoding="utf-8") as steps:
        for index, row in enumerate(rows[:args.max_prompts], 1):
            with timer.phase("rollout"):
                prompt, completions = rollout(model, tokenizer, row["question"], args, device)
            with timer.phase("reward_and_advantage", gpu=False):
                predictions = [parse_answer(text) for _, text, _ in completions]
                gold = Fraction(row["answer"])
                rewards = [int(predicted == gold) for predicted in predictions]
                advantages = group_advantages(rewards)
            kind = {0: "all_wrong", args.group_size: "all_correct"}.get(sum(rewards), "mixed")
            tally[kind] += 1
            tally["parsed"] += sum(prediction is not None for prediction in predictions)
            tally["correct"] += sum(rewards)
            tally["truncated"] += sum(truncated for _, _, truncated in completions)
            tally["tokens"] += sum(tokens.numel() for tokens, _, _ in completions)
            group = {**row, "group": index, "kind": kind, "rewards": rewards, "advantages": advantages,
                     "completions": [
                         {"text": text, "parsed": str(pred) if pred is not None else None,
                          "tokens": tokens.numel(), "truncated": cutoff}
                         for (tokens, text, cutoff), pred in zip(completions, predictions, strict=True)]}
            write_line(groups, group)
            if kind == "mixed" and example is None:
                example = group
                print(f"first mixed {row['id']} | rewards={rewards} | advantages={advantages}", flush=True)
            if index == 1 or index % 8 == 0:
                print(f"rollout {index}/{args.max_prompts} | mixed={tally['mixed']}/{index}", flush=True)
            if not training or kind != "mixed":
                continue

            sequences = [item[0] for item in completions]
            with torch.no_grad():
                with timer.phase("old_logps"):
                    old_scores = [token_logps(model, prompt, completion) for completion in sequences]
                with timer.phase("reference_logps"), model.disable_adapter():
                    references = [token_logps(model, prompt, completion) for completion in sequences]
            # Reuse this batch briefly while keeping old log probabilities fixed for ratio clipping.
            for _ in range(min(args.updates_per_group, args.steps - step)):
                with timer.phase("policy_forward_backward"):
                    optimizer.zero_grad(set_to_none=True)
                    loss_sum = kl_sum = clips = 0.0
                    for completion, old, ref, advantage in zip(sequences, old_scores, references, advantages, strict=True):
                        policy = token_logps(model, prompt, completion)
                        loss, kl, clipped = completion_loss(policy, old, ref, advantage, args.clip, args.beta)
                        value = loss.item()
                        if not math.isfinite(value):
                            raise RuntimeError(f"Non-finite loss on {row['id']} at update {step + 1}.")
                        (loss / args.group_size).backward()
                        loss_sum += value
                        kl_sum += kl.mean().item()
                        clips += clipped.sum().item()
                with timer.phase("optimizer"):
                    norm = torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0, error_if_nonfinite=True).item()
                    optimizer.step()
                step += 1
                item = {"step": step, "group": index, "id": row["id"], "loss": loss_sum / args.group_size,
                        "grad_norm": norm, "mean_sample_kl": kl_sum / args.group_size,
                        "ratio_outside_clip_fraction": clips / sum(seq.numel() for seq in sequences)}
                write_line(steps, item)
                if step <= 2 or step % 8 == 0:
                    print(f"update {step}/{args.steps} | loss={item['loss']:+.5f} | grad_norm={norm:.5f} "
                          f"| sample_kl={item['mean_sample_kl']:.5f}", flush=True)
                if step in args.save_steps or step == args.steps:
                    with timer.phase("checkpoint"):
                        path = args.run_dir / f"step-{step}"
                        model.save_pretrained(path, safe_serialization=True)
                        checkpoints[str(step)] = digest(path / "adapter_model.safetensors")
            if step == args.steps:
                break

    if training and step and str(step) not in checkpoints:
        with timer.phase("checkpoint"):
            path = args.run_dir / f"step-{step}"
            model.save_pretrained(path, safe_serialization=True)
            checkpoints[str(step)] = digest(path / "adapter_model.safetensors")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_seconds = perf_counter() - started
    stats = {"stage": args.stage, "model": MODEL, "revision": REVISION, "model_sha256": WEIGHTS_SHA256,
             "dataset": manifest, "seed": args.seed, "group_size": args.group_size,
             "answer_format": args.answer_format,
             "max_new_tokens": args.max_new_tokens, "max_prompts": args.max_prompts,
             "settings": {"lr": args.lr, "beta": args.beta, "clip": args.clip, "updates_per_group": args.updates_per_group,
                          "lora_rank": 8, "lora_alpha": 16, "lora_targets": TARGETS} if training else None,
             "rollouts": summarize(tally, args.group_size),
             "requested_updates": args.steps if training else 0, "updates": step,
             "changed_adapter_tensors": sum(not torch.equal(item.detach().cpu(), original[name])
                                             for name, item in trainable.items()),
             "checkpoints": checkpoints, "first_mixed_id": example["id"] if example is not None else None,
             "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
             "dtype": str(next(model.parameters()).dtype), "torch_version": torch.__version__,
             "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 1024 ** 2, 2)
             if device.type == "cuda" else None, "seconds": round(wall_seconds, 2)}
    if timer.enabled:
        stats["profile"] = timer.report(wall_seconds, tally["tokens"])
    if sft_start is not None:
        stats["initial_math_sft"] = sft_start
    if example is not None:
        (args.run_dir / "first_mixed.json").write_text(json.dumps(example, ensure_ascii=False, indent=2) + "\n",
                                                       encoding="utf-8")
    (args.run_dir / "report.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)
    if training and (not stats["changed_adapter_tensors"] or step < args.steps):
        raise SystemExit("Update target not reached or no adapter change. See report.json for rollout counts.")


def main():
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("probe", "train"))
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--save-steps", type=int, nargs="+", default=(8, 32),
                        help="Save adapters at these intermediate steps and at the final step.")
    parser.add_argument("--max-prompts", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--answer-format", choices=tuple(ANSWER_PARSERS), default="strict")
    parser.add_argument("--sft-run", type=Path, help="Start from the verified merged math SFT adapter.")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--updates-per-group", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile", action="store_true", help="Record synchronized per-phase wall timing.")
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--beta", type=float, default=0.02)
    parser.add_argument("--clip", type=float, default=0.2)
    args = parser.parse_args()
    rows, manifest = read_set(ROOT / "data", args.stage)
    if not 1 <= args.max_prompts <= len(rows) or args.group_size < 2 or args.max_new_tokens < 1:
        parser.error("Use a valid prompt budget, at least two completions, and a positive token budget.")
    if (not 1 <= args.steps <= args.max_prompts * args.updates_per_group
            or any(step < 1 for step in args.save_steps)
            or args.updates_per_group < 1 or not (0 < args.clip < 1 and args.lr > 0 and args.beta >= 0)
            or not all(math.isfinite(value) for value in (args.lr, args.beta, args.clip))):
        parser.error("Invalid training settings or insufficient group budget for the requested updates.")
    if args.run_dir.exists():
        parser.error(f"Output already exists: {args.run_dir}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Run with the existing BF16-capable CUDA environment.")
    if (digest(args.model_dir / "tokenizer.json") != TOKENIZER_SHA256
            or digest(args.model_dir / "model.safetensors") != WEIGHTS_SHA256):
        raise ValueError("Use the pinned local Qwen2.5-1.5B-Instruct model.")

    if args.stage == "train":
        random.Random(args.seed).shuffle(rows)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    config = AutoConfig.from_pretrained(args.model_dir, local_files_only=True)
    if not config.use_sliding_window:
        config.sliding_window = None
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, config=config, local_files_only=True, use_safetensors=True,
        torch_dtype=torch.bfloat16, attn_implementation="eager",
    ).to(device)
    sft_start = None
    if args.sft_run is not None:
        with torch.random.fork_rng(devices=[device.index]):
            model, sft_start = merge_math_sft(model, args.sft_run, manifest)
        print(f"Using merged math SFT start | adapter SHA256={sft_start['adapter_sha256']}", flush=True)
    if args.stage == "train":
        model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                                                lora_dropout=0.0, target_modules=TARGETS))
    run(model, tokenizer, rows, manifest, args, device, sft_start)


if __name__ == "__main__":
    main()
