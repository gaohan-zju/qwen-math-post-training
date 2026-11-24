"""Compare the original model and both 64-update GRPO adapters on a fixed held-out set."""

import argparse
from contextlib import nullcontext
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import torch

from math_data import ROOT, SYSTEM, digest, explicit_final_answer, final_answer
from train_grpo import MODEL, REVISION, TOKENIZER_SHA256, WEIGHTS_SHA256


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def check_pair(runs):
    metadata, adapters = {}, {}
    for mode, path in runs.items():
        report = read(path / "report.json")
        weight = path / "step-64" / "adapter_model.safetensors"
        sha = digest(weight)
        if (report["stage"] != "train" or report["updates"] != 64 or sha != report["checkpoints"]["64"]
                or report["model_sha256"] != WEIGHTS_SHA256 or report.get("answer_format", "strict") != mode):
            raise ValueError(f"Unexpected {mode} training report or weights.")
        metadata[mode] = {key: report[key] for key in ("dataset", "seed", "settings", "group_size",
                                                       "max_new_tokens", "max_prompts", "requested_updates")}
        adapters[mode] = (weight.parent, sha)
    if metadata["strict"] != metadata["explicit"]:
        raise ValueError("The two training reports differ in another setting besides answer extraction.")
    return adapters


@torch.inference_mode()
def generate(model, tokenizer, rows, batch_size, limit, device, label):
    from transformers import GenerationConfig

    eos = model.generation_config.eos_token_id or tokenizer.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos)
    settings = GenerationConfig(do_sample=False, max_new_tokens=limit, use_cache=True,
                                bos_token_id=tokenizer.bos_token_id, eos_token_id=eos,
                                pad_token_id=tokenizer.pad_token_id)
    results = []
    for start in range(0, len(rows), batch_size):
        block = rows[start:start + batch_size]
        prompts = [tokenizer.apply_chat_template([{"role": "system", "content": SYSTEM},
                                                   {"role": "user", "content": row["question"]}],
                                                  tokenize=False, add_generation_prompt=True) for row in block]
        batch = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to(device)
        samples = model.generate(**batch, generation_config=settings, use_model_defaults=False)
        for row, tokens in zip(block, samples[:, batch.input_ids.shape[1]:].tolist(), strict=True):
            stop = next((i for i, tok in enumerate(tokens) if tok in stops), None)
            active = tokens if stop is None else tokens[:stop + 1]
            text = tokenizer.decode(active, skip_special_tokens=True)
            strict, explicit = final_answer(text), explicit_final_answer(text)
            gold = Fraction(row["answer"])
            results.append({"id": row["id"], "answer": row["answer"], "text": text,
                            "strict_correct": strict == gold, "correct": explicit == gold,
                            "parsed": str(explicit) if explicit is not None else None,
                            "truncated": stop is None and len(active) == limit})
        if len(results) % 32 == 0 or len(results) == len(rows):
            print(f"{label}: {len(results)}/{len(rows)}", flush=True)
    return results


def score(rows):
    return {"samples": len(rows), "correct": sum(row["correct"] for row in rows),
            "strict_correct": sum(row["strict_correct"] for row in rows),
            "parsed": sum(row["parsed"] is not None for row in rows),
            "truncated": sum(row["truncated"] for row in rows)}


def paired(before, after):
    fixed, regressed = [], []
    for first, second in zip(before, after, strict=True):
        if first["id"] != second["id"]:
            raise ValueError("Reports differ in case order.")
        if first["correct"] != second["correct"]:
            (fixed if second["correct"] else regressed).append(first["id"])
    return {"delta_correct": len(fixed) - len(regressed), "fixed": fixed, "regressed": regressed}


def main():
    import peft
    import transformers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--run-dir", default=ROOT / "runs/gsm8k-holdout-128", type=Path)
    parser.add_argument("--strict-run", default=ROOT / "runs/grpo-64", type=Path)
    parser.add_argument("--explicit-run", default=ROOT / "runs/grpo-64-explicit", type=Path)
    parser.add_argument("--batch-size", default=8, type=int)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use the existing BF16 CUDA environment.")
    if (digest(args.model_dir / "model.safetensors") != WEIGHTS_SHA256
            or digest(args.model_dir / "tokenizer.json") != TOKENIZER_SHA256):
        raise ValueError("Use the pinned Qwen weights and tokenizer.")
    adapters = check_pair({"strict": args.strict_run, "explicit": args.explicit_run})
    test = ROOT / "holdout/pairs.jsonl"
    manifest = read(ROOT / "holdout/manifest.json")
    if digest(test) != manifest["pairs_sha256"]:
        raise ValueError("Unexpected held-out data hash.")
    with test.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    ids = [row["id"] for row in rows]
    if len(ids) != manifest["count"] or len(set(ids)) != len(ids):
        raise ValueError("Unexpected test count or duplicate IDs.")
    args.run_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0")
    generation_limit = 256
    protocol = {"model": MODEL, "revision": REVISION, "model_sha256": WEIGHTS_SHA256,
                "tokenizer_sha256": TOKENIZER_SHA256, "prompt_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest(),
                "scorer_sha256": digest(ROOT / "math_data.py"), "evaluator_sha256": digest(Path(__file__)),
                "holdout": manifest, "decoding": "greedy",
                "max_new_tokens": generation_limit, "batch_size": args.batch_size, "dtype": "torch.bfloat16",
                "gpu": torch.cuda.get_device_name(device), "torch": torch.__version__,
                "transformers": transformers.__version__, "peft": peft.__version__}
    expected = {"base": None, **{label: entry[1] for label, entry in adapters.items()}}
    results = {}
    for label, sha in expected.items():
        path = args.run_dir / f"{label}.json"
        if path.is_file():
            existing = read(path)
            if (existing["protocol"] != protocol or existing["adapter_sha256"] != sha
                    or [row["id"] for row in existing["examples"]] != ids):
                raise ValueError(f"Existing {path} uses a different test or checkpoint.")
            results[label] = existing["examples"]
            print(f"Using existing {path}", flush=True)
    if len(results) < len(expected):
        config = transformers.AutoConfig.from_pretrained(args.model_dir, local_files_only=True)
        if not config.use_sliding_window:
            config.sliding_window = None
        model = transformers.AutoModelForCausalLM.from_pretrained(
            args.model_dir, config=config, local_files_only=True, use_safetensors=True,
            torch_dtype=torch.bfloat16, attn_implementation="eager",
        ).to(device)
        model = peft.PeftModel.from_pretrained(model, adapters["strict"][0], adapter_name="strict", local_files_only=True)
        model.load_adapter(adapters["explicit"][0], adapter_name="explicit", local_files_only=True)
        model.eval()
        tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
        tokenizer.padding_side = "left"
        for label, sha in expected.items():
            if label in results:
                continue
            if label != "base":
                model.set_adapter(label)
            with model.disable_adapter() if label == "base" else nullcontext():
                examples = generate(model, tokenizer, rows, args.batch_size, generation_limit, device, label)
            write(args.run_dir / f"{label}.json", {"protocol": protocol, "adapter_sha256": sha, "examples": examples})
            results[label] = examples
    summary = {"protocol": protocol, "checkpoint_metrics": {label: score(results[label]) for label in expected},
               "base_to_strict": paired(results["base"], results["strict"]),
               "base_to_explicit": paired(results["base"], results["explicit"]),
               "strict_to_explicit": paired(results["strict"], results["explicit"])}
    write(args.run_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
