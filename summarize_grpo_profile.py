"""Summarize a profiled GRPO run and compare its weights with the original run."""

import argparse
import json
from pathlib import Path

from math_data import digest


def summarize(original_path, profiled_path):
    original = json.loads(original_path.read_text(encoding="utf-8"))
    profiled = json.loads(profiled_path.read_text(encoding="utf-8"))
    settings = ("stage", "model_sha256", "dataset", "seed", "group_size", "answer_format", "max_new_tokens",
                "max_prompts", "settings", "initial_math_sft", "dtype", "gpu", "torch_version")
    if any(original[key] != profiled[key] for key in settings):
        raise ValueError("The profiled run differs from the original training configuration.")
    step = str(profiled["updates"])
    if profiled["updates"] != profiled["requested_updates"] or step not in original["checkpoints"]:
        raise ValueError("Use a completed profiled run at a checkpoint step shared by the original.")
    sha = profiled["checkpoints"][step]
    for path, recorded in ((original_path, original["checkpoints"][step]), (profiled_path, sha)):
        weights = path.parent / f"step-{step}" / "adapter_model.safetensors"
        if digest(weights) != recorded:
            raise ValueError(f"Checkpoint hash differs from the report: {weights}")
    profile = profiled["profile"]
    phases = profile["phases"]
    groups, mixed = (profiled["rollouts"][name] for name in ("groups", "mixed"))
    expected = {"rollout": groups, "reward_and_advantage": groups, "old_logps": mixed,
                "reference_logps": mixed, "policy_forward_backward": int(step), "optimizer": int(step)}
    if any(phases[name]["calls"] != count for name, count in expected.items()):
        raise ValueError("Per-phase call counts differ from the rollout and optimizer counts.")
    return {"updates": int(step), "same_checkpoint_sha256": sha == original["checkpoints"][step],
            "wall_seconds": profiled["seconds"], "peak_allocated_mib": profiled["peak_allocated_mib"],
            "groups": groups, "mixed_groups": mixed, **profile}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--profiled", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.original, args.profiled), indent=2))
