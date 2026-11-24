"""Replay two answer parsers on the same logged model completions."""

import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path

from math_data import explicit_final_answer, final_answer


def group_kind(rewards):
    return {0: "all_wrong", len(rewards): "all_correct"}.get(sum(rewards), "mixed")


def audit(stream):
    strict_counts, explicit_counts, changes = Counter(), Counter(), Counter()
    examples = []
    for line in stream:
        group = json.loads(line)
        gold = Fraction(group["answer"])
        outcomes = {"strict": [], "explicit": []}
        for result in group["completions"]:
            strict = final_answer(result["text"])
            explicit = explicit_final_answer(result["text"])
            recorded = str(strict) if strict is not None else None
            if recorded != result["parsed"]:
                raise ValueError(f"Existing parse differs from strict replay for {group['id']}.")
            for name, counts, prediction in (("strict", strict_counts, strict), ("explicit", explicit_counts, explicit)):
                counts["answers"] += 1
                counts["parsed"] += int(prediction is not None)
                counts["correct"] += int(prediction == gold)
                outcomes[name].append(int(prediction == gold))
            if strict is not None and explicit != strict:
                raise ValueError(f"Parser regression for {group['id']}.")
            if strict is None and explicit is not None:
                key = "newly_correct" if explicit == gold else "newly_parsed_wrong"
                changes[key] += 1
                if key == "newly_correct" and len(examples) < 5:
                    examples.append({"id": group["id"], "answer": str(gold), "ending": result["text"][-140:]})
        if outcomes["strict"] != group["rewards"]:
            raise ValueError(f"Existing rewards differ from strict replay for {group['id']}.")
        kind_before, kind_after = group_kind(outcomes["strict"]), group_kind(outcomes["explicit"])
        strict_counts[kind_before] += 1
        explicit_counts[kind_after] += 1
        if kind_before != kind_after:
            changes[f"{kind_before}_to_{kind_after}"] += 1
    columns = ("answers", "parsed", "correct", "all_wrong", "mixed", "all_correct")
    return {"strict": {key: strict_counts[key] for key in columns},
            "explicit": {key: explicit_counts[key] for key in columns},
            "changes": dict(changes), "newly_correct_examples": examples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with args.groups.open(encoding="utf-8") as file:
        result = audit(file)
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as file:
            print(rendered, file=file)
    print(rendered)
