"""Prepare GSM8K training prompts and score the final numeric answer."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import re

ROOT = Path(__file__).resolve().parent
UPSTREAM = "https://github.com/openai/grade-school-math"
SYSTEM = ("Solve the math problem and show your reasoning concisely. Finish with one final line "
          "in the format #### <number>. Put only the final numeric answer on that line.")
NUMBER = r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+|/[1-9][0-9]*)?"
FINAL = re.compile(rf"####\s*({NUMBER})\.?", re.ASCII)
UNITS = r"(?:[ \t]+(?:gallons?|lit(?:er|re)s?|dollars?|cents?|apples?|animals?|miles?|hours?|minutes?))?"
HASH_END = re.compile(rf"#{{4,6}}[ \t]*(?:\n[ \t]*)?\$?({NUMBER})\.?", re.ASCII)
PHRASE_END = re.compile(rf"(?:^|[.!?][ \t]+)[* \t]*(?:(?:so|therefore|thus),?[ \t]+)?"
                        rf"(?:the[ \t]+)?(?:final[ \t]+)?answer(?:[ \t]+is[ \t]+|[ \t]*:[ \t]*)"
                        rf"[* \t]*\$?({NUMBER})[* \t]*{UNITS}[ \t]*[.!]?$", re.I | re.ASCII)
BOX_END = re.compile(rf"\\boxed\{{[ \t]*\$?({NUMBER})[ \t]*\}}[ \t]*"
                     rf"(?:\\\]|\\\)|\$\$?)?{UNITS}[ \t]*[.!]?$", re.I | re.ASCII)


def final_answer(text):
    """Use exactly one final answer marker on the last nonempty line."""
    if not isinstance(text, str) or text.count("####") != 1:
        return None
    last = text.strip().rsplit("\n", 1)[-1].strip().strip("*").strip().replace("−", "-")
    match = FINAL.fullmatch(last) if len(last) <= 80 else None
    return Fraction(match[1].replace(",", "")) if match else None


def explicit_final_answer(text):
    """Accept a few explicit final formats without guessing from intermediate arithmetic."""
    strict = final_answer(text)
    if strict is not None or not isinstance(text, str) or not text.strip():
        return strict
    lines = text.strip().replace("−", "-").splitlines()
    last = lines[-1].strip().strip("*").strip()[-480:]
    markers = text.count("####")
    if markers == 1:
        match = HASH_END.fullmatch(last) or HASH_END.fullmatch("\n".join(lines[-2:]))
    elif markers or last.count(r"\boxed{") > 1:
        return None
    else:
        match = PHRASE_END.search(last) or BOX_END.search(last)
    return Fraction(match[1].replace(",", "")) if match and len(match[1]) <= 72 else None


ANSWER_PARSERS = {"strict": final_answer, "explicit": explicit_final_answer}


def digest(path):
    hashed = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            hashed.update(block)
    return hashed.hexdigest()


def read_set(data, name):
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    path = data / f"{name}.jsonl"
    info = manifest["sets"][name]
    if digest(path) != info["sha256"]:
        raise ValueError(f"Unexpected {name} file hash.")
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    if len(rows) != info["count"] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Unexpected row count or duplicate IDs in {name}.")
    return rows, manifest


def prepare(source, revision, out):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Provide the official source commit SHA.")
    rows, seen = [], set()
    i = 0
    with source.open(encoding="utf-8") as file:
        for i, line in enumerate(file, 1):
            row = json.loads(line)
            question = row["question"].strip()
            key = " ".join(question.split()).casefold()
            answer = final_answer(row["answer"])
            if answer is None or not key or key in seen:
                continue
            seen.add(key)
            rows.append({"id": f"gsm8k-train-{i:05d}", "question": question, "answer": str(answer)})
    if i != 7473 or len(rows) < 576:
        raise ValueError("Expected the official GSM8K train split with enough valid rows.")

    random.Random(42).shuffle(rows)
    out.mkdir(parents=True, exist_ok=True)
    sets = {}
    for name, records in (("probe", rows[:64]), ("train", rows[64:576])):
        path = out / f"{name}.jsonl"
        path.write_bytes("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records).encode("utf-8"))
        sets[name] = {"count": len(records), "sha256": digest(path)}
    manifest = {"dataset": "GSM8K", "source": UPSTREAM, "revision": revision, "license": "MIT",
                "source_file": "grade_school_math/data/train.jsonl", "source_sha256": digest(source),
                "source_total": i, "eligible": len(rows), "seed": 42, "sets": sets}
    (out / "manifest.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    prepare(args.source, args.revision, args.output)
