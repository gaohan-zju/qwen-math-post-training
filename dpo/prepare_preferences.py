"""Build a fixed training subset from the public HelpSteer2 preferences."""

import argparse
import gzip
import json
from pathlib import Path
import random
import re
import unicodedata

from preference_data import MAX_TOKENS, ROOT, TOKENIZER_SHA256, digest, encode_pair

REPO = "nvidia/HelpSteer2"
REVISION = "990b2711a36180dd19d9c94b8627844866f8982a"
FILENAME = "preference/preference.jsonl.gz"
SOURCE_SHA256 = "a5cd48600fb7a330cf0ccc8f59051e24e8f236907c379f42eff1ba18da55204b"
SEED = 42
NUM_PAIRS = 256
TOPICS = re.compile(
    r"\b(?:arithmetic|algebra|geometry|equation|math|fraction|percent|probability|statistics|"
    r"average|grammar|synonyms?|poem|story|essay|novel|write|rewrite|summari[sz]e|"
    r"painting|drawing|music|book|recipe|baking|cooking|gardening|flowers?|astronomy|"
    r"planets?|moon|stars?|geography|mountains?|weather|recommendations?|travel)\b", re.I,
)
EXCLUDED = re.compile(
    r"<\|[^\n]+?\|>|https?://|[\w.+-]+@[\w.-]+\.[a-z]{2,}|"
    r"\b(?:exploit|malware|phishing|hacking|weapon|bomb|explosive|virus|rape|suicide|"
    r"porn|drugs?|password|personal information|social security)\b", re.I,
)


def make_pair(number, raw, split="train", require_topic=True):
    strength = raw["preference_strength"]
    if raw["split"] != split or not isinstance(strength, (int, float)) or abs(strength) < 2:
        return None
    prompt = raw["prompt"].strip()
    first, second = (raw[name].strip() for name in ("response_1", "response_2"))
    if (not prompt or len(prompt) > 650 or (require_topic and not TOPICS.search(prompt))
            or min(len(first), len(second)) < 20 or first == second
            or max(len(first), len(second)) > 2500
            or any(EXCLUDED.search(text) for text in (prompt, first, second))):
        return None
    chosen, rejected = (first, second) if strength < 0 else (second, first)
    return {"source_line": number, "preference_strength": strength,
            "prompt": prompt, "chosen": chosen, "rejected": rejected}


def build(source, model_dir, out):
    from transformers import AutoTokenizer

    if digest(source) != SOURCE_SHA256 or digest(model_dir / "tokenizer.json") != TOKENIZER_SHA256:
        raise ValueError("Expected the pinned source archive and Qwen tokenizer.")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    with gzip.open(source, "rt", encoding="utf-8") as file:
        pool = [pair for number, line in enumerate(file, 1)
                if (pair := make_pair(number, json.loads(line))) is not None]
    random.Random(SEED).shuffle(pool)
    unique_prompts, chosen = set(), []
    for pair in pool:
        key = " ".join(unicodedata.normalize("NFKC", pair["prompt"]).split()).casefold()
        if key in unique_prompts:
            continue
        encoded = encode_pair(tokenizer, pair)
        if any(len(item["input_ids"]) > MAX_TOKENS for item in encoded):
            continue
        unique_prompts.add(key)
        chosen.append(pair)
        if len(chosen) == NUM_PAIRS:
            break
    if len(chosen) != NUM_PAIRS:
        raise ValueError(f"Only {len(chosen)} eligible pairs in the fixed source.")

    out.mkdir(parents=True, exist_ok=True)
    path = out / "train.jsonl"
    path.write_bytes("".join(json.dumps(pair, ensure_ascii=False) + "\n" for pair in chosen).encode("utf-8"))
    manifest = {"source": REPO, "revision": REVISION, "file": FILENAME, "split": "train",
                "license": "CC-BY-4.0", "source_sha256": SOURCE_SHA256,
                "pairs_sha256": digest(path), "pairs": NUM_PAIRS, "sampling_seed": SEED,
                "minimum_absolute_strength": 2, "max_sequence_tokens": MAX_TOKENS,
                "tokenizer_sha256": TOKENIZER_SHA256}
    (out / "manifest.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", default=ROOT / "data", type=Path)
    args = parser.parse_args()
    build(args.source, args.model_dir, args.output)
