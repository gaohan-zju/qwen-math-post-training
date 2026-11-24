"""将 Alpaca 数据转换为 messages，检查、去重并按指令分组划分。"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import random
import unicodedata

from check_data import validate_sample
from download_data import FILENAME, REVISION, ROOT


def normalize(text):
    """统一全半角和连续空白，仅用于比较，保留原正文。"""
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


def convert_record(record):
    if not isinstance(record, dict):
        raise ValueError("记录不是字典")
    for field in ("instruction", "input", "output"):
        if not isinstance(record.get(field), str):
            raise ValueError(f"{field} 缺失或不是字符串")
    instruction = record["instruction"].strip()
    extra = record["input"].strip()
    answer = record["output"].strip()
    if not instruction or not answer:
        raise ValueError("instruction 或 output 为空")
    prompt = instruction if not extra else instruction + "\n\n" + extra
    sample = {"messages": [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": answer},
    ]}
    valid, reason = validate_sample(sample)
    if not valid:
        raise ValueError(reason)
    return sample, normalize(instruction)


def prepare_records(records, sizes, seed):
    """相同输入去重；答案冲突的输入剔除；相同指令只进入一个集合。"""
    if any(sizes[name] <= 0 for name in ("train", "validation", "test")):
        raise ValueError("每个集合的数量必须大于 0")
    stats = Counter()
    unique = {}
    conflicts = set()
    for record in records:
        stats["source_rows"] += 1
        try:
            sample, group = convert_record(record)
        except ValueError:
            stats["invalid_rows"] += 1
            continue
        prompt = normalize(sample["messages"][0]["content"])
        if prompt in conflicts:
            stats["conflict_rows_removed"] += 1
        elif prompt in unique:
            old = unique[prompt][0]["messages"][1]["content"]
            if old == sample["messages"][1]["content"]:
                stats["duplicate_rows_removed"] += 1
            else:
                del unique[prompt]
                conflicts.add(prompt)
                stats["conflict_rows_removed"] += 2
        else:
            unique[prompt] = (sample, group)
    grouped = defaultdict(list)
    for sample, group in unique.values():
        grouped[group].append(sample)
    groups = list(grouped.items())
    random.Random(seed).shuffle(groups)
    stats["eligible_unique_rows"] = len(unique)
    stats["instruction_groups"] = len(groups)
    stats["conflicting_prompts"] = len(conflicts)
    splits = {}
    group_sets = {}
    # 先留出测试与验证；整组分配，不拆开同一指令的不同 input。
    for name in ("test", "validation", "train"):
        remaining = sizes[name]
        selected, unused = [], []
        selected_groups = set()
        for group, examples in groups:
            if len(examples) <= remaining:
                selected.extend(examples)
                selected_groups.add(group)
                remaining -= len(examples)
            else:
                unused.append((group, examples))
        if remaining:
            raise ValueError(f"无法按整组划分满足 {name}={sizes[name]}，请降低数量")
        splits[name] = selected
        group_sets[name] = selected_groups
        groups = unused
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if group_sets[left] & group_sets[right]:
            raise RuntimeError("发现跨集合指令重叠")
    stats["unused_unique_rows"] = sum(len(examples) for _, examples in groups)
    return splits, dict(stats)


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-size", type=int, default=2000)
    parser.add_argument("--val-size", type=int, default=200)
    parser.add_argument("--test-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    sizes = {"train": args.train_size, "validation": args.val_size, "test": args.test_size}
    if any(size <= 0 for size in sizes.values()):
        parser.error("每个数据集的样本数量必须大于 0")
    input_path = ROOT / "data" / "raw" / FILENAME
    manifest_path = input_path.parent / "source.json"
    if not input_path.exists() or not manifest_path.exists():
        parser.error("请先执行 python download_data.py")
    source = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw = input_path.read_bytes()
    if source["revision"] != REVISION or hashlib.sha256(raw).hexdigest() != source["sha256"]:
        raise ValueError("数据版本或 SHA256 不匹配，请重新下载")
    records = json.loads(raw)
    if not isinstance(records, list):
        raise ValueError("数据顶层必须是列表")
    splits, stats = prepare_records(records, sizes, args.seed)
    output = ROOT / "data" / "processed"
    output.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, rows in splits.items():
        path = output / f"{name}.jsonl"
        write_jsonl(path, rows)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_jsonl(output / "preview_train.jsonl", splits["train"][:20])
    report = {
        "source": source, "seed": args.seed, "sizes": sizes, "stats": stats,
        "sha256": hashes, "split_policy": "normalized instruction groups, exact prompt dedup",
        "limitations": "没有语义级去重或答案事实核验；开放回答不能用字符串相等衡量质量。",
    }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"sizes": sizes, "stats": stats}, ensure_ascii=False, indent=2))
    print("完成：data/processed/；人工抽查 preview_train.jsonl 中的 20 条训练样本。")


if __name__ == "__main__":
    main()
