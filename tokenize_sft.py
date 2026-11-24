"""为 Qwen2.5-0.5B-Instruct 构造单轮 SFT 张量所需的 token 和标签。"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from check_data import validate_sample
from prepare_data import write_jsonl

ROOT = Path(__file__).resolve().parent
DEFAULT_TOKENIZER = ROOT / "models" / "qwen2.5-0.5b-instruct-tokenizer"
EOS = "<|im_end|>"
IGNORE_INDEX = -100


def encode_sample(tokenizer, sample):
    """仅监督最后的回答正文及结束标记，保留未错位的 labels。"""
    valid, reason = validate_sample(sample)
    if not valid:
        raise ValueError(reason)
    messages = sample["messages"]
    roles = [message["role"] for message in messages]
    if roles not in (["user", "assistant"], ["system", "user", "assistant"]):
        raise ValueError("需要单轮 user/assistant 对话，可带一条 system 消息")
    if any(marker in message["content"] for message in messages
           for marker in ("<|im_start|>", EOS, "<|endoftext|>")):
        raise ValueError("消息正文包含 Qwen 对话控制标记")

    # 推理前缀包含 assistant 角色头，训练文本还包含实际答案。
    prefix = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True
    )
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    target = messages[-1]["content"] + EOS
    text = prefix + target
    if not prefix or not rendered.startswith(text) or rendered[len(text):].strip():
        raise ValueError("对话模板的前缀、回答或结束标记与预期不符")

    # 对连续文本只编码一次。用字符偏移找边界，防止分开编码时 BPE 合并结果不同。
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = encoded["input_ids"]
    labels = []
    for token, (start, end) in zip(input_ids, encoded["offset_mapping"]):
        if start < len(prefix) < end:
            raise ValueError("token 横跨提示与回答边界")
        labels.append(token if start >= len(prefix) else IGNORE_INDEX)
    supervised = [token for token in labels if token != IGNORE_INDEX]
    if (not supervised or labels[0] != IGNORE_INDEX
            or supervised[-1] != tokenizer.eos_token_id
            or tokenizer.decode(supervised, clean_up_tokenization_spaces=False) != target):
        raise ValueError("标签无法完整还原回答及 EOS")
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}


def encode_file(path, tokenizer, max_length):
    examples = []
    stats = Counter(source_rows=0, kept_rows=0, too_long=0, supervised_tokens=0)
    with path.open(encoding="utf-8-sig") as source:
        for index, line in enumerate(source, 1):
            if not line.strip():
                continue
            stats["source_rows"] += 1
            try:
                example = encode_sample(tokenizer, json.loads(line))
            except ValueError as error:
                raise ValueError(f"{path.name} 第 {index} 行：{error}") from error
            if len(example["input_ids"]) > max_length:
                stats["too_long"] += 1
                continue
            examples.append(example)
            stats["kept_rows"] += 1
            stats["supervised_tokens"] += sum(label != IGNORE_INDEX for label in example["labels"])
    if not examples:
        raise ValueError(f"{path.name} 没有可用样本，请检查输入或增大 --max-length")
    return examples, dict(stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "tokenized")
    parser.add_argument("--max-length", type=int, default=512)
    args = parser.parse_args()
    if args.max_length < 2:
        parser.error("--max-length 必须至少为 2")
    if args.input_dir.resolve() == args.output_dir.resolve():
        parser.error("输入和输出目录必须不同")
    if not args.tokenizer_dir.is_dir():
        parser.error("未找到 tokenizer 目录，请按 README 下载 tokenizer 文件")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True, use_fast=True)
    if not tokenizer.is_fast or tokenizer.eos_token != EOS:
        parser.error("需要 Qwen2.5 Instruct 的 fast tokenizer，且 EOS 为 " + EOS)
    split_names = ("train", "validation", "test")
    input_paths = {name: args.input_dir / f"{name}.jsonl" for name in split_names}
    if not all(path.is_file() for path in input_paths.values()):
        parser.error("缺少划分后的 JSONL，请先执行 prepare_data.py")
    splits, stats = {}, {}
    for name, path in input_paths.items():
        splits[name], stats[name] = encode_file(path, tokenizer, args.max_length)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        write_jsonl(args.output_dir / f"{name}.jsonl", rows)

    row = splits["train"][0]
    boundary = next(i for i, label in enumerate(row["labels"]) if label != IGNORE_INDEX)
    preview = {
        "masked_prompt": tokenizer.decode(row["input_ids"][:boundary], clean_up_tokenization_spaces=False),
        "supervised_answer": tokenizer.decode(row["labels"][boundary:], clean_up_tokenization_spaces=False),
        "first_label_index": boundary,
        "first_predicting_logit_index": boundary - 1,
        **row,
    }
    report = {
        "tokenizer_dir": str(args.tokenizer_dir),
        "tokenizer_sha256": hashlib.sha256((args.tokenizer_dir / "tokenizer.json").read_bytes()).hexdigest(),
        "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "eos_token_id": tokenizer.eos_token_id,
        "max_length": args.max_length,
        "split_stats": stats,
    }
    for filename, payload in (("preview_train.json", preview), ("report.json", report)):
        (args.output_dir / filename).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"已生成 token 数据和训练样本预览：{args.output_dir}")


if __name__ == "__main__":
    main()
