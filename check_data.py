"""检查公开数据转换后的 SFT 对话数据。仅使用 Python 标准库。"""

import argparse
import json
from pathlib import Path


def validate_sample(sample):
    """返回 (是否通过, 原因)，遇到第一个问题即返回。"""
    if not isinstance(sample, dict):
        return False, "样本必须是字典"

    messages = sample.get("messages")
    if not isinstance(messages, list) or not messages:
        return False, "messages 必须是非空列表"

    allowed_roles = {"system", "user", "assistant"}
    for index, message in enumerate(messages, start=1):
        if not isinstance(message, dict):
            return False, f"第 {index} 条消息必须是字典"
        if "role" not in message or "content" not in message:
            return False, f"第 {index} 条消息缺少 role 或 content"

        role = message["role"]
        content = message["content"]
        if not isinstance(role, str) or role not in allowed_roles:
            return False, f"第 {index} 条消息的 role 不合法"
        if not isinstance(content, str):
            return False, f"{role} 的 content 必须是字符串"
        if not content.strip():
            return False, f"{role} 的 content 为空"

    if messages[-1]["role"] != "assistant":
        return False, "最后一条消息的 role 不是 assistant"

    return True, "通过"


def check_file(input_path, output_path):
    """检查 JSONL，跳过空白行，将通过的样本写入输出文件。"""
    input_path = Path(input_path)
    output_path = Path(output_path)
    if input_path.resolve() == output_path.resolve():
        raise ValueError("输入和输出路径不能相同")

    total = 0
    passed = 0
    # w 模式会覆盖上一次结果，重复运行不会追加数据。
    with input_path.open("r", encoding="utf-8-sig") as source:
        with output_path.open("w", encoding="utf-8") as target:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                total += 1
                try:
                    sample = json.loads(line)
                except json.JSONDecodeError as error:
                    print(f"第 {line_number} 条：失败，JSON 格式错误：{error.msg}")
                    continue

                valid, reason = validate_sample(sample)
                if valid:
                    passed += 1
                    target.write(json.dumps(sample, ensure_ascii=False) + "\n")
                    print(f"第 {line_number} 条：通过")
                else:
                    print(f"第 {line_number} 条：失败，{reason}")

    failed = total - passed
    print(f"总计：{total} 条，通过：{passed} 条，失败：{failed} 条")
    return total, passed, failed


def main():
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=folder / "data/processed/train.jsonl")
    parser.add_argument("--output", type=Path, default=folder / "data/processed/checked_train.jsonl")
    args = parser.parse_args()
    if not args.input.exists():
        parser.error("输入不存在，请先运行 download_data.py 和 prepare_data.py")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _, _, failed = check_file(args.input, args.output)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
