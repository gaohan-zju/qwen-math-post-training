"""下载固定版本的公开数据，并记录来源与文件校验值。"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
REPO = "llamafactory/alpaca_gpt4_zh"
REVISION = "065394ee242c43928298de8f43a8748ffd16f3e3"
FILENAME = "alpaca_gpt4_data_zh.json"


def main():
    hf = shutil.which("hf")
    if hf is None:
        raise SystemExit("请先执行：python -m pip install -r requirements.txt")
    destination = ROOT / "data" / "raw"
    destination.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    # 公共数据无需登录；将缓存限定在项目内。
    env["HF_HOME"] = str(ROOT / "data" / "hf_cache")
    env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    env["HF_HUB_DISABLE_XET"] = "1"
    subprocess.run(
        [hf, "download", REPO, FILENAME, "README.md", "--repo-type", "dataset",
         "--revision", REVISION, "--local-dir", str(destination)],
        check=True, env=env,
    )
    raw = (destination / FILENAME).read_bytes()
    rows = json.loads(raw)
    if not isinstance(rows, list):
        raise ValueError("数据顶层必须是列表")
    manifest = {
        "repo_id": REPO, "revision": REVISION, "filename": FILENAME,
        "source_url": f"https://huggingface.co/datasets/{REPO}/tree/{REVISION}",
        "original_project": "https://github.com/Instruction-Tuning-with-GPT-4/GPT-4-LLM",
        "sha256": hashlib.sha256(raw).hexdigest(), "rows": len(rows),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (destination / "source.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"下载完成：{len(rows)} 条，来源记录：data/raw/source.json")


if __name__ == "__main__":
    main()
