r"""下载并校验部署用向量模型文件（只用标准库，可在部署机上直接跑）。

用法（在仓库根目录）：
    python deploy/fetch_model.py              # 缺的文件下载，已有的校验 SHA-256
    python deploy/fetch_model.py --verify     # 只校验，不下载；有缺失或哈希不符退出码 1

文件清单、来源地址（按提交号钉死）、大小与 SHA-256 写在 deploy/models/MANIFEST.json。
下载先写 .part 临时文件，大小与哈希都对上才改名落位，对不上就删掉临时文件并报错，不留半截文件。
走代理时照常设 HTTPS_PROXY 环境变量（urllib 会读）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "models" / "MANIFEST.json"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_manifest(path: Path = MANIFEST) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def model_dir(manifest: dict) -> Path:
    return MANIFEST.parent / manifest["dir"]


def verify(manifest: dict) -> list[str]:
    """返回问题清单（空表示全部文件在位且哈希一致）。"""
    problems = []
    base = model_dir(manifest)
    for item in manifest["files"]:
        p = base / item["name"]
        if not p.is_file():
            problems.append(f"缺文件：{item['name']}")
        elif p.stat().st_size != item["size"]:
            problems.append(f"大小不符：{item['name']}（{p.stat().st_size} ≠ {item['size']}）")
        elif sha256_of(p) != item["sha256"]:
            problems.append(f"SHA-256 不符：{item['name']}")
    return problems


def download(item: dict, dest: Path) -> None:
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(item["url"], headers={"User-Agent": "kbta-deploy-fetch/1"})
    h = hashlib.sha256()
    size = 0
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, part.open("wb") as out:
            for block in iter(lambda: resp.read(1 << 20), b""):
                out.write(block)
                h.update(block)
                size += len(block)
        if size != item["size"] or h.hexdigest() != item["sha256"]:
            raise RuntimeError(f"{item['name']} 下载后校验不符：大小 {size}，SHA-256 {h.hexdigest()}")
        part.replace(dest)
    finally:
        if part.exists():
            part.unlink()


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="下载并校验部署用向量模型")
    parser.add_argument("--verify", action="store_true", help="只校验，不下载")
    args = parser.parse_args(argv)
    manifest = load_manifest()
    base = model_dir(manifest)
    base.mkdir(parents=True, exist_ok=True)
    if not args.verify:
        for item in manifest["files"]:
            dest = base / item["name"]
            if dest.is_file() and dest.stat().st_size == item["size"] and sha256_of(dest) == item["sha256"]:
                print(f"已在位：{item['name']}")
                continue
            print(f"下载：{item['name']}（{item['size']} 字节，来自 {item['repo']}@{item['revision'][:12]}）", flush=True)
            download(item, dest)
    problems = verify(manifest)
    for p in problems:
        print(p)
    if problems:
        return 1
    print(f"模型文件校验通过：{manifest['model_id']}，{len(manifest['files'])} 个文件，SHA-256 全部一致")
    return 0


if __name__ == "__main__":
    sys.exit(main())
