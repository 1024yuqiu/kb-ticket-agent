r"""一键构建文档索引（可重复执行，幂等）。

用法（在仓库根目录）：
    .venv\Scripts\python.exe scripts\build_index.py            # 构建或增量刷新 data/kbta.db 里的 kb_chunks
    .venv\Scripts\python.exe scripts\build_index.py --force    # 全部块重新向量化
    .venv\Scripts\python.exe scripts\build_index.py --db D:\tmp\idx.db --corpus corpus

做的事：把 corpus/ 的 Markdown 文档按标题结构切块，逐块调向量端点生成向量，写进 SQLite 的 kb_chunks 表
（每块记录文档编号、章节路径、块序号、原文、所用模型名与向量维度）。
向量端点、密钥、模型名从 KBTA_EMBED_BASE_URL / KBTA_EMBED_API_KEY / KBTA_EMBED_MODEL 读取
（环境变量优先，其次仓库根目录 .env，示例见 .env.example）。

幂等：块的送嵌文本与模型都没变就沿用旧向量，不再调用端点；重复执行后表内容不变。
日志只打印文档数、块数、模型名与维度，不打印端点地址与密钥。
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
try:
    import kbta  # noqa: F401
except ImportError:  # 未做可编辑安装时，直接从源码目录导入
    sys.path.insert(0, str(ROOT / "src"))

from kbta.config import ConfigError, load_settings  # noqa: E402
from kbta.kb.chunker import DEFAULT_MAX_CHARS  # noqa: E402
from kbta.kb.doc_index import CORPUS_DIR  # noqa: E402
from kbta.kb.embedding import EmbeddingError  # noqa: E402
from kbta.kb.indexer import build_index  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="构建文档向量索引")
    parser.add_argument("--db", type=Path, help="索引所在 SQLite 库，默认取 KBTA_DB_PATH")
    parser.add_argument("--corpus", type=Path, default=CORPUS_DIR, help="文档目录，默认 corpus/")
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS, help="单块字数上限")
    parser.add_argument("--force", action="store_true", help="忽略已有向量，全部重新向量化")
    args = parser.parse_args(argv)

    try:
        settings = load_settings()
        if args.db is not None:
            settings = dataclasses.replace(settings, db_path=args.db.resolve())
        build_index(settings, args.corpus, force=args.force, max_chars=args.max_chars)
    except (ConfigError, EmbeddingError, ValueError) as exc:
        print(f"构建失败：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())