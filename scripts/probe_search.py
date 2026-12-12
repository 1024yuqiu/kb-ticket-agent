r"""检索自检：用几个探针问题实测 kb_search，打印每题 top-1 命中的文档、章节与相似度。

用法（在仓库根目录，先运行 scripts\build_index.py）：
    .venv\Scripts\python.exe scripts\probe_search.py
    .venv\Scripts\python.exe scripts\probe_search.py --top-k 3      # 同时列出每题前 3 名

探针只是「问题 + 应命中的文档编号」，检索走与 MCP 工具 kb_search 同一个函数；
不改文档、不做任何问答对照表。有题没命中应命中的文档时退出码为 1。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
try:
    import kbta  # noqa: F401
except ImportError:
    sys.path.insert(0, str(ROOT / "src"))

from kbta.config import load_settings  # noqa: E402
from kbta.kb import retriever  # noqa: E402

PROBES = (
    ("年假有几天", "doc-01"),
    ("出差住宿标准是多少", "doc-02"),
    ("VPN 连不上怎么办", "doc-03"),
    ("打印机卡纸怎么处理", "doc-10"),
)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="kb_search 探针自检")
    parser.add_argument("--top-k", type=int, default=1, help="每题打印前几名，默认 1")
    args = parser.parse_args(argv)

    settings = load_settings()
    failed = 0
    for question, expected in PROBES:
        result = retriever.search(question, max(args.top_k, 1), settings=settings)
        if not result["ok"]:
            print(f"探针失败：{question} → {result['error_code']}：{result['message']}", file=sys.stderr)
            return 2
        top = result["results"][0]
        hit = top["doc_id"] == expected
        failed += not hit
        print(f"[{'命中' if hit else '未命中'}] {question}  应命中 {expected}")
        for item in result["results"]:
            print(f"    #{item['rank']} {item['doc_id']} {item['doc_name']} | {item['section']}"
                  f" | 相似度 {item['score']:.4f}")
    print(f"结果：{len(PROBES) - failed}/{len(PROBES)} 题 top-1 命中应命中文档；模型 {result['model']}，维度 {result['dim']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
