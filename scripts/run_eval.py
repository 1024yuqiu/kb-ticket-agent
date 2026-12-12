r"""全量评测：一条命令复跑（60 道有答案题 + 20 道文档外题）。

用法（在仓库根目录）：
    .venv\Scripts\python.exe scripts\run_eval.py
    .venv\Scripts\python.exe scripts\run_eval.py --no-readme      # 不刷新 README 数字表

需要真实的向量端点（KBTA_EMBED_*，bge-m3 维度 1024）与问答模型（KBTA_LLM_*），开跑前自检不过就停（退出码 2）。
结果：results/eval-report.md（人读）、results/eval-report.json（演示台成绩单面板读这份）、
results/history/eval-<运行编号>.md|json（每次一份副本）；README 里的数字表同步刷新。
评测用独立库 data/eval-run.db（每次重建，不碰演示库）。全部题有结果时退出码 0，有题最终出错为 1。
数据均为虚构，仅做演示用途。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
try:
    import kbta  # noqa: F401
except ImportError:  # 未做可编辑安装时，直接从源码目录导入
    sys.path.insert(0, str(ROOT / "src"))

from kbta.evaluation.runner import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
