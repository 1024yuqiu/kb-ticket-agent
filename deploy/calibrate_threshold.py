r"""拒答阈值 KBTA_QA_MIN_SCORE 重标：按主线为 bge-m3 定 0.55 时的同一套方法，为部署用小模型索引重新定值。

用法（在仓库根目录，主线虚拟环境；先起好 deploy/embed_server.py）：
    python deploy/calibrate_threshold.py --out deploy/results/<目录>/calibration.json

方法（照搬二期第 2 单定 0.55 的做法，开跑前写定，不看评测集）：
1. 应答探针：scripts/probe_search.py 的同一组 4 个探针问题，用部署向量服务取查询向量，
   与索引全部块算余弦相似度（与 retriever.search 同一算法），记 top-1 相似度与是否命中应命中文档；
2. 跨文档块相似度：索引里所有「不属于同一篇文档」的块两两余弦相似度（有序对，主线 bge-m3 那次是 15962 对），
   取第 1 / 10 / 50 / 90 / 99 百分位（线性插值）；
3. 定值规则：新阈值 = 跨文档块相似度中位数四舍五入到 0.01（bge-m3：中位数 0.552 → 0.55），
   并要求它严格低于 4 个探针 top-1 的最小值、且 4 个探针 top-1 全部命中应命中文档；任一条不满足就不出值（退出码 1）。
4. 方法复现核对：对主线 bge-m3 索引（data/kbta.db，只读、immutable 打开，不调端点）算同一组跨文档分位点，
   应复现二期记录的 P1 0.425 / P10 0.48 / P50 0.552 / P90 0.643 / P99 0.777（各差 ≤ 0.001），复现不了也不出值。

不读 eval/dataset.json，不调问答模型，不写任何库。向量端点只认本脚本参数（默认本机服务），令牌取 KBTA_EMBED_SERVER_TOKEN。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
try:
    import kbta  # noqa: F401
except ImportError:
    sys.path.insert(0, str(ROOT / "src"))

from kbta.config import load_settings  # noqa: E402
from kbta.kb.embedding import EmbeddingClient, cosine, unpack_vector  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from probe_search import PROBES  # noqa: E402

MODEL = "bge-small-zh-v1.5"
DIM = 512
DEPLOY_DB = ROOT / "deploy" / "data" / "kbta.db"
M3_DB = ROOT / "data" / "kbta.db"
PCTS = (1, 10, 50, 90, 99)
M3_RECORDED = {1: 0.425, 10: 0.48, 50: 0.552, 90: 0.643, 99: 0.777}
M3_RECORDED_PAIRS = 15962
M3_RECORDED_PROBES = (0.69, 0.77)
M3_THRESHOLD = 0.55


def read_chunks(db: Path) -> list[dict]:
    conn = sqlite3.connect(f"file:{db.as_posix()}?mode=ro&immutable=1", uri=True)
    try:
        rows = conn.execute(
            "SELECT chunk_id, doc_id, model, dim, embedding FROM kb_chunks ORDER BY doc_id, chunk_idx").fetchall()
    finally:
        conn.close()
    return [{"chunk_id": c, "doc_id": d, "model": m, "dim": n, "vec": unpack_vector(e)} for c, d, m, n, e in rows]


def percentile(sorted_vals: list[float], p: float) -> float:
    """线性插值百分位（与 numpy 默认口径相同）。"""
    k = (len(sorted_vals) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def cross_doc_stats(chunks: list[dict]) -> dict:
    vals = []
    for a in chunks:
        for b in chunks:
            if a["doc_id"] != b["doc_id"]:
                vals.append(cosine(a["vec"], b["vec"]))
    vals.sort()
    return {"pairs_ordered": len(vals), "min": vals[0], "max": vals[-1],
            "percentiles": {str(p): percentile(vals, p) for p in PCTS}}


def probe_scores(chunks: list[dict], settings) -> list[dict]:
    with EmbeddingClient(settings) as client:
        qvecs = client.embed([q.strip() for q, _ in PROBES]).vectors
    out = []
    for (question, expected), qv in zip(PROBES, qvecs):
        scored = sorted(((cosine(qv, c["vec"]), c) for c in chunks), key=lambda t: (-t[0], t[1]["chunk_id"]))
        top = scored[0]
        out.append({"question": question, "expected_doc": expected, "top1_chunk": top[1]["chunk_id"],
                    "top1_doc": top[1]["doc_id"], "top1_score": round(top[0], 4), "hit": top[1]["doc_id"] == expected,
                    "top3": [{"chunk_id": c["chunk_id"], "score": round(s, 4)} for s, c in scored[:3]]})
    return out


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="按 bge-m3 定 0.55 的同一方法为小模型索引重标拒答阈值")
    parser.add_argument("--embed-url", default="http://127.0.0.1:8090/v1")
    parser.add_argument("--index", type=Path, default=DEPLOY_DB)
    parser.add_argument("--m3-index", type=Path, default=M3_DB)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    problems: list[str] = []
    m3_chunks = read_chunks(args.m3_index.resolve())
    m3 = cross_doc_stats(m3_chunks)
    for p, rec in M3_RECORDED.items():
        got = m3["percentiles"][str(p)]
        if abs(got - rec) > 0.001 + 1e-9:
            problems.append(f"bge-m3 跨文档 P{p} 复现为 {got:.4f}，与二期记录 {rec} 不符")
    if m3["pairs_ordered"] != M3_RECORDED_PAIRS:
        problems.append(f"bge-m3 跨文档对数 {m3['pairs_ordered']}，与二期记录 {M3_RECORDED_PAIRS} 不符")
    print(f"方法复现（bge-m3 索引 {len(m3_chunks)} 块，{m3['pairs_ordered']} 对）："
          + "、".join(f"P{p} {m3['percentiles'][str(p)]:.4f}" for p in PCTS))

    chunks = read_chunks(args.index.resolve())
    if {(c["model"], c["dim"]) for c in chunks} != {(MODEL, DIM)}:
        print(f"部署索引不是 {MODEL}/{DIM}，停")
        return 2
    small = cross_doc_stats(chunks)
    print(f"小模型跨文档（{len(chunks)} 块，{small['pairs_ordered']} 对）："
          + "、".join(f"P{p} {small['percentiles'][str(p)]:.4f}" for p in PCTS)
          + f"；最小 {small['min']:.4f} 最大 {small['max']:.4f}")

    token = os.environ.get("KBTA_EMBED_SERVER_TOKEN") or "local-no-token"
    settings = dataclasses.replace(load_settings(), embed_base_url=args.embed_url.rstrip("/"), embed_api_key=token,
                                   embed_model=MODEL, embed_timeout=60.0, embed_batch_size=16)
    probes = probe_scores(chunks, settings)
    for pr in probes:
        print(f"探针 [{'命中' if pr['hit'] else '未命中'}] {pr['question']} → {pr['top1_chunk']} {pr['top1_score']:.4f}")
    probe_min = min(p["top1_score"] for p in probes)
    probe_max = max(p["top1_score"] for p in probes)
    median = small["percentiles"]["50"]
    threshold = round(median + 1e-12, 2)
    if not all(p["hit"] for p in probes):
        problems.append("有探针 top-1 没命中应命中文档")
    if not threshold < probe_min:
        problems.append(f"中位数取整 {threshold} 不低于探针 top-1 最小值 {probe_min}")

    out = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "method": "新阈值 = 跨文档块两两余弦相似度（有序对）中位数四舍五入到 0.01，须严格低于 4 个应答探针 top-1 最小值且探针全部命中；"
                  "与二期为 bge-m3 定 0.55 的方法相同，不使用评测集",
        "embed_model": MODEL, "embed_dim": DIM, "index": "deploy/data/kbta.db", "index_chunks": len(chunks),
        "probes": probes, "probe_top1_min": probe_min, "probe_top1_max": probe_max,
        "cross_doc": small,
        "m3_reproduction": {"index": "data/kbta.db", "chunks": len(m3_chunks), **m3,
                            "recorded_percentiles": {str(k): v for k, v in M3_RECORDED.items()},
                            "recorded_pairs": M3_RECORDED_PAIRS, "recorded_probe_top1": list(M3_RECORDED_PROBES),
                            "recorded_threshold": M3_THRESHOLD},
        "threshold": None if problems else threshold,
        "problems": problems,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    if problems:
        for p in problems:
            print("不出值：" + p)
        return 1
    print(f"新阈值 {threshold}（跨文档中位数 {median:.4f}；探针 top-1 {probe_min:.4f}–{probe_max:.4f}）→ {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
