"""检索与取文（二期第 1 单：向量检索）。

- search：把问题送向量端点得到查询向量，与 kb_chunks 里全部块向量在本进程内算余弦相似度，返回 top-k 块。
  向量计算用标准库完成（块数为几十到几百量级，不需要向量库或数值框架）。
- get_doc：按 doc_id 返回整篇原文，或用 chunk_idx 返回其中一块。

业务失败以 {ok: False, error_code, message} 返回，不抛异常，方便 MCP 调用方读懂原因：
INVALID_ARGUMENT、INDEX_NOT_BUILT、INDEX_MODEL_MISMATCH、EMBED_UNAVAILABLE、DOC_NOT_FOUND、CHUNK_NOT_FOUND。
双路检索（加关键词召回）与拒答阈值留给后续单，本模块的 score 就是纯余弦相似度。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from kbta.config import Settings, load_settings
from kbta.data.db import connect, read_tx
from kbta.kb.doc_index import CORPUS_DIR
from kbta.kb.embedding import EmbeddingClient, EmbeddingError, cosine, unpack_vector

MAX_TOP_K = 20
_DOC_ID = re.compile(r"^(?:doc-)?(\d{1,3})$", re.IGNORECASE)
_TITLE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)


def _error(code: str, message: str, **extra: Any) -> dict[str, Any]:
    return {"ok": False, "error_code": code, "message": message, **extra}


def _read_chunks(db_path: Path, with_vectors: bool) -> list[dict[str, Any]]:
    columns = "chunk_id, doc_id, doc_no, doc_title, file_name, chunk_idx, section_path, content, model, dim"
    if with_vectors:
        columns += ", embedding"
    conn = connect(db_path)
    try:
        with read_tx(conn):
            rows = conn.execute(f"SELECT {columns} FROM kb_chunks ORDER BY doc_id, chunk_idx").fetchall()
    finally:
        conn.close()
    return [dict(r) for r in rows]


def search(
    query: str,
    top_k: int = 5,
    *,
    settings: Settings | None = None,
    client: EmbeddingClient | None = None,
) -> dict[str, Any]:
    """返回 {ok, query, top_k, model, dim, results: [{rank, doc_id, doc_name, doc_no, chunk_id,
    section, snippet, score}]}；score 为余弦相似度（保留 4 位小数），snippet 为块原文。"""
    if not isinstance(query, str) or not query.strip():
        return _error("INVALID_ARGUMENT", "query 不能为空")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= MAX_TOP_K:
        return _error("INVALID_ARGUMENT", f"top_k 必须是 1 到 {MAX_TOP_K} 的整数，当前值：{top_k!r}")
    settings = settings or load_settings()

    rows = _read_chunks(settings.db_path, with_vectors=True)
    if not rows:
        return _error("INDEX_NOT_BUILT", "文档索引还没有构建：请先运行 scripts/build_index.py")
    models = {r["model"] for r in rows}
    if len(models) != 1 or (settings.embed_model and settings.embed_model not in models):
        return _error(
            "INDEX_MODEL_MISMATCH",
            f"索引使用的向量模型是 {'、'.join(sorted(models))}，与当前配置的 KBTA_EMBED_MODEL 不一致，"
            "请重新运行 scripts/build_index.py --force",
        )

    own_client = client is None
    try:
        client = client or EmbeddingClient(settings)
        result = client.embed([query.strip()])
    except EmbeddingError as exc:
        return _error("EMBED_UNAVAILABLE", f"无法生成查询向量：{exc}")
    finally:
        if own_client and client is not None:
            client.close()

    qvec = result.vectors[0]
    dim = rows[0]["dim"]
    if len(qvec) != dim:
        return _error("INDEX_MODEL_MISMATCH", f"查询向量维度 {len(qvec)} 与索引维度 {dim} 不一致，请重建索引")

    scored = [(cosine(qvec, unpack_vector(r["embedding"])), r) for r in rows]
    scored.sort(key=lambda item: (-item[0], item[1]["chunk_id"]))
    results = [
        {
            "rank": i,
            "doc_id": r["doc_id"],
            "doc_name": r["doc_title"],
            "doc_no": r["doc_no"],
            "chunk_id": r["chunk_id"],
            "section": r["section_path"],
            "snippet": r["content"],
            "score": round(score, 4),
        }
        for i, (score, r) in enumerate(scored[:top_k], start=1)
    ]
    return {"ok": True, "query": query, "top_k": top_k, "model": rows[0]["model"], "dim": dim,
            "results": results}


def _normalize_doc_id(doc_id: Any) -> str | None:
    match = _DOC_ID.match(str(doc_id).strip()) if doc_id is not None else None
    return f"doc-{int(match.group(1)):02d}" if match else None


def _find_doc_file(norm_id: str, corpus_dir: Path) -> Path | None:
    prefix = int(norm_id.split("-")[1])
    for path in sorted(Path(corpus_dir).glob("*.md")):
        m = re.match(r"^(\d+)-", path.name)
        if m and int(m.group(1)) == prefix:
            return path
    return None


def get_doc(
    doc_id: str,
    chunk_idx: int | None = None,
    *,
    settings: Settings | None = None,
    corpus_dir: Path = CORPUS_DIR,
) -> dict[str, Any]:
    """整篇：{ok, doc_id, doc_name, doc_no, file_name, content}。
    指定块：{ok, doc_id, doc_name, doc_no, file_name, chunk_count, chunk: {chunk_id, chunk_idx, section, content}}。
    doc_id 写 doc-03，也容忍 03 / 3。"""
    norm = _normalize_doc_id(doc_id)
    if norm is None:
        return _error("INVALID_ARGUMENT", f"doc_id 格式应为 doc-03（取自 kb_search 结果），当前值：{doc_id!r}")
    if chunk_idx is not None and (isinstance(chunk_idx, bool) or not isinstance(chunk_idx, int) or chunk_idx < 0):
        return _error("INVALID_ARGUMENT", f"chunk_idx 必须是从 0 起的整数，当前值：{chunk_idx!r}")

    if chunk_idx is None:
        path = _find_doc_file(norm, corpus_dir)
        if path is None:
            return _error("DOC_NOT_FOUND", f"没有 {norm} 这篇文档")
        content = path.read_text(encoding="utf-8-sig")
        title = _TITLE.search(content)
        doc_no = re.search(r"^\|\s*文件编号\s*\|\s*(.*?)\s*\|\s*$", content, re.MULTILINE)
        return {
            "ok": True, "doc_id": norm,
            "doc_name": title.group(1) if title else path.stem,
            "doc_no": doc_no.group(1) if doc_no else None,
            "file_name": path.name, "content": content,
        }

    settings = settings or load_settings()
    rows = [r for r in _read_chunks(settings.db_path, with_vectors=False) if r["doc_id"] == norm]
    if not rows:
        if _find_doc_file(norm, corpus_dir) is None:
            return _error("DOC_NOT_FOUND", f"没有 {norm} 这篇文档")
        return _error("INDEX_NOT_BUILT", "文档索引还没有构建：请先运行 scripts/build_index.py")
    hit = next((r for r in rows if r["chunk_idx"] == chunk_idx), None)
    if hit is None:
        return _error("CHUNK_NOT_FOUND", f"{norm} 共 {len(rows)} 块，没有第 {chunk_idx} 块（序号从 0 起）",
                      chunk_count=len(rows))
    return {
        "ok": True, "doc_id": norm, "doc_name": hit["doc_title"], "doc_no": hit["doc_no"],
        "file_name": hit["file_name"], "chunk_count": len(rows),
        "chunk": {"chunk_id": hit["chunk_id"], "chunk_idx": hit["chunk_idx"],
                  "section": hit["section_path"], "content": hit["content"]},
    }
