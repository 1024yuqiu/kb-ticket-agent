"""索引构建：切分 corpus/ 的文档、调向量端点、把块与向量写进 SQLite 的 kb_chunks 表。

幂等：块 ID 由「文档编号 + 块序号」决定；某块的送嵌文本哈希与所用模型都没变时，沿用库里的旧向量、
不重新调用端点，整张表重复构建后内容不变。文档删改后多出来的旧块在同一事务里清掉。
向量先全部取回、再开写事务落库，端点中途失败时库保持原样。
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from kbta.clock import Clock, SystemClock, to_iso
from kbta.config import Settings
from kbta.data.db import connect, read_tx, write_tx
from kbta.kb.chunker import DEFAULT_MAX_CHARS, Chunk, chunk_file
from kbta.kb.doc_index import CORPUS_DIR
from kbta.kb.embedding import EmbeddingClient, EmbeddingError, pack_vector

_PLAIN_FIELDS = ("doc_id", "doc_no", "doc_title", "file_name", "chunk_idx", "section_path", "content")


@dataclass(frozen=True)
class IndexSummary:
    documents: int
    chunks: int
    embedded: int      # 本次实际调用端点生成向量的块数
    reused: int        # 沿用旧向量的块数
    removed: int       # 清掉的过期块数
    model: str
    dim: int
    total_tokens: int | None


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def collect_chunks(corpus_dir: Path = CORPUS_DIR, max_chars: int = DEFAULT_MAX_CHARS) -> tuple[int, list[Chunk]]:
    """切分目录下全部 .md，返回（文档数，块列表）。文档序号重复视为错误。"""
    files = sorted(Path(corpus_dir).glob("*.md"))
    if not files:
        raise ValueError(f"目录下没有 .md 文档：{corpus_dir}")
    chunks: list[Chunk] = []
    seen: set[str] = set()
    for f in files:
        part = chunk_file(f, max_chars)
        if part:
            if part[0].doc_id in seen:
                raise ValueError(f"文档序号重复：{part[0].doc_id}")
            seen.add(part[0].doc_id)
            chunks.extend(part)
    return len(seen), chunks


def build_index(
    settings: Settings,
    corpus_dir: Path = CORPUS_DIR,
    *,
    force: bool = False,
    max_chars: int = DEFAULT_MAX_CHARS,
    client: EmbeddingClient | None = None,
    clock: Clock | None = None,
    log: Callable[[str], None] = print,
) -> IndexSummary:
    """构建（或增量刷新）索引。force=True 时全部块重新向量化。"""
    documents, chunks = collect_chunks(corpus_dir, max_chars)
    log(f"切分完成：{documents} 篇文档 → {len(chunks)} 块（每块上限约 {max_chars} 字）")

    conn = connect(settings.db_path)
    try:
        with read_tx(conn):
            old = {r["chunk_id"]: dict(r) for r in conn.execute("SELECT * FROM kb_chunks")}
    finally:
        conn.close()

    own_client = client is None
    client = client or EmbeddingClient(settings)
    try:
        model = client.model
        hashes = {c.chunk_id: _sha256(c.embed_text) for c in chunks}
        todo = [
            c for c in chunks
            if force
            or c.chunk_id not in old
            or old[c.chunk_id]["embed_sha256"] != hashes[c.chunk_id]
            or old[c.chunk_id]["model"] != model
        ]
        log(f"向量模型：{model}；需要向量化 {len(todo)} 块，沿用旧向量 {len(chunks) - len(todo)} 块")
        fresh: dict[str, list[float]] = {}
        tokens: int | None = 0
        dim = 0
        if todo:
            result = client.embed([c.embed_text for c in todo])
            fresh = {c.chunk_id: v for c, v in zip(todo, result.vectors)}
            tokens, dim = result.total_tokens, result.dim
            log(f"向量化完成：{len(todo)} 块，维度 {dim}" + (f"，消耗 {tokens} tokens" if tokens is not None else ""))
    finally:
        if own_client:
            client.close()

    now = to_iso((clock or SystemClock()).now())
    keep = {c.chunk_id for c in chunks}
    conn = connect(settings.db_path)
    try:
        with write_tx(conn):
            stale = [cid for cid in old if cid not in keep]
            conn.executemany("DELETE FROM kb_chunks WHERE chunk_id = ?", [(cid,) for cid in stale])
            # 删旧块与改序号可能撞 UNIQUE(doc_id, chunk_idx)，所以先把要重写的块也清掉再插
            rewrite = [c for c in chunks if c.chunk_id in fresh or _plain_changed(old.get(c.chunk_id), c)]
            conn.executemany("DELETE FROM kb_chunks WHERE chunk_id = ?", [(c.chunk_id,) for c in rewrite])
            for c in rewrite:
                if c.chunk_id in fresh:
                    vec = fresh[c.chunk_id]
                    blob, row_dim, stamp = pack_vector(vec), len(vec), now
                    row_model, row_sha = model, hashes[c.chunk_id]
                else:  # 只有元数据变了：沿用旧向量
                    prev = old[c.chunk_id]
                    blob, row_dim, stamp = prev["embedding"], prev["dim"], prev["indexed_at"]
                    row_model, row_sha = prev["model"], prev["embed_sha256"]
                conn.execute(
                    "INSERT INTO kb_chunks (chunk_id, doc_id, doc_no, doc_title, file_name, chunk_idx,"
                    " section_path, content, embed_sha256, model, dim, embedding, indexed_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (c.chunk_id, c.doc_id, c.doc_no, c.doc_title, c.file_name, c.chunk_idx,
                     c.section_path, c.text, row_sha, row_model, row_dim, blob, stamp),
                )
            stats = conn.execute(
                "SELECT COUNT(*), COUNT(DISTINCT model), COUNT(DISTINCT dim), MIN(model), MIN(dim)"
                " FROM kb_chunks"
            ).fetchone()
            if stats[1] != 1 or stats[2] != 1:
                raise EmbeddingError("索引里的模型或维度不唯一，已回滚；请用 --force 重建")
            total, _, _, final_model, final_dim = stats
    finally:
        conn.close()

    summary = IndexSummary(
        documents=documents, chunks=total, embedded=len(fresh), reused=len(chunks) - len(fresh),
        removed=len(stale), model=final_model, dim=final_dim, total_tokens=tokens if todo else 0,
    )
    log(f"索引已写入：{summary.documents} 篇 / {summary.chunks} 块 / 维度 {summary.dim} / 模型 {summary.model}"
        f"（新向量化 {summary.embedded}，沿用 {summary.reused}，清除过期 {summary.removed}）")
    return summary


def _plain_changed(old_row: dict | None, chunk: Chunk) -> bool:
    if old_row is None:
        return True
    new = {
        "doc_id": chunk.doc_id, "doc_no": chunk.doc_no, "doc_title": chunk.doc_title,
        "file_name": chunk.file_name, "chunk_idx": chunk.chunk_idx,
        "section_path": chunk.section_path, "content": chunk.text,
    }
    return any(old_row[k] != new[k] for k in _PLAIN_FIELDS)
