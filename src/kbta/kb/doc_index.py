"""文档索引登记：把 corpus/ 下的 Markdown 文档登记进 kb_documents 表。

一期只登记元信息（标题、发文单位、文件编号、版本、生效日期）与正文路径、大小、哈希，
不做切分、向量化与检索（二期实现）。登记是「整表替换」：同一批文档重复登记结果相同，不产生重复行。
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from pathlib import Path
from typing import Any

from kbta.clock import Clock, SystemClock, to_iso
from kbta.config import PROJECT_ROOT
from kbta.data.db import connect, read_tx, write_tx

CORPUS_DIR = PROJECT_ROOT / "corpus"

_FILE_PREFIX = re.compile(r"^(\d+)-")
_META_ROW = re.compile(r"^\|\s*(?P<key>[^|]+?)\s*\|\s*(?P<value>.*?)\s*\|\s*$")
_META_KEYS = {
    "发文单位": "issuer",
    "文件编号": "doc_no",
    "版本号": "version",
    "生效日期": "effective_date",
}


def parse_document(path: Path, root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """读一篇文档，返回登记所需的元信息。文件名须以数字序号开头（如 03-xxx.md）。"""
    match = _FILE_PREFIX.match(path.name)
    if match is None:
        raise ValueError(f"文档文件名须以数字序号开头：{path.name}")
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig")

    title = None
    meta: dict[str, str] = {}
    for line in text.splitlines():
        if title is None and line.startswith("# "):
            title = line[2:].strip()
            continue
        row = _META_ROW.match(line)
        if row and row.group("key") in _META_KEYS:
            meta.setdefault(_META_KEYS[row.group("key")], row.group("value"))
    if not title:
        raise ValueError(f"文档缺少一级标题：{path.name}")

    try:
        rel = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        rel = path.resolve().as_posix()
    return {
        "doc_id": f"doc-{int(match.group(1)):02d}",
        "title": title,
        "file_name": path.name,
        "path": rel,
        "issuer": meta.get("issuer"),
        "doc_no": meta.get("doc_no"),
        "version": meta.get("version"),
        "effective_date": meta.get("effective_date"),
        "size_bytes": len(raw),
        "content_sha256": hashlib.sha256(raw).hexdigest(),
    }


def scan_corpus(corpus_dir: Path = CORPUS_DIR, root: Path = PROJECT_ROOT) -> list[dict[str, Any]]:
    """扫描目录下全部 .md 文档，按序号排序；序号重复视为错误。"""
    files = sorted(Path(corpus_dir).glob("*.md"))
    records = [parse_document(f, root) for f in files]
    seen: set[str] = set()
    for record in records:
        if record["doc_id"] in seen:
            raise ValueError(f"文档序号重复：{record['doc_id']}")
        seen.add(record["doc_id"])
    return records


def register_documents(
    db_path: Path,
    records: list[dict[str, Any]],
    clock: Clock | None = None,
) -> int:
    """整表替换式登记，返回登记篇数。同一事务内完成，失败时旧登记不受影响。"""
    now = to_iso((clock or SystemClock()).now())
    conn = connect(Path(db_path))
    try:
        with write_tx(conn):
            conn.execute("DELETE FROM kb_documents")
            conn.executemany(
                "INSERT INTO kb_documents (doc_id, title, file_name, path, issuer, doc_no,"
                " version, effective_date, size_bytes, content_sha256, registered_at)"
                " VALUES (:doc_id, :title, :file_name, :path, :issuer, :doc_no,"
                " :version, :effective_date, :size_bytes, :content_sha256, :registered_at)",
                [{**r, "registered_at": now} for r in records],
            )
    finally:
        conn.close()
    return len(records)


def list_documents(db_path: Path) -> list[dict[str, Any]]:
    """读已登记的文档，按 doc_id 排序。"""
    conn = connect(Path(db_path))
    try:
        with read_tx(conn):
            rows: list[sqlite3.Row] = conn.execute(
                "SELECT * FROM kb_documents ORDER BY doc_id"
            ).fetchall()
    finally:
        conn.close()
    return [dict(row) for row in rows]
