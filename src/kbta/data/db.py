"""工单与审计 SQLite 库：建表与连接。

表：
- tickets        工单主表（一行一张单，含时间线关键时间点）
- ticket_events  工单时间线（给人看的业务事件：建单、流转、处理记录、分派、追问、催办、升级）
- audit_log      审计表（每次工单类工具调用一条，含被拒绝的调用）
- kb_documents   文档索引登记表（元信息与正文路径）
- kb_chunks      文档块与向量表（二期：切分后的原文块、向量、所用模型名与维度）
- traces / trace_log  调用链（四期：一次问答一个关联号，各步输入输出原文）
- notifications  播报（四期：催办、升级通知）
- demo_clock     演示时钟锚点（四期：加速 / 拨快）

去重的唯一性约束：同一提问人 + 同一归一化问题键，在「未关闭」状态下最多一张单，
由部分唯一索引 ux_tickets_open_question 在库层兜底（应用层先查、库层再拦并发）。
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from collections.abc import Iterator
from pathlib import Path

# v2：新增 kb_documents；v3：新增 kb_chunks（块与向量）；
# v4：tickets 加拒答原因、最高相似度、关联号、人工接管字段，audit_log 加关联号，
#     新增 traces / trace_log（调用链）、notifications（播报）、demo_clock（演示时钟）。
# 建表语句均为 IF NOT EXISTS，旧库补列走 _MIGRATE_COLUMNS，可直接升级
SCHEMA_VERSION = 4

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS tickets (
    id                INTEGER PRIMARY KEY,               -- 内部序号，工单号由它生成
    ticket_id         TEXT    NOT NULL UNIQUE,           -- 对外工单号，如 TK-000001
    requester         TEXT    NOT NULL,                  -- 提问人
    question          TEXT    NOT NULL,                  -- 原问题（原样保存）
    question_key      TEXT    NOT NULL,                  -- 归一化问题键，去重用
    retrieval_log     TEXT    NOT NULL DEFAULT '[]',     -- 已尝试的检索记录（JSON 数组）
    category          TEXT    NOT NULL DEFAULT '未分类', -- 初步分类
    source            TEXT    NOT NULL DEFAULT 'manual'
                      CHECK (source IN ('refusal', 'user_request', 'manual')),
    status            TEXT    NOT NULL DEFAULT 'new'
                      CHECK (status IN ('new', 'in_progress', 'pending_info',
                                        'resolved', 'closed', 'escalated')),
    priority          TEXT    NOT NULL DEFAULT 'normal'
                      CHECK (priority IN ('normal', 'high', 'urgent')),
    assignee          TEXT,                              -- 处理人，NULL 表示待分派
    remind_count      INTEGER NOT NULL DEFAULT 0,        -- 催办次数（四期使用）
    last_reminded_at  TEXT,                              -- 最近一次催办时间（四期节流使用）
    escalation_level  INTEGER NOT NULL DEFAULT 0,        -- 升级级数（四期使用）
    created_at        TEXT    NOT NULL,
    updated_at        TEXT    NOT NULL,
    first_response_at TEXT,                              -- 首次进入「处理中」
    resolved_at       TEXT,                              -- 最近一次进入「已解决」
    closed_at         TEXT,
    escalated_at      TEXT,                              -- 最近一次进入「已升级」
    refusal_reason    TEXT,                              -- 拒答转单时的拒答原因（v4）
    top_score         REAL,                              -- 拒答转单时检索的最高相似度（v4）
    trace_id          TEXT,                              -- 建单那次问答的调用链关联号（v4）
    human_takeover    INTEGER NOT NULL DEFAULT 0,        -- 1 = 已由人工接管，Agent 不再自动回复追问（v4）
    taken_over_by     TEXT,                              -- 接管人（v4）
    taken_over_at     TEXT                               -- 接管时间（v4）
);

-- 未关闭工单内「提问人 + 问题键」唯一；关单后同一问题可以重新建单
CREATE UNIQUE INDEX IF NOT EXISTS ux_tickets_open_question
    ON tickets (requester, question_key) WHERE status <> 'closed';
CREATE INDEX IF NOT EXISTS ix_tickets_status    ON tickets (status);
CREATE INDEX IF NOT EXISTS ix_tickets_requester ON tickets (requester, status);

CREATE TABLE IF NOT EXISTS ticket_events (
    id          INTEGER PRIMARY KEY,
    ticket_id   TEXT    NOT NULL REFERENCES tickets (ticket_id),
    event_type  TEXT    NOT NULL
                CHECK (event_type IN ('created', 'status_changed', 'note', 'assigned',
                                      'follow_up', 'reminded', 'escalated')),
    from_status TEXT,
    to_status   TEXT,
    actor       TEXT    NOT NULL,
    content     TEXT,
    created_at  TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_events_ticket ON ticket_events (ticket_id, id);

CREATE TABLE IF NOT EXISTS audit_log (
    id          INTEGER PRIMARY KEY,
    created_at  TEXT    NOT NULL,
    actor       TEXT    NOT NULL,
    action      TEXT    NOT NULL,                        -- 动作名，如 ticket_update
    ticket_id   TEXT,
    outcome     TEXT    NOT NULL CHECK (outcome IN ('ok', 'rejected', 'error')),
    params      TEXT    NOT NULL DEFAULT '{}',           -- 调用参数（JSON）
    detail      TEXT,                                    -- 结果说明或拒绝原因
    trace_id    TEXT                                     -- 调用链关联号（v4）
);
CREATE INDEX IF NOT EXISTS ix_audit_ticket ON audit_log (ticket_id, id);

-- 调用链（v4）：一次问答一个关联号 TR-000001；其后的建单、追问、催办、升级都挂在同一关联号下
CREATE TABLE IF NOT EXISTS traces (
    id          INTEGER PRIMARY KEY,
    trace_id    TEXT    NOT NULL UNIQUE,
    created_at  TEXT    NOT NULL,
    channel     TEXT    NOT NULL,                        -- web / mcp / script
    requester   TEXT,
    question    TEXT
);

-- 调用链步骤：payload 为该步输入输出的 JSON 原文，回放时原样返回
CREATE TABLE IF NOT EXISTS trace_log (
    id          INTEGER PRIMARY KEY,
    trace_id    TEXT    NOT NULL,
    created_at  TEXT    NOT NULL,
    step        TEXT    NOT NULL,                        -- request / retrieval / llm_call / qa_result / dedupe / classify / ticket_create / follow_up / takeover / remind / escalate / broadcast / reply ...
    ticket_id   TEXT,
    payload     TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_trace_log_trace ON trace_log (trace_id, id);
CREATE INDEX IF NOT EXISTS ix_trace_log_ticket ON trace_log (ticket_id, id);

-- 播报（v4）：催办与升级时发给处理人 / 上级角色的通知，演示台播报栏读这里
CREATE TABLE IF NOT EXISTS notifications (
    id          INTEGER PRIMARY KEY,
    created_at  TEXT    NOT NULL,
    ticket_id   TEXT    NOT NULL,
    kind        TEXT    NOT NULL CHECK (kind IN ('remind', 'escalate')),
    recipients  TEXT    NOT NULL DEFAULT '[]',           -- JSON 数组
    message     TEXT    NOT NULL,
    trace_id    TEXT
);

-- 演示时钟（v4）：虚拟时间 = anchor_virtual + (真实时间 - anchor_real) × speed；只有一行
CREATE TABLE IF NOT EXISTS demo_clock (
    id              INTEGER PRIMARY KEY CHECK (id = 1),
    anchor_real     TEXT NOT NULL,
    anchor_virtual  TEXT NOT NULL,
    speed           REAL NOT NULL
);

-- 文档索引登记：只登记元信息与正文路径，切分、向量化与检索在二期实现
CREATE TABLE IF NOT EXISTS kb_documents (
    doc_id          TEXT PRIMARY KEY,                    -- 如 doc-03，取文件名数字前缀
    title           TEXT NOT NULL,                       -- 文档标题（正文一级标题）
    file_name       TEXT NOT NULL,
    path            TEXT NOT NULL,                       -- 正文路径，相对仓库根目录，正斜杠
    issuer          TEXT,                                -- 发文单位
    doc_no          TEXT,                                -- 文件编号
    version         TEXT,
    effective_date  TEXT,
    size_bytes      INTEGER NOT NULL,
    content_sha256  TEXT NOT NULL,                       -- 正文哈希，二期据此判断是否需要重建索引
    registered_at   TEXT NOT NULL
);

-- 文档块与向量：build_index.py 写入，kb_search / kb_get_doc 读取
CREATE TABLE IF NOT EXISTS kb_chunks (
    chunk_id      TEXT PRIMARY KEY,                      -- 如 doc-03#02：文档编号 + 块序号
    doc_id        TEXT NOT NULL,                         -- 如 doc-03
    doc_no        TEXT,                                  -- 文件编号，如 IT-VPN-2026-003
    doc_title     TEXT NOT NULL,
    file_name     TEXT NOT NULL,
    chunk_idx     INTEGER NOT NULL,                      -- 文档内块序号，从 0 起
    section_path  TEXT NOT NULL,                         -- 章节路径，如「文档名 > 二、打印流程」
    content       TEXT NOT NULL,                         -- 块原文（Markdown 原样）
    embed_sha256  TEXT NOT NULL,                         -- 送去向量化的文本哈希，据此判断是否需要重新向量化
    model         TEXT NOT NULL,                         -- 生成向量所用模型名
    dim           INTEGER NOT NULL,                      -- 向量维度
    embedding     BLOB    NOT NULL,                      -- 小端 float32 向量
    indexed_at    TEXT    NOT NULL,
    UNIQUE (doc_id, chunk_idx)
);
CREATE INDEX IF NOT EXISTS ix_chunks_doc ON kb_chunks (doc_id, chunk_idx);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    """打开连接并确保表结构存在。

    isolation_level=None：由调用方显式 BEGIN IMMEDIATE / COMMIT 控制事务，
    写事务一开始就拿写锁，读-判-写之间不会被别的写者插队。
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    try:
        _ensure_wal(conn)
        init_schema(conn)
    except BaseException:
        conn.close()
        raise
    return conn


def _ensure_wal(conn: sqlite3.Connection) -> None:
    """WAL：读不阻塞写、写不阻塞读，避免演示台轮询看板时让写操作提交超时。

    journal_mode 是持久化在库文件里的，只有新库第一次需要切换；切换要独占锁，
    且 SQLite 在这一步不走 busy_timeout，多个连接同时首次打开新库时会立刻报 locked，所以自行重试。
    """
    if conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal":
        return
    deadline = time.monotonic() + 5.0
    while True:
        try:
            conn.execute("PRAGMA journal_mode = WAL")
            return
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc) or time.monotonic() > deadline:
                raise
            time.sleep(0.05)


def _statements(script: str) -> list[str]:
    """把建表脚本拆成单条语句（按 SQLite 语法判断语句完整性，不按分号硬切）。"""
    statements: list[str] = []
    buffer = ""
    for line in script.splitlines(keepends=True):
        buffer += line
        if sqlite3.complete_statement(buffer):
            statements.append(buffer.strip())
            buffer = ""
    if buffer.strip():
        raise ValueError(f"建表脚本末尾有不完整的语句：{buffer.strip()[:80]}")
    return statements


def init_schema(conn: sqlite3.Connection) -> None:
    """建表。在 BEGIN IMMEDIATE 里检查版本并建表，多个连接同时初始化新库时只有一个真正建表。"""
    if conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION:
        return
    with write_tx(conn):
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version == SCHEMA_VERSION:
            return
        if version > SCHEMA_VERSION:
            raise RuntimeError(
                f"数据库结构版本 {version} 高于代码支持的 {SCHEMA_VERSION}，请升级代码或换库"
            )
        for statement in _statements(SCHEMA_SQL):
            conn.execute(statement)
        _migrate_columns(conn)
        for statement in _statements(POST_MIGRATION_SQL):
            conn.execute(statement)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")


# 旧库（v1–v3）里已存在的表不会被 CREATE TABLE IF NOT EXISTS 补列，这里逐列补齐
_MIGRATE_COLUMNS: dict[str, tuple[tuple[str, str], ...]] = {
    "tickets": (
        ("refusal_reason", "TEXT"),
        ("top_score", "REAL"),
        ("trace_id", "TEXT"),
        ("human_takeover", "INTEGER NOT NULL DEFAULT 0"),
        ("taken_over_by", "TEXT"),
        ("taken_over_at", "TEXT"),
    ),
    "audit_log": (("trace_id", "TEXT"),),
}

# 依赖补列结果的索引，补列之后再建
POST_MIGRATION_SQL = """
CREATE INDEX IF NOT EXISTS ix_tickets_trace ON tickets (trace_id);
CREATE INDEX IF NOT EXISTS ix_audit_trace ON audit_log (trace_id, id);
"""


def _migrate_columns(conn: sqlite3.Connection) -> None:
    for table, columns in _MIGRATE_COLUMNS.items():
        existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        for name, decl in columns:
            if name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")


@contextmanager
def read_tx(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """读事务：读多条语句时放在同一快照里，保证详情与时间线一致。"""
    conn.execute("BEGIN")
    try:
        yield conn
    finally:
        if conn.in_transaction:
            conn.execute("ROLLBACK")


@contextmanager
def write_tx(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """写事务：BEGIN IMMEDIATE，正常结束提交，出异常回滚后原样抛出。

    提交本身失败（如锁超时）时同样回滚，保证连接不残留未结束的事务。
    """
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
