"""调用链记录与回放（四期）。

一次问答分配一个关联号（TR-000001 起，一键重置后重新编号）。之后这次问答引出的每一步——
检索、问答模型调用、问答结果、去重判定、分类、建单 / 挂单、回复，以及该工单后来的催办、升级、播报——
都以「步骤名 + 输入输出 JSON 原文」追加到 trace_log，同一关联号也写进工单（tickets.trace_id）
和审计表（audit_log.trace_id）。回放按写入顺序原样返回每一步的 JSON 原文。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from kbta.clock import Clock, SystemClock, to_iso
from kbta.data.db import connect, read_tx, write_tx


def dumps(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, default=str, sort_keys=False)


class TraceRecorder:
    def __init__(self, db_path: Path, clock: Clock | None = None) -> None:
        self.db_path = Path(db_path)
        self.clock = clock or SystemClock()

    def start(self, channel: str, requester: str | None, question: str | None) -> str:
        now = to_iso(self.clock.now())
        conn = connect(self.db_path)
        try:
            with write_tx(conn):
                next_id = conn.execute("SELECT COALESCE(MAX(id), 0) + 1 FROM traces").fetchone()[0]
                trace_id = f"TR-{next_id:06d}"
                conn.execute(
                    "INSERT INTO traces (id, trace_id, created_at, channel, requester, question)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (next_id, trace_id, now, channel, requester, question),
                )
        finally:
            conn.close()
        return trace_id

    def record(self, trace_id: str | None, step: str, payload: Any, ticket_id: str | None = None) -> None:
        if not trace_id:
            return
        now = to_iso(self.clock.now())
        conn = connect(self.db_path)
        try:
            with write_tx(conn):
                conn.execute(
                    "INSERT INTO trace_log (trace_id, created_at, step, ticket_id, payload)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (trace_id, now, step, ticket_id, dumps(payload)),
                )
        finally:
            conn.close()

    def replay(self, trace_id: str) -> dict[str, Any]:
        """{ok, trace: {trace_id, created_at, channel, requester, question}, steps: [{seq, created_at, step,
        ticket_id, payload_json, payload}], audit: [...]}；payload_json 为写入时的 JSON 原文。"""
        conn = connect(self.db_path)
        try:
            with read_tx(conn):
                head = conn.execute("SELECT * FROM traces WHERE trace_id = ?", (trace_id,)).fetchone()
                steps = conn.execute(
                    "SELECT * FROM trace_log WHERE trace_id = ? ORDER BY id", (trace_id,)
                ).fetchall()
                audit = conn.execute(
                    "SELECT created_at, actor, action, ticket_id, outcome, params, detail FROM audit_log"
                    " WHERE trace_id = ? ORDER BY id", (trace_id,)
                ).fetchall()
        finally:
            conn.close()
        if head is None:
            return {"ok": False, "error_code": "TRACE_NOT_FOUND", "message": f"关联号 {trace_id} 不存在"}
        return {
            "ok": True,
            "trace": {k: head[k] for k in ("trace_id", "created_at", "channel", "requester", "question")},
            "steps": [
                {"seq": i, "created_at": s["created_at"], "step": s["step"], "ticket_id": s["ticket_id"],
                 "payload_json": s["payload"], "payload": json.loads(s["payload"])}
                for i, s in enumerate(steps, start=1)
            ],
            "audit": [dict(a) for a in audit],
        }

    def traces_for_ticket(self, ticket_id: str) -> list[str]:
        conn = connect(self.db_path)
        try:
            rows = conn.execute(
                "SELECT trace_id FROM trace_log WHERE ticket_id = ? GROUP BY trace_id ORDER BY MIN(id)",
                (ticket_id,),
            ).fetchall()
        finally:
            conn.close()
        return [r["trace_id"] for r in rows]
