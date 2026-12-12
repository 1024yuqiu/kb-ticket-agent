"""工单服务：建单、查单、列表、更新（含状态流转），以及去重查询。

约定：
- 每个操作单独开一条连接，用完即关（SQLite 单机足够快，也避免跨线程共享连接）。
- 写操作在 BEGIN IMMEDIATE 事务里「读-判-写」，成功时业务改动、时间线事件和审计记录同一事务提交；
  被拒绝的写操作回滚业务改动后，另起事务记一条 outcome=rejected 的审计。
- 读操作（查单、列表）不写审计。
- 业务错误一律抛 TicketError 子类，由 MCP 层转为结构化结果。
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import timedelta, timezone
from pathlib import Path
from typing import Any, TypeVar

from kbta.clock import Clock, SystemClock, to_iso
from kbta.data.db import connect, read_tx, write_tx
from kbta.tickets import policy
from kbta.tickets.errors import (
    DuplicateOpenTicket,
    IllegalTransition,
    InvalidArgument,
    RemindLimitReached,
    RemindNotAllowed,
    RemindThrottled,
    TicketClosed,
    TicketError,
    TicketNotFound,
)
from kbta.tickets.normalize import question_key
from kbta.tickets.state_machine import TicketStatus, check_transition, parse_status

T = TypeVar("T")
logger = logging.getLogger(__name__)

SOURCES = ("refusal", "user_request", "manual")
DEFAULT_CATEGORY = "未分类"
MAX_RETRIEVAL_ITEMS = 50
MAX_LIST_LIMIT = 200
DEFAULT_BUSINESS_TZ = timezone(timedelta(hours=8))
SERVICE_DESK = "苏晴（服务台专员）"  # 待分派工单的催办对象（规范第十一条：工单提交与查询找服务台专员）
# 播报与人话回复统一带的虚构标注
FICTION_TAG = "〔数据均为虚构，仅做演示用途〕"

# 进入某状态时要写的时间点字段
_STATUS_TIMESTAMP = {
    TicketStatus.RESOLVED: "resolved_at",
    TicketStatus.CLOSED: "closed_at",
    TicketStatus.ESCALATED: "escalated_at",
}

_SUMMARY_FIELDS = (
    "ticket_id", "requester", "question", "category", "source", "status",
    "priority", "assignee", "created_at", "updated_at",
)
_DETAIL_FIELDS = _SUMMARY_FIELDS + (
    "remind_count", "last_reminded_at", "escalation_level",
    "first_response_at", "resolved_at", "closed_at", "escalated_at",
    "refusal_reason", "top_score", "trace_id", "taken_over_by", "taken_over_at",
)


def _text(name: str, value: Any, max_len: int) -> str:
    if not isinstance(value, str):
        raise InvalidArgument(f"{name} 必须是字符串")
    text = value.strip()
    if not text:
        raise InvalidArgument(f"{name} 不能为空")
    if len(text) > max_len:
        raise InvalidArgument(f"{name} 超过 {max_len} 字")
    return text


def _blank_to_none(value: Any) -> Any:
    """可选参数传空串（大模型调工具时常见）视同未提供，与 list_tickets 的过滤口径一致。"""
    return None if isinstance(value, str) and not value.strip() else value


def _first_text(*values: Any) -> str:
    """审计用操作人：取第一个非空字符串，都没有时记 unknown（参数校验失败也要能落审计）。"""
    for value in values:
        if isinstance(value, str) and value.strip():
            return value.strip()[:64]
    return "unknown"


def _retrieval_log(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise InvalidArgument("检索记录 retrieval_log 必须是对象数组")
    if len(value) > MAX_RETRIEVAL_ITEMS:
        raise InvalidArgument(f"检索记录最多 {MAX_RETRIEVAL_ITEMS} 条")
    try:
        json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise InvalidArgument(f"检索记录无法序列化为 JSON：{exc}") from exc
    return value


def _summary(row: sqlite3.Row) -> dict[str, Any]:
    data = {key: row[key] for key in _SUMMARY_FIELDS}
    data["status_label"] = TicketStatus(row["status"]).label
    data["priority_label"] = policy.priority_label(row["priority"])
    data["human_takeover"] = bool(row["human_takeover"])
    return data


def _detail(row: sqlite3.Row) -> dict[str, Any]:
    data = {key: row[key] for key in _DETAIL_FIELDS}
    data["status_label"] = TicketStatus(row["status"]).label
    data["priority_label"] = policy.priority_label(row["priority"])
    data["human_takeover"] = bool(row["human_takeover"])
    data["retrieval_log"] = json.loads(row["retrieval_log"])
    return data


def _event(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "event_type": row["event_type"],
        "from_status": row["from_status"],
        "to_status": row["to_status"],
        "actor": row["actor"],
        "content": row["content"],
        "created_at": row["created_at"],
    }


class TicketService:
    def __init__(self, db_path: Path, clock: Clock | None = None,
                 business_tz: timezone = DEFAULT_BUSINESS_TZ) -> None:
        self.db_path = Path(db_path)
        self.clock = clock or SystemClock()
        self.business_tz = business_tz

    # ---------- 基础设施 ----------

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = connect(self.db_path)
        try:
            yield conn
        finally:
            conn.close()

    def _now(self) -> str:
        return to_iso(self.clock.now())

    def _audit(
        self,
        conn: sqlite3.Connection,
        *,
        action: str,
        actor: str,
        ticket_id: str | None,
        outcome: str,
        params: dict[str, Any],
        detail: str | None,
        trace_id: str | None = None,
    ) -> None:
        conn.execute(
            "INSERT INTO audit_log (created_at, actor, action, ticket_id, outcome, params, detail, trace_id)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (self._now(), actor, action, ticket_id, outcome,
             json.dumps(params, ensure_ascii=False, default=str), detail, trace_id),
        )

    def _add_event(
        self,
        conn: sqlite3.Connection,
        ticket_id: str,
        event_type: str,
        actor: str,
        *,
        from_status: str | None = None,
        to_status: str | None = None,
        content: str | None = None,
        at: str,
    ) -> None:
        conn.execute(
            "INSERT INTO ticket_events"
            " (ticket_id, event_type, from_status, to_status, actor, content, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (ticket_id, event_type, from_status, to_status, actor, content, at),
        )

    def _write(
        self,
        action: str,
        actor: str,
        ticket_id: str | None,
        params: dict[str, Any],
        op: Callable[[sqlite3.Connection], T],
        trace_id: str | None = None,
    ) -> T:
        """执行写操作；被拒绝或出错时补记审计后原样抛出。

        补记审计本身失败（如库被长时间锁住）时只记日志，仍抛出原始的业务错误或异常，
        保证调用方看到的是真正的失败原因。
        """
        with self._conn() as conn:
            try:
                return op(conn)
            except TicketError as exc:
                target = ticket_id or exc.extra.get("ticket_id") or exc.extra.get("existing_ticket_id")
                self._audit_failure(conn, action=action, actor=actor, ticket_id=target,
                                    outcome="rejected", params=params, detail=exc.message,
                                    trace_id=trace_id)
                raise
            except Exception as exc:
                self._audit_failure(conn, action=action, actor=actor, ticket_id=ticket_id,
                                    outcome="error", params=params,
                                    detail=f"{type(exc).__name__}: {exc}", trace_id=trace_id)
                raise

    def _audit_failure(self, conn: sqlite3.Connection, **kwargs: Any) -> None:
        try:
            if conn.in_transaction:  # 防御：上一事务未正常结束时先回滚
                conn.execute("ROLLBACK")
            with write_tx(conn):
                self._audit(conn, **kwargs)
        except sqlite3.Error:
            logger.exception("补记审计失败：action=%s ticket_id=%s outcome=%s",
                             kwargs.get("action"), kwargs.get("ticket_id"), kwargs.get("outcome"))

    @staticmethod
    def _fetch(conn: sqlite3.Connection, ticket_id: str) -> sqlite3.Row:
        row = conn.execute("SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
        if row is None:
            raise TicketNotFound(f"工单 {ticket_id} 不存在", ticket_id=ticket_id)
        return row

    @staticmethod
    def _find_open_row(conn: sqlite3.Connection, requester: str, key: str) -> sqlite3.Row | None:
        return conn.execute(
            "SELECT * FROM tickets WHERE requester = ? AND question_key = ? AND status <> 'closed'",
            (requester, key),
        ).fetchone()

    # ---------- 建单 ----------

    def create_ticket(
        self,
        requester: str,
        question: str,
        retrieval_log: list[dict[str, Any]] | None = None,
        category: str | None = None,
        source: str = "manual",
        actor: str | None = None,
        refusal_reason: str | None = None,
        top_score: float | None = None,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        """建一张新工单，返回 {ok, ticket_id, status, ...}。

        同一提问人对同一问题（归一化后相同）已有未关闭工单时抛 DuplicateOpenTicket，
        extra 里带 existing_ticket_id；挂单（追问记到原单）由工单管家 / 服务台 Agent 在此之上处理。
        refusal_reason / top_score：拒答转单时的拒答原因与检索最高相似度；trace_id：调用链关联号。
        """
        params = {"requester": requester, "question": question, "category": category,
                  "source": source, "refusal_reason": refusal_reason, "top_score": top_score,
                  "retrieval_log_items": len(retrieval_log) if isinstance(retrieval_log, list) else None}
        audit_actor = _first_text(actor, requester)

        def op(conn: sqlite3.Connection) -> dict[str, Any]:
            req = _text("提问人 requester", requester, 64)
            q = _text("原问题 question", question, 2000)
            key = question_key(q)
            if not key:
                raise InvalidArgument("原问题去掉空白和标点后为空")
            log = _retrieval_log(retrieval_log)
            cat = DEFAULT_CATEGORY if _blank_to_none(category) is None else _text("分类 category", category, 32)
            if source not in SOURCES:
                raise InvalidArgument(f"来源 source 只能是 {', '.join(SOURCES)}")
            who = _text("操作人 actor", actor, 64) if actor is not None else req
            reason = None if _blank_to_none(refusal_reason) is None else _text("拒答原因", refusal_reason, 500)
            if top_score is not None and (isinstance(top_score, bool) or not isinstance(top_score, (int, float))):
                raise InvalidArgument("top_score 必须是数字")
            now = self._now()

            with write_tx(conn):
                existing = self._find_open_row(conn, req, key)
                if existing is not None:
                    raise self._duplicate(existing, req)
                next_id = conn.execute("SELECT COALESCE(MAX(id), 0) + 1 FROM tickets").fetchone()[0]
                ticket_id = f"TK-{next_id:06d}"
                try:
                    conn.execute(
                        "INSERT INTO tickets (id, ticket_id, requester, question, question_key,"
                        " retrieval_log, category, source, status, created_at, updated_at,"
                        " refusal_reason, top_score, trace_id)"
                        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'new', ?, ?, ?, ?, ?)",
                        (next_id, ticket_id, req, q, key, json.dumps(log, ensure_ascii=False),
                         cat, source, now, now, reason, top_score, trace_id),
                    )
                except sqlite3.IntegrityError:
                    # 部分唯一索引兜底：理论上 IMMEDIATE 事务内已查过，这里防御并发与外部写入
                    existing = self._find_open_row(conn, req, key)
                    if existing is None:
                        raise
                    raise self._duplicate(existing, req) from None
                content = f"建单（来源：{source}，分类：{cat}）"
                if reason:
                    content += f"；拒答原因：{reason}"
                self._add_event(conn, ticket_id, "created", who, to_status="new", content=content, at=now)
                self._audit(conn, action="ticket_create", actor=who, ticket_id=ticket_id,
                            outcome="ok", params=params, detail="建单成功", trace_id=trace_id)
            return {"ok": True, "ticket_id": ticket_id, "status": "new",
                    "status_label": TicketStatus.NEW.label, "created_at": now}

        return self._write("ticket_create", audit_actor, None, params, op, trace_id)

    @staticmethod
    def _duplicate(existing: sqlite3.Row, requester: str) -> DuplicateOpenTicket:
        status = TicketStatus(existing["status"])
        return DuplicateOpenTicket(
            f"提问人 {requester} 对同一问题已有未关闭工单 {existing['ticket_id']}"
            f"（状态：{status.label}），不重复建单",
            existing_ticket_id=existing["ticket_id"],
            existing_status=status.value,
        )

    # ---------- 查询 ----------

    def get_ticket(self, ticket_id: str) -> dict[str, Any]:
        """返回 {ok, ticket: 详情, timeline: [事件...]}，时间线按发生顺序。"""
        tid = _text("工单号 ticket_id", ticket_id, 32)
        with self._conn() as conn, read_tx(conn):
            row = self._fetch(conn, tid)
            events = conn.execute(
                "SELECT * FROM ticket_events WHERE ticket_id = ? ORDER BY id", (tid,)
            ).fetchall()
        return {"ok": True, "ticket": _detail(row), "timeline": [_event(e) for e in events]}

    def list_tickets(
        self,
        status: str | None = None,
        requester: str | None = None,
        open_only: bool = False,
        limit: int = 50,
    ) -> dict[str, Any]:
        """按状态 / 提问人过滤列出工单（新单在前）。status 接受英文代码或中文名。"""
        clauses: list[str] = []
        args: list[Any] = []
        if status is not None and str(status).strip():
            try:
                parsed = parse_status(status)
            except ValueError as exc:
                raise InvalidArgument(str(exc)) from exc
            clauses.append("status = ?")
            args.append(parsed.value)
        if requester is not None and requester.strip():
            clauses.append("requester = ?")
            args.append(requester.strip())
        if open_only:
            clauses.append("status <> 'closed'")
        if not isinstance(limit, int) or not 1 <= limit <= MAX_LIST_LIMIT:
            raise InvalidArgument(f"limit 必须是 1–{MAX_LIST_LIMIT} 的整数")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT * FROM tickets {where} ORDER BY id DESC LIMIT ?", (*args, limit)
            ).fetchall()
        return {"ok": True, "count": len(rows), "tickets": [_summary(r) for r in rows]}

    def find_open_ticket(self, requester: str, question: str) -> dict[str, Any] | None:
        """去重查询：同一提问人 + 同一问题（归一化后）的未关闭工单详情，没有则 None。"""
        req = _text("提问人 requester", requester, 64)
        key = question_key(_text("原问题 question", question, 2000))
        with self._conn() as conn:
            row = self._find_open_row(conn, req, key)
        return None if row is None else _detail(row)

    # ---------- 更新与流转 ----------

    def update_ticket(
        self,
        ticket_id: str,
        to_status: str | None = None,
        note: str | None = None,
        assignee: str | None = None,
        actor: str = "服务台",
        trace_id: str | None = None,
        action: str = "ticket_update",
    ) -> dict[str, Any]:
        """状态流转 / 追加处理记录 / 指定处理人，三者至少给一个（空串视同未提供）。

        状态流转必须符合状态机；非法时抛 IllegalTransition（message 为拒绝原因）。
        已关闭工单不接受任何修改。流转到「已升级」时升级级数 +1、时间线记 escalated 事件；
        四期 ticket_escalate 在同一路径上再加优先级上调与通知。
        处理人与原值相同、又没有别的改动时为无变化更新：不改库，只记审计。
        """
        params = {"ticket_id": ticket_id, "to_status": to_status, "note": note,
                  "assignee": assignee}
        audit_actor = _first_text(actor)
        audit_tid = ticket_id if isinstance(ticket_id, str) else None
        to_status, note, assignee = _blank_to_none(to_status), _blank_to_none(note), _blank_to_none(assignee)

        def op(conn: sqlite3.Connection) -> dict[str, Any]:
            tid = _text("工单号 ticket_id", ticket_id, 32)
            who = _text("操作人 actor", actor, 64)
            if to_status is None and note is None and assignee is None:
                raise InvalidArgument("to_status、note、assignee 至少提供一个")
            target: TicketStatus | None = None
            if to_status is not None:
                try:
                    target = parse_status(to_status)
                except ValueError as exc:
                    raise InvalidArgument(str(exc)) from exc
            note_text = _text("处理记录 note", note, 2000) if note is not None else None
            new_assignee = _text("处理人 assignee", assignee, 64) if assignee is not None else None
            now = self._now()

            with write_tx(conn):
                row = self._fetch(conn, tid)
                current = TicketStatus(row["status"])
                if target is not None:
                    check = check_transition(current, target)
                    if not check.allowed:
                        raise IllegalTransition(
                            check.reason, ticket_id=tid,
                            from_status=current.value, to_status=target.value,
                        )
                elif current is TicketStatus.CLOSED:
                    raise TicketClosed("工单已关闭（终态），不接受修改", ticket_id=tid)

                sets: dict[str, Any] = {"updated_at": now}
                changes: list[str] = []

                if new_assignee is not None and new_assignee != row["assignee"]:
                    sets["assignee"] = new_assignee
                    self._add_event(conn, tid, "assigned", who, at=now,
                                    content=f"处理人：{row['assignee'] or '待分派'} → {new_assignee}")
                    changes.append("assignee")

                if target is not None:
                    sets["status"] = target.value
                    if target is TicketStatus.IN_PROGRESS and row["first_response_at"] is None:
                        sets["first_response_at"] = now
                    if target in _STATUS_TIMESTAMP:
                        sets[_STATUS_TIMESTAMP[target]] = now
                    event_type = "status_changed"
                    if target is TicketStatus.ESCALATED:
                        sets["escalation_level"] = row["escalation_level"] + 1
                        event_type = "escalated"
                    self._add_event(conn, tid, event_type, who, at=now,
                                    from_status=current.value, to_status=target.value,
                                    content=note_text)
                    changes.append("status")
                elif note_text is not None:
                    self._add_event(conn, tid, "note", who, at=now, content=note_text)
                if note_text is not None:
                    changes.append("note")

                final = target or current
                if changes:
                    assignments = ", ".join(f"{col} = ?" for col in sets)
                    cur = conn.execute(
                        f"UPDATE tickets SET {assignments} WHERE ticket_id = ? AND status = ?",
                        (*sets.values(), tid, current.value),
                    )
                    if cur.rowcount != 1:  # IMMEDIATE 事务下不应发生，防御性检查
                        raise RuntimeError(f"工单 {tid} 更新时状态已被改动")
                    updated_at = now
                else:
                    updated_at = row["updated_at"]

                detail = (f"「{current.label}」→「{final.label}」" if target is not None
                          else f"更新 {', '.join(changes) or '无变化'}")
                self._audit(conn, action=action, actor=who, ticket_id=tid,
                            outcome="ok", params=params, detail=detail, trace_id=trace_id)

            return {
                "ok": True,
                "ticket_id": tid,
                "from_status": current.value,
                "status": final.value,
                "status_label": final.label,
                "changes": changes,
                "updated_at": updated_at,
            }

        return self._write(action, audit_actor, audit_tid, params, op, trace_id)

    # ---------- 三期：追问挂单、人工接管、关单 ----------

    def add_follow_up(
        self,
        ticket_id: str,
        content: str,
        actor: str,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        """把追问（同一提问人对同一问题再次提问 / 要求转人工）记到原单时间线（follow_up 事件），不改状态。"""
        params = {"ticket_id": ticket_id, "content": content}
        audit_tid = ticket_id if isinstance(ticket_id, str) else None

        def op(conn: sqlite3.Connection) -> dict[str, Any]:
            tid = _text("工单号 ticket_id", ticket_id, 32)
            who = _text("操作人 actor", actor, 64)
            text = _text("追问内容 content", content, 2000)
            now = self._now()
            with write_tx(conn):
                row = self._fetch(conn, tid)
                if row["status"] == TicketStatus.CLOSED.value:
                    raise TicketClosed("工单已关闭（终态），不接受追问；如问题仍存在请新建工单", ticket_id=tid)
                self._add_event(conn, tid, "follow_up", who, at=now, content=text)
                conn.execute("UPDATE tickets SET updated_at = ? WHERE ticket_id = ?", (now, tid))
                self._audit(conn, action="ticket_follow_up", actor=who, ticket_id=tid, outcome="ok",
                            params=params, detail="追问已挂到原单", trace_id=trace_id)
            status = TicketStatus(row["status"])
            return {"ok": True, "ticket_id": tid, "status": status.value, "status_label": status.label,
                    "human_takeover": bool(row["human_takeover"]), "assignee": row["assignee"],
                    "updated_at": now}

        return self._write("ticket_follow_up", _first_text(actor), audit_tid, params, op, trace_id)

    def takeover(
        self,
        ticket_id: str,
        operator: str,
        note: str | None = None,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        """人工接管：标记 human_takeover、处理人改为接管人；新建 / 已升级的单按状态机流转到处理中，
        其余未关闭状态保持原状态。接管后 Agent 不再自动回复本单追问。已关闭工单不能接管。"""
        params = {"ticket_id": ticket_id, "operator": operator, "note": note}
        audit_tid = ticket_id if isinstance(ticket_id, str) else None
        note = _blank_to_none(note)

        def op(conn: sqlite3.Connection) -> dict[str, Any]:
            tid = _text("工单号 ticket_id", ticket_id, 32)
            who = _text("接管人 operator", operator, 64)
            note_text = _text("接管说明 note", note, 2000) if note is not None else None
            now = self._now()
            with write_tx(conn):
                row = self._fetch(conn, tid)
                current = TicketStatus(row["status"])
                if current is TicketStatus.CLOSED:
                    raise TicketClosed("工单已关闭（终态），不能接管", ticket_id=tid)
                if row["human_takeover"]:
                    raise InvalidArgument(
                        f"工单 {tid} 已由 {row['taken_over_by']} 于 {row['taken_over_at']} 接管，无需重复接管",
                        ticket_id=tid)
                target = current
                if current in (TicketStatus.NEW, TicketStatus.ESCALATED):
                    target = TicketStatus.IN_PROGRESS
                    check = check_transition(current, target)
                    if not check.allowed:  # 防御：流转表变化时仍以状态机为准
                        raise IllegalTransition(check.reason, ticket_id=tid,
                                                from_status=current.value, to_status=target.value)
                sets: dict[str, Any] = {"human_takeover": 1, "taken_over_by": who, "taken_over_at": now,
                                        "updated_at": now}
                if row["assignee"] != who:
                    sets["assignee"] = who
                    self._add_event(conn, tid, "assigned", who, at=now,
                                    content=f"处理人：{row['assignee'] or '待分派'} → {who}")
                content = f"人工接管：{who} 接手，Agent 不再自动回复本单追问"
                if note_text:
                    content += f"。{note_text}"
                if target is not current:
                    sets["status"] = target.value
                    if row["first_response_at"] is None:
                        sets["first_response_at"] = now
                    self._add_event(conn, tid, "status_changed", who, at=now, from_status=current.value,
                                    to_status=target.value, content=content)
                else:
                    self._add_event(conn, tid, "note", who, at=now, content=content)
                assignments = ", ".join(f"{col} = ?" for col in sets)
                conn.execute(f"UPDATE tickets SET {assignments} WHERE ticket_id = ? AND status = ?",
                             (*sets.values(), tid, current.value))
                self._audit(conn, action="ticket_takeover", actor=who, ticket_id=tid, outcome="ok",
                            params=params, detail=f"人工接管；「{current.label}」→「{target.label}」",
                            trace_id=trace_id or row["trace_id"])
            return {"ok": True, "ticket_id": tid, "from_status": current.value, "status": target.value,
                    "status_label": target.label, "human_takeover": True, "taken_over_by": who,
                    "taken_over_at": now}

        return self._write("ticket_takeover", _first_text(operator), audit_tid, params, op, trace_id)

    def close_ticket(self, ticket_id: str, actor: str, note: str | None = None,
                     trace_id: str | None = None) -> dict[str, Any]:
        """关单：按状态机只能从「已解决」关闭（提问人确认后），其余状态返回 ILLEGAL_TRANSITION。"""
        return self.update_ticket(ticket_id, to_status=TicketStatus.CLOSED.value,
                                  note=note or "提问人确认，关单", actor=actor,
                                  trace_id=trace_id, action="ticket_close")

    # ---------- 四期：催办、升级 ----------

    def remind_ticket(
        self,
        ticket_id: str,
        actor: str,
        *,
        auto: bool = False,
        reason: str | None = None,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        """催办处理人一次。服务端节流（规范第六条）：距上次催办不足 2 个工作小时拒绝并返回剩余时间；
        满 3 次后拒绝并提示改走升级。只对新建 / 处理中 / 已升级的单催办。"""
        params = {"ticket_id": ticket_id, "auto": auto, "reason": reason}
        audit_tid = ticket_id if isinstance(ticket_id, str) else None
        tz = self.business_tz

        def op(conn: sqlite3.Connection) -> dict[str, Any]:
            tid = _text("工单号 ticket_id", ticket_id, 32)
            who = _text("操作人 actor", actor, 64)
            now_dt = self.clock.now()
            now = to_iso(now_dt)
            with write_tx(conn):
                row = self._fetch(conn, tid)
                status = TicketStatus(row["status"])
                if status is TicketStatus.CLOSED:
                    raise TicketClosed("工单已关闭（终态），不能催办", ticket_id=tid)
                if status in (TicketStatus.PENDING_INFO, TicketStatus.RESOLVED):
                    waiting = "等提问人补充信息" if status is TicketStatus.PENDING_INFO else "等提问人确认解决结果"
                    raise RemindNotAllowed(f"工单当前「{status.label}」，正在{waiting}，不催办处理人",
                                           ticket_id=tid, status=status.value)
                count = row["remind_count"]
                if count >= policy.REMIND_MAX_COUNT:
                    raise RemindLimitReached(
                        f"工单 {tid} 已催办 {count} 次，达到上限 {policy.REMIND_MAX_COUNT} 次，"
                        "不再催办，改走升级流程（规范第六条第 3 款）",
                        ticket_id=tid, remind_count=count)
                if row["last_reminded_at"]:
                    last = policy.parse_iso(row["last_reminded_at"])
                    used = policy.working_seconds(last, now_dt, tz)
                    if used < policy.REMIND_MIN_INTERVAL:
                        remaining = policy.REMIND_MIN_INTERVAL - used
                        retry_at = policy.add_working(now_dt, remaining, tz)
                        raise RemindThrottled(
                            f"距上次催办（{policy.fmt_local(last, tz)}）只过了工作时间 {policy.fmt_duration(used)}，"
                            f"两次催办须间隔工作时间 {policy.fmt_duration(policy.REMIND_MIN_INTERVAL)}；"
                            f"还需等待 {policy.fmt_duration(remaining, round_up=True)}"
                            f"（约 {policy.fmt_local(retry_at, tz)} 后可再催办）",
                            ticket_id=tid, remaining_seconds=round(remaining, 3),
                            remaining_text=policy.fmt_duration(remaining, round_up=True),
                            retry_after=to_iso(retry_at), last_reminded_at=row["last_reminded_at"],
                            remind_count=count)
                n = count + 1
                target = row["assignee"] or SERVICE_DESK
                why = reason or ("超过首次响应时限仍未接手" if auto else f"{who} 发起催办")
                content = (f"第 {n} 次催办（{'系统自动' if auto else '手动'}，上限 {policy.REMIND_MAX_COUNT} 次）："
                           f"{why}；已通知 {target}")
                self._add_event(conn, tid, "reminded", who, at=now, content=content)
                conn.execute(
                    "UPDATE tickets SET remind_count = ?, last_reminded_at = ?, updated_at = ? WHERE ticket_id = ?",
                    (n, now, now, tid))
                message = f"工单 {tid}（{row['question'][:40]}）第 {n} 次催办：{why}，请 {target} 尽快处理。{FICTION_TAG}"
                self._notify(conn, tid, "remind", [target], message, now, trace_id or row["trace_id"])
                self._audit(conn, action="ticket_remind", actor=who, ticket_id=tid, outcome="ok",
                            params=params, detail=f"第 {n} 次催办", trace_id=trace_id or row["trace_id"])
            return {"ok": True, "ticket_id": tid, "reminded": True, "remind_count": n, "reminded_at": now,
                    "notified": [target], "message": message, "throttled_reason": None}

        return self._write("ticket_remind", _first_text(actor), audit_tid, params, op, trace_id)

    def escalate_ticket(
        self,
        ticket_id: str,
        reason: str,
        actor: str,
        *,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        """升级（规范第七条）：按状态机流转到「已升级」、升级次数 +1、优先级上调一档（紧急不变）、
        通知运维部负责人（升级后为紧急时抄送总经理），写时间线、播报与审计。"""
        params = {"ticket_id": ticket_id, "reason": reason}
        audit_tid = ticket_id if isinstance(ticket_id, str) else None

        def op(conn: sqlite3.Connection) -> dict[str, Any]:
            tid = _text("工单号 ticket_id", ticket_id, 32)
            who = _text("操作人 actor", actor, 64)
            why = _text("升级理由 reason", reason, 500)
            now = self._now()
            with write_tx(conn):
                row = self._fetch(conn, tid)
                current = TicketStatus(row["status"])
                check = check_transition(current, TicketStatus.ESCALATED)
                if not check.allowed:
                    raise IllegalTransition(check.reason, ticket_id=tid, from_status=current.value,
                                            to_status=TicketStatus.ESCALATED.value)
                old_p = row["priority"]
                new_p = policy.raise_priority(old_p)
                level = row["escalation_level"] + 1
                recipients = policy.escalation_recipients(new_p)
                p_text = (f"优先级「{policy.priority_label(old_p)}」→「{policy.priority_label(new_p)}」"
                          if new_p != old_p else f"优先级保持「{policy.priority_label(new_p)}」")
                content = f"第 {level} 次升级：{why}；{p_text}；已通知 {'、'.join(recipients)}"
                self._add_event(conn, tid, "escalated", who, at=now, from_status=current.value,
                                to_status=TicketStatus.ESCALATED.value, content=content)
                cur = conn.execute(
                    "UPDATE tickets SET status = 'escalated', priority = ?, escalation_level = ?,"
                    " escalated_at = ?, updated_at = ? WHERE ticket_id = ? AND status = ?",
                    (new_p, level, now, now, tid, current.value))
                if cur.rowcount != 1:
                    raise RuntimeError(f"工单 {tid} 升级时状态已被改动")
                message = (f"工单 {tid}（{row['question'][:40]}）已升级：{why}；{p_text}。"
                           f"请 {recipients[0]} 指定处理人。{FICTION_TAG}")
                self._notify(conn, tid, "escalate", recipients, message, now, trace_id or row["trace_id"])
                self._audit(conn, action="ticket_escalate", actor=who, ticket_id=tid, outcome="ok",
                            params=params, detail=f"「{current.label}」→「已升级」；{p_text}",
                            trace_id=trace_id or row["trace_id"])
            return {"ok": True, "ticket_id": tid, "escalated": True, "from_status": current.value,
                    "status": "escalated", "status_label": TicketStatus.ESCALATED.label,
                    "from_priority": old_p, "priority": new_p, "priority_label": policy.priority_label(new_p),
                    "escalation_level": level, "notified": recipients, "escalated_at": now,
                    "message": message}

        return self._write("ticket_escalate", _first_text(actor), audit_tid, params, op, trace_id)

    def _notify(self, conn: sqlite3.Connection, ticket_id: str, kind: str, recipients: list[str],
                message: str, at: str, trace_id: str | None) -> None:
        conn.execute(
            "INSERT INTO notifications (created_at, ticket_id, kind, recipients, message, trace_id)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (at, ticket_id, kind, json.dumps(recipients, ensure_ascii=False), message, trace_id))

    # ---------- 巡检与播报读取 ----------

    def sweep_candidates(self) -> list[dict[str, Any]]:
        """巡检用：新建 / 处理中的工单详情 + 状态变化序列 [(时刻, from, to)]。"""
        with self._conn() as conn, read_tx(conn):
            rows = conn.execute(
                "SELECT * FROM tickets WHERE status IN ('new', 'in_progress') ORDER BY id").fetchall()
            out = []
            for row in rows:
                events = conn.execute(
                    "SELECT created_at, from_status, to_status FROM ticket_events"
                    " WHERE ticket_id = ? AND to_status IS NOT NULL ORDER BY id", (row["ticket_id"],)
                ).fetchall()
                out.append({"ticket": _detail(row),
                            "status_changes": [(policy.parse_iso(e["created_at"]), e["from_status"],
                                                e["to_status"]) for e in events]})
        return out

    def list_notifications(self, limit: int = 50, ticket_id: str | None = None) -> dict[str, Any]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_LIST_LIMIT:
            raise InvalidArgument(f"limit 必须是 1–{MAX_LIST_LIMIT} 的整数")
        where, args = ("WHERE ticket_id = ?", [ticket_id]) if ticket_id else ("", [])
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT * FROM notifications {where} ORDER BY id DESC LIMIT ?", (*args, limit)).fetchall()
        return {"ok": True, "count": len(rows), "notifications": [
            {"created_at": r["created_at"], "ticket_id": r["ticket_id"], "kind": r["kind"],
             "recipients": json.loads(r["recipients"]), "message": r["message"], "trace_id": r["trace_id"]}
            for r in rows]}
