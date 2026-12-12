"""工单管家：查单播报（三期）、催办与超时升级（四期）。定时器 + 规则实现，不调模型。

- query_status：按工单号或提问人（可带问题描述）定位工单，用库里的字段原值拼播报：
  状态、优先级、处理人、已等待时长、催办 / 升级次数、是否人工接管。播报里的每个字段都直接取自
  工单详情（ticket_get 同一份数据），不做改写，所以与库内状态逐字一致；返回里另附 facts 便于核对。
- remind：手动催办，节流规则在 TicketService.remind_ticket（服务端强制，任何入口都绕不过）。
- escalate：手动升级，走 TicketService.escalate_ticket（状态机 + 优先级上调 + 通知）。
- sweep：巡检。规则全部来自《服务台工单提交规范》（见 tickets/policy.py）：
  1. 新建 / 处理中超过处理时限（扣除待补充、已解决区间）→ 升级；
  2. 新建且催办已满 3 次，距最后一次催办再过 KBTA_ESCALATE_AFTER_LAST_REMIND_HOURS 个工作小时仍未接手 → 升级；
  3. 新建且超过首次响应时限、距上次催办不少于 2 个工作小时 → 自动催办一次。
  每次巡检对每张单最多做一个动作，所以即使长时间没巡检，补跑时也不会一次连催多次。
巡检触发的催办、升级、播报都追加到该工单建单时的调用链关联号下。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from kbta.config import Settings
from kbta.tickets import TicketError, TicketService
from kbta.tickets import policy
from kbta.tickets.service import FICTION_TAG
from kbta.trace import TraceRecorder

SYSTEM_ACTOR = "系统（工单管家）"


def _bigrams(text: str) -> set[str]:
    chars = [c for c in text.casefold() if not c.isspace()]
    return {a + b for a, b in zip(chars, chars[1:])}


class TicketSteward:
    def __init__(self, service: TicketService, recorder: TraceRecorder, settings: Settings) -> None:
        self.service = service
        self.recorder = recorder
        self.tz = settings.business_tz
        self.escalate_wait = settings.escalate_after_last_remind_hours * policy.HOUR

    # ---------- 查单播报 ----------

    def _facts(self, t: dict[str, Any], now: datetime) -> dict[str, Any]:
        created = policy.parse_iso(t["created_at"])
        end = policy.parse_iso(t["closed_at"]) if t["status"] == "closed" and t["closed_at"] else now
        waited = (end - created).total_seconds()
        return {
            "ticket_id": t["ticket_id"], "question": t["question"], "status": t["status"],
            "status_label": t["status_label"], "priority": t["priority"], "priority_label": t["priority_label"],
            "assignee": t["assignee"], "assignee_text": t["assignee"] or "待分派",
            "created_at": t["created_at"], "created_local": policy.fmt_local(created, self.tz),
            "waited_seconds": int(waited), "waited_minutes": int(waited // 60),
            "waited_text": policy.fmt_duration(waited),
            "remind_count": t["remind_count"], "escalation_level": t["escalation_level"],
            "human_takeover": t["human_takeover"], "taken_over_by": t["taken_over_by"],
        }

    def _speech(self, f: dict[str, Any]) -> str:
        parts = [f"您的工单 {f['ticket_id']}（{f['question']}）当前状态：{f['status_label']}",
                 f"优先级：{f['priority_label']}", f"处理人：{f['assignee_text']}"]
        if f["status"] == "closed":
            parts.append(f"已关闭，自 {f['created_local']} 建单起共历时 {f['waited_text']}")
        else:
            parts.append(f"已等待 {f['waited_text']}（自 {f['created_local']} 建单起）")
        if f["remind_count"]:
            parts.append(f"已催办 {f['remind_count']} 次")
        if f["escalation_level"]:
            parts.append(f"已升级 {f['escalation_level']} 次")
        if f["human_takeover"]:
            parts.append(f"已由人工 {f['taken_over_by']} 接管")
        return "；".join(parts) + "。"

    def query_status(
        self,
        requester: str | None = None,
        question_description: str | None = None,
        ticket_id: str | None = None,
    ) -> dict[str, Any]:
        """返回 {ok, requester, target_ticket_id, tickets: [facts...], facts, speech}。"""
        req = requester.strip() if isinstance(requester, str) and requester.strip() else None
        tid = ticket_id.strip().upper() if isinstance(ticket_id, str) and ticket_id.strip() else None
        if req is None and tid is None:
            return {"ok": False, "error_code": "INVALID_ARGUMENT", "message": "requester 与 ticket_id 至少提供一个"}
        now = self.service.clock.now()
        try:
            if tid is not None:
                t = self.service.get_ticket(tid)["ticket"]
                if req is not None and t["requester"] != req:
                    return {"ok": False, "error_code": "TICKET_NOT_FOUND",
                            "message": f"提问人 {req} 名下没有工单 {tid}"}
                pool = [t]
                target = t
            else:
                listed = self.service.list_tickets(requester=req, limit=200)["tickets"]
                if not listed:
                    return {"ok": True, "requester": req, "target_ticket_id": None, "tickets": [],
                            "facts": None, "speech": f"您（{req}）名下暂无工单。{FICTION_TAG}"}
                pool = [self.service.get_ticket(x["ticket_id"])["ticket"] for x in listed]
                target = self._pick(pool, question_description)
        except TicketError as exc:
            return exc.to_dict()
        facts = self._facts(target, now)
        speech = self._speech(facts)
        others = [x for x in pool if x["ticket_id"] != target["ticket_id"] and x["status"] != "closed"]
        if others:
            speech += "您另有未关闭工单：" + "，".join(
                f"{x['ticket_id']}（{x['status_label']}）" for x in others) + "。"
        return {"ok": True, "requester": req or target["requester"], "target_ticket_id": target["ticket_id"],
                "tickets": [self._facts(x, now) for x in pool], "facts": facts,
                "speech": speech + FICTION_TAG}

    @staticmethod
    def _pick(pool: list[dict[str, Any]], description: str | None) -> dict[str, Any]:
        """有描述时取与描述字二元组重合最多的单；否则（或都不重合）取最新的未关闭单，没有未关闭单取最新一张。"""
        open_ = [t for t in pool if t["status"] != "closed"]
        if description:
            want = _bigrams(description)
            scored = sorted(pool, key=lambda t: (-len(want & _bigrams(t["question"])),
                                                 t["status"] == "closed", -int(t["ticket_id"][3:])))
            if scored and want & _bigrams(scored[0]["question"]):
                return scored[0]
        return (open_ or pool)[0]  # list_tickets 新单在前

    # ---------- 催办 / 升级（手动） ----------

    def _ticket_trace(self, ticket_id: Any) -> str | None:
        if not isinstance(ticket_id, str):
            return None
        try:
            return self.service.get_ticket(ticket_id)["ticket"]["trace_id"]
        except TicketError:
            return None

    def _trace_ticket_step(self, ticket_id: Any, step: str, payload: dict[str, Any],
                           trace_id: str | None) -> None:
        if trace_id and isinstance(ticket_id, str):
            self.recorder.record(trace_id, step, payload, ticket_id=ticket_id)

    def remind(self, ticket_id: str, actor: str = "提问人", *, auto: bool = False,
               reason: str | None = None, trace_id: str | None = None) -> dict[str, Any]:
        trace_id = trace_id or self._ticket_trace(ticket_id)
        try:
            result = self.service.remind_ticket(ticket_id, actor, auto=auto, reason=reason, trace_id=trace_id)
        except TicketError as exc:
            result = {**exc.to_dict(), "reminded": False, "throttled_reason": exc.message}
        self._trace_ticket_step(ticket_id, "remind", {"actor": actor, "auto": auto, "result": result}, trace_id)
        if result.get("ok"):
            self._trace_ticket_step(ticket_id, "broadcast", {"kind": "remind", "recipients": result["notified"],
                                                             "message": result["message"]}, trace_id)
        return result

    def takeover(self, ticket_id: str, operator: str, note: str | None = None) -> dict[str, Any]:
        """人工接管（TicketService.takeover），并把这一步记进建单关联号的调用链。"""
        trace_id = self._ticket_trace(ticket_id)
        try:
            result = self.service.takeover(ticket_id, operator, note, trace_id=trace_id)
        except TicketError as exc:
            result = exc.to_dict()
        self._trace_ticket_step(ticket_id, "takeover", {"operator": operator, "note": note, "result": result},
                                trace_id)
        return result

    def update(self, ticket_id: str, *, to_status: str | None = None, note: str | None = None,
               assignee: str | None = None, actor: str = "服务台") -> dict[str, Any]:
        """状态流转 / 处理记录 / 指定处理人（TicketService.update_ticket），带上建单关联号并记进调用链，
        与催办、升级、接管同一口径（三期四期验收记账第 14 条）。业务错误照常抛 TicketError。"""
        trace_id = self._ticket_trace(ticket_id)
        params = {"to_status": to_status, "note": note, "assignee": assignee, "actor": actor}
        try:
            result = self.service.update_ticket(ticket_id, to_status=to_status, note=note, assignee=assignee,
                                                actor=actor, trace_id=trace_id)
        except TicketError as exc:
            self._trace_ticket_step(ticket_id, "ticket_update", {**params, "result": exc.to_dict()}, trace_id)
            raise
        self._trace_ticket_step(ticket_id, "ticket_update", {**params, "result": result}, trace_id)
        return result

    def close(self, ticket_id: str, actor: str = "提问人", note: str | None = None) -> dict[str, Any]:
        """关单（TicketService.close_ticket），带上建单关联号并记进调用链。业务错误照常抛 TicketError。"""
        trace_id = self._ticket_trace(ticket_id)
        params = {"actor": actor, "note": note}
        try:
            result = self.service.close_ticket(ticket_id, actor, note, trace_id=trace_id)
        except TicketError as exc:
            self._trace_ticket_step(ticket_id, "ticket_close", {**params, "result": exc.to_dict()}, trace_id)
            raise
        self._trace_ticket_step(ticket_id, "ticket_close", {**params, "result": result}, trace_id)
        return result

    def escalate(self, ticket_id: str, reason: str, actor: str = "服务台", *,
                 trace_id: str | None = None) -> dict[str, Any]:
        trace_id = trace_id or self._ticket_trace(ticket_id)
        try:
            result = self.service.escalate_ticket(ticket_id, reason, actor, trace_id=trace_id)
        except TicketError as exc:
            result = {**exc.to_dict(), "escalated": False}
        self._trace_ticket_step(ticket_id, "escalate", {"actor": actor, "reason": reason, "result": result},
                                trace_id)
        if result.get("ok"):
            self._trace_ticket_step(ticket_id, "broadcast", {"kind": "escalate", "recipients": result["notified"],
                                                             "message": result["message"]}, trace_id)
        return result

    # ---------- 巡检 ----------

    def due_action(self, cand: dict[str, Any], now: datetime) -> tuple[str, str] | None:
        """判定一张单此刻该做什么：('escalate' | 'remind', 理由) 或 None。纯计算，不写库。"""
        t = cand["ticket"]
        prio = t["priority"]
        created = policy.parse_iso(t["created_at"])
        restart = policy.parse_iso(t["escalated_at"]) if t["escalated_at"] else None
        elapsed = policy.processing_elapsed(created, restart, cand["status_changes"], now, self.tz)
        limit = policy.PROCESSING_LIMIT[prio]
        if elapsed >= limit:
            return ("escalate", f"超过处理时限（{policy.priority_label(prio)}优先级 "
                                f"{policy.fmt_duration(limit)} 工作时间）仍未解决")
        if t["status"] != "new":
            return None
        last = policy.parse_iso(t["last_reminded_at"]) if t["last_reminded_at"] else None
        since_last = policy.working_seconds(last, now, self.tz) if last else None
        if t["remind_count"] >= policy.REMIND_MAX_COUNT:
            if since_last is None or since_last >= self.escalate_wait:
                return ("escalate", f"催办满 {policy.REMIND_MAX_COUNT} 次后仍未被处理人接手")
            return None
        first_limit = policy.FIRST_RESPONSE_LIMIT[prio]
        if policy.working_seconds(created, now, self.tz) >= first_limit:
            if since_last is None or since_last >= policy.REMIND_MIN_INTERVAL:
                return ("remind", f"新建超过首次响应时限（{policy.priority_label(prio)}优先级 "
                                  f"{policy.fmt_duration(first_limit)} 工作时间）仍未接手")
        return None

    def sweep(self) -> dict[str, Any]:
        now = self.service.clock.now()
        done: list[dict[str, Any]] = []
        candidates = self.service.sweep_candidates()
        for cand in candidates:
            action = self.due_action(cand, now)
            if action is None:
                continue
            kind, reason = action
            tid = cand["ticket"]["ticket_id"]
            trace_id = cand["ticket"]["trace_id"]
            # 快照之后工单可能已被接管 / 流转 / 催办：动手前按最新状态再判一次
            fresh = next((c for c in self.service.sweep_candidates() if c["ticket"]["ticket_id"] == tid), None)
            if fresh is None or self.due_action(fresh, now) != action:
                continue
            if kind == "escalate":
                result = self.escalate(tid, reason, SYSTEM_ACTOR, trace_id=trace_id)
            else:
                result = self.remind(tid, SYSTEM_ACTOR, auto=True, reason=reason, trace_id=trace_id)
            done.append({"ticket_id": tid, "action": kind, "reason": reason, "ok": bool(result.get("ok")),
                         "result": result})
        return {"ok": True, "now": now.isoformat(), "checked": len(candidates), "actions": done}
