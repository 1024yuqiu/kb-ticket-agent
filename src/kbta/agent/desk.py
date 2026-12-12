"""服务台 Agent（三期）：把问答、自动建单、去重挂单、人工接管、查单与催办串成一条链。

ask（kb_answer 工具与问答窗口共用）：
1. 分配调用链关联号，记下请求；
2. 去重判定：同一提问人 + 归一化同题（一期口径，tickets/normalize.py）是否已有未关闭工单；
   已有且已被人工接管 → 不调问答、不自动回复，追问挂到原单，告知已转人工；
3. 否则照常走 qa_agent.answer（三层拒答闸、阈值、引用过滤全部原样）；
4. 拒答（任一层闸）→ 已有未关闭单则把追问挂到原单（follow_up），没有则自动分类后建单
   （source=refusal，带原问题、提问人、检索记录（命中片段与相似度）、最高相似度、拒答原因、分类）；
   建单时撞上并发重复，同样落到原单；
5. 每一步输入输出原文写进调用链（trace_log）。

handle_message（问答窗口）：先按规则识别「查单 / 催办 / 转人工」意图，其余走 ask。
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from kbta.agent import classifier, qa_agent
from kbta.agent.ticket_steward import TicketSteward
from kbta.config import Settings
from kbta.tickets import TicketError, TicketService
from kbta.tickets.errors import DuplicateOpenTicket
from kbta.tickets.normalize import question_key
from kbta.tickets.service import FICTION_TAG
from kbta.trace import TraceRecorder

AGENT_ACTOR = "服务台Agent"
HANDOFF_TEXT = "该问题已由人工接管，Agent 不再自动回复"

_TK = re.compile(r"(?<![A-Za-z0-9])TK-\d{6}(?!\d)", re.IGNORECASE)
_STATUS = re.compile(r"(工单|单子|那个单|报障).{0,12}(怎么样|进度|状态|处理到|到哪|好了没|有结果|进展)|"
                     r"(怎么样了|进度如何|处理得怎么样|有进展吗)")
_REMIND = re.compile(r"催一下|催一催|催办|帮我催|加急处理|怎么还没人")
_TRANSFER = re.compile(r"转人工|人工客服|找人工|人工处理|我要报障|要报障|报障")
_DEICTIC = re.compile(r"这个|那个|刚才|刚刚|上面|这事|此事|它")
# 判断「后面还有没有实质问题」时去掉的口语词；建单时只去掉转人工意图词，问题原话其余部分照存
_STRIP = re.compile(r"转人工|人工客服|找人工|人工处理|我要报障|要报障|报障|请|帮我|麻烦|一下|很急|着急|紧急|要")
_INTENT_WORDS = re.compile(r"转人工|人工客服|找人工|人工处理|我要报障|要报障|报障")
# 问的是「催办 / 转人工 / 报障」这些制度本身（如「工单催办有什么规则」「什么情况下会转人工」），
# 不是要办这件事：交给知识库问答，不截成催办或转人工（三期四期验收记账第 12 条）。
_RULE_GAP = r"[^，。！？；、：,.!?;:\s]"   # 只在同一分句内找，不跨标点
_RULE_QUESTION = re.compile(
    rf"(催办|催单|转人工|人工客服|人工处理|报障){_RULE_GAP}{{0,6}}?"
    r"(规则|规定|制度|流程|标准|条件|时限|间隔|次数|上限|几次|多少次|多久|怎么算|是什么|有哪些)"
    rf"|(什么情况|哪些情况|什么时候|何时|在什么){_RULE_GAP}{{0,12}}?(催办|转人工|人工客服|报障)"
)
# 带这些词就是在提要求（「帮我催办」「我要报障」），不按制度问题放行
_REQUEST_WORDS = re.compile(r"帮我|我要|麻烦|给我|请(?!问)")
# 指代词之外至少还要有这么多个归一化字符，才算「另说了一个新问题」
_MIN_SUBSTANTIVE = 6
# 判断「指的是哪张单」时不算数的泛义二元组
_GENERIC_BIGRAMS = frozenset({"问题", "一下", "还是", "不行", "怎么", "什么", "处理", "没有", "可以", "能不", "不能"})


def _bigrams(text: str) -> set[str]:
    return {a + b for a, b in zip(text, text[1:])}


def route_intent(message: str) -> tuple[str, str | None]:
    """问答窗口的意图路由（纯规则、不调模型）：返回 (意图, 工单号)。

    意图取 remind / status / transfer / qa。消息里点名了工单号时按催办或查单处理；
    没点名工单号、没有「帮我 / 我要 / 请」之类的请求词、同一分句里又是在问催办 / 转人工制度本身的，走 qa。
    """
    text = message.strip() if isinstance(message, str) else ""
    tk = _TK.search(text)
    tid = tk.group(0).upper() if tk else None
    rule_question = (tid is None and not _REQUEST_WORDS.search(text)
                     and bool(_RULE_QUESTION.search(text)))
    if _REMIND.search(text) and not rule_question:
        return "remind", tid
    if tid or _STATUS.search(text):
        return "status", tid
    if _TRANSFER.search(text) and not rule_question:
        return "transfer", tid
    return "qa", tid


class ServiceDesk:
    def __init__(
        self,
        settings: Settings,
        service: TicketService,
        steward: TicketSteward,
        recorder: TraceRecorder,
        qa_fn: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self.settings = settings
        self.service = service
        self.steward = steward
        self.recorder = recorder
        self.qa_fn = qa_fn or qa_agent.answer

    # ---------- 问答 + 自动建单 ----------

    def ask(self, question: str, requester: str, channel: str = "mcp") -> dict[str, Any]:
        if not isinstance(question, str) or not question.strip() or not isinstance(requester, str) \
                or not requester.strip():
            # 参数错误不进调用链，原样交给问答 Agent 给出同口径的 INVALID_ARGUMENT
            return self.qa_fn(question, requester, settings=self.settings)
        question, requester = question.strip(), requester.strip()
        trace_id = self.recorder.start(channel, requester, question)

        def rec(step: str, payload: Any, ticket_id: str | None = None) -> None:
            self.recorder.record(trace_id, step, payload, ticket_id=ticket_id)

        rec("request", {"channel": channel, "requester": requester, "question": question})
        existing = self._find_open(requester, question)
        rec("dedupe", {"question_key": question_key(question),
                       "existing_ticket_id": existing["ticket_id"] if existing else None,
                       "human_takeover": bool(existing and existing["human_takeover"])},
            existing["ticket_id"] if existing else None)

        if existing and existing["human_takeover"]:
            fu = self._follow_up(existing["ticket_id"], f"追问（人工接管中，Agent 未自动回复）：{question}",
                                 requester, trace_id)
            reply = (f"您的问题已由人工 {existing['taken_over_by']} 接管（工单 {existing['ticket_id']}，"
                     f"当前状态：{fu.get('status_label', existing['status_label'])}），"
                     f"本次追问已转交处理人，请等待人工回复。{FICTION_TAG}")
            result = {"ok": True, "answered": False, "handled_by_human": True, "answer": HANDOFF_TEXT,
                      "citations": [], "refusal_reason": None, "retrieval_log": [],
                      "usage": {"input_tokens": 0, "output_tokens": 0, "latency_ms": 0},
                      "ticket": {"action": "follow_up", **self._brief(existing["ticket_id"])},
                      "reply": reply, "trace_id": trace_id}
            rec("reply", result, existing["ticket_id"])
            return result

        captured: dict[str, Any] = {}

        def qa_trace(step: str, payload: dict[str, Any]) -> None:
            if step == "retrieval":
                captured["retrieval"] = payload
            rec(step, payload)

        qa = self.qa_fn(question, requester, settings=self.settings, trace=qa_trace)
        rec("qa_result", qa)
        if not qa.get("ok"):  # 端点 / 模型不可用等错误不是拒答，不建单
            out = {**qa, "trace_id": trace_id}
            rec("reply", out)
            return out
        if qa.get("answered"):
            out = {**qa, "ticket": None, "reply": qa["answer"], "trace_id": trace_id}
            rec("reply", out)
            return out

        log = self._ticket_log(qa, captured.get("retrieval"))
        top = max((x["score"] for x in log if isinstance(x.get("score"), (int, float))), default=None)
        reason = qa.get("refusal_reason") or "拒答"
        if existing:
            ticket = self._attach(existing["ticket_id"], f"追问（再次拒答：{reason}）：{question}",
                                  requester, trace_id)
        else:
            cls = classifier.classify(question, log, source="refusal")
            rec("classify", cls)
            params = {"requester": requester, "question": question, "retrieval_log": log,
                      "category": cls["category"], "source": "refusal", "actor": AGENT_ACTOR,
                      "refusal_reason": reason, "top_score": top, "trace_id": trace_id}
            try:
                created = self.service.create_ticket(**params)
                rec("ticket_create", {"params": params, "result": created}, created["ticket_id"])
                ticket = {"action": "created", **self._brief(created["ticket_id"])}
            except DuplicateOpenTicket as exc:  # 并发下别人先建了：同样落到原单
                rec("ticket_create", {"params": params, "result": exc.to_dict()}, exc.extra["existing_ticket_id"])
                ticket = self._attach(exc.extra["existing_ticket_id"], f"追问（再次拒答：{reason}）：{question}",
                                      requester, trace_id)
            except TicketError as exc:
                rec("ticket_create", {"params": params, "result": exc.to_dict()})
                ticket = {"action": "failed", "error": exc.to_dict()}
        if ticket["action"] == "created":
            reply = (f"{qa_agent.REFUSAL_TEXT}。已为您自动建单 {ticket['ticket_id']}（分类：{ticket['category']}），"
                     f"服务台会尽快处理；可以随时问我「我那个工单怎么样了」查看进度。{FICTION_TAG}")
        elif ticket["action"] == "follow_up":
            reply = (f"{qa_agent.REFUSAL_TEXT}。您就这个问题已有工单 {ticket['ticket_id']}"
                     f"（当前状态：{ticket['status_label']}），本次追问已记录到原工单，不重复建单。{FICTION_TAG}")
        else:
            reply = f"{qa_agent.REFUSAL_TEXT}。自动建单失败：{ticket['error']['message']}{FICTION_TAG}"
        out = {**qa, "ticket": ticket, "reply": reply, "trace_id": trace_id}
        rec("reply", out, ticket.get("ticket_id"))
        return out

    def _find_open(self, requester: str, question: str) -> dict[str, Any] | None:
        try:
            return self.service.find_open_ticket(requester, question)
        except TicketError:  # 问题去掉标点后为空等：没有可比对的键，按无既有单处理
            return None

    def _follow_up(self, ticket_id: str, content: str, requester: str, trace_id: str) -> dict[str, Any]:
        try:
            result = self.service.add_follow_up(ticket_id, content, requester, trace_id=trace_id)
        except TicketError as exc:
            result = exc.to_dict()
        self.recorder.record(trace_id, "follow_up", {"ticket_id": ticket_id, "content": content, "result": result},
                             ticket_id=ticket_id)
        return result

    def _attach(self, ticket_id: str, content: str, requester: str, trace_id: str) -> dict[str, Any]:
        fu = self._follow_up(ticket_id, content, requester, trace_id)
        if not fu.get("ok"):
            return {"action": "failed", "error": fu}
        return {"action": "follow_up", **self._brief(ticket_id)}

    def _brief(self, ticket_id: str) -> dict[str, Any]:
        t = self.service.get_ticket(ticket_id)["ticket"]
        return {k: t[k] for k in ("ticket_id", "status", "status_label", "category", "priority",
                                  "priority_label", "assignee", "human_takeover", "source")}

    @staticmethod
    def _ticket_log(qa: dict[str, Any], retrieval: dict[str, Any] | None) -> list[dict[str, Any]]:
        """工单里的检索记录：每个检索块的文档、章节、命中片段、相似度、是否达到阈值。"""
        used = {x.get("chunk_id"): x.get("used") for x in qa.get("retrieval_log") or []}
        results = ((retrieval or {}).get("result") or {}).get("results")
        if results:
            return [{"rank": r["rank"], "chunk_id": r["chunk_id"], "doc_id": r["doc_id"],
                     "doc_name": r["doc_name"], "section": r["section"], "snippet": r["snippet"],
                     "score": r["score"], "used": bool(used.get(r["chunk_id"]))} for r in results]
        return [dict(x) for x in qa.get("retrieval_log") or []]

    # ---------- 问答窗口：意图路由 ----------

    def handle_message(self, message: str, requester: str, channel: str = "web") -> dict[str, Any]:
        text = message.strip() if isinstance(message, str) else ""
        intent, tid = route_intent(text)
        if intent == "remind":
            return self._remind_intent(text, requester, tid, channel)
        if intent == "status":
            return self._status_intent(text, requester, tid, channel)
        if intent == "transfer":
            return self._transfer_intent(text, requester, channel)
        return {"intent": "qa", **self.ask(text, requester, channel)}

    def _intent_trace(self, channel: str, requester: str, text: str, intent: str) -> str:
        trace_id = self.recorder.start(channel, requester, text)
        self.recorder.record(trace_id, "request", {"channel": channel, "requester": requester,
                                                   "question": text, "intent": intent})
        return trace_id

    def _latest_open(self, requester: str) -> str | None:
        rows = self.service.list_tickets(requester=requester, open_only=True, limit=1)["tickets"]
        return rows[0]["ticket_id"] if rows else None

    def _referred_open(self, requester: str, substantive: str) -> str | None:
        """带指代词的转人工：在提问人的未关闭单里找与剩余内容共享实义字二元组最多的一张（同数取最新）。"""
        want = _bigrams(substantive) - _GENERIC_BIGRAMS
        if not want:
            return None
        rows = self.service.list_tickets(requester=requester, open_only=True, limit=50)["tickets"]
        best, best_n = None, 0
        for row in rows:  # 新单在前，同数保留先遇到的（更新的）那张
            n = len(want & _bigrams(question_key(row["question"])))
            if n > best_n:
                best, best_n = row["ticket_id"], n
        return best

    def _status_intent(self, text: str, requester: str, tid: str | None, channel: str) -> dict[str, Any]:
        trace_id = self._intent_trace(channel, requester, text, "status")
        result = self.steward.query_status(requester, text, tid)
        reply = result.get("speech") or result.get("message")
        out = {"intent": "status", **result, "reply": reply, "trace_id": trace_id}
        self.recorder.record(trace_id, "reply", out, ticket_id=result.get("target_ticket_id"))
        return out

    def _remind_intent(self, text: str, requester: str, tid: str | None, channel: str) -> dict[str, Any]:
        trace_id = self._intent_trace(channel, requester, text, "remind")
        target = tid or self._latest_open(requester)
        if target is None:
            out = {"intent": "remind", "ok": False, "error_code": "TICKET_NOT_FOUND",
                   "reply": f"您名下没有未关闭的工单，无需催办。{FICTION_TAG}", "trace_id": trace_id}
        else:
            try:
                owner = self.service.get_ticket(target)["ticket"]["requester"] if tid else requester
            except TicketError:
                owner = None
            if owner != requester:
                out = {"intent": "remind", "ok": False, "error_code": "TICKET_NOT_FOUND",
                       "reply": f"您名下没有工单 {target}。{FICTION_TAG}", "trace_id": trace_id}
            else:
                result = self.steward.remind(target, requester)
                reply = (f"已为您催办工单 {target}（第 {result['remind_count']} 次），已通知 "
                         f"{'、'.join(result['notified'])}。{FICTION_TAG}" if result.get("ok")
                         else f"工单 {target} 本次催办未发出：{result.get('message')}{FICTION_TAG}")
                out = {"intent": "remind", **result, "reply": reply, "trace_id": trace_id}
        self.recorder.record(trace_id, "reply", out, ticket_id=target)
        return out

    def _transfer_intent(self, text: str, requester: str, channel: str) -> dict[str, Any]:
        trace_id = self._intent_trace(channel, requester, text, "transfer")
        rest = _STRIP.sub("", text)
        # 指代词（「刚才那个」）+ 内容与某张未关闭单相关 → 挂到那张单；
        # 去掉口语词和指代词后还有实质内容、又与已有单不相关 → 是新问题，按新问题建单或挂到同题原单；
        # 只剩指代（「这个转人工」）→ 挂到最新未关闭单。指代词不再无条件优先于实质内容（记账第 12 条）。
        substantive = question_key(_DEICTIC.sub("", rest))
        latest = self._latest_open(requester)
        referred = self._referred_open(requester, substantive) if _DEICTIC.search(rest) else None
        if referred:
            ticket = self._attach(referred, f"提问人要求转人工：{text}", requester, trace_id)
        elif len(substantive) >= _MIN_SUBSTANTIVE:
            question = _INTENT_WORDS.sub("", text).strip(" ：:，,。.！!；;、")
            existing = self._find_open(requester, question)
            if existing:
                ticket = self._attach(existing["ticket_id"], f"提问人要求转人工：{text}", requester, trace_id)
            else:
                cls = classifier.classify(question)
                self.recorder.record(trace_id, "classify", cls)
                params = {"requester": requester, "question": question, "category": cls["category"],
                          "source": "user_request", "actor": AGENT_ACTOR, "trace_id": trace_id}
                try:
                    created = self.service.create_ticket(**params)
                    self.recorder.record(trace_id, "ticket_create", {"params": params, "result": created},
                                         ticket_id=created["ticket_id"])
                    ticket = {"action": "created", **self._brief(created["ticket_id"])}
                except TicketError as exc:
                    self.recorder.record(trace_id, "ticket_create", {"params": params, "result": exc.to_dict()})
                    ticket = {"action": "failed", "error": exc.to_dict()}
        elif latest:
            ticket = self._attach(latest, f"提问人要求转人工：{text}", requester, trace_id)
        else:
            ticket = None
        if ticket is None:
            reply = f"请先描述一下要报障的问题，我来为您建单转人工。{FICTION_TAG}"
        elif ticket["action"] == "created":
            reply = (f"已为您建单 {ticket['ticket_id']} 并标记为主动转人工（分类：{ticket['category']}），"
                     f"服务台会尽快联系您。{FICTION_TAG}")
        elif ticket["action"] == "follow_up":
            reply = (f"已在原工单 {ticket['ticket_id']}（当前状态：{ticket['status_label']}）上标记您要求转人工，"
                     f"不重复建单。{FICTION_TAG}")
        else:
            reply = f"转人工失败：{ticket['error']['message']}{FICTION_TAG}"
        out = {"intent": "transfer", "ok": ticket is not None and ticket["action"] != "failed",
               "ticket": ticket, "reply": reply, "trace_id": trace_id}
        self.recorder.record(trace_id, "reply", out, ticket_id=ticket.get("ticket_id") if ticket else None)
        return out
