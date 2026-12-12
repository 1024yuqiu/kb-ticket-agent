"""工单类 MCP 工具（全部为真实实现）。

一期：ticket_create、ticket_get、ticket_list、ticket_update（接 TicketService）。
三期：ticket_query_by_user（查单播报）、ticket_takeover（人工接管）、ticket_close（关单）；
     ticket_create 未给分类时按既有分类口径自动分类。
四期：ticket_remind（催办，服务端节流）、ticket_escalate（升级，优先级上调 + 通知）、
     trace_replay（按关联号回放一次问答的全链）。

业务错误（参数不合法、工单不存在、非法流转、重复建单、催办被节流等）以结构化结果返回：
{ok: false, error_code, message, ...}，不抛协议层异常，方便 Agent 读懂原因后调整。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from mcp.server.fastmcp import FastMCP

from kbta.agent import classifier
from kbta.agent.ticket_steward import TicketSteward
from kbta.tickets import TicketError, TicketService
from kbta.trace import TraceRecorder


def _call(fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    try:
        return fn()
    except TicketError as exc:
        return exc.to_dict()


def register(mcp: FastMCP, service: TicketService, steward: TicketSteward, recorder: TraceRecorder) -> None:
    @mcp.tool()
    def ticket_create(
        requester: str,
        question: str,
        retrieval_log: list[dict[str, Any]] | None = None,
        category: str | None = None,
        source: str = "manual",
        refusal_reason: str | None = None,
        top_score: float | None = None,
    ) -> dict[str, Any]:
        """新建工单（记录动作，不需审批）。

        输入：
        - requester：提问人（大小写敏感、精确比较）
        - question：原问题（原样保存）
        - retrieval_log：已尝试的检索记录，对象数组（如 kb_answer 返回的 retrieval_log），可空
        - category：初步分类；不给时按既有分类口径自动分类（考勤请假、差旅报销、远程办公、账号邮箱、
          入职开通、设备领用、会议室、文件权限、账号安全、软件授权、打印设备、其他）
        - source：来源，refusal（拒答转单）| user_request（用户主动报障/转人工）| manual（手工）
        - refusal_reason / top_score：拒答原因与检索最高相似度，可空
        输出：成功 {ok: true, ticket_id, status, status_label, created_at, category}；
        同一提问人对同一问题已有未关闭工单时 {ok: false, error_code: "DUPLICATE_OPEN_TICKET",
        existing_ticket_id, existing_status, message}，不重复建单。
        """
        cat = category
        if cat is None or (isinstance(cat, str) and not cat.strip()):
            cat = classifier.classify(question if isinstance(question, str) else "", retrieval_log
                                      if isinstance(retrieval_log, list) else None,
                                      source=source if isinstance(source, str) else None)["category"]

        def go() -> dict[str, Any]:
            result = service.create_ticket(
                requester=requester, question=question, retrieval_log=retrieval_log,
                category=cat, source=source, refusal_reason=refusal_reason, top_score=top_score,
            )
            return {**result, "category": cat}

        return _call(go)

    @mcp.tool()
    def ticket_get(ticket_id: str) -> dict[str, Any]:
        """查询单张工单的详情与时间线。

        输入：ticket_id（如 TK-000001）
        输出：{ok, ticket: {ticket_id, requester, question, retrieval_log, category, source,
               status, status_label, priority, priority_label, assignee, remind_count, last_reminded_at,
               escalation_level, created_at, updated_at, first_response_at, resolved_at,
               closed_at, escalated_at, refusal_reason, top_score, trace_id, human_takeover,
               taken_over_by, taken_over_at},
               timeline: [{event_type, from_status, to_status, actor, content, created_at}]}
        工单不存在时 {ok: false, error_code: "TICKET_NOT_FOUND"}。
        """
        return _call(lambda: service.get_ticket(ticket_id))

    @mcp.tool()
    def ticket_list(
        status: str | None = None,
        requester: str | None = None,
        open_only: bool = False,
        limit: int = 50,
    ) -> dict[str, Any]:
        """按状态 / 提问人过滤列出工单，新单在前。

        输入：
        - status：状态过滤，英文代码或中文名均可：new/新建、in_progress/处理中、
          pending_info/待补充、resolved/已解决、closed/已关闭、escalated/已升级；空为不过滤
        - requester：提问人过滤；空为不过滤
        - open_only：为 true 时只列未关闭工单
        - limit：最多返回条数，1–200，默认 50
        输出：{ok, count, tickets: [{ticket_id, requester, question, category, source, status,
               status_label, priority, priority_label, assignee, human_takeover, created_at, updated_at}]}
        """
        return _call(lambda: service.list_tickets(
            status=status, requester=requester, open_only=open_only, limit=limit,
        ))

    @mcp.tool()
    def ticket_update(
        ticket_id: str,
        to_status: str | None = None,
        note: str | None = None,
        assignee: str | None = None,
        actor: str = "服务台",
    ) -> dict[str, Any]:
        """更新工单：状态流转、追加处理记录、指定处理人（三者至少给一个）。

        输入：
        - ticket_id：工单号
        - to_status：目标状态（英文代码或中文名），必须是合法流转：
          新建→处理中/已升级；处理中→待补充/已解决/已升级；待补充→处理中/已解决/已升级；
          已解决→已关闭/处理中/已升级；已升级→处理中/已解决；已关闭为终态。
          流转到已升级时升级级数 +1（优先级上调与通知请用 ticket_escalate）
        - note：处理记录，写入时间线
        - assignee：处理人
        - actor：操作人，缺省「服务台」
        可选参数传空串视同未提供。
        输出：成功 {ok: true, ticket_id, from_status, status, status_label, changes, updated_at}，
        changes 为空表示无变化；
        非法流转（含对已关闭工单给 to_status）{ok: false, error_code: "ILLEGAL_TRANSITION",
        message: 拒绝原因, from_status, to_status}；
        对已关闭工单只给 note / assignee {ok: false, error_code: "TICKET_CLOSED"}。
        """
        return _call(lambda: steward.update(
            ticket_id, to_status=to_status, note=note, assignee=assignee, actor=actor,
        ))

    @mcp.tool()
    def ticket_query_by_user(
        requester: str | None = None,
        question_description: str | None = None,
        ticket_id: str | None = None,
    ) -> dict[str, Any]:
        """按提问人（可带问题描述）或工单号查工单状态，生成人话播报。

        输入（requester 与 ticket_id 至少给一个；两者都给时工单须属于该提问人）：
        - requester：提问人
        - question_description：用户口中的问题描述，如「我刚才那个投影仪的单子」，可空；
          有描述时选与描述最接近的工单，否则选最新的未关闭工单
        - ticket_id：工单号，如 TK-000008
        输出：{ok, requester, target_ticket_id,
               facts: {ticket_id, question, status, status_label, priority_label, assignee_text,
                       waited_minutes, waited_text, remind_count, escalation_level, human_takeover, ...},
               tickets: [该提问人全部工单的同结构 facts], speech: 播报文本}
        播报里的状态、优先级、处理人等字段直接取自库内工单详情（与 ticket_get 一致）。
        """
        return steward.query_status(requester, question_description, ticket_id)

    @mcp.tool()
    def ticket_takeover(ticket_id: str, operator: str, note: str | None = None) -> dict[str, Any]:
        """人工接管工单：处理人改为接管人并标记人工接管，之后 Agent 不再自动回复该问题的追问。

        新建 / 已升级的单按状态机流转到「处理中」，其余未关闭状态保持不变；已关闭工单不能接管；
        重复接管被拒绝。每次调用记审计（ticket_takeover）。
        输入：ticket_id；operator：接管人；note：接管说明，可空
        输出：{ok, ticket_id, from_status, status, status_label, human_takeover, taken_over_by, taken_over_at}
        """
        return steward.takeover(ticket_id, operator, note)

    @mcp.tool()
    def ticket_close(ticket_id: str, actor: str = "提问人", note: str | None = None) -> dict[str, Any]:
        """关单（提问人确认问题已解决后）。按状态机只能从「已解决」关闭，其余状态返回 ILLEGAL_TRANSITION。

        输入：ticket_id；actor：操作人，缺省「提问人」；note：关单说明，可空
        输出：{ok, ticket_id, from_status, status: "closed", status_label, changes, updated_at}
        """
        return _call(lambda: steward.close(ticket_id, actor, note))

    @mcp.tool()
    def ticket_remind(ticket_id: str, actor: str = "提问人") -> dict[str, Any]:
        """催办工单处理人；服务端按《服务台工单提交规范》第六条节流。

        规则：两次催办间隔不少于 2 个工作小时（周一至周五 09:00–18:00，午休不计）；每张单最多 3 次，
        满 3 次后改走升级；待补充 / 已解决 / 已关闭的单不催办。
        输入：ticket_id；actor：发起人，缺省「提问人」
        输出：成功 {ok: true, ticket_id, reminded: true, remind_count, reminded_at, notified, message}；
        间隔不足 {ok: false, error_code: "REMIND_THROTTLED", reminded: false, throttled_reason,
        remaining_seconds, remaining_text, retry_after}；
        满 3 次 {ok: false, error_code: "REMIND_LIMIT_REACHED"}；状态不适合 {error_code: "REMIND_NOT_ALLOWED"}。
        被拒绝的催办同样记审计。
        """
        return steward.remind(ticket_id, actor)

    @mcp.tool()
    def ticket_escalate(ticket_id: str, reason: str, actor: str = "服务台") -> dict[str, Any]:
        """升级工单：状态流转到「已升级」、升级次数 +1、优先级上调一档（紧急保持不变），
        通知技术中心运维部负责人（升级后为紧急时同时抄送总经理），写时间线、播报与审计。

        输入：ticket_id；reason：升级理由；actor：操作人，缺省「服务台」
        输出：{ok, ticket_id, escalated: true, from_priority, priority, priority_label, escalation_level,
               notified, escalated_at, message}；已升级 / 已关闭等不能升级时 {ok: false, error_code:
               "ILLEGAL_TRANSITION", escalated: false}。
        """
        return steward.escalate(ticket_id, reason, actor)

    @mcp.tool()
    def trace_replay(trace_id: str) -> dict[str, Any]:
        """按调用链关联号（如 TR-000001，见 kb_answer 返回的 trace_id 或工单详情的 trace_id）回放一次问答的全链：
        请求 → 检索 → 问答模型 → 问答结果 → 去重 → 分类 → 建单 / 挂单 → 回复，以及该工单后来的催办、升级、播报。

        输出：{ok, trace: {trace_id, created_at, channel, requester, question},
               steps: [{seq, created_at, step, ticket_id, payload_json: 写入时的 JSON 原文, payload}],
               audit: [同一关联号下的审计记录]}；关联号不存在时 {ok: false, error_code: "TRACE_NOT_FOUND"}。
        """
        if not isinstance(trace_id, str) or not trace_id.strip():
            return {"ok": False, "error_code": "INVALID_ARGUMENT", "message": "trace_id 不能为空"}
        return recorder.replay(trace_id.strip().upper())
