"""工单状态机。

主线：新建 → 处理中 → 待补充 → 已解决 → 已关闭；任一未关闭状态 → 已升级。
完整的合法流转表见 TRANSITIONS，规则说明见 docs/architecture.md 第 5 节。
本模块只做纯判定，不碰数据库，便于穷举测试。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class TicketStatus(str, Enum):
    NEW = "new"
    IN_PROGRESS = "in_progress"
    PENDING_INFO = "pending_info"
    RESOLVED = "resolved"
    CLOSED = "closed"
    ESCALATED = "escalated"

    @property
    def label(self) -> str:
        return STATUS_LABELS[self]


STATUS_LABELS: dict[TicketStatus, str] = {
    TicketStatus.NEW: "新建",
    TicketStatus.IN_PROGRESS: "处理中",
    TicketStatus.PENDING_INFO: "待补充",
    TicketStatus.RESOLVED: "已解决",
    TicketStatus.CLOSED: "已关闭",
    TicketStatus.ESCALATED: "已升级",
}

_S = TicketStatus

# 合法流转表：键为当前状态，值为允许到达的状态。
TRANSITIONS: dict[TicketStatus, frozenset[TicketStatus]] = {
    _S.NEW: frozenset({_S.IN_PROGRESS, _S.ESCALATED}),
    _S.IN_PROGRESS: frozenset({_S.PENDING_INFO, _S.RESOLVED, _S.ESCALATED}),
    # 待补充：提问人补充信息后回到处理中；补充内容足以直接结案时可直接已解决
    _S.PENDING_INFO: frozenset({_S.IN_PROGRESS, _S.RESOLVED, _S.ESCALATED}),
    # 已解决：提问人确认后关闭；提问人反馈没解决可重开回处理中；仍属未关闭，可升级
    _S.RESOLVED: frozenset({_S.CLOSED, _S.IN_PROGRESS, _S.ESCALATED}),
    # 已升级：上级角色接手回到处理中，或直接给出解决
    _S.ESCALATED: frozenset({_S.IN_PROGRESS, _S.RESOLVED}),
    # 已关闭：终态
    _S.CLOSED: frozenset(),
}

OPEN_STATUSES: frozenset[TicketStatus] = frozenset(s for s in TicketStatus if s is not _S.CLOSED)

_ORDER = list(TicketStatus)


def _labels(statuses: frozenset[TicketStatus]) -> str:
    return "、".join(s.label for s in sorted(statuses, key=_ORDER.index)) or "（无）"


def parse_status(value: str | TicketStatus) -> TicketStatus:
    """接受英文代码（in_progress）或中文名（处理中）；不认识的抛 ValueError（带合法取值）。"""
    if isinstance(value, TicketStatus):
        return value
    text = str(value).strip()
    for status in TicketStatus:
        if text == status.value or text == status.label:
            return status
    legal = "、".join(f"{s.value}（{s.label}）" for s in TicketStatus)
    raise ValueError(f"未知状态 {text!r}，合法状态：{legal}")


@dataclass(frozen=True)
class TransitionCheck:
    allowed: bool
    reason: str


def check_transition(current: TicketStatus, target: TicketStatus) -> TransitionCheck:
    """判定 current → target 是否合法；不合法时 reason 说明原因和可去的状态。"""
    if current is _S.CLOSED:
        return TransitionCheck(
            False, "工单已关闭，「已关闭」是终态，不允许再流转；如问题仍存在请新建工单"
        )
    if current is target:
        return TransitionCheck(False, f"工单已处于「{current.label}」，无需流转")
    allowed = TRANSITIONS[current]
    if target in allowed:
        return TransitionCheck(True, f"「{current.label}」→「{target.label}」")
    return TransitionCheck(
        False,
        f"不允许从「{current.label}」流转到「{target.label}」；"
        f"「{current.label}」只能流转到：{_labels(allowed)}",
    )
