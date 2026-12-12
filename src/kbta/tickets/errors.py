"""工单服务的业务错误。每种错误带稳定的 error_code，MCP 层原样转成结构化结果。"""

from __future__ import annotations

from typing import Any


class TicketError(Exception):
    code = "TICKET_ERROR"

    def __init__(self, message: str, **extra: Any) -> None:
        super().__init__(message)
        self.message = message
        self.extra = extra

    def to_dict(self) -> dict[str, Any]:
        return {"ok": False, "error_code": self.code, "message": self.message, **self.extra}


class InvalidArgument(TicketError):
    code = "INVALID_ARGUMENT"


class TicketNotFound(TicketError):
    code = "TICKET_NOT_FOUND"


class IllegalTransition(TicketError):
    code = "ILLEGAL_TRANSITION"


class TicketClosed(TicketError):
    code = "TICKET_CLOSED"


class DuplicateOpenTicket(TicketError):
    code = "DUPLICATE_OPEN_TICKET"


class RemindThrottled(TicketError):
    """距上次催办不足最小间隔（规范第六条第 2、5 款）。extra 带剩余时间。"""
    code = "REMIND_THROTTLED"


class RemindLimitReached(TicketError):
    """已达催办次数上限（规范第六条第 3 款），改走升级流程。"""
    code = "REMIND_LIMIT_REACHED"


class RemindNotAllowed(TicketError):
    """当前状态不适合催办处理人（待补充等提问人、已解决等确认）。"""
    code = "REMIND_NOT_ALLOWED"
