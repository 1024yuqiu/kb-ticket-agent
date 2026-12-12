"""工单域：状态机、问题归一化、工单服务（一期真实实现）。"""

from kbta.tickets.errors import TicketError
from kbta.tickets.service import TicketService
from kbta.tickets.state_machine import TRANSITIONS, TicketStatus, check_transition, parse_status

__all__ = [
    "TRANSITIONS",
    "TicketError",
    "TicketService",
    "TicketStatus",
    "check_transition",
    "parse_status",
]
