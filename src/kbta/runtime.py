"""组装运行期组件：时钟、工单服务、调用链、工单管家、服务台 Agent。

MCP 服务与演示台都从这里拿同一套对象，保证两个入口走同一条业务路径；
另外提供后台巡检线程（定时调工单管家 sweep，触发自动催办与超时升级）。
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from kbta.agent.desk import ServiceDesk
from kbta.agent.ticket_steward import TicketSteward
from kbta.clock import Clock, clock_for
from kbta.config import Settings
from kbta.tickets import TicketService
from kbta.trace import TraceRecorder

logger = logging.getLogger(__name__)


@dataclass
class Runtime:
    settings: Settings
    clock: Clock
    service: TicketService
    recorder: TraceRecorder
    steward: TicketSteward
    desk: ServiceDesk
    # 巡检与一键重置互斥（同一进程内）
    lock: threading.Lock


def build_runtime(
    settings: Settings,
    clock: Clock | None = None,
    qa_fn: Callable[..., dict[str, Any]] | None = None,
) -> Runtime:
    clock = clock or clock_for(settings)
    service = TicketService(settings.db_path, clock, settings.business_tz)
    recorder = TraceRecorder(settings.db_path, clock)
    steward = TicketSteward(service, recorder, settings)
    desk = ServiceDesk(settings, service, steward, recorder, qa_fn=qa_fn)
    return Runtime(settings, clock, service, recorder, steward, desk, threading.Lock())


def sweep_once(rt: Runtime) -> dict[str, Any]:
    with rt.lock:
        return rt.steward.sweep()


def start_sweeper(rt: Runtime, stop: threading.Event | None = None) -> threading.Event:
    """起后台巡检线程（守护线程），返回停止事件。间隔为 0 时不起线程。"""
    stop = stop or threading.Event()
    interval = rt.settings.sweep_interval_seconds
    if interval <= 0:
        return stop

    def loop() -> None:
        while not stop.wait(interval):
            try:
                result = sweep_once(rt)
                for action in result["actions"]:
                    logger.info("巡检：%s %s %s", action["ticket_id"], action["action"], action["reason"])
            except Exception:  # 巡检失败不拖垮服务，记日志后下一轮再试
                logger.exception("工单巡检失败")

    threading.Thread(target=loop, name="kbta-sweeper", daemon=True).start()
    return stop
