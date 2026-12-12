"""演示控制：一键重置、拨快演示时钟。

一键重置 = 演示时钟拨回 KBTA_DEMO_START → 经 scripts/seed_demo.py 的同一套逻辑清空并重灌示例工单
（工单、时间线、审计、调用链、播报全部清空，工单号与关联号都从 1 重新编号；文档索引 kb_chunks 不动）。
先拨时钟再重灌：重灌期间若有别的进程在巡检，看到的也是起始时刻，不会对旧单误触发。
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import timedelta
from types import ModuleType
from typing import Any

from kbta.clock import DemoClock, to_iso
from kbta.config import PROJECT_ROOT
from kbta.runtime import Runtime
from kbta.tickets import policy

SEED_SCRIPT = PROJECT_ROOT / "scripts" / "seed_demo.py"
MAX_ADVANCE_HOURS = 24 * 14


def _seed_module() -> ModuleType:
    name = "kbta_seed_demo"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SEED_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"找不到灌数据脚本 {SEED_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclass 解析注解时要在 sys.modules 里找到本模块
    spec.loader.exec_module(module)
    return module


def _demo_clock(rt: Runtime) -> DemoClock:
    if not isinstance(rt.clock, DemoClock):
        raise RuntimeError("当前时钟不是演示时钟，不能重置或拨快")
    return rt.clock


def clock_info(rt: Runtime) -> dict[str, Any]:
    now = rt.clock.now()
    speed = rt.clock.info()["speed"] if isinstance(rt.clock, DemoClock) else 1.0
    return {"ok": True, "now": to_iso(now), "now_local": policy.fmt_local(now, rt.settings.business_tz),
            "weekday": "一二三四五六日"[now.astimezone(rt.settings.business_tz).weekday()], "speed": speed}


def reset_demo(rt: Runtime) -> dict[str, Any]:
    clock = _demo_clock(rt)
    seed = _seed_module()
    with rt.lock:
        clock.set(rt.settings.demo_start, speed=rt.settings.demo_clock_speed)
        summary = seed.seed(rt.settings.db_path, seed.CORPUS_DIR, seed.DEFAULT_START_DATE, force=True)
    return {"ok": True, "tickets": len(summary["tickets"]), "documents": summary["documents"],
            "cleared_tickets": summary["cleared_tickets"], **{"clock": clock_info(rt)}}


def advance(rt: Runtime, hours: float = 0.0, working_hours: float = 0.0) -> dict[str, Any]:
    """拨快演示时钟：hours 按自然时间，working_hours 按工作时间（跳过夜间与周末），二选一；拨完立即巡检一次。"""
    clock = _demo_clock(rt)
    for name, value in (("hours", hours), ("working_hours", working_hours)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= MAX_ADVANCE_HOURS:
            return {"ok": False, "error_code": "INVALID_ARGUMENT",
                    "message": f"{name} 必须是 0–{MAX_ADVANCE_HOURS} 的数字"}
    if (hours > 0) == (working_hours > 0):
        return {"ok": False, "error_code": "INVALID_ARGUMENT", "message": "hours 与 working_hours 须且只须给一个正数"}
    with rt.lock:
        now = clock.now()
        target = (now + timedelta(hours=hours) if hours
                  else policy.add_working(now, working_hours * policy.HOUR, rt.settings.business_tz))
        clock.set(target, speed=clock.info()["speed"])
        swept = rt.steward.sweep()
    return {"ok": True, "clock": clock_info(rt), "sweep": swept}
