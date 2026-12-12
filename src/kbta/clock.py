"""时钟抽象。

所有时间戳都经由 Clock 取得、统一存 UTC ISO-8601 字符串。
四期的「演示加速时钟」DemoClock 是又一个 Clock 实现，工单逻辑不用改。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from kbta.config import Settings


class Clock(Protocol):
    def now(self) -> datetime:
        """返回带时区的当前时间。"""
        ...


class SystemClock:
    """真实时钟（UTC）。"""

    def now(self) -> datetime:
        return datetime.now(timezone.utc)


class ManualClock:
    """手动拨动的时钟，供测试与演示控制台使用。"""

    def __init__(self, start: datetime | None = None) -> None:
        self._now = start or datetime(2026, 1, 1, tzinfo=timezone.utc)
        if self._now.tzinfo is None:
            raise ValueError("ManualClock 需要带时区的时间")

    def now(self) -> datetime:
        return self._now

    def advance(self, **kwargs: float) -> datetime:
        """按 timedelta 参数拨快，例如 advance(minutes=30)。"""
        self._now = self._now + timedelta(**kwargs)
        return self._now


def to_iso(dt: datetime) -> str:
    """转为 UTC ISO-8601 字符串（毫秒精度），作为库内统一时间格式。"""
    return dt.astimezone(timezone.utc).isoformat(timespec="milliseconds")


class DemoClock:
    """演示加速时钟：虚拟时间 = 锚点虚拟时间 + (真实时间 − 锚点真实时间) × 倍率。

    锚点存在库表 demo_clock 里，MCP 服务与演示台两个进程读同一份，拨快 / 重置对两边同时生效。
    倍率取 KBTA_DEMO_CLOCK_SPEED（1 = 与真实时间同速）；库里还没有锚点时，以本对象创建时刻为锚点、
    不写库（避免在别的写事务里取时间时抢写锁）。
    """

    def __init__(self, db_path: Path, speed: float = 1.0, real: Clock | None = None) -> None:
        self.db_path = Path(db_path)
        self.speed = speed
        self.real = real or SystemClock()
        start = self.real.now()
        self._fallback = (start, start, speed)

    def _state(self) -> tuple[datetime, datetime, float]:
        from kbta.data.db import connect

        conn = connect(self.db_path)
        try:
            row = conn.execute(
                "SELECT anchor_real, anchor_virtual, speed FROM demo_clock WHERE id = 1"
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return self._fallback
        return (datetime.fromisoformat(row["anchor_real"]), datetime.fromisoformat(row["anchor_virtual"]),
                float(row["speed"]))

    def now(self) -> datetime:
        anchor_real, anchor_virtual, speed = self._state()
        elapsed = (self.real.now() - anchor_real).total_seconds()
        return anchor_virtual + timedelta(seconds=elapsed * speed)

    def info(self) -> dict[str, object]:
        anchor_real, anchor_virtual, speed = self._state()
        return {"now": to_iso(self.now()), "speed": speed, "anchor_virtual": to_iso(anchor_virtual)}

    def set(self, virtual: datetime, speed: float | None = None) -> datetime:
        """把虚拟时间设到 virtual（从此刻起按倍率继续走）。"""
        from kbta.data.db import connect, write_tx

        if virtual.tzinfo is None:
            raise ValueError("演示时钟需要带时区的时间")
        use_speed = self.speed if speed is None else speed
        conn = connect(self.db_path)
        try:
            with write_tx(conn):
                conn.execute(
                    "INSERT INTO demo_clock (id, anchor_real, anchor_virtual, speed) VALUES (1, ?, ?, ?)"
                    " ON CONFLICT(id) DO UPDATE SET anchor_real = excluded.anchor_real,"
                    " anchor_virtual = excluded.anchor_virtual, speed = excluded.speed",
                    (to_iso(self.real.now()), to_iso(virtual), use_speed),
                )
        finally:
            conn.close()
        return virtual

    def advance(self, **kwargs: float) -> datetime:
        """按 timedelta 参数拨快，例如 advance(hours=2)。"""
        return self.set(self.now() + timedelta(**kwargs), speed=self._state()[2])


def clock_for(settings: "Settings") -> DemoClock:
    """服务进程统一用的时钟：演示时钟（倍率 KBTA_DEMO_CLOCK_SPEED，未重置过时等同真实时间）。"""
    return DemoClock(settings.db_path, settings.demo_clock_speed)
