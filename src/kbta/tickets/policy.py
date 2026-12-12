"""催办与升级的制度口径，以及工作时间计算。

口径来源：corpus/12-服务台工单提交规范.md（OPS-TKT-2026-012 v1.2），该文第一条第 3 款写明它是
「服务台工单响应时限、催办与升级规则的唯一依据」。下列常量逐条对应原文：

- 第四条：时限按工作时间计算（周一至周五 09:00–18:00，午休 12:00–13:00 不计入）；
  首次响应 一般 4 / 高 2 / 紧急 1 个工作小时；处理时限 一般 16 / 高 8 / 紧急 4 个工作小时；
  第 2 款：进入「待补充」时处理时限暂停计算。
- 第六条：新建超过首次响应时限自动催办一次；之后每次间隔不少于 2 个工作小时；每张单上限 3 次，
  超过上限改为升级；服务端对同一工单的催办请求节流，间隔不足的重复请求拒绝并留痕。
- 第七条：催办满 3 次仍未接手、或超过处理时限仍未解决时自动升级；优先级上调一档（紧急保持不变）；
  状态变为「已升级」、升级次数 +1；通知运维部负责人 陈默，紧急工单升级时同时抄送总经理 沈亦舟。

规范没写的口径放在配置里显式给默认值（见 config.py DEFAULTS 注释）：公司时区、催办满 3 次后
再等多久升级、巡检间隔、演示起始时间。

现行口径（三期四期验收已逐条看过，演示口径成立；本期只把口径写死在这里，不改实现。
接真实制度前须按正式 SLA 逐条复核）：
1. 抄送总经理：「紧急工单升级时同时抄送」按升级后的优先级判断（高 → 紧急、紧急 → 紧急都抄送）。
2. 「已解决」暂停：「已解决」视同已给出处理方案，处理时限与「待补充」一样暂停计算（PAUSED_STATUSES）。
3. escalated_at 锚点：升级后处理时限从最近一次升级时刻（escalated_at）按新优先级重新起算，
   不再从建单时刻算（processing_elapsed 的 restart_at）。
4. 「已升级」状态本身不暂停计时：上级在「已升级」里搁置超过新优先级的处理时限后才指派处理人时，
   转入处理中后的下一轮巡检会再次升级（督促上级及时分派；新接手人此时没有额外的处理窗口）。
另：没有节假日表，节假日按工作日计（规范第十条第 2 款的节假日例外未实现）。
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone, tzinfo

PRIORITIES = ("normal", "high", "urgent")
PRIORITY_LABELS = {"normal": "一般", "high": "高", "urgent": "紧急"}

HOUR = 3600.0
# 第四条表格（单位：工作秒）
FIRST_RESPONSE_LIMIT = {"normal": 4 * HOUR, "high": 2 * HOUR, "urgent": 1 * HOUR}
PROCESSING_LIMIT = {"normal": 16 * HOUR, "high": 8 * HOUR, "urgent": 4 * HOUR}
# 第六条
REMIND_MIN_INTERVAL = 2 * HOUR
REMIND_MAX_COUNT = 3
# 第七条
ESCALATION_OWNER = "陈默（技术中心运维部负责人）"
URGENT_CC = "沈亦舟（总经理）"
# 处理时限暂停计算的状态（第四条第 2 款；「已解决」见模块说明第 2 点）
PAUSED_STATUSES = frozenset({"pending_info", "resolved"})

# 第四条：工作时段（本地时间）
WORK_PERIODS: tuple[tuple[time, time], ...] = ((time(9, 0), time(12, 0)), (time(13, 0), time(18, 0)))
WORK_SECONDS_PER_DAY = sum(
    (datetime.combine(date.min, b) - datetime.combine(date.min, a)).total_seconds() for a, b in WORK_PERIODS
)


def priority_label(priority: str) -> str:
    return PRIORITY_LABELS.get(priority, priority)


def raise_priority(priority: str) -> str:
    """上调一档：一般 → 高 → 紧急；已是紧急保持不变。"""
    idx = PRIORITIES.index(priority) if priority in PRIORITIES else 0
    return PRIORITIES[min(idx + 1, len(PRIORITIES) - 1)]


def escalation_recipients(new_priority: str) -> list[str]:
    return [ESCALATION_OWNER, URGENT_CC] if new_priority == "urgent" else [ESCALATION_OWNER]


def _periods_on(day: date, tz: tzinfo) -> list[tuple[datetime, datetime]]:
    if day.weekday() >= 5:  # 周六、周日
        return []
    return [(datetime.combine(day, a, tz), datetime.combine(day, b, tz)) for a, b in WORK_PERIODS]


def working_seconds(start: datetime, end: datetime, tz: tzinfo) -> float:
    """start 到 end 之间落在工作时段内的秒数（end 早于 start 时为 0）。"""
    if end <= start:
        return 0.0
    s, e = start.astimezone(tz), end.astimezone(tz)
    total = 0.0
    day = s.date()
    while day <= e.date():
        for a, b in _periods_on(day, tz):
            lo, hi = max(a, s), min(b, e)
            if hi > lo:
                total += (hi - lo).total_seconds()
        day += timedelta(days=1)
    return total


def add_working(start: datetime, seconds: float, tz: tzinfo) -> datetime:
    """从 start 起再经过 seconds 个工作秒所到达的时刻（返回与 start 同为带时区时间）。"""
    left = max(0.0, seconds)
    cur = start.astimezone(tz)
    day = cur.date()
    while True:
        for a, b in _periods_on(day, tz):
            lo = max(a, cur)
            if b <= lo:
                continue
            span = (b - lo).total_seconds()
            if left <= span:
                return lo + timedelta(seconds=left)
            left -= span
        day += timedelta(days=1)
        cur = datetime.combine(day, time(0, 0), tz)


def processing_elapsed(
    created_at: datetime,
    restart_at: datetime | None,
    status_changes: list[tuple[datetime, str | None, str | None]],
    now: datetime,
    tz: tzinfo,
) -> float:
    """处理时限已用工作秒：从建单（或最近一次升级）起算，扣掉处于暂停状态的区间。

    status_changes：按时间排序的 (时刻, from_status, to_status)。
    """
    start = restart_at or created_at
    total = working_seconds(start, now, tz)
    paused_since: datetime | None = None
    for at, _from, to in status_changes:
        if to in PAUSED_STATUSES and paused_since is None:
            paused_since = at
        elif to not in PAUSED_STATUSES and paused_since is not None:
            total -= working_seconds(max(paused_since, start), max(at, start), tz)
            paused_since = None
    if paused_since is not None:
        total -= working_seconds(max(paused_since, start), now, tz)
    return max(0.0, total)


def fmt_duration(seconds: float, *, round_up: bool = False) -> str:
    """把秒数写成「X 小时 Y 分钟」。round_up=True 时不足 1 分钟的零头进位（用于「还需等待」）。"""
    seconds = max(0.0, seconds)
    minutes = int(seconds // 60)
    if round_up and seconds % 60:
        minutes += 1
    hours, mins = divmod(minutes, 60)
    if hours and mins:
        return f"{hours} 小时 {mins} 分钟"
    if hours:
        return f"{hours} 小时"
    return f"{mins} 分钟"


def fmt_local(moment: datetime, tz: tzinfo) -> str:
    return moment.astimezone(tz).strftime("%Y-%m-%d %H:%M")


def parse_iso(text: str) -> datetime:
    value = datetime.fromisoformat(text)
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
