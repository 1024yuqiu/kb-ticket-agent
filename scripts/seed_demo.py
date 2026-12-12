r"""一键灌演示数据（可重复执行，幂等）。

用法（在仓库根目录）：
    .venv\Scripts\python.exe scripts\seed_demo.py                 # 灌进默认演示库 data/kbta.db
    .venv\Scripts\python.exe scripts\seed_demo.py --db D:\tmp\demo.db
    .venv\Scripts\python.exe scripts\seed_demo.py --force         # 演示库里有别的工单时也强制清空重灌

做两件事：
1. 把 corpus/ 下的 12 篇企业文档登记进文档索引表 kb_documents（只登记元信息与正文路径，检索在二期）。
2. 先清空演示库里的工单、时间线、审计记录、调用链与播报，再经「工单服务」的公开接口（create_ticket / update_ticket）
   建 7 张不同状态的示例工单并逐步流转。状态只能经状态机合法流转到达，脚本不直接写库造状态；
   时间戳来自脚本自带的固定时钟，所以每次重灌结果逐字相同（工单号 TK-000001 起重新编号）。

幂等：每次都是「清空 → 重灌」，重复执行不会产生重复数据。
保护：演示库里如果存在不属于本脚本示例集的工单（例如手工建的单），默认拒绝清空，加 --force 才执行。

说明：示例工单里的「检索记录」是人工编写的演示内容（片段取自 corpus 原文，相似度为示意值），
不是真实检索结果；二期问答链接入后，自动建单会写入真实检索记录。
示例工单的分类全部取自 src/kbta/agent/classifier.py 的 CATEGORIES（与自动建单同一套 12 类），
7 张单覆盖其中 7 类（远程办公、软件授权、差旅报销、打印设备、考勤请假、账号安全、会议室）；
其余 5 类（账号邮箱、入职开通、设备领用、文件权限、其他）不预置示例单，由演示时的拒答自动建单产生。
全部人名取自虚构设定集，数据均为虚构，仅做演示用途。
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
try:
    import kbta  # noqa: F401
except ImportError:  # 未做可编辑安装时，直接从源码目录导入
    sys.path.insert(0, str(ROOT / "src"))

from kbta.clock import to_iso  # noqa: E402
from kbta.config import load_settings  # noqa: E402
from kbta.data.db import connect, write_tx  # noqa: E402
from kbta.kb.doc_index import CORPUS_DIR, register_documents, scan_corpus  # noqa: E402
from kbta.tickets import TicketService  # noqa: E402

LOCAL_TZ = timezone(timedelta(hours=8))
DEFAULT_START_DATE = "2026-12-07"  # 周一；示例工单的时间线落在这一周内
EXPECTED_DOC_COUNT = 12


# ---------------------------------------------------------------------------
# 示例数据
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Event:
    day: int            # 相对起始日的第几天（0 = 起始日）
    hhmm: str           # 当天本地时间 HH:MM（UTC+8）
    actor: str          # 操作人
    to_status: str | None = None
    assignee: str | None = None
    note: str | None = None


@dataclass(frozen=True)
class SeedTicket:
    key: str
    requester: str
    question: str
    category: str
    source: str                         # refusal | user_request | manual
    hits: tuple[tuple[str, str, float], ...]   # (doc_id, 原文片段, 示意相似度)
    created: tuple[int, str]            # (day, HH:MM)
    events: tuple[Event, ...] = field(default_factory=tuple)


SEED_TICKETS: tuple[SeedTicket, ...] = (
    SeedTicket(
        key="vpn", requester="唐棠", category="远程办公", source="user_request",
        question="VPN 客户端连接时一直提示「网关不可达」，我已经重启过客户端，还是连不上，需要人工看一下。",
        hits=(("doc-03", "提示「网关不可达」：确认本机可以正常上网，然后重启 VPN 客户端；仍无法连接，请提交工单。", 0.83),),
        created=(0, "09:20"),
        events=(
            Event(0, "09:48", "苏晴", "in_progress", "周屿",
                  "已接手，分派技术中心运维工程师周屿跟进。请先确认本机可以正常上网，并提供 VPN 客户端版本与报错截图。"),
            Event(0, "10:32", "周屿", note="远程核对：本机网络正常，客户端版本较旧，网关配置缓存异常。"),
            Event(0, "11:06", "周屿", "resolved",
                  note="已卸载旧客户端，重装服务台提供的最新安装包，重新绑定验证器后连接成功。请确认是否恢复正常。"),
            Event(0, "11:25", "唐棠", "closed", note="已确认可以正常连接，问题解决。"),
        ),
    ),
    SeedTicket(
        key="pdf", requester="罗放", category="软件授权", source="user_request",
        question="客户成功部需要一款 PDF 编辑软件来处理客户合同扫描件，公司软件清单里没有，能帮忙申请授权并安装吗？",
        hits=(("doc-09", "员工需要安装清单之外的软件，应在服务台提交工单，注明软件名称、版本、用途与是否涉及付费。", 0.71),),
        created=(0, "14:10"),
        events=(
            Event(0, "14:40", "苏晴", "in_progress", "苏晴",
                  "已接手。按《常用软件安装与授权说明》第三条评估，涉及付费授权须经部门负责人批准。"),
            Event(0, "14:46", "苏晴", "pending_info",
                  note="请补充：1. 软件名称与版本；2. 使用场景；3. 部门负责人是否已同意付费。"),
            Event(0, "16:30", "苏晴", "in_progress",
                  note="提问人已补充：软件为 PDF 编辑工具，用于处理客户合同扫描件，部门负责人已同意。继续评估。"),
            Event(1, "10:20", "苏晴", "resolved",
                  note="评估通过，已安装并加入公司软件清单；授权按席位由服务台统一管理。请确认能否正常使用。"),
            Event(1, "11:05", "苏晴", "in_progress",
                  note="提问人反馈：打开软件提示授权已过期，仍无法使用，重新打开处理。"),
            Event(1, "14:30", "苏晴", "resolved", note="已重新激活该席位授权，打开不再提示过期。请再次确认。"),
            Event(1, "15:12", "罗放", "closed", note="确认可以正常使用。"),
        ),
    ),
    SeedTicket(
        key="ofd", requester="何嘉", category="差旅报销", source="refusal",
        question="财务报销系统里上传 OFD 格式的电子发票时一直转圈，换了浏览器也一样，是哪里出了问题？",
        hits=(
            ("doc-11", "电子发票直接上传原始文件（PDF 或 OFD 格式），不接受截图。", 0.58),
            ("doc-02", "电子发票须上传原始文件，不接受截图、手工誊写或重复上传的票据。", 0.44),
        ),
        created=(0, "16:10"),
        events=(
            Event(0, "16:35", "苏晴", "in_progress", "林晚",
                  "已接手，分派技术中心运维工程师林晚排查报销系统的发票上传功能。"),
            Event(1, "10:15", "林晚",
                  note="已复现：文件较大时上传请求超时，后端无报错日志，判断为网关上传超时设置偏短。"),
            Event(3, "09:50", "林晚", "resolved", note="已调整上传超时配置，并用 OFD 发票验证上传成功。请重试后确认。"),
        ),
    ),
    SeedTicket(
        key="printer", requester="白露", category="打印设备", source="user_request",
        question="3 楼的打印机打出来全是空白页，换了几个文件都一样，需要人工看看。",
        hits=(("doc-10", "| 打印出现空白页或乱码 | 重新选择驱动，并确认文件本身可正常预览；仍不正常的，提交工单 |", 0.79),),
        created=(1, "13:30"),
        events=(
            Event(1, "14:05", "苏晴", "in_progress", "方亦圆",
                  "已接手。设备维修与耗材由行政部协调，分派行政部资产与会议室管理员方亦圆跟进。"),
            Event(1, "15:20", "方亦圆", "pending_info",
                  note="请补充：1. 打印机的设备名称（机身标签，格式如 3F-东区-01）；"
                       "2. 是所有文件都打出空白页，还是仅个别文件；3. 打印设置界面的截图。"),
        ),
    ),
    SeedTicket(
        key="leave", requester="顾行之", category="考勤请假", source="refusal",
        question="我上个月转正了，OA 协同里的年假余额显示为 0 天，转正后当年应该折算多少天？",
        hits=(("doc-01", "试用期员工在试用期内不享受年假，转正之日起按剩余月份折算当年年假天数，折算后不足 1 天的部分不予计算。", 0.52),),
        created=(2, "09:40"),
        events=(
            Event(2, "10:10", "苏晴", "in_progress", "唐棠",
                  "已接手。涉及个人年假余额核对，转人力资源部入职与考勤专员唐棠处理。"),
            Event(2, "14:30", "唐棠",
                  note="已调出入职与转正记录，正在按转正日折算当年年假，核对完成后在本单回复。"),
        ),
    ),
    SeedTicket(
        key="phishing", requester="方亦圆", category="账号安全", source="user_request",
        question="收到一封自称财务部的邮件，要求点链接核对报销账号，我已经在页面里输入了域账号和密码，该怎么办？",
        hits=(("doc-08", "收到要求点击链接、输入账号密码或紧急转账的邮件，应先与发件人通过电话等其他渠道核实。", 0.86),),
        created=(2, "15:05"),
        events=(
            Event(2, "15:12", "苏晴", "in_progress", "苏晴",
                  "已接手。请立即修改域账号密码并保持电脑联网、不要关机，不要再点击邮件中的任何链接；我们同步核查账号登录记录。"),
            Event(2, "15:40", "苏晴", "escalated",
                  note="疑似钓鱼邮件已被点击且已输入凭据，属安全事件，超出服务台处置范围，"
                       "升级给技术中心运维部负责人陈默，需排查账号近期登录记录。"),
            Event(2, "16:30", "陈默",
                  note="已收到升级，正在核查该账号的异常登录与邮箱转发规则，核查完成后指定后续处理人。"),
        ),
    ),
    SeedTicket(
        key="meeting", requester="罗放", category="会议室", source="user_request",
        question="A 厅的视频会议终端开机后连不上公司视频会议服务，明天上午有对外评审会，需要人工处理。",
        hits=(("doc-06", "视频会议中如出现声音或画面异常，请先检查麦克风与摄像头线缆，然后重启终端；仍无法恢复的，提交工单。", 0.77),),
        created=(3, "17:10"),
    ),
)


# ---------------------------------------------------------------------------
# 灌数据逻辑
# ---------------------------------------------------------------------------

class SeedClock:
    """脚本自带的可设定时钟：灌每一步前设定到该步的时间。"""

    def __init__(self, start: datetime) -> None:
        self._now = start

    def set(self, moment: datetime) -> None:
        self._now = moment

    def now(self) -> datetime:
        return self._now


@dataclass
class Step:
    when: datetime
    order: int
    ticket: SeedTicket
    event: Event | None  # None = 建单


def build_steps(start_date: str) -> list[Step]:
    try:
        midnight = datetime.fromisoformat(start_date).replace(tzinfo=LOCAL_TZ)
    except ValueError as exc:
        raise SystemExit(f"--start-date 必须是 YYYY-MM-DD：{start_date!r}") from exc

    def moment(day: int, hhmm: str) -> datetime:
        hour, minute = (int(x) for x in hhmm.split(":"))
        return midnight + timedelta(days=day, hours=hour, minutes=minute)

    steps: list[Step] = []
    order = 0
    for ticket in SEED_TICKETS:
        steps.append(Step(moment(*ticket.created), order, ticket, None))
        order += 1
        for event in ticket.events:
            steps.append(Step(moment(event.day, event.hhmm), order, ticket, event))
            order += 1
    steps.sort(key=lambda s: (s.when, s.order))
    return steps


def retrieval_log(ticket: SeedTicket, titles: dict[str, str]) -> list[dict[str, Any]]:
    log = []
    for doc_id, snippet, score in ticket.hits:
        if doc_id not in titles:
            raise SystemExit(f"示例工单 {ticket.key} 引用了未登记的文档 {doc_id}")
        log.append({"doc_id": doc_id, "doc_name": titles[doc_id], "snippet": snippet, "score": score})
    return log


def guard_existing(db_path: Path, force: bool) -> int:
    """清库前检查：库里有不属于示例集的工单时拒绝（除非 --force）。返回现有工单数。"""
    conn = connect(db_path)
    try:
        rows = conn.execute("SELECT requester, question FROM tickets").fetchall()
    finally:
        conn.close()
    seed_keys = {(t.requester, t.question) for t in SEED_TICKETS}
    foreign = [r for r in rows if (r["requester"], r["question"]) not in seed_keys]
    if foreign and not force:
        raise SystemExit(
            f"演示库 {db_path} 里有 {len(foreign)} 张不属于示例集的工单，为避免误删已拒绝清空。"
            "确认可以清空请加 --force 重跑。"
        )
    return len(rows)


def clear_demo_data(db_path: Path) -> None:
    conn = connect(db_path)
    try:
        with write_tx(conn):
            conn.execute("DELETE FROM ticket_events")
            conn.execute("DELETE FROM tickets")
            conn.execute("DELETE FROM audit_log")
            # 四期：调用链与播报跟着工单一起清，关联号从 TR-000001 重新编号
            conn.execute("DELETE FROM trace_log")
            conn.execute("DELETE FROM traces")
            conn.execute("DELETE FROM notifications")
    finally:
        conn.close()


def seed(db_path: Path, corpus_dir: Path, start_date: str, force: bool = False) -> dict[str, Any]:
    """清空并重灌，返回结果摘要（供打印与测试使用）。"""
    records = scan_corpus(corpus_dir)
    if len(records) != EXPECTED_DOC_COUNT:
        raise SystemExit(f"{corpus_dir} 下应有 {EXPECTED_DOC_COUNT} 篇文档，实际 {len(records)} 篇")
    titles = {r["doc_id"]: r["title"] for r in records}

    steps = build_steps(start_date)
    previous = guard_existing(db_path, force)
    clear_demo_data(db_path)

    clock = SeedClock(steps[0].when)
    register_documents(db_path, records, clock)
    service = TicketService(db_path, clock)

    ids: dict[str, str] = {}
    for step in steps:
        clock.set(step.when)
        ticket = step.ticket
        if step.event is None:
            result = service.create_ticket(
                requester=ticket.requester, question=ticket.question,
                retrieval_log=retrieval_log(ticket, titles),
                category=ticket.category, source=ticket.source,
            )
            ids[ticket.key] = result["ticket_id"]
        else:
            event = step.event
            service.update_ticket(
                ids[ticket.key], to_status=event.to_status, note=event.note,
                assignee=event.assignee, actor=event.actor,
            )

    listing = service.list_tickets(limit=200)["tickets"]
    return {
        "documents": len(records),
        "cleared_tickets": previous,
        "tickets": sorted(listing, key=lambda t: t["ticket_id"]),
        "last_event_at": steps[-1].when,
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="一键灌演示数据（文档索引 + 示例工单），可重复执行。")
    parser.add_argument("--db", type=Path, default=None, help="演示库路径，默认取配置 KBTA_DB_PATH（data/kbta.db）")
    parser.add_argument("--corpus", type=Path, default=CORPUS_DIR, help="文档目录，默认 corpus/")
    parser.add_argument("--start-date", default=DEFAULT_START_DATE,
                        help=f"示例工单时间线的起始日（周一，本地时间 UTC+8），默认 {DEFAULT_START_DATE}")
    parser.add_argument("--force", action="store_true", help="库里有非示例工单时也清空重灌")
    args = parser.parse_args()

    db_path = args.db if args.db is not None else load_settings().db_path
    summary = seed(Path(db_path), args.corpus, args.start_date, args.force)

    print(f"演示库：{db_path}")
    print(f"已清空旧工单 {summary['cleared_tickets']} 张；登记文档 {summary['documents']} 篇；"
          f"灌入示例工单 {len(summary['tickets'])} 张：")
    for t in summary["tickets"]:
        print(f"  {t['ticket_id']}  {t['status_label']:<4}  提问人 {t['requester']:<4}  "
              f"处理人 {t['assignee'] or '（待分派）':<6}  {t['category']}")
    if summary["last_event_at"] > datetime.now(timezone.utc):
        print(f"[提示] 最后一条时间线 {to_iso(summary['last_event_at'])} 晚于当前时间，"
              "可用 --start-date 调早起始日。")
    print("数据均为虚构，仅做演示用途。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
