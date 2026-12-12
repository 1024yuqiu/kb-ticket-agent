"""三期（工单闭环）与四期（催办升级与收口）测试。

问答走真实 qa_agent.answer（三层拒答闸原样），向量端点与问答模型用桩；时钟用手动时钟或
「假真实时间」驱动的演示时钟，全部不联网、结果可复现。
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

from kbta.agent import classifier, qa_agent
from kbta.agent.desk import HANDOFF_TEXT
from kbta.clock import DemoClock, ManualClock
from kbta.config import ConfigError, load_settings
from kbta.data.db import SCHEMA_VERSION, connect
from kbta.kb.doc_index import CORPUS_DIR
from kbta.runtime import build_runtime
from kbta.tickets import policy
from kbta.tickets.service import FICTION_TAG
from kbta.web.app import create_app

from test_qa import LLM_ENV, StubLLM
from test_kb_index import KbTestCase

TZ = timezone(timedelta(hours=8))
FRI_0900 = datetime(2026, 12, 11, 9, 0, tzinfo=TZ)   # 周五 09:00（演示起始时刻）
OUT_OF_KB = "公司股票代码是多少"


def strip_latency(value):
    """去掉真实耗时字段（墙钟毫秒数，每次运行不同）；JSON 原文里的同名字段一并去掉。"""
    if isinstance(value, dict):
        return {k: strip_latency(v) for k, v in value.items() if k != "latency_ms"}
    if isinstance(value, list):
        return [strip_latency(v) for v in value]
    if isinstance(value, str) and value.startswith("{") and "latency_ms" in value:
        return strip_latency(json.loads(value))
    return value


def audit_rows(db: Path, action: str | None = None) -> list[tuple]:
    conn = sqlite3.connect(db)
    try:
        sql = "SELECT action, outcome, ticket_id, detail, trace_id FROM audit_log"
        args: tuple = ()
        if action:
            sql += " WHERE action = ?"
            args = (action,)
        return conn.execute(sql + " ORDER BY id", args).fetchall()
    finally:
        conn.close()


class DeskTestCase(KbTestCase):
    """真实索引（两篇测试文档 + 假向量端点）+ 真实 qa_agent + 桩模型 + 手动时钟。"""

    min_score = "0.30"

    def setUp(self) -> None:
        super().setUp()
        self.env = {**self.env, **LLM_ENV, "KBTA_QA_MIN_SCORE": self.min_score, "KBTA_QA_TOP_K": "3",
                    "KBTA_SWEEP_INTERVAL_SECONDS": "0"}
        self.settings = load_settings(environ=self.env, env_file=None)
        self.build()
        self.llm = StubLLM()
        self.qa_calls = 0
        self.clock = ManualClock(FRI_0900)
        self.rt = build_runtime(self.settings, clock=self.clock, qa_fn=self.qa)
        self.db = self.settings.db_path

    def qa(self, question, requester, *, settings, trace=None):
        self.qa_calls += 1
        return qa_agent.answer(question, requester, settings=settings, embed_client=self.client(),
                               llm_client=self.llm, trace=trace)

    def set_threshold(self, value: str) -> None:
        self.settings = load_settings(environ={**self.env, "KBTA_QA_MIN_SCORE": value}, env_file=None)
        self.rt = build_runtime(self.settings, clock=self.clock, qa_fn=self.qa)

    def ticket(self, tid: str) -> dict:
        return self.rt.service.get_ticket(tid)

    def count(self) -> int:
        return self.rt.service.list_tickets(limit=200)["count"]


# ---------------------------------------------------------------------------
# 三期：拒答自动建单（三层闸）
# ---------------------------------------------------------------------------

class AutoTicketTest(DeskTestCase):
    def test_gate1_below_threshold_creates_ticket_with_full_record(self):
        self.set_threshold("0.98")
        r = self.rt.desk.ask(OUT_OF_KB, "员工-甲")
        self.assertTrue(r["ok"])
        self.assertFalse(r["answered"])
        self.assertEqual(qa_agent.REFUSAL_TEXT, r["answer"], "拒答文案口径不变")
        self.assertEqual([], self.llm.calls, "第一层闸拒答时不调模型")
        self.assertEqual("created", r["ticket"]["action"])
        detail = self.ticket(r["ticket"]["ticket_id"])["ticket"]
        self.assertEqual((OUT_OF_KB, "员工-甲", "refusal", "new"),
                         (detail["question"], detail["requester"], detail["source"], detail["status"]))
        self.assertIn("低于阈值 0.98", detail["refusal_reason"])
        self.assertEqual(r["refusal_reason"], detail["refusal_reason"])
        log = detail["retrieval_log"]
        self.assertEqual({x["chunk_id"] for x in r["retrieval_log"]}, {x["chunk_id"] for x in log})
        for item in log:
            for key in ("doc_id", "doc_name", "section", "snippet", "score", "used"):
                self.assertIn(key, item)
            self.assertTrue(item["snippet"].strip(), "检索记录带命中片段原文")
        self.assertEqual(max(x["score"] for x in log), detail["top_score"], "最高相似度")
        self.assertIn(detail["category"], classifier.CATEGORIES)
        self.assertEqual(r["trace_id"], detail["trace_id"])
        self.assertIn(r["ticket"]["ticket_id"], r["reply"])
        self.assertIn(FICTION_TAG, r["reply"])

    def test_gate2_model_no_answer_creates_ticket(self):
        self.llm.reply = "NO_ANSWER"
        r = self.rt.desk.ask("年假按工龄计算的细则", "员工-甲")
        self.assertFalse(r["answered"])
        self.assertEqual(1, len(self.llm.calls))
        detail = self.ticket(r["ticket"]["ticket_id"])["ticket"]
        self.assertIn("模型判定无答案", detail["refusal_reason"])
        self.assertEqual("考勤请假", detail["category"])

    def test_gate3_no_citation_creates_ticket(self):
        self.llm.reply = "年假是 5 天。"
        r = self.rt.desk.ask("年假按工龄计算吗", "员工-甲")
        self.assertFalse(r["answered"])
        self.assertIn("未标注", self.ticket(r["ticket"]["ticket_id"])["ticket"]["refusal_reason"])

    def test_answered_creates_no_ticket(self):
        r = self.rt.desk.ask("年假按工龄计算", "员工-甲")
        self.assertTrue(r["answered"], r)
        self.assertIsNone(r["ticket"])
        self.assertEqual(0, self.count())

    def test_errors_are_not_refusals(self):
        s = load_settings(environ={**self.env, "KBTA_DB_PATH": str(self.db) + ".none"}, env_file=None)
        rt = build_runtime(s, clock=self.clock, qa_fn=self.qa)
        r = rt.desk.ask(OUT_OF_KB, "员工-甲")
        self.assertEqual("INDEX_NOT_BUILT", r["error_code"])
        self.assertEqual(0, rt.service.list_tickets()["count"])
        r = self.rt.desk.ask("  ", "员工-甲")
        self.assertEqual("INVALID_ARGUMENT", r["error_code"])

    def test_classifier_uses_existing_categories(self):
        self.assertEqual("会议室", classifier.classify("会议室投影仪的灯泡是什么型号？")["category"])
        self.assertEqual("打印设备", classifier.classify("3 楼打印机卡纸")["category"])
        by_doc = classifier.classify("完全无关的一句话", [{"doc_id": "doc-03", "score": 0.4},
                                                          {"doc_id": "doc-10", "score": 0.2}])
        self.assertEqual(("远程办公", "top_doc"), (by_doc["category"], by_doc["rule"]))
        self.assertEqual("其他", classifier.classify("完全无关的一句话")["category"])
        for cat in classifier.KEYWORDS:
            self.assertIn(cat, classifier.CATEGORIES)

    def test_refusal_classification_ignores_top_doc(self):
        log = [{"doc_id": "doc-11", "score": 0.4}, {"doc_id": "doc-03", "score": 0.2}]
        plain = classifier.classify("今天股市行情怎么样？", log, source="refusal")
        self.assertEqual(("其他", "default"), (plain["category"], plain["rule"]), "拒答无关键词不按最近文档归类")
        kw = classifier.classify("上市公司的发票怎么开？", log, source="refusal")
        self.assertEqual(("差旅报销", "keyword"), (kw["category"], kw["rule"]), "拒答仍认关键词")
        self.assertEqual("top_doc", classifier.classify("今天股市行情怎么样？", log)["rule"], "非拒答兜底行为不变")
        r = self.rt.desk.ask("今天股市行情怎么样？", "员工-乙")
        self.assertFalse(r["answered"])
        self.assertEqual("其他", self.ticket(r["ticket"]["ticket_id"])["ticket"]["category"])


class DedupTest(DeskTestCase):
    min_score = "0.98"

    def test_same_question_follow_up_not_new_ticket(self):
        first = self.rt.desk.ask("会议室投影仪的灯泡是什么型号？", "员工-甲")
        tid = first["ticket"]["ticket_id"]
        again = self.rt.desk.ask("会议室投影仪的灯泡 是什么型号 ?", "员工-甲")
        self.assertEqual(("follow_up", tid), (again["ticket"]["action"], again["ticket"]["ticket_id"]))
        self.assertIn(tid, again["reply"])
        self.assertIn("不重复建单", again["reply"])
        self.assertEqual(1, self.count())
        timeline = self.ticket(tid)["timeline"]
        self.assertEqual("follow_up", timeline[-1]["event_type"])
        self.assertIn("会议室投影仪的灯泡 是什么型号 ?", timeline[-1]["content"])

    def test_phase1_rulings_kept(self):
        a = self.rt.desk.ask("报销上限是1.5万吗", "员工-甲")["ticket"]["ticket_id"]
        b = self.rt.desk.ask("报销上限是15万吗", "员工-甲")["ticket"]["ticket_id"]
        self.assertNotEqual(a, b, "保留数字间小数点")
        c = self.rt.desk.ask("C#怎么装", "员工-甲")["ticket"]["ticket_id"]
        d = self.rt.desk.ask("C怎么装", "员工-甲")["ticket"]["ticket_id"]
        self.assertNotEqual(c, d, "保留 #")
        e = self.rt.desk.ask("C#怎么装", "员工-A")["ticket"]
        f = self.rt.desk.ask("C#怎么装", "员工-a")["ticket"]
        self.assertEqual(("created", "created"), (e["action"], f["action"]), "提问人大小写敏感")

    def test_closed_ticket_allows_new_one(self):
        tid = self.rt.desk.ask(OUT_OF_KB, "员工-甲")["ticket"]["ticket_id"]
        for s in ("in_progress", "resolved"):
            self.rt.service.update_ticket(tid, s)
        self.rt.service.close_ticket(tid, "员工-甲")
        again = self.rt.desk.ask(OUT_OF_KB, "员工-甲")["ticket"]
        self.assertEqual("created", again["action"])
        self.assertNotEqual(tid, again["ticket_id"])


# ---------------------------------------------------------------------------
# 三期：查单播报、人工接管、关单、意图路由
# ---------------------------------------------------------------------------

class StatusSpeechTest(DeskTestCase):
    min_score = "0.98"

    def assert_speech_matches_db(self, result: dict) -> None:
        t = self.ticket(result["target_ticket_id"])["ticket"]
        f = result["facts"]
        for key in ("ticket_id", "question", "status", "status_label", "priority_label", "assignee",
                    "remind_count", "escalation_level", "human_takeover", "created_at"):
            self.assertEqual(t[key], f[key], key)
        speech = result["speech"]
        self.assertIn(f"您的工单 {t['ticket_id']}（{t['question']}）当前状态：{t['status_label']}", speech)
        self.assertIn(f"优先级：{t['priority_label']}", speech)
        self.assertIn(f"处理人：{t['assignee'] or '待分派'}", speech)
        self.assertIn(FICTION_TAG, speech)

    def test_speech_by_requester_and_ticket_id(self):
        tid = self.rt.desk.ask(OUT_OF_KB, "员工-甲")["ticket"]["ticket_id"]
        self.clock.advance(minutes=65)
        r = self.rt.steward.query_status("员工-甲")
        self.assertEqual(tid, r["target_ticket_id"])
        self.assert_speech_matches_db(r)
        self.assertIn("已等待 1 小时 5 分钟（自 2026-12-11 09:00 建单起）", r["speech"])
        self.assertEqual(65, r["facts"]["waited_minutes"])
        self.rt.service.update_ticket(tid, "in_progress", assignee="周屿", actor="苏晴")
        r = self.rt.steward.query_status(ticket_id=tid)
        self.assert_speech_matches_db(r)
        self.assertIn("当前状态：处理中；优先级：一般；处理人：周屿", r["speech"])
        self.assertEqual("TICKET_NOT_FOUND", self.rt.steward.query_status("员工-乙", ticket_id=tid)["error_code"])
        self.assertIn("暂无工单", self.rt.steward.query_status("员工-乙")["speech"])
        self.assertEqual("INVALID_ARGUMENT", self.rt.steward.query_status()["error_code"])

    def test_description_picks_matching_ticket(self):
        a = self.rt.desk.ask("会议室投影仪的灯泡是什么型号", "员工-甲")["ticket"]["ticket_id"]
        b = self.rt.desk.ask("报销系统上传发票一直转圈", "员工-甲")["ticket"]["ticket_id"]
        self.assertEqual(a, self.rt.steward.query_status("员工-甲", "我那个投影仪的单子")["target_ticket_id"])
        self.assertEqual(b, self.rt.steward.query_status("员工-甲", "刚才那个单子")["target_ticket_id"])

    def test_chat_intents(self):
        tid = self.rt.desk.ask("会议室投影仪的灯泡是什么型号？", "员工-甲")["ticket"]["ticket_id"]
        r = self.rt.desk.handle_message("这个很急要报障，转人工", "员工-甲")
        self.assertEqual(("transfer", "follow_up", tid), (r["intent"], r["ticket"]["action"], r["ticket"]["ticket_id"]))
        self.assertEqual(1, self.count())
        self.assertIn("提问人要求转人工", self.ticket(tid)["timeline"][-1]["content"])
        r = self.rt.desk.handle_message("我刚才那个单子怎么样了？", "员工-甲")
        self.assertEqual(("status", tid), (r["intent"], r["target_ticket_id"]))
        self.assertEqual(r["speech"], r["reply"])
        r = self.rt.desk.handle_message("帮我催一下", "员工-甲")
        self.assertEqual(("remind", True, 1), (r["intent"], r["ok"], r["remind_count"]))
        r = self.rt.desk.handle_message("报障：财务共享盘 Z 盘整个打不开了", "员工-乙")
        self.assertEqual(("transfer", "created", "user_request"),
                         (r["intent"], r["ticket"]["action"], r["ticket"]["source"]))
        r = self.rt.desk.handle_message(f"{tid} 进度如何", "员工-乙")
        self.assertEqual("TICKET_NOT_FOUND", r["error_code"], "不能查别人的工单")

    def test_review_fixes_ticket_id_and_transfer_text(self):
        a = self.rt.desk.ask("会议室投影仪的灯泡是什么型号", "员工-甲")["ticket"]["ticket_id"]
        b = self.rt.desk.ask("报销系统上传发票一直转圈", "员工-甲")["ticket"]["ticket_id"]
        r = self.rt.desk.handle_message(f"催一下{a}", "员工-甲")
        self.assertEqual(("remind", a), (r["intent"], r["ticket_id"]), "工单号紧贴中文也要认出，不能落到最新单")
        r = self.rt.desk.handle_message(f"工单{a}怎么样", "员工-甲")
        self.assertEqual(("status", a), (r["intent"], r["target_ticket_id"]))
        self.assertNotEqual(a, b)
        r = self.rt.desk.handle_message("TK-999999 催一下", "员工-甲")
        self.assertEqual(("remind", "TICKET_NOT_FOUND"), (r["intent"], r["error_code"]), "不存在的单不抛异常")
        r = self.rt.desk.handle_message("报障：重要文件需要恢复，请尽快", "员工-丙")
        tid = r["ticket"]["ticket_id"]
        self.assertEqual("重要文件需要恢复，请尽快", self.ticket(tid)["ticket"]["question"], "建单保存原话")
        again = self.rt.desk.ask("重要文件需要恢复，请尽快", "员工-丙")
        self.assertEqual(("follow_up", tid), (again["ticket"]["action"], again["ticket"]["ticket_id"]))


class TakeoverTest(DeskTestCase):
    min_score = "0.98"

    def test_takeover_stops_auto_reply_and_is_audited(self):
        tid = self.rt.desk.ask(OUT_OF_KB, "员工-甲")["ticket"]["ticket_id"]
        calls = self.qa_calls
        r = self.rt.service.takeover(tid, "苏晴", note="电话联系提问人")
        self.assertEqual(("new", "in_progress", True), (r["from_status"], r["status"], r["human_takeover"]))
        t = self.ticket(tid)["ticket"]
        self.assertEqual(("苏晴", "苏晴", True), (t["assignee"], t["taken_over_by"], t["human_takeover"]))
        self.assertIsNotNone(t["first_response_at"])
        ok = [a for a in audit_rows(self.db, "ticket_takeover") if a[1] == "ok"]
        self.assertEqual(1, len(ok))
        self.assertEqual(t["trace_id"], ok[0][4], "接管审计挂在建单关联号下")

        follow = self.rt.desk.ask(OUT_OF_KB + "？", "员工-甲")
        self.assertEqual(calls, self.qa_calls, "已接管工单的追问不再调用问答")
        self.assertTrue(follow["handled_by_human"])
        self.assertEqual(HANDOFF_TEXT, follow["answer"])
        self.assertNotEqual(qa_agent.REFUSAL_TEXT, follow["answer"])
        self.assertEqual(("follow_up", tid), (follow["ticket"]["action"], follow["ticket"]["ticket_id"]))
        self.assertIn("苏晴", follow["reply"])
        self.assertIn("人工接管中", self.ticket(tid)["timeline"][-1]["content"])
        # 别的问题照常问答
        self.rt.desk.ask("另一个完全不同的问题", "员工-甲")
        self.assertEqual(calls + 1, self.qa_calls)

    def test_takeover_rules(self):
        tid = self.rt.desk.ask(OUT_OF_KB, "员工-甲")["ticket"]["ticket_id"]
        self.rt.service.update_ticket(tid, "in_progress")
        self.rt.service.update_ticket(tid, "pending_info")
        r = self.rt.service.takeover(tid, "苏晴")
        self.assertEqual(("pending_info", "pending_info"), (r["from_status"], r["status"]), "待补充保持原状态")
        from kbta.tickets.errors import InvalidArgument, TicketClosed

        with self.assertRaises(InvalidArgument):
            self.rt.service.takeover(tid, "林晚")
        for s in ("resolved", "closed"):
            self.rt.service.update_ticket(tid, s)
        with self.assertRaises(TicketClosed):
            self.rt.service.takeover(tid, "苏晴")
        self.assertEqual(2, len([a for a in audit_rows(self.db, "ticket_takeover") if a[1] == "rejected"]))

    def test_close_only_from_resolved(self):
        from kbta.tickets.errors import IllegalTransition

        tid = self.rt.desk.ask(OUT_OF_KB, "员工-甲")["ticket"]["ticket_id"]
        with self.assertRaises(IllegalTransition):
            self.rt.service.close_ticket(tid, "员工-甲")
        self.rt.service.update_ticket(tid, "in_progress")
        self.rt.service.update_ticket(tid, "resolved")
        r = self.rt.service.close_ticket(tid, "员工-甲", "已确认")
        self.assertEqual("closed", r["status"])
        self.assertEqual([("ticket_close", "rejected"), ("ticket_close", "ok")],
                         [a[:2] for a in audit_rows(self.db, "ticket_close")])


# ---------------------------------------------------------------------------
# 四期：工作时间、催办节流、自动催办与升级
# ---------------------------------------------------------------------------

class WorkingTimeTest(unittest.TestCase):
    def test_working_seconds(self):
        h = policy.HOUR
        self.assertEqual(3 * h, policy.working_seconds(FRI_0900, FRI_0900.replace(hour=12), TZ))
        self.assertEqual(3 * h, policy.working_seconds(FRI_0900, FRI_0900.replace(hour=13), TZ), "午休不计")
        self.assertEqual(8 * h, policy.working_seconds(FRI_0900, FRI_0900 + timedelta(days=3, hours=-1), TZ),
                         "周五 09:00 到周一 08:00 只有周五 8 小时")
        fri17 = FRI_0900.replace(hour=17)
        self.assertEqual(8 * h, policy.working_seconds(fri17, fri17 + timedelta(days=3), TZ),
                         "周五 17:00 到周一 17:00：周五 1 小时 + 周一 7 小时")
        self.assertEqual(0, policy.working_seconds(FRI_0900, FRI_0900, TZ))

    def test_add_working(self):
        fri17 = FRI_0900.replace(hour=17)
        self.assertEqual(datetime(2026, 12, 14, 10, 0, tzinfo=TZ), policy.add_working(fri17, 2 * policy.HOUR, TZ))
        self.assertEqual(FRI_0900.replace(hour=14), policy.add_working(FRI_0900, 4 * policy.HOUR, TZ))
        sat = datetime(2026, 12, 12, 10, 0, tzinfo=TZ)
        self.assertEqual(datetime(2026, 12, 14, 9, 30, tzinfo=TZ), policy.add_working(sat, 1800, TZ))

    def test_processing_elapsed_pauses_in_pending(self):
        changes = [(FRI_0900 + timedelta(hours=1), "new", "in_progress"),
                   (FRI_0900 + timedelta(hours=2), "in_progress", "pending_info"),
                   (FRI_0900 + timedelta(hours=7), "pending_info", "in_progress")]
        now = FRI_0900.replace(hour=18)
        # 09–18 工作 8 小时，扣掉 11:00–16:00 待补充（午休已不计，实际 4 小时）
        self.assertEqual(4 * policy.HOUR, policy.processing_elapsed(FRI_0900, None, changes, now, TZ))

    def test_policy_values_from_corpus(self):
        text = (CORPUS_DIR / "12-服务台工单提交规范.md").read_text(encoding="utf-8")
        for snippet in ("| 一般 | 4 个工作小时 | 2 个工作日（16 个工作小时） |",
                        "| 高 | 2 个工作小时 | 1 个工作日（8 个工作小时） |",
                        "| 紧急 | 1 个工作小时 | 4 个工作小时 |",
                        "每次催办间隔不少于 2 个工作小时", "催办次数上限为 3 次",
                        "周一至周五 09:00–18:00，午休 12:00–13:00 不计入", "陈默", "沈亦舟"):
            self.assertIn(snippet, text)
        self.assertEqual({"normal": 4, "high": 2, "urgent": 1},
                         {k: v / policy.HOUR for k, v in policy.FIRST_RESPONSE_LIMIT.items()})
        self.assertEqual({"normal": 16, "high": 8, "urgent": 4},
                         {k: v / policy.HOUR for k, v in policy.PROCESSING_LIMIT.items()})
        self.assertEqual((2 * policy.HOUR, 3), (policy.REMIND_MIN_INTERVAL, policy.REMIND_MAX_COUNT))

    def test_config_defaults_for_unwritten_rules(self):
        s = load_settings(environ={}, env_file=None)
        self.assertEqual(timezone(timedelta(hours=8)), s.business_tz)
        self.assertEqual((2.0, 5.0), (s.escalate_after_last_remind_hours, s.sweep_interval_seconds))
        self.assertEqual(FRI_0900, s.demo_start)
        for key, bad in (("KBTA_BUSINESS_UTC_OFFSET", "8"), ("KBTA_SWEEP_INTERVAL_SECONDS", "-1"),
                         ("KBTA_DEMO_START", "2026-12-11T09:00:00"), ("KBTA_ESCALATE_AFTER_LAST_REMIND_HOURS", "0")):
            with self.assertRaises(ConfigError, msg=key):
                load_settings(environ={key: bad}, env_file=None)


class RemindThrottleTest(DeskTestCase):
    min_score = "0.98"

    def setUp(self) -> None:
        super().setUp()
        self.tid = self.rt.desk.ask(OUT_OF_KB, "员工-甲")["ticket"]["ticket_id"]

    def test_min_interval_and_remaining_time(self):
        r = self.rt.steward.remind(self.tid, "员工-甲")
        self.assertEqual((True, 1, True), (r["ok"], r["remind_count"], r["reminded"]))
        self.assertEqual(["苏晴（服务台专员）"], r["notified"])
        r = self.rt.steward.remind(self.tid, "员工-甲")
        self.assertEqual(("REMIND_THROTTLED", False), (r["error_code"], r["reminded"]))
        self.assertEqual("2 小时", r["remaining_text"])
        self.assertIn("还需等待 2 小时", r["message"])
        self.clock.advance(minutes=90)  # 10:30，已过 1.5 个工作小时
        r = self.rt.steward.remind(self.tid, "员工-甲")
        self.assertEqual("30 分钟", r["remaining_text"])
        self.assertIn("约 2026-12-11 11:00 后可再催办", r["message"])
        self.clock.advance(minutes=30)
        self.assertTrue(self.rt.steward.remind(self.tid, "员工-甲")["ok"])
        t = self.ticket(self.tid)["ticket"]
        self.assertEqual((2, "2026-12-11T03:00:00.000+00:00"), (t["remind_count"], t["last_reminded_at"]))
        rejected = [a for a in audit_rows(self.db, "ticket_remind") if a[1] == "rejected"]
        self.assertEqual(2, len(rejected), "被节流的催办留痕")
        self.assertIn("还需等待", rejected[0][3])

    def test_interval_counts_working_time_only(self):
        self.clock.advance(hours=8)  # 周五 17:00
        self.assertTrue(self.rt.steward.remind(self.tid, "员工-甲")["ok"])
        self.clock.advance(days=2, hours=17)  # 周一 10:00：只过了周五 1 小时 + 周一 1 小时
        r = self.rt.steward.remind(self.tid, "员工-甲")
        self.assertTrue(r["ok"], r)

    def test_limit_and_status_rules(self):
        for _ in range(3):
            self.assertTrue(self.rt.steward.remind(self.tid, "员工-甲")["ok"])
            self.clock.advance(hours=3)  # 09:00 / 12:00 / 15:00，两两之间都满 2 个工作小时
        r = self.rt.steward.remind(self.tid, "员工-甲")
        self.assertEqual("REMIND_LIMIT_REACHED", r["error_code"])
        other = self.rt.desk.ask("另一个库外问题", "员工-甲")["ticket"]["ticket_id"]
        self.rt.service.update_ticket(other, "in_progress")
        self.rt.service.update_ticket(other, "pending_info")
        self.assertEqual("REMIND_NOT_ALLOWED", self.rt.steward.remind(other, "员工-甲")["error_code"])
        self.assertEqual("TICKET_NOT_FOUND", self.rt.steward.remind("TK-999999", "员工-甲")["error_code"])


class SweepTest(DeskTestCase):
    min_score = "0.98"

    def setUp(self) -> None:
        super().setUp()
        r = self.rt.desk.ask(OUT_OF_KB, "员工-甲")
        self.tid, self.trace_id = r["ticket"]["ticket_id"], r["trace_id"]

    def at(self, when: datetime) -> dict:
        self.clock._now = when  # noqa: SLF001  测试里直接拨到指定时刻
        return self.rt.steward.sweep()

    def actions(self, result: dict) -> list[tuple[str, str]]:
        return [(a["ticket_id"], a["action"]) for a in result["actions"]]

    def test_auto_remind_then_escalate_after_three(self):
        self.assertEqual([], self.actions(self.at(FRI_0900.replace(hour=13, minute=59))))
        self.assertEqual([(self.tid, "remind")], self.actions(self.at(FRI_0900.replace(hour=14))))
        self.assertEqual([], self.actions(self.at(FRI_0900.replace(hour=15, minute=59))), "间隔不足 2 工作小时")
        self.assertEqual([(self.tid, "remind")], self.actions(self.at(FRI_0900.replace(hour=16))))
        self.assertEqual([(self.tid, "remind")], self.actions(self.at(FRI_0900.replace(hour=18))))
        mon = datetime(2026, 12, 14, 10, 59, tzinfo=TZ)
        self.assertEqual([], self.actions(self.at(mon)), "满 3 次后再等 2 工作小时")
        result = self.at(mon.replace(minute=0, hour=11))
        self.assertEqual([(self.tid, "escalate")], self.actions(result))
        t = self.ticket(self.tid)
        tk = t["ticket"]
        self.assertEqual(("escalated", "high", 1, 3), (tk["status"], tk["priority"], tk["escalation_level"],
                                                       tk["remind_count"]))
        esc = t["timeline"][-1]
        self.assertEqual("escalated", esc["event_type"])
        self.assertIn("催办满 3 次后仍未被处理人接手", esc["content"])
        self.assertIn("优先级「一般」→「高」", esc["content"])
        self.assertIn("陈默", esc["content"])
        reminded = [e for e in t["timeline"] if e["event_type"] == "reminded"]
        self.assertEqual(3, len(reminded))
        self.assertIn("第 1 次催办（系统自动", reminded[0]["content"])
        notes = self.rt.service.list_notifications(ticket_id=self.tid)["notifications"]
        self.assertEqual(["escalate", "remind", "remind", "remind"], [n["kind"] for n in notes])
        self.assertEqual(["陈默（技术中心运维部负责人）"], notes[0]["recipients"])
        self.assertIn(FICTION_TAG, notes[0]["message"])
        self.assertEqual([], self.actions(self.at(mon.replace(hour=17))), "已升级的单不再巡检")

    def test_processing_limit_escalates_and_pending_pauses(self):
        self.rt.service.update_ticket(self.tid, "in_progress", assignee="周屿")
        other = self.rt.desk.ask("另一个库外问题", "员工-乙")["ticket"]["ticket_id"]
        self.rt.service.update_ticket(other, "in_progress", assignee="林晚")
        self.clock._now = FRI_0900.replace(hour=10)
        self.rt.service.update_ticket(other, "pending_info")
        self.clock._now = FRI_0900.replace(hour=14)
        self.rt.service.update_ticket(other, "in_progress")
        mon_17 = datetime(2026, 12, 14, 17, 59, tzinfo=TZ)
        self.assertEqual([], self.actions(self.at(mon_17)))
        result = self.at(mon_17.replace(hour=18, minute=0))  # 周五 8 + 周一 8 = 16 工作小时
        self.assertEqual([(self.tid, "escalate")], self.actions(result))
        self.assertIn("超过处理时限", result["actions"][0]["reason"])
        # other 在待补充里停了 10:00–14:00（3 个工作小时），要到周二 12:00 才满 16 小时
        self.assertEqual([], self.actions(self.at(datetime(2026, 12, 15, 11, 59, tzinfo=TZ))))
        self.assertEqual([(other, "escalate")], self.actions(self.at(datetime(2026, 12, 15, 12, 0, tzinfo=TZ))))

    def test_urgent_escalation_ccs_general_manager(self):
        r1 = self.rt.steward.escalate(self.tid, "人工升级", "苏晴")
        self.assertEqual(("normal", "high", ["陈默（技术中心运维部负责人）"]),
                         (r1["from_priority"], r1["priority"], r1["notified"]))
        again = self.rt.steward.escalate(self.tid, "重复升级", "苏晴")
        self.assertEqual(("ILLEGAL_TRANSITION", False), (again["error_code"], again["escalated"]))
        self.rt.service.update_ticket(self.tid, "in_progress", assignee="周屿", actor="陈默")
        r2 = self.rt.steward.escalate(self.tid, "再次超时", "苏晴")
        self.assertEqual(("urgent", 2), (r2["priority"], r2["escalation_level"]))
        self.assertIn("沈亦舟（总经理）", r2["notified"])
        self.rt.service.update_ticket(self.tid, "in_progress", actor="陈默")
        r3 = self.rt.steward.escalate(self.tid, "第三次", "苏晴")
        self.assertEqual("urgent", r3["priority"], "紧急保持不变")
        self.assertIn("优先级保持「紧急」", r3["message"])


# ---------------------------------------------------------------------------
# 四期：调用链回放
# ---------------------------------------------------------------------------

class TraceReplayTest(DeskTestCase):
    def test_full_chain_replays_verbatim(self):
        self.llm.reply = "NO_ANSWER"  # 走到第二层闸，链里有检索、模型调用两步
        r = self.rt.desk.ask("年假按工龄计算的细则", "员工-甲")
        tid, trace_id = r["ticket"]["ticket_id"], r["trace_id"]
        self.clock._now = FRI_0900.replace(hour=14)
        self.rt.steward.sweep()                      # 自动催办
        self.rt.steward.remind(tid, "员工-甲")        # 被节流的手动催办
        self.rt.steward.escalate(tid, "人工升级", "苏晴")
        replay = self.rt.recorder.replay(trace_id)
        self.assertTrue(replay["ok"])
        steps = [s["step"] for s in replay["steps"]]
        self.assertEqual(["request", "dedupe", "retrieval", "llm_call", "qa_result", "classify",
                          "ticket_create", "reply", "remind", "broadcast", "remind", "escalate", "broadcast"],
                         steps)
        by = {}
        for s in replay["steps"]:
            by.setdefault(s["step"], []).append(s)
            self.assertEqual(json.loads(s["payload_json"]), s["payload"])
        self.assertEqual(json.loads(json.dumps(r, ensure_ascii=False)), by["reply"][0]["payload"],
                         "回复步原样等于返回给调用方的结果")
        self.assertEqual(r["refusal_reason"], by["qa_result"][0]["payload"]["refusal_reason"])
        llm = by["llm_call"][0]["payload"]
        self.assertEqual(self.llm.calls[0], llm["messages"], "模型输入逐字")
        self.assertEqual("NO_ANSWER", llm["reply_text"])
        retrieval = by["retrieval"][0]["payload"]
        self.assertEqual(0.30, retrieval["threshold"])
        self.assertEqual(r["retrieval_log"][0]["chunk_id"], retrieval["result"]["results"][0]["chunk_id"])
        created = by["ticket_create"][0]["payload"]
        self.assertEqual(tid, created["result"]["ticket_id"])
        self.assertEqual("REMIND_THROTTLED", by["remind"][1]["payload"]["result"]["error_code"])
        self.assertEqual("high", by["escalate"][0]["payload"]["result"]["priority"])
        audit = [(a["action"], a["outcome"]) for a in replay["audit"]]
        self.assertEqual([("ticket_create", "ok"), ("ticket_remind", "ok"), ("ticket_remind", "rejected"),
                          ("ticket_escalate", "ok")], audit)
        self.assertEqual([trace_id], self.rt.recorder.traces_for_ticket(tid))
        self.assertEqual("TRACE_NOT_FOUND", self.rt.recorder.replay("TR-999999")["error_code"])

    def test_trace_ids_sequential(self):
        a = self.rt.desk.ask("年假按工龄计算", "员工-甲")["trace_id"]
        b = self.rt.desk.ask("年假按工龄计算", "员工-甲")["trace_id"]
        self.assertEqual(("TR-000001", "TR-000002"), (a, b))


# ---------------------------------------------------------------------------
# 四期：演示时钟、库升级、Web 演示台、一键重置后连续重演三幕
# ---------------------------------------------------------------------------

class DemoClockTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / "c.db"
        self.real = ManualClock(datetime(2026, 12, 11, 1, 0, tzinfo=timezone.utc))

    def test_speed_and_shared_anchor(self):
        clock = DemoClock(self.db, speed=60, real=self.real)
        self.assertEqual(self.real.now(), clock.now(), "未设锚点时从当前时刻起算")
        clock.set(FRI_0900)
        self.real.advance(minutes=1)
        self.assertEqual(FRI_0900 + timedelta(hours=1), clock.now(), "60 倍速：真实 1 分钟 = 虚拟 1 小时")
        other = DemoClock(self.db, speed=1, real=self.real)  # 另一个进程：读同一份锚点与倍率
        self.assertEqual(clock.now(), other.now())
        other.advance(hours=2)
        self.assertEqual(FRI_0900 + timedelta(hours=3), clock.now())
        self.assertEqual(60, clock.info()["speed"])

    def test_old_schema_upgrades(self):
        conn = sqlite3.connect(self.db)
        conn.executescript("""
            CREATE TABLE tickets (id INTEGER PRIMARY KEY, ticket_id TEXT NOT NULL UNIQUE, requester TEXT NOT NULL,
              question TEXT NOT NULL, question_key TEXT NOT NULL, retrieval_log TEXT NOT NULL DEFAULT '[]',
              category TEXT NOT NULL DEFAULT '未分类', source TEXT NOT NULL DEFAULT 'manual',
              status TEXT NOT NULL DEFAULT 'new', priority TEXT NOT NULL DEFAULT 'normal', assignee TEXT,
              remind_count INTEGER NOT NULL DEFAULT 0, last_reminded_at TEXT,
              escalation_level INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
              first_response_at TEXT, resolved_at TEXT, closed_at TEXT, escalated_at TEXT);
            CREATE TABLE audit_log (id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, actor TEXT NOT NULL,
              action TEXT NOT NULL, ticket_id TEXT, outcome TEXT NOT NULL, params TEXT NOT NULL DEFAULT '{}',
              detail TEXT);
            INSERT INTO tickets (id, ticket_id, requester, question, question_key, created_at, updated_at)
              VALUES (1, 'TK-000001', 'u1', 'q', 'q', 'x', 'x');
            PRAGMA user_version = 3;
        """)
        conn.close()
        conn = connect(self.db)
        try:
            self.assertEqual(SCHEMA_VERSION, conn.execute("PRAGMA user_version").fetchone()[0])
            cols = {r[1] for r in conn.execute("PRAGMA table_info(tickets)")}
            self.assertLessEqual({"refusal_reason", "top_score", "trace_id", "human_takeover"}, cols)
            self.assertEqual(0, conn.execute("SELECT human_takeover FROM tickets").fetchone()[0])
            self.assertIn("trace_id", {r[1] for r in conn.execute("PRAGMA table_info(audit_log)")})
        finally:
            conn.close()


class WebDemoTest(DeskTestCase):
    """演示台：一键重置后按三幕走一遍，再重置再走一遍，两遍输出逐字相同。"""

    min_score = "0.98"  # 测试索引只有两篇假文档，库外问题全部走拒答

    def setUp(self) -> None:
        super().setUp()
        self.real = ManualClock(datetime(2026, 12, 11, 0, 0, tzinfo=timezone.utc))  # 固定的「真实时间」
        self.dclock = DemoClock(self.db, speed=1, real=self.real)
        self.app = create_app(self.db, qa_fn=self.qa, clock=self.dclock, settings=self.settings,
                              background_sweep=False)

    def call(self, method: str, path: str, payload=None) -> httpx.Response:
        async def go():
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://demo.local") as c:
                if method == "POST":  # 浏览器端 postJSON 的同款请求：总带 JSON 体
                    return await c.request(method, path, json={} if payload is None else payload)
                return await c.request(method, path, json=payload)

        return asyncio.run(go())

    def test_write_endpoints_require_json(self):
        async def go():
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://demo.local") as c:
                return [await c.post(p, content=b"x=1", headers={"Content-Type": "application/x-www-form-urlencoded"})
                        for p in ("/api/demo/reset", "/api/demo/sweep", "/api/tickets/TK-000001/takeover")]

        self.assertEqual([415, 415, 415], [r.status_code for r in asyncio.run(go())], "跨站表单不能触发写接口")

    def three_acts(self) -> list:
        out = []
        reset = self.call("POST", "/api/demo/reset").json()
        out.append(reset)
        q = "会议室投影仪的灯泡是什么型号？"
        # 第二幕：拒答自动建单 → 追问不重复建单 → 转人工落到原单
        out.append(self.call("POST", "/api/ask", {"question": q, "requester": "罗放"}).json())
        out.append(self.call("POST", "/api/ask", {"question": q, "requester": "罗放"}).json())
        out.append(self.call("POST", "/api/ask", {"question": "这个很急要报障，转人工", "requester": "罗放"}).json())
        # 第三幕：查单播报 → 拨快 → 自动催办 → 手动催办被节流 → 再拨快 → 升级
        out.append(self.call("POST", "/api/ask", {"question": "我刚才那个单子怎么样了", "requester": "罗放"}).json())
        out.append(self.call("POST", "/api/demo/advance", {"working_hours": 5}).json())
        out.append(self.call("POST", "/api/ask", {"question": "帮我催一下", "requester": "罗放"}).json())
        out.append(self.call("POST", "/api/demo/advance", {"working_hours": 2}).json())
        out.append(self.call("POST", "/api/demo/advance", {"working_hours": 2}).json())
        out.append(self.call("POST", "/api/demo/advance", {"working_hours": 2}).json())
        out.append(self.call("GET", "/api/tickets/TK-000008").json())
        out.append(self.call("GET", "/api/notifications").json())
        out.append(self.call("GET", "/api/trace/TR-000001").json())
        return out

    def test_reset_then_replay_three_acts_twice(self):
        first = self.three_acts()
        self.assertEqual(7, first[0]["tickets"])
        self.assertEqual("2026-12-11 09:00", first[0]["clock"]["now_local"])
        created = first[1]
        self.assertEqual(("created", "TK-000008"), (created["ticket"]["action"], created["ticket"]["ticket_id"]))
        self.assertEqual(("follow_up", "TK-000008"), (first[2]["ticket"]["action"], first[2]["ticket"]["ticket_id"]))
        self.assertEqual(("transfer", "TK-000008"), (first[3]["intent"], first[3]["ticket"]["ticket_id"]))
        self.assertIn("当前状态：新建", first[4]["speech"])
        swept = [(a["ticket_id"], a["action"]) for a in first[5]["sweep"]["actions"]]
        self.assertIn(("TK-000008", "remind"), swept, "过首次响应时限自动催办")
        self.assertEqual("REMIND_THROTTLED", first[6]["error_code"], "间隔内手动催办被拒")
        self.assertIn("还需等待", first[6]["reply"])
        final = first[10]["ticket"]
        self.assertEqual(("escalated", "high", 3), (final["status"], final["priority"], final["remind_count"]))
        self.assertEqual("escalate", first[11]["notifications"][0]["kind"])
        steps = [s["step"] for s in first[12]["steps"]]
        for step in ("request", "retrieval", "qa_result", "ticket_create", "remind", "escalate", "broadcast"):
            self.assertIn(step, steps)

        second = self.three_acts()
        self.assertEqual(strip_latency(first[1:]), strip_latency(second[1:]),
                         "重置后重演，三幕输出逐字相同（只去掉真实耗时 latency_ms）")
        self.assertEqual({k: v for k, v in first[0].items() if k != "cleared_tickets"},
                         {k: v for k, v in second[0].items() if k != "cleared_tickets"})

    def test_takeover_endpoint_and_old_paths_stay_read_only(self):
        self.call("POST", "/api/demo/reset")
        r = self.call("POST", "/api/ask", {"question": "会议室投影仪的灯泡是什么型号？", "requester": "罗放"}).json()
        tid = r["ticket"]["ticket_id"]
        t = self.call("POST", f"/api/tickets/{tid}/takeover", {"operator": "苏晴"})
        self.assertEqual(200, t.status_code)
        self.assertTrue(t.json()["human_takeover"])
        again = self.call("POST", f"/api/tickets/{tid}/takeover", {"operator": "苏晴"})
        self.assertEqual(400, again.status_code)
        follow = self.call("POST", "/api/ask", {"question": "会议室投影仪的灯泡是什么型号", "requester": "罗放"}).json()
        self.assertTrue(follow["handled_by_human"])
        self.assertEqual(409, self.call("POST", f"/api/tickets/{tid}/close", {}).status_code)
        self.assertEqual(200, self.call("POST", f"/api/tickets/{tid}/transition",
                                        {"to_status": "resolved", "note": "已答复型号"}).status_code)
        self.assertEqual(200, self.call("POST", f"/api/tickets/{tid}/close", {}).status_code)
        for method in ("POST", "PUT", "PATCH", "DELETE"):
            self.assertEqual(405, self.call(method, "/api/tickets").status_code)
            self.assertEqual(405, self.call(method, f"/api/tickets/{tid}").status_code)
        q = self.call("GET", f"/api/query?ticket_id={tid}").json()
        self.assertIn("当前状态：已关闭", q["speech"])
        self.assertEqual(400, self.call("POST", "/api/demo/advance", {"hours": -1}).status_code)
        self.assertEqual(400, self.call("POST", "/api/demo/advance", {"hours": 1, "working_hours": 1}).status_code)

    def test_db_path_reaches_ask(self):
        """二期记账第 9 条：create_app(db_path=...) 的库路径透传到 /api/ask 的问答。"""
        seen = []

        def spy(question, requester, *, settings, trace=None):
            seen.append(settings.db_path)
            return self.qa(question, requester, settings=settings, trace=trace)

        app = create_app(self.db, qa_fn=spy, clock=self.dclock, background_sweep=False)
        self.app = app
        self.call("POST", "/api/ask", {"question": "年假按工龄计算"})
        self.assertEqual([Path(self.db)], seen)
        # 不注入问答：用真实 qa_agent，空库路径应报 INDEX_NOT_BUILT（而不是去读默认库）
        empty = Path(self.tmp.name) / "empty.db"
        self.app = create_app(empty, background_sweep=False)
        r = self.call("POST", "/api/ask", {"question": "年假按工龄计算"})
        self.assertEqual((503, "INDEX_NOT_BUILT"), (r.status_code, r.json()["error_code"]))

    def test_pages_carry_fiction_notice_and_console(self):
        board = self.call("GET", "/board").text
        js = self.call("GET", "/static/board.js").text
        for marker in ("数据均为虚构，仅做演示用途", "演示控制台", "播报"):
            self.assertIn(marker, board)
        for api in ("/api/demo/reset", "/api/demo/advance", "/takeover", "/api/trace/"):
            self.assertIn(api, js)


if __name__ == "__main__":
    unittest.main()
