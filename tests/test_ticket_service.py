"""工单服务测试：建单、流转、拒绝、去重、审计、库层唯一约束、配置加载。"""

import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from kbta.clock import ManualClock
from kbta.config import ConfigError, load_settings
from kbta.data.db import connect
from kbta.tickets.errors import (
    DuplicateOpenTicket,
    IllegalTransition,
    InvalidArgument,
    TicketClosed,
    TicketNotFound,
)
from kbta.tickets.normalize import question_key
from kbta.tickets.service import TicketService


class TicketServiceTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db = Path(self._tmp.name) / "t.db"
        self.clock = ManualClock()
        self.svc = TicketService(self.db, self.clock)

    def tearDown(self):
        self._tmp.cleanup()

    def audit(self):
        conn = sqlite3.connect(self.db)
        try:
            return conn.execute("SELECT action, outcome, ticket_id, detail FROM audit_log ORDER BY id").fetchall()
        finally:
            conn.close()

    def test_create_and_full_flow_with_timestamps(self):
        tid = self.svc.create_ticket("u1", "VPN 连不上？", source="user_request")["ticket_id"]
        self.assertEqual(tid, "TK-000001")
        self.clock.advance(minutes=5)
        self.svc.update_ticket(tid, "in_progress", assignee="h1", actor="h1")
        first = self.svc.get_ticket(tid)["ticket"]["first_response_at"]
        self.clock.advance(minutes=5)
        self.svc.update_ticket(tid, "pending_info", actor="h1")
        self.svc.update_ticket(tid, "in_progress", actor="h1")
        self.svc.update_ticket(tid, "resolved", actor="h1")
        self.svc.update_ticket(tid, "closed", actor="h1")
        t = self.svc.get_ticket(tid)["ticket"]
        self.assertEqual(t["status"], "closed")
        self.assertEqual(t["first_response_at"], first, "再次进入处理中不覆盖首次响应时间")
        self.assertEqual(t["first_response_at"], "2026-01-01T00:05:00.000+00:00")
        self.assertIsNotNone(t["closed_at"])

    def test_illegal_transition_rolls_back_and_is_audited(self):
        tid = self.svc.create_ticket("u1", "q1")["ticket_id"]
        with self.assertRaises(IllegalTransition) as ctx:
            self.svc.update_ticket(tid, "closed", note="想直接关")
        self.assertIn("只能流转到", ctx.exception.message)
        detail = self.svc.get_ticket(tid)
        self.assertEqual(detail["ticket"]["status"], "new")
        self.assertEqual(len(detail["timeline"]), 1, "被拒绝的流转不进时间线")
        last = self.audit()[-1]
        self.assertEqual((last[0], last[1], last[2]), ("ticket_update", "rejected", tid))

    def test_closed_rejects_note(self):
        tid = self.svc.create_ticket("u1", "q1")["ticket_id"]
        for s in ("in_progress", "resolved", "closed"):
            self.svc.update_ticket(tid, s)
        with self.assertRaises(TicketClosed):
            self.svc.update_ticket(tid, note="x")

    def test_invalid_arguments(self):
        with self.assertRaises(InvalidArgument):
            self.svc.create_ticket("", "q")
        with self.assertRaises(InvalidArgument):
            self.svc.create_ticket("u1", "？？ ！")
        with self.assertRaises(InvalidArgument):
            self.svc.create_ticket("u1", "q", source="email")
        with self.assertRaises(InvalidArgument):
            self.svc.create_ticket("u1", "q", retrieval_log=["not-a-dict"])
        tid = self.svc.create_ticket("u1", "q")["ticket_id"]
        with self.assertRaises(InvalidArgument):
            self.svc.update_ticket(tid)
        with self.assertRaises(InvalidArgument):
            self.svc.list_tickets(status="done")
        with self.assertRaises(TicketNotFound):
            self.svc.get_ticket("TK-404404")
        rejected = [r for r in self.audit() if r[1] == "rejected"]
        self.assertEqual(len(rejected), 5, "写操作的参数错误也记审计")

    def test_dedup_query_and_constraint(self):
        tid = self.svc.create_ticket("u1", "打印机 卡纸怎么办？")["ticket_id"]
        self.assertEqual(self.svc.find_open_ticket("u1", "打印机卡纸怎么办")["ticket_id"], tid)
        self.assertIsNone(self.svc.find_open_ticket("u2", "打印机卡纸怎么办"))
        with self.assertRaises(DuplicateOpenTicket) as ctx:
            self.svc.create_ticket("u1", "打印机卡纸怎么办?")
        self.assertEqual(ctx.exception.extra["existing_ticket_id"], tid)
        # 升级后的单仍算未关闭
        self.svc.update_ticket(tid, "escalated")
        with self.assertRaises(DuplicateOpenTicket):
            self.svc.create_ticket("u1", "打印机卡纸怎么办")
        for s in ("resolved", "closed"):
            self.svc.update_ticket(tid, s)
        self.assertIsNone(self.svc.find_open_ticket("u1", "打印机卡纸怎么办"))
        self.assertTrue(self.svc.create_ticket("u1", "打印机卡纸怎么办")["ok"])

    def test_partial_unique_index_blocks_direct_insert(self):
        self.svc.create_ticket("u1", "q1")
        conn = connect(self.db)
        try:
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO tickets (id, ticket_id, requester, question, question_key,"
                    " status, created_at, updated_at) VALUES (99, 'TK-000099', 'u1', 'Q1', ?, 'new', 'x', 'x')",
                    (question_key("q1"),),
                )
            # 已关闭的同键单不受约束
            conn.execute(
                "INSERT INTO tickets (id, ticket_id, requester, question, question_key,"
                " status, created_at, updated_at) VALUES (98, 'TK-000098', 'u1', 'Q1', ?, 'closed', 'x', 'x')",
                (question_key("q1"),),
            )
        finally:
            conn.close()

    def test_duplicate_rejection_audit_points_to_existing(self):
        tid = self.svc.create_ticket("u1", "q1")["ticket_id"]
        with self.assertRaises(DuplicateOpenTicket):
            self.svc.create_ticket("u1", "q1")
        last = self.audit()[-1]
        self.assertEqual((last[0], last[1], last[2]), ("ticket_create", "rejected", tid))

    def test_integrity_error_becomes_duplicate(self):
        """应用层预查漏判时（模拟并发），库层唯一索引兜底并转成重复建单错误。"""
        tid = self.svc.create_ticket("u1", "q1")["ticket_id"]
        real = TicketService._find_open_row
        calls = {"n": 0}

        def flaky(conn, requester, key):
            calls["n"] += 1
            return None if calls["n"] == 1 else real(conn, requester, key)

        with mock.patch.object(TicketService, "_find_open_row", staticmethod(flaky)):
            with self.assertRaises(DuplicateOpenTicket) as ctx:
                self.svc.create_ticket("u1", "q1")
        self.assertEqual(calls["n"], 2, "应先预查漏判、再在唯一索引冲突后复查")
        self.assertEqual(ctx.exception.extra["existing_ticket_id"], tid)
        self.assertEqual(self.svc.list_tickets()["count"], 1)

    def test_concurrent_create_yields_single_ticket(self):
        results: list[str] = []
        lock = threading.Lock()

        def worker():
            svc = TicketService(self.db, self.clock)
            try:
                svc.create_ticket("u1", "并发同一问题")
                outcome = "ok"
            except DuplicateOpenTicket:
                outcome = "dup"
            with lock:
                results.append(outcome)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(sorted(results), ["dup"] * 7 + ["ok"])
        self.assertEqual(self.svc.list_tickets()["count"], 1)

    def test_escalate_via_update_sets_escalation_fields(self):
        tid = self.svc.create_ticket("u1", "q1")["ticket_id"]
        self.svc.update_ticket(tid, "escalated", note="超时")
        detail = self.svc.get_ticket(tid)
        self.assertEqual(detail["ticket"]["escalation_level"], 1)
        self.assertIsNotNone(detail["ticket"]["escalated_at"])
        self.assertEqual(detail["timeline"][-1]["event_type"], "escalated")
        self.svc.update_ticket(tid, "in_progress")
        self.svc.update_ticket(tid, "escalated")
        self.assertEqual(self.svc.get_ticket(tid)["ticket"]["escalation_level"], 2)

    def test_blank_optional_params_are_ignored(self):
        tid = self.svc.create_ticket("u1", "q1", category="  ")["ticket_id"]
        self.assertEqual(self.svc.get_ticket(tid)["ticket"]["category"], "未分类")
        r = self.svc.update_ticket(tid, to_status="in_progress", note="", assignee="")
        self.assertEqual(r["changes"], ["status"])
        with self.assertRaises(InvalidArgument):
            self.svc.update_ticket(tid, to_status="", note=" ")

    def test_noop_update_does_not_touch_ticket(self):
        tid = self.svc.create_ticket("u1", "q1")["ticket_id"]
        self.svc.update_ticket(tid, assignee="h1")
        before = self.svc.get_ticket(tid)
        self.clock.advance(minutes=1)
        r = self.svc.update_ticket(tid, assignee="h1")
        self.assertEqual(r["changes"], [])
        after = self.svc.get_ticket(tid)
        self.assertEqual(before, after)
        self.assertEqual(self.audit()[-1][3], "更新 无变化")

    def test_audit_failure_keeps_business_error(self):
        tid = self.svc.create_ticket("u1", "q1")["ticket_id"]
        real = TicketService._audit

        def failing(svc, conn, **kw):
            if kw["outcome"] == "rejected":
                raise sqlite3.OperationalError("database is locked")
            return real(svc, conn, **kw)

        with mock.patch.object(TicketService, "_audit", failing), \
                self.assertLogs("kbta.tickets.service", level="ERROR"):
            with self.assertRaises(IllegalTransition):
                self.svc.update_ticket(tid, "closed")

    def test_closed_to_closed_reports_terminal(self):
        tid = self.svc.create_ticket("u1", "q1")["ticket_id"]
        for s in ("in_progress", "resolved", "closed"):
            self.svc.update_ticket(tid, s)
        with self.assertRaises(IllegalTransition) as ctx:
            self.svc.update_ticket(tid, "closed")
        self.assertIn("终态", ctx.exception.message)

    def test_list_filters(self):
        a = self.svc.create_ticket("u1", "a")["ticket_id"]
        b = self.svc.create_ticket("u2", "b")["ticket_id"]
        self.svc.update_ticket(b, "in_progress")
        self.assertEqual([t["ticket_id"] for t in self.svc.list_tickets()["tickets"]], [b, a])
        self.assertEqual([t["ticket_id"] for t in self.svc.list_tickets(status="处理中")["tickets"]], [b])
        self.assertEqual([t["ticket_id"] for t in self.svc.list_tickets(requester="u1")["tickets"]], [a])


class ConfigTest(unittest.TestCase):
    def test_defaults_and_overrides(self):
        s = load_settings(environ={}, env_file=None)
        self.assertEqual(s.mcp_transport, "stdio")
        self.assertEqual(s.mcp_port, 8765)
        self.assertTrue(s.db_path.is_absolute())
        s = load_settings(environ={"KBTA_WEB_PORT": "9001", "KBTA_LLM_API_KEY": "sk-fake"}, env_file=None)
        self.assertEqual(s.web_port, 9001)
        self.assertNotIn("sk-fake", repr(s), "凭据不进 repr")

    def test_dotenv_does_not_override_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("KBTA_WEB_PORT=7000\nKBTA_MCP_HOST='0.0.0.0'\n# 注释\n", encoding="utf-8")
            s = load_settings(environ={"KBTA_WEB_PORT": "9001"}, env_file=env_file)
            self.assertEqual(s.web_port, 9001)
            self.assertEqual(s.mcp_host, "0.0.0.0")

    def test_bad_values(self):
        with self.assertRaises(ConfigError):
            load_settings(environ={"KBTA_MCP_PORT": "abc"}, env_file=None)
        with self.assertRaises(ConfigError):
            load_settings(environ={"KBTA_MCP_TRANSPORT": "ws"}, env_file=None)
        with self.assertRaises(ConfigError):
            load_settings(environ={"KBTA_DEMO_CLOCK_SPEED": "nan"}, env_file=None)

    def test_dotenv_with_bom(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("KBTA_WEB_PORT=7000\n", encoding="utf-8-sig")
            self.assertEqual(load_settings(environ={}, env_file=env_file).web_port, 7000)


class QuestionKeyTest(unittest.TestCase):
    def test_same_question_variants(self):
        self.assertEqual(question_key("出差住宿报销标准是多少？"), question_key("出差住宿报销标准 是多少?"))
        self.assertEqual(question_key("ＶＰＮ连不上"), question_key("vpn 连不上。"))

    def test_meaningful_symbols_kept(self):
        self.assertNotEqual(question_key("报销上限是1.5万吗"), question_key("报销上限是15万吗"))
        self.assertNotEqual(question_key("C#怎么装"), question_key("C怎么装"))
        self.assertEqual(question_key("版本是 3.2."), "版本是3.2")


if __name__ == "__main__":
    unittest.main()
