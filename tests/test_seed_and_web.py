"""灌数据脚本与演示台只读页面测试：幂等、状态覆盖、人名口径、页面与接口可访问、无写路径、无外部资源。"""

import asyncio
import importlib.util
import re
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import httpx

from kbta.kb.doc_index import CORPUS_DIR, list_documents, scan_corpus
from kbta.tickets import TicketService
from kbta.web.app import STATIC_DIR, create_app

ROOT = Path(__file__).resolve().parents[1]
FICTION_NOTICE = "数据均为虚构，仅做演示用途"

# 设定集（FICTIONAL-COMPANY.md）里的人名；示例工单里的提问人、处理人、操作人只许从这里取
ALLOWED_PEOPLE = {
    "沈亦舟", "陈默", "周屿", "林晚", "苏晴", "顾行之", "白露",
    "何嘉", "唐棠", "罗放", "方亦圆",
}


def load_seed_module():
    spec = importlib.util.spec_from_file_location("seed_demo", ROOT / "scripts" / "seed_demo.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["seed_demo"] = module  # dataclass 解析注解时要在 sys.modules 里找到本模块
    spec.loader.exec_module(module)
    return module


def snapshot(db: Path) -> dict:
    conn = sqlite3.connect(db)
    try:
        return {
            table: conn.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall()
            for table in ("tickets", "ticket_events", "audit_log", "kb_documents")
        }
    finally:
        conn.close()


class SeedTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db = Path(self._tmp.name) / "demo.db"
        self.seed = load_seed_module()

    def tearDown(self):
        self._tmp.cleanup()

    def run_seed(self, **kwargs):
        return self.seed.seed(self.db, CORPUS_DIR, self.seed.DEFAULT_START_DATE, **kwargs)

    def test_seed_is_idempotent(self):
        self.run_seed()
        first = snapshot(self.db)
        self.run_seed()
        self.assertEqual(first, snapshot(self.db))

    def test_documents_registered(self):
        self.run_seed()
        docs = list_documents(self.db)
        self.assertEqual(12, len(docs))
        self.assertEqual([f"doc-{i:02d}" for i in range(1, 13)], [d["doc_id"] for d in docs])
        for doc in docs:
            self.assertTrue((ROOT / doc["path"]).is_file(), doc["path"])
            self.assertTrue(doc["title"] and doc["doc_no"] and doc["issuer"])

    def test_ticket_states_cover_required(self):
        self.run_seed()
        tickets = TicketService(self.db).list_tickets(limit=200)["tickets"]
        self.assertTrue(6 <= len(tickets) <= 8)
        self.assertEqual(
            {"new", "in_progress", "pending_info", "resolved", "closed", "escalated"},
            {t["status"] for t in tickets},
        )

    def test_only_setting_book_names(self):
        self.run_seed()
        service = TicketService(self.db)
        people = set()
        for t in service.list_tickets(limit=200)["tickets"]:
            people.add(t["requester"])
            if t["assignee"]:
                people.add(t["assignee"])
            for event in service.get_ticket(t["ticket_id"])["timeline"]:
                people.add(event["actor"])
        self.assertLessEqual(people, ALLOWED_PEOPLE)

    def test_timelines_are_chronological_and_not_in_future(self):
        summary = self.run_seed()
        self.assertLess(summary["last_event_at"], datetime.now(timezone.utc))
        service = TicketService(self.db)
        for t in service.list_tickets(limit=200)["tickets"]:
            stamps = [e["created_at"] for e in service.get_ticket(t["ticket_id"])["timeline"]]
            self.assertEqual(sorted(stamps), stamps, t["ticket_id"])

    def test_retrieval_snippets_come_from_corpus(self):
        self.run_seed()
        service = TicketService(self.db)
        texts = {r["doc_id"]: (ROOT / r["path"]).read_text(encoding="utf-8-sig")
                 for r in scan_corpus(CORPUS_DIR)}
        for t in service.list_tickets(limit=200)["tickets"]:
            log = service.get_ticket(t["ticket_id"])["ticket"]["retrieval_log"]
            self.assertTrue(log, t["ticket_id"])
            for item in log:
                self.assertIn(item["snippet"], texts[item["doc_id"]], t["ticket_id"])

    def test_refuses_to_clear_foreign_tickets_without_force(self):
        self.run_seed()
        TicketService(self.db).create_ticket("唐棠", "一张手工建的、不属于示例集的工单")
        with self.assertRaises(SystemExit):
            self.run_seed()
        self.assertEqual(8, len(TicketService(self.db).list_tickets(limit=200)["tickets"]))
        self.run_seed(force=True)
        self.assertEqual(7, len(TicketService(self.db).list_tickets(limit=200)["tickets"]))


class WebTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.db = Path(cls._tmp.name) / "demo.db"
        seed = load_seed_module()
        seed.seed(cls.db, CORPUS_DIR, seed.DEFAULT_START_DATE)
        cls.app = create_app(cls.db)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def request(self, method: str, path: str) -> httpx.Response:
        async def go():
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://demo.local") as client:
                return await client.request(method, path)

        return asyncio.run(go())

    def test_pages_and_health(self):
        for path in ("/", "/board"):
            resp = self.request("GET", path)
            self.assertEqual(200, resp.status_code, path)
            self.assertIn(FICTION_NOTICE, resp.text, path)
            self.assertIn("演示台", resp.text, path)
        health = self.request("GET", "/healthz")
        self.assertEqual(200, health.status_code)
        self.assertTrue(health.json()["ok"])

    def test_qa_page_structure(self):
        text = self.request("GET", "/").text
        for marker in ("提问输入框", "回答区", "拒答提示区"):
            self.assertIn(marker, text)

    def test_ticket_list_and_detail(self):
        listing = self.request("GET", "/api/tickets").json()
        self.assertEqual(7, listing["count"])
        detail = self.request("GET", "/api/tickets/TK-000002").json()
        self.assertTrue(detail["ok"])
        self.assertEqual("closed", detail["ticket"]["status"])
        self.assertGreaterEqual(len(detail["timeline"]), 8)
        filtered = self.request("GET", "/api/tickets?status=escalated").json()
        self.assertEqual(["TK-000006"], [t["ticket_id"] for t in filtered["tickets"]])

    def test_error_statuses(self):
        self.assertEqual(404, self.request("GET", "/api/tickets/TK-999999").status_code)
        self.assertEqual(400, self.request("GET", "/api/tickets?status=bogus").status_code)

    def test_docs_api(self):
        data = self.request("GET", "/api/docs").json()
        self.assertEqual(12, data["count"])

    def test_no_write_paths(self):
        for method in ("POST", "PUT", "PATCH", "DELETE"):
            for path in ("/", "/board", "/api/tickets", "/api/tickets/TK-000001", "/api/docs"):
                self.assertEqual(405, self.request(method, path).status_code, f"{method} {path}")

    def test_static_assets_served_and_offline(self):
        for name in ("style.css", "board.js", "qa.js"):
            self.assertEqual(200, self.request("GET", f"/static/{name}").status_code, name)
        external = re.compile(r"""(?:src|href)\s*=\s*["']\s*(?:https?:)?//|url\(\s*["']?(?:https?:)?//""")
        for path in sorted(STATIC_DIR.iterdir()):
            content = path.read_text(encoding="utf-8")
            self.assertIsNone(external.search(content), f"{path.name} 引用了外部资源")


if __name__ == "__main__":
    unittest.main()
