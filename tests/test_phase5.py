"""五期（评测与收口）测试：评测题集与计分、三处数字同源、成绩单面板、记账第 12–16 条的修复。

全部不联网：问答走桩模型与假向量端点，评测数据用 tests/eval_fixtures.py 拼的假结果。
"""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import tempfile
import unittest
from pathlib import Path

import httpx

from kbta.agent import classifier
from kbta.agent.desk import route_intent
from kbta.config import PROJECT_ROOT
from kbta.evaluation import report, scoring
from kbta.evaluation.dataset import DatasetError, load_dataset, parse_dataset
from kbta.tickets.normalize import question_key
from kbta.web.app import STATIC_DIR, create_app

from eval_fixtures import fake_data
from test_phase34 import DeskTestCase


def _post(app, path, **kwargs) -> httpx.Response:
    async def go():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://demo.local") as c:
            return await c.post(path, **kwargs)

    return asyncio.run(go())


def _get(app, path) -> httpx.Response:
    async def go():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://demo.local") as c:
            return await c.get(path)

    return asyncio.run(go())


# ---------------------------------------------------------------------------
# 评测题集
# ---------------------------------------------------------------------------

def _demo_questions() -> list[str]:
    """演示剧情、冒烟自检、示例工单、检索探针里用到的问题（评测题不许与之重合，防背题）。"""
    qs = re.findall(r'data-q="([^"]+)"', (STATIC_DIR / "index.html").read_text(encoding="utf-8"))
    for name in ("smoke_test.py", "smoke_phase34.py", "seed_demo.py", "probe_search.py"):
        text = (PROJECT_ROOT / "scripts" / name).read_text(encoding="utf-8")
        qs += re.findall(r'question="([^"]+)"', text)
        qs += re.findall(r'^Q_[A-Z]+ = "([^"]+)"', text, re.MULTILINE)
        qs += re.findall(r'^(?:QUESTION|OTHER_QUESTION) = "([^"]+)"', text, re.MULTILINE)
        qs += re.findall(r'^\s+\("([^"]+)", "doc-\d{2}"\),', text, re.MULTILINE)
    return qs


class DatasetTest(unittest.TestCase):
    def setUp(self) -> None:
        self.ds = load_dataset()

    def test_scale_matches_taskbook(self):
        ans, oob = self.ds.of_type("answerable"), self.ds.of_type("out_of_kb")
        self.assertEqual((60, 20), (len(ans), len(oob)))
        per_doc: dict[str, int] = {}
        for it in ans:
            per_doc[it.expected_docs[0]] = per_doc.get(it.expected_docs[0], 0) + 1
        self.assertEqual({f"doc-{n:02d}": 5 for n in range(1, 13)}, per_doc, "12 篇文档每篇 5 道")
        self.assertGreaterEqual(sum(it.control for it in ans), 10, "要有不该转单对照题")
        self.assertIn("虚构", self.ds.fiction_note)

    def test_expected_docs_exist(self):
        docs = {f"doc-{int(p.name[:2]):02d}" for p in (PROJECT_ROOT / "corpus").glob("*.md")}
        for it in self.ds.items:
            self.assertLessEqual(set(it.expected_docs), docs, it.id)

    def test_no_overlap_with_demo_questions(self):
        demo = {question_key(q) for q in _demo_questions()}
        self.assertGreater(len(demo), 10, "应找到演示与自检用的问题")
        clash = [it.id for it in self.ds.items if question_key(it.question) in demo]
        self.assertEqual([], clash)

    def test_eval_questions_route_to_qa_in_chat_window(self):
        """评测题（含「工单催办有什么规则」「什么情况下转人工」）在问答窗口都应走知识库问答。"""
        self.assertEqual([], [it.id for it in self.ds.items if route_intent(it.question)[0] != "qa"])

    def test_parse_rejects_bad_items(self):
        base = {"name": "n", "version": "1", "created": "d", "method": "m", "fiction_note": "f"}
        bad = [
            [{"id": "X", "type": "answerable", "question": "q", "expected_docs": ["doc-01"], "key_points": []}],
            [{"id": "X", "type": "out_of_kb", "question": "q", "expected_docs": ["doc-01"]}],
            [{"id": "X", "type": "answerable", "question": "q", "expected_docs": ["doc-1"],
              "key_points": [{"point": "p", "any": ["a"]}]}],
            [{"id": "X", "type": "out_of_kb", "question": "q"}, {"id": "X", "type": "out_of_kb", "question": "q"}],
            [{"id": "X", "type": "answerable", "question": "q", "expected_docs": ["doc-01"],
              "key_points": [{"point": "p", "any": []}]}],
        ]
        for items in bad:
            with self.assertRaises(DatasetError, msg=items):
                parse_dataset({**base, "items": items})


# ---------------------------------------------------------------------------
# 计分
# ---------------------------------------------------------------------------

class ScoringTest(unittest.TestCase):
    def setUp(self) -> None:
        self.ds = load_dataset()
        self.item = next(i for i in self.ds.items if i.id == "B02")   # 餐补 100 元 / 不满 24 小时 50 元
        self.oob = next(i for i in self.ds.items if i.type == "out_of_kb")

    def score(self, item, result, **kw):
        args = {"served_model": "deepseek-flash", "llm_calls": 1, "latency_s": 1.0, "ticket_create_s": None,
                "chunk_text": {"doc-02#05": "原文"}, "intent": "qa"}
        args.update(kw)
        return scoring.score_item(item, result, **args)

    def test_rule_hits_normalize_width_case_space(self):
        self.assertEqual([True, True], scoring.rule_hits(self.item, "每天１００元 [1]，不满24小时按 50 元计[2]"))
        self.assertEqual([True, False], scoring.rule_hits(self.item, "每天 100 元"))

    def test_parse_judge(self):
        self.assertEqual(([True, False], ["a", ""]), scoring.parse_judge('前缀 {"hits": [true, false], "notes": ["a"]}', 2))
        for bad in ("没有 JSON", '{"hits": [true]}', '{"hits": ["yes", false]}'):
            with self.assertRaises(ValueError):
                scoring.parse_judge(bad, 2)

    def test_answered_correct_needs_all_points_and_no_ticket(self):
        res = {"ok": True, "answered": True, "answer": "每天 100 元，不满 24 小时按 50 元计 [1]",
               "citations": [{"ref": 1, "doc_id": "doc-02", "chunk_id": "doc-02#05", "snippet": "原文"}],
               "retrieval_log": [{"chunk_id": "doc-02#05", "doc_id": "doc-02", "score": 0.7, "used": True}],
               "usage": {"input_tokens": 1000, "output_tokens": 100}, "ticket": None}
        r = self.score(self.item, res, judge=([True, True], ["", ""]))
        self.assertTrue(r["correct"] and r["routing_ok"] and r["retrieval_top1_hit"] and r["citation_hit"])
        self.assertTrue(r["citations_verbatim"])
        self.assertAlmostEqual(1000 / 1e6 * 2 + 100 / 1e6 * 8, r["cost_cny"])
        r = self.score(self.item, res, judge=([True, False], ["", "漏了"]))
        self.assertFalse(r["correct"])
        self.assertEqual(1, r["points_hit"])
        r = self.score(self.item, res, judge=None, judge_error="裁判输出解析失败")
        self.assertFalse(r["correct"], "裁判没判出结果不能算答对")

    def test_misrefusal_scores_zero_and_counts_as_wrong_ticket(self):
        res = {"ok": True, "answered": False, "answer": "知识库中没有找到相关内容",
               "refusal_reason": "最高相似度 0.5 低于阈值 0.55", "citations": [],
               "retrieval_log": [{"chunk_id": "doc-02#05", "doc_id": "doc-02", "score": 0.5, "used": False}],
               "usage": {}, "ticket": {"action": "created", "ticket_id": "TK-000001", "source": "refusal"}}
        r = self.score(self.item, res, llm_calls=0)
        self.assertEqual((False, False, 0, "阈值闸"), (r["correct"], r["routing_ok"], r["points_hit"], r["gate"]))
        self.assertTrue(r["retrieval_hit"], "检索命中与是否作答分开算")

    def test_out_of_kb_needs_refusal_and_created_ticket(self):
        refused = {"ok": True, "answered": False, "refusal_reason": "检索到的片段不足以回答该问题（模型判定无答案）",
                   "retrieval_log": [], "usage": {}, "citations": [],
                   "ticket": {"action": "created", "ticket_id": "TK-000002", "source": "refusal"}}
        r = self.score(self.oob, refused)
        self.assertEqual((True, "模型闸"), (r["routing_ok"], r["gate"]))
        r = self.score(self.oob, {**refused, "ticket": {"action": "follow_up", "ticket_id": "TK-000001",
                                                        "source": "refusal"}})
        self.assertFalse(r["routing_ok"], "挂到旧单不算本题建单")
        r = self.score(self.oob, {**refused, "answered": True, "answer": "瞎编 [1]", "ticket": None})
        self.assertFalse(r["routing_ok"])
        r = self.score(self.oob, {"ok": False, "error_code": "EMBED_UNAVAILABLE", "message": "x"}, llm_calls=0)
        self.assertEqual((False, False), (r["ok"], r["routing_ok"]))

    def test_unknown_model_price_is_an_error(self):
        with self.assertRaises(KeyError):
            scoring.cost_cny("some-model", 1, 1)
        res = {"ok": True, "answered": True, "answer": "每天 100 元 [1]", "citations": [], "retrieval_log": [],
               "usage": {"input_tokens": 10, "output_tokens": 1}, "ticket": None}
        r = self.score(self.item, res, served_model="some-model", judge=([True, True], ["", ""]))
        self.assertIsNone(r["cost_cny"], "逐题记录不因缺单价中断，记 None")
        self.assertEqual(1, scoring.summarize([r])["cost"]["price_missing"])

    def test_runner_refuses_to_wipe_non_eval_db(self):
        from kbta.config import load_settings
        from kbta.evaluation.runner import PreflightError, prepare_db

        settings = load_settings(environ={}, env_file=None)
        with tempfile.TemporaryDirectory() as tmp:
            for path in (Path(settings.db_path), Path(tmp) / "kbta.db"):
                with self.assertRaises(PreflightError, msg=str(path)):
                    prepare_db(settings, path, print)

    def test_summary_counts(self):
        s = fake_data()["summary"]
        self.assertEqual((59, 60), (s["answer"]["correct"], s["answer"]["total"]))
        self.assertEqual((19, 20, 1), (s["refusal"]["correct"], s["refusal"]["total"], s["refusal"]["answered_wrongly"]))
        self.assertEqual((79, 80), (s["routing"]["correct"], s["routing"]["total"]))
        self.assertEqual(0, s["cost"]["ticket_llm_calls"])
        self.assertEqual(19, s["latency"]["ticket_n"])


# ---------------------------------------------------------------------------
# 三处数字同源：评测报告 / README 数字表 / 成绩单面板
# ---------------------------------------------------------------------------

class SameSourceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.data = fake_data()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_report_readme_and_panel_share_headline_text(self):
        paths = report.write_reports(self.data, self.dir)
        md = paths["md"].read_text(encoding="utf-8")
        self.assertTrue(paths["history_md"].is_file() and paths["history_json"].is_file())
        readme = self.dir / "README.md"
        readme.write_text(f"头\n{report.README_BEGIN}\n旧\n{report.README_END}\n尾\n", encoding="utf-8")
        self.assertTrue(report.update_readme(self.data, readme))
        block = report.readme_block(readme)
        self.assertEqual(report.render_readme_block(self.data), block)
        self.assertTrue(readme.read_text(encoding="utf-8").startswith("头\n") and "尾" in readme.read_text(encoding="utf-8"))
        panel = _get(create_app(background_sweep=False, results_dir=self.dir), "/api/scorecard").json()
        self.assertEqual(self.data["headline"], panel["headline"])
        for h in self.data["headline"]:
            row = f"| {h['label']} | **{h['value']}** | {h['sample']} |"
            self.assertIn(row, md)
            self.assertIn(row, block)
        self.assertIn("数据均为虚构", md)
        self.assertIn("数据均为虚构", block)

    def test_readme_without_markers_is_left_alone(self):
        readme = self.dir / "README.md"
        readme.write_text("没有标记\n", encoding="utf-8")
        self.assertFalse(report.update_readme(self.data, readme))
        self.assertEqual("没有标记\n", readme.read_text(encoding="utf-8"))

    def test_panel_says_not_run_when_no_results(self):
        r = _get(create_app(background_sweep=False, results_dir=self.dir), "/api/scorecard")
        self.assertEqual((404, "EVAL_NOT_RUN"), (r.status_code, r.json()["error_code"]))

    def test_repo_artifacts_are_in_sync(self):
        """仓库里实跑落的 results/eval-report.json 与 README 数字表、eval-report.md 逐字一致。"""
        data = report.load_report()
        if data is None:
            self.assertIn("评测尚未运行", report.readme_block() or "", "没有实跑结果时 README 不许出现数字")
            return
        self.assertEqual(report.render_readme_block(data), report.readme_block())
        md = (report.RESULTS_DIR / report.REPORT_MD).read_text(encoding="utf-8")
        self.assertEqual(report.render_markdown(data) + "\n", md)


class ScorecardPageTest(unittest.TestCase):
    def test_page_has_fiction_banner_and_reads_same_json(self):
        app = create_app(background_sweep=False)
        html = _get(app, "/scorecard").text
        self.assertIn("数据均为虚构，仅做演示用途", html)
        self.assertIn("/static/scorecard.js", html)
        js = (STATIC_DIR / "scorecard.js").read_text(encoding="utf-8")
        self.assertIn('fetch("/api/scorecard"', js)
        self.assertNotIn("toFixed(1)", js, "面板不重新格式化主数字")
        for page in ("index.html", "board.html", "scorecard.html"):
            self.assertIn('href="/scorecard"', (STATIC_DIR / page).read_text(encoding="utf-8"), page)
        self.assertIn('fetch("/api/scorecard"', (STATIC_DIR / "qa.js").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 记账第 12 条：问答窗口意图路由与指代词
# ---------------------------------------------------------------------------

class IntentRouteTest(unittest.TestCase):
    def test_rule_questions_go_to_qa(self):
        for q in ("工单催办规则是什么？", "什么情况下应该转人工？", "一张工单最多能催办几次？",
                  "报障流程是怎样的？有哪些规定", "什么时候会自动催办"):
            self.assertEqual("qa", route_intent(q)[0], q)

    def test_real_intents_unchanged(self):
        cases = {"帮我催一下": "remind", "催一下TK-000001": "remind", "帮我催一下，怎么还没人处理": "remind",
                 "这个很急要报障，转人工": "transfer", "报障：财务共享盘 Z 盘整个打不开了": "transfer",
                 "我刚才那个单子怎么样了？": "status", "TK-000002 进度如何": "status",
                 "TK-000003": "status", "出差住宿报销标准是多少？": "qa"}
        for q, want in cases.items():
            self.assertEqual(want, route_intent(q)[0], q)
        self.assertEqual(("remind", "TK-000001"), route_intent("催一下tk-000001"))

    def test_rule_carve_out_does_not_swallow_requests(self):
        """制度问题放行只在同一分句内、且没有请求词时生效（审查发现的跨分句误放行）。"""
        cases = {"帮我催办一下，都多久了": "remind", "我的单子什么时候有人处理？帮我催办": "remind",
                 "转人工，我等了多久都没人理": "transfer", "报障，打印机是什么问题都不知道": "transfer",
                 "我要报障，打印机卡纸是什么情况": "transfer",
                 "请问工单催办规则是什么": "qa"}
        for q, want in cases.items():
            self.assertEqual(want, route_intent(q)[0], q)


class TransferDeicticTest(DeskTestCase):
    min_score = "0.98"  # 测试索引只有两篇假文档，库外问题全部走拒答

    def test_new_problem_with_deictic_word_creates_new_ticket(self):
        old = self.rt.desk.ask("会议室投影仪的灯泡是什么型号？", "罗放")["ticket"]["ticket_id"]
        r = self.rt.desk.handle_message("报障：刚才打印机卡纸了，请转人工", "罗放")
        self.assertEqual(("transfer", "created", "user_request"),
                         (r["intent"], r["ticket"]["action"], r["ticket"]["source"]))
        self.assertNotEqual(old, r["ticket"]["ticket_id"], "新问题不能挂到不相关的旧单")
        self.assertEqual("打印设备", r["ticket"]["category"])

    def test_pure_deictic_still_attaches_latest_open(self):
        old = self.rt.desk.ask("会议室投影仪的灯泡是什么型号？", "罗放")["ticket"]["ticket_id"]
        r = self.rt.desk.handle_message("这个很急要报障，转人工", "罗放")
        self.assertEqual(("follow_up", old), (r["ticket"]["action"], r["ticket"]["ticket_id"]))
        r = self.rt.desk.handle_message("那个问题请转人工", "罗放")
        self.assertEqual(("follow_up", old), (r["ticket"]["action"], r["ticket"]["ticket_id"]))

    def test_deictic_follow_up_attaches_to_related_open_ticket(self):
        rel = self.rt.desk.ask("报销系统上传发票一直转圈", "罗放")["ticket"]["ticket_id"]
        self.rt.desk.ask("会议室投影仪的灯泡是什么型号？", "罗放")  # 更新的一张，但与这次说的不相关
        r = self.rt.desk.handle_message("刚才问的报销那个问题还是不行，转人工", "罗放")
        self.assertEqual(("follow_up", rel), (r["ticket"]["action"], r["ticket"]["ticket_id"]))
        self.assertEqual(2, self.count(), "说的是旧问题，不新建单")

    def test_rule_question_answered_not_ticketed(self):
        r = self.rt.desk.handle_message("什么情况下应该转人工？", "新员工")
        self.assertEqual("qa", r["intent"])
        self.assertNotEqual("user_request", (r.get("ticket") or {}).get("source"), "制度问题不能被截成主动转人工")
        r = self.rt.desk.handle_message("工单催办规则是什么？", "新员工")
        self.assertEqual("qa", r["intent"])
        self.assertNotIn("无需催办", r["reply"])


# ---------------------------------------------------------------------------
# 记账第 13 条：/api/ask 只收 application/json
# ---------------------------------------------------------------------------

class AskJsonOnlyTest(unittest.TestCase):
    def test_non_json_content_type_rejected_before_handler(self):
        app = create_app(answer_fn=lambda q, r: self.fail("不应调用"), background_sweep=False)
        for headers in ({"Content-Type": "text/plain"}, {"Content-Type": "application/x-www-form-urlencoded"}, {}):
            r = _post(app, "/api/ask", content=b'{"question": "x"}', headers=headers)
            self.assertEqual((415, "UNSUPPORTED_MEDIA_TYPE"), (r.status_code, r.json()["error_code"]), headers)

    def test_json_still_accepted(self):
        app = create_app(answer_fn=lambda q, r: {"ok": True, "answered": True, "answer": "好 [1]"},
                         background_sweep=False)
        r = _post(app, "/api/ask", json={"question": "年假几天"})
        self.assertEqual(200, r.status_code)
        r = _post(app, "/api/ask", content=b'{"question": "x"}',
                  headers={"Content-Type": "application/json; charset=utf-8"})
        self.assertEqual(200, r.status_code, "带 charset 的 JSON 也收")


# ---------------------------------------------------------------------------
# 记账第 14 条：示例工单分类、ticket_update / ticket_close 进调用链、KBTA_LOG_DIR 说明
# ---------------------------------------------------------------------------

class SeedCategoryTest(unittest.TestCase):
    def test_seed_categories_come_from_classifier(self):
        import importlib.util
        import sys

        spec = importlib.util.spec_from_file_location("seed_demo_p5", PROJECT_ROOT / "scripts" / "seed_demo.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["seed_demo_p5"] = module
        spec.loader.exec_module(module)
        cats = {t.category for t in module.SEED_TICKETS}
        self.assertLessEqual(cats, set(classifier.CATEGORIES))
        self.assertEqual(7, len(cats))


class TraceUpdateCloseTest(DeskTestCase):
    min_score = "0.98"

    def steps(self, trace_id: str) -> list[str]:
        return [s["step"] for s in self.rt.recorder.replay(trace_id)["steps"]]

    def test_update_and_close_recorded_under_ticket_trace(self):
        r = self.rt.desk.ask("会议室投影仪的灯泡是什么型号？", "罗放")
        tid, trace_id = r["ticket"]["ticket_id"], r["trace_id"]
        self.rt.steward.update(tid, to_status="in_progress", assignee="苏晴", actor="苏晴")
        self.rt.steward.update(tid, to_status="resolved", note="已答复型号", actor="苏晴")
        self.rt.steward.close(tid, "罗放")
        self.assertEqual(["ticket_update", "ticket_update", "ticket_close"], self.steps(trace_id)[-3:])
        conn = sqlite3.connect(self.db)
        try:
            rows = conn.execute("SELECT action, trace_id FROM audit_log WHERE ticket_id = ? AND action IN"
                                " ('ticket_update', 'ticket_close') ORDER BY id", (tid,)).fetchall()
        finally:
            conn.close()
        self.assertEqual([("ticket_update", trace_id)] * 2 + [("ticket_close", trace_id)], rows)

    def test_rejected_update_is_traced_and_still_raises(self):
        from kbta.tickets import TicketError

        r = self.rt.desk.ask("会议室投影仪的灯泡是什么型号？", "罗放")
        with self.assertRaises(TicketError):
            self.rt.steward.close(r["ticket"]["ticket_id"], "罗放")
        last = self.rt.recorder.replay(r["trace_id"])["steps"][-1]
        self.assertEqual(("ticket_close", "ILLEGAL_TRANSITION"), (last["step"], last["payload"]["result"]["error_code"]))

    def test_web_transition_and_close_use_traced_path(self):
        app = create_app(self.db, qa_fn=self.qa, clock=self.clock, settings=self.settings, background_sweep=False)
        r = _post(app, "/api/ask", json={"question": "会议室投影仪的灯泡是什么型号？", "requester": "罗放"}).json()
        tid = r["ticket"]["ticket_id"]
        for path, body in ((f"/api/tickets/{tid}/transition", {"to_status": "in_progress"}),
                           (f"/api/tickets/{tid}/transition", {"to_status": "resolved", "note": "已答复"}),
                           (f"/api/tickets/{tid}/close", {})):
            self.assertEqual(200, _post(app, path, json=body).status_code, path)
        self.assertEqual(["ticket_update", "ticket_update", "ticket_close"], self.steps(r["trace_id"])[-3:])
        bad = _post(app, f"/api/tickets/{tid}/close", json={})
        self.assertEqual((409, "ILLEGAL_TRANSITION"), (bad.status_code, bad.json()["error_code"]))


class ConfigDocsTest(unittest.TestCase):
    def test_env_example_notes(self):
        text = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
        log_dir = text[:text.index("KBTA_LOG_DIR=")]
        self.assertIn("当前未使用", log_dir.splitlines()[-2] + log_dir.splitlines()[-1])
        sweep = text[:text.index("KBTA_SWEEP_INTERVAL_SECONDS=")].splitlines()[-2:]
        self.assertIn("演示默认值", "".join(sweep))

    def test_policy_states_current_rules(self):
        from kbta.tickets import policy

        doc = policy.__doc__ or ""
        for marker in ("抄送总经理", "「已解决」暂停", "escalated_at 锚点", "「已升级」状态本身不暂停计时", "正式 SLA"):
            self.assertIn(marker, doc)
        readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("正式 SLA", readme)
        self.assertIn("演示默认值", readme)


if __name__ == "__main__":
    unittest.main()
