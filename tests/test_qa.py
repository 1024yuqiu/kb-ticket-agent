"""带出处问答（kb_answer）的测试：向量端点与问答模型全部用桩，不联网、不调真 API。"""

from __future__ import annotations

import asyncio
import json
import re
import unittest

import httpx

from kbta.agent import qa_agent
from kbta.agent.llm import LLMClient, LLMError, LLMResult
from kbta.config import ConfigError, load_settings
from kbta.web.app import create_app

from test_kb_index import KbTestCase

LLM_ENV = {
    "KBTA_LLM_BASE_URL": "https://llm.example.invalid",
    "KBTA_LLM_API_KEY": "sk-fake-llm-key",
    "KBTA_LLM_MODEL": "fake-chat",
}
IN_DOMAIN = "年假按工龄计算"  # 与 DOC_A「一、总则」块高度相似


class StubLLM:
    """记录收到的消息，按预设回复。"""

    def __init__(self, reply: str = "年假按工龄计算 [1]。") -> None:
        self.reply = reply
        self.calls: list[list[dict]] = []

    def chat(self, messages, *, temperature: float = 0.1) -> LLMResult:
        self.calls.append(list(messages))
        return LLMResult(self.reply, "fake-chat", 100, 20)

    def close(self) -> None:
        pass


class QaTestCase(KbTestCase):
    min_score = "0.30"

    def setUp(self) -> None:
        super().setUp()
        self.env = {**self.env, **LLM_ENV, "KBTA_QA_MIN_SCORE": self.min_score, "KBTA_QA_TOP_K": "3"}
        self.settings = load_settings(environ=self.env, env_file=None)
        self.build()
        self.llm = StubLLM()

    def ask(self, question: str = IN_DOMAIN, llm=None):
        return qa_agent.answer(question, "tester", settings=self.settings,
                               embed_client=self.client(), llm_client=llm or self.llm)


class AnswerTest(QaTestCase):
    def test_answer_with_citations(self):
        r = self.ask()
        self.assertTrue(r["ok"] and r["answered"], r)
        self.assertIn("[1]", r["answer"])
        self.assertIsNone(r["refusal_reason"])
        self.assertEqual(1, len(self.llm.calls))
        self.assertEqual(100, r["usage"]["input_tokens"])
        cite = r["citations"][0]
        for key in ("ref", "doc_id", "doc_title", "doc_name", "section", "chunk_id", "snippet", "score"):
            self.assertIn(key, cite)
        self.assertEqual(1, cite["ref"])
        self.assertEqual("doc-01", cite["doc_id"])
        self.assertEqual("测试文档甲", cite["doc_title"])
        self.assertEqual("测试文档甲 > 一、总则", cite["section"])

    def test_prompt_carries_source_info_and_system_rules(self):
        self.ask()
        system, user = self.llm.calls[0]
        self.assertEqual("system", system["role"])
        self.assertIn("只能依据", system["content"])
        self.assertIn("NO_ANSWER", system["content"])
        self.assertIn("[1] 文档：测试文档甲｜章节：测试文档甲 > 一、总则｜块：doc-01#01", user["content"])
        self.assertIn("年假按工龄计算", user["content"])
        self.assertIn(IN_DOMAIN, user["content"].split("【问题】")[-1])

    def test_citations_match_retrieved_chunks(self):
        from kbta.kb import retriever

        found = retriever.search(IN_DOMAIN, 3, settings=self.settings, client=self.client())
        by_chunk = {x["chunk_id"]: x for x in found["results"]}
        self.llm.reply = "结论一 [1]，结论二 [2]。无效编号 [9] 与重复 [1] 被忽略。"
        self.settings = load_settings(environ={**self.env, "KBTA_QA_MIN_SCORE": "0"}, env_file=None)
        r = self.ask()
        self.assertEqual([1, 2], [c["ref"] for c in r["citations"]])
        # 越界编号 [9] 属无效引用：不进引用列表，也从回答正文里去掉
        self.assertNotIn("[9]", r["answer"])
        self.assertIn("[1]", r["answer"])
        for c in r["citations"]:
            src = by_chunk[c["chunk_id"]]
            self.assertEqual((src["doc_id"], src["section"], src["snippet"], src["score"]),
                             (c["doc_id"], c["section"], c["snippet"], c["score"]))
        # ref=n 对应喂给模型的第 n 个片段（按检索排名）
        order = [x["chunk_id"] for x in found["results"]]
        self.assertEqual(order[:2], [c["chunk_id"] for c in r["citations"]])
        self.assertEqual({x["chunk_id"] for x in found["results"]}, {x["chunk_id"] for x in r["retrieval_log"]})

    def test_answer_without_valid_marker_is_refused(self):
        self.llm.reply = "年假是 5 天。"  # 没有 [n]，无法核对
        r = self.ask()
        self.assertTrue(r["ok"])
        self.assertFalse(r["answered"])
        self.assertEqual([], r["citations"])
        self.assertEqual(qa_agent.REFUSAL_TEXT, r["answer"])
        self.assertIn("未标注", r["refusal_reason"])

    def test_out_of_range_citation_filtered(self):
        self.llm.reply = "年假按工龄计算 [1] [9]。"
        r = self.ask()
        self.assertTrue(r["answered"], r)
        self.assertEqual([1], [c["ref"] for c in r["citations"]])
        self.assertNotIn("[9]", r["answer"])

    def test_only_out_of_range_citations_refused(self):
        for reply in ("年假是 5 天 [9]。", "年假是 5 天 [0] [99]。"):
            self.llm.reply = reply
            r = self.ask()
            self.assertTrue(r["ok"])
            self.assertFalse(r["answered"], reply)
            self.assertEqual([], r["citations"])
            self.assertEqual(qa_agent.REFUSAL_TEXT, r["answer"])
            self.assertIn("未标注", r["refusal_reason"])

    def test_invalid_arguments(self):
        for q in ("", "   ", None, "字" * 201):
            r = self.ask(q)
            self.assertFalse(r["ok"])
            self.assertEqual("INVALID_ARGUMENT", r["error_code"])
        r = qa_agent.answer("问题", " ", settings=self.settings, embed_client=self.client(), llm_client=self.llm)
        self.assertEqual("INVALID_ARGUMENT", r["error_code"])
        self.assertEqual([], self.llm.calls)

    def test_llm_failure_reported_not_fabricated(self):
        class Boom(StubLLM):
            def chat(self, messages, *, temperature=0.1):
                raise LLMError("HTTP 401")

        r = self.ask(llm=Boom())
        self.assertFalse(r["ok"])
        self.assertEqual("LLM_UNAVAILABLE", r["error_code"])

    def test_llm_not_configured(self):
        env = {k: v for k, v in self.env.items() if not k.startswith("KBTA_LLM_")}
        s = load_settings(environ=env, env_file=None)
        r = qa_agent.answer(IN_DOMAIN, "tester", settings=s, embed_client=self.client())
        self.assertEqual("LLM_UNAVAILABLE", r["error_code"])

    def test_index_missing_passthrough(self):
        s = load_settings(environ={**self.env, "KBTA_DB_PATH": str(self.settings.db_path) + ".none"},
                          env_file=None)
        r = qa_agent.answer(IN_DOMAIN, "tester", settings=s, embed_client=self.client(), llm_client=self.llm)
        self.assertEqual("INDEX_NOT_BUILT", r["error_code"])
        self.assertEqual([], self.llm.calls)


class RefusalTest(QaTestCase):
    min_score = "0.98"  # 比任何非原文查询都高：模拟「检索不到足够相关的块」

    def test_below_threshold_refuses_without_calling_llm(self):
        r = self.ask("公司股票代码是多少")
        self.assertTrue(r["ok"])
        self.assertFalse(r["answered"])
        self.assertEqual("知识库中没有找到相关内容", r["answer"])
        self.assertEqual([], r["citations"])
        self.assertIn("低于阈值 0.98", r["refusal_reason"])
        self.assertEqual([], self.llm.calls, "拒答时不得调用模型")
        self.assertTrue(r["retrieval_log"])
        self.assertFalse(any(x["used"] for x in r["retrieval_log"]))

    def test_threshold_boundary_is_inclusive(self):
        from kbta.kb import retriever

        top = retriever.search(IN_DOMAIN, 1, settings=self.settings, client=self.client())["results"][0]["score"]
        for threshold, expect in ((top, True), (min(top + 0.0001, 1.0), False)):
            s = load_settings(environ={**self.env, "KBTA_QA_MIN_SCORE": str(threshold)}, env_file=None)
            r = qa_agent.answer(IN_DOMAIN, "tester", settings=s, embed_client=self.client(), llm_client=StubLLM())
            self.assertEqual(expect, r["answered"], (threshold, r))


class ModelNoAnswerTest(QaTestCase):
    def test_model_no_answer_is_refusal(self):
        self.llm.reply = "NO_ANSWER"
        r = self.ask()
        self.assertTrue(r["ok"])
        self.assertFalse(r["answered"])
        self.assertEqual("知识库中没有找到相关内容", r["answer"])
        self.assertEqual([], r["citations"])
        self.assertIn("模型判定无答案", r["refusal_reason"])

    def test_wrapped_or_decorated_no_answer_is_refusal(self):
        for reply in ("`NO_ANSWER`", "```\nNO_ANSWER\n```", "NO_ANSWER [1]", "**NO_ANSWER**",
                      "NO_ANSWER。", "无法回答：NO_ANSWER [1]"):
            self.llm.reply = reply
            r = self.ask()
            self.assertTrue(r["ok"], reply)
            self.assertFalse(r["answered"], reply)
            self.assertEqual([], r["citations"], reply)
            self.assertIn("模型判定无答案", r["refusal_reason"], reply)

    def test_similar_words_not_treated_as_no_answer(self):
        self.llm.reply = "年假按工龄计算 [1]，标记 NO_ANSWERS 不是拒答。"
        self.assertTrue(self.ask()["answered"])


class QaConfigTest(unittest.TestCase):
    def test_defaults_and_validation(self):
        s = load_settings(environ={}, env_file=None)
        self.assertEqual((0.55, 5), (s.qa_min_score, s.qa_top_k))
        for key, bad in (("KBTA_QA_MIN_SCORE", "1.5"), ("KBTA_QA_MIN_SCORE", "abc"),
                         ("KBTA_QA_TOP_K", "0"), ("KBTA_QA_TOP_K", "21")):
            with self.assertRaises(ConfigError, msg=f"{key}={bad}"):
                load_settings(environ={key: bad}, env_file=None)


class LLMClientTest(unittest.TestCase):
    def make(self, handler, **kw) -> LLMClient:
        s = load_settings(environ=LLM_ENV, env_file=None)
        c = LLMClient(s, transport=httpx.MockTransport(handler), sleep=lambda x: None, **kw)
        self.addCleanup(c.close)
        return c

    def test_request_shape_and_parse(self):
        seen = {}

        def handler(req: httpx.Request) -> httpx.Response:
            seen["url"] = str(req.url)
            seen["auth"] = req.headers["authorization"]
            seen["body"] = json.loads(req.content)
            return httpx.Response(200, json={"model": "m", "choices": [{"message": {"content": " 好 "}}],
                                             "usage": {"prompt_tokens": 7, "completion_tokens": 2}})

        r = self.make(handler).chat([{"role": "user", "content": "hi"}])
        self.assertEqual("https://llm.example.invalid/chat/completions", seen["url"])
        self.assertEqual("Bearer sk-fake-llm-key", seen["auth"])
        self.assertEqual("fake-chat", seen["body"]["model"])
        self.assertEqual(("好", 7, 2), (r.text, r.input_tokens, r.output_tokens))

    def test_retry_then_fail_without_leaking_key(self):
        calls = []

        def handler(req):
            calls.append(1)
            return httpx.Response(503, text="busy")

        with self.assertRaises(LLMError) as cm:
            self.make(handler).chat([{"role": "user", "content": "hi"}])
        self.assertEqual(3, len(calls))
        self.assertNotIn("sk-fake-llm-key", str(cm.exception))

    def test_auth_error_not_retried_and_bad_shape(self):
        calls = []

        def handler(req):
            calls.append(1)
            return httpx.Response(401, text="bad key")

        with self.assertRaises(LLMError):
            self.make(handler).chat([{"role": "user", "content": "hi"}])
        self.assertEqual(1, len(calls))
        with self.assertRaises(LLMError):
            self.make(lambda r: httpx.Response(200, json={"choices": []})).chat([])

    def test_error_message_scrubs_url_and_key(self):
        body = ("upstream error at https://llm.example.invalid/chat/completions "
                "key=sk-fake-llm-key host https://other.example.invalid/x")
        for status in (401, 503):
            with self.assertRaises(LLMError) as cm:
                self.make(lambda r, s=status: httpx.Response(s, text=body)).chat([{"role": "user", "content": "hi"}])
            msg = str(cm.exception)
            self.assertNotIn("sk-fake-llm-key", msg)
            self.assertNotIn("llm.example.invalid", msg)
            self.assertNotIn("https://", msg)
            self.assertIn("***", msg)

    def test_requires_config(self):
        with self.assertRaises(LLMError):
            LLMClient(load_settings(environ={}, env_file=None))


class WebAskTest(unittest.TestCase):
    def post(self, app, payload=None, raw=None, ctype="application/json"):
        async def go():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://demo.local") as c:
                return await c.post("/api/ask", json=payload) if raw is None else \
                    await c.post("/api/ask", content=raw, headers={"Content-Type": ctype})

        return asyncio.run(go())

    def test_ask_passes_through_answer_and_refusal(self):
        seen = []
        replies = iter([
            {"ok": True, "answered": True, "answer": "五天 [1]", "refusal_reason": None, "retrieval_log": [],
             "citations": [{"ref": 1, "doc_id": "doc-01", "doc_title": "T", "section": "S"}], "usage": {}},
            {"ok": True, "answered": False, "answer": "知识库中没有找到相关内容",
             "refusal_reason": "低", "citations": [], "retrieval_log": [], "usage": {}},
            {"ok": False, "error_code": "EMBED_UNAVAILABLE", "message": "端点不可用"},
        ])

        def fake(question, requester):
            seen.append((question, requester))
            return next(replies)

        app = create_app(answer_fn=fake)
        r = self.post(app, {"question": " 年假几天 "})
        self.assertEqual(200, r.status_code)
        self.assertTrue(r.json()["answered"])
        self.assertEqual("doc-01", r.json()["citations"][0]["doc_id"])
        self.assertEqual(("年假几天", "demo-web"), (seen[0][0].strip(), seen[0][1]))
        r = self.post(app, {"question": "股票代码"})
        self.assertEqual(200, r.status_code)
        self.assertFalse(r.json()["answered"])
        self.assertEqual("知识库中没有找到相关内容", r.json()["answer"])
        r = self.post(app, {"question": "x"})
        self.assertEqual(503, r.status_code)
        self.assertEqual("EMBED_UNAVAILABLE", r.json()["error_code"])

    def test_ask_rejects_bad_body(self):
        app = create_app(answer_fn=lambda q, r: self.fail("不应调用"))
        for kwargs in ({"payload": {}}, {"payload": {"question": "  "}}, {"payload": {"question": 5}},
                       {"raw": b"not json"}):
            r = self.post(app, **kwargs)
            self.assertEqual(400, r.status_code, kwargs)
            self.assertEqual("INVALID_ARGUMENT", r.json()["error_code"])

    def test_page_has_real_qa_wiring(self):
        from kbta.web.app import STATIC_DIR

        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        js = (STATIC_DIR / "qa.js").read_text(encoding="utf-8")
        self.assertNotIn("占位", html)
        self.assertIsNotNone(re.search(r'fetch\("/api/ask"', js))
        for marker in ("提问输入框", "回答区", "拒答提示区", 'id="cites"'):
            self.assertIn(marker, html)


if __name__ == "__main__":
    unittest.main()
