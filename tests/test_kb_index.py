"""文档切分、向量端点客户端、索引构建（幂等）与检索的单元测试。

向量端点用 httpx.MockTransport 假冒：把文本的字二元组哈希成 64 维向量。只验证本地逻辑，不联网。
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import httpx

from kbta.config import ConfigError, load_settings
from kbta.kb import retriever
from kbta.kb.chunker import chunk_markdown
from kbta.kb.embedding import (
    EmbeddingClient, EmbeddingError, cosine, pack_vector, unpack_vector,
)
from kbta.kb.indexer import build_index
from kbta.data.db import connect

DIM = 64

DOC_A = """# 测试文档甲

| 项目 | 内容 |
|---|---|
| 文件编号 | T-A-001 |

## 一、总则

1. 年假按工龄计算。

## 二、流程

### 1. 申请

提交申请单。

### 2. 审批

主管审批。
"""

DOC_B = """# 测试文档乙

| 项目 | 内容 |
|---|---|
| 文件编号 | T-B-002 |

## 一、打印机

卡纸时打开盖板取出纸张。
"""


def fake_vector(text: str) -> list[float]:
    vec = [0.0] * DIM
    for a, b in zip(text, text[1:]):
        h = int(hashlib.md5((a + b).encode("utf-8")).hexdigest(), 16)
        vec[h % DIM] += 1.0
    return vec


class FakeEndpoint:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.status_queue: list[httpx.Response] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.status_queue:
            return self.status_queue.pop(0)
        body = json.loads(request.content)
        texts = body["input"]
        self.calls.append(texts)
        data = [{"index": i, "embedding": fake_vector(t)} for i, t in enumerate(texts)]
        return httpx.Response(200, json={"data": data, "usage": {"total_tokens": len(texts)}})


class KbTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.corpus = root / "corpus"
        self.corpus.mkdir()
        (self.corpus / "01-甲.md").write_text(DOC_A, encoding="utf-8")
        (self.corpus / "02-乙.md").write_text(DOC_B, encoding="utf-8")
        self.env = env = {
            "KBTA_DB_PATH": str(root / "kb.db"),
            "KBTA_EMBED_BASE_URL": "https://embed.example.invalid/v1",
            "KBTA_EMBED_API_KEY": "sk-fake-test-key",
            "KBTA_EMBED_MODEL": "fake-embed",
        }
        self.settings = load_settings(environ=env, env_file=None)
        self.endpoint = FakeEndpoint()

    def client(self, **kw) -> EmbeddingClient:
        c = EmbeddingClient(self.settings, transport=httpx.MockTransport(self.endpoint),
                            sleep=lambda s: None, **kw)
        self.addCleanup(c.close)
        return c

    def build(self, **kw):
        return build_index(self.settings, self.corpus, client=self.client(), log=lambda m: None, **kw)

    def rows(self):
        conn = connect(self.settings.db_path)
        try:
            return [tuple(r) for r in conn.execute(
                "SELECT chunk_id, section_path, content, model, dim, embedding, indexed_at"
                " FROM kb_chunks ORDER BY chunk_id")]
        finally:
            conn.close()


class ChunkerTest(unittest.TestCase):
    def test_sections_and_metadata(self):
        chunks = chunk_markdown(DOC_A, "doc-01", "01-甲.md")
        paths = [c.section_path for c in chunks]
        self.assertEqual(paths, [
            "测试文档甲 > 文档信息",
            "测试文档甲 > 一、总则",
            "测试文档甲 > 二、流程 > 1. 申请",
            "测试文档甲 > 二、流程 > 2. 审批",
        ])
        self.assertEqual([c.chunk_idx for c in chunks], [0, 1, 2, 3])
        self.assertEqual(chunks[1].chunk_id, "doc-01#01")
        self.assertTrue(all(c.doc_no == "T-A-001" and c.doc_title == "测试文档甲" for c in chunks))
        self.assertIn("年假按工龄计算", chunks[1].text)

    def test_long_section_split_and_table_header_kept(self):
        rows = "\n".join(f"| 行{i} | {'x' * 40} |" for i in range(40))
        doc = f"# 长表\n\n## 一、表\n\n| 项 | 值 |\n|---|---|\n{rows}\n"
        chunks = chunk_markdown(doc, "doc-09", "09-长.md", max_chars=300)
        self.assertGreater(len(chunks), 3)
        for c in chunks:
            self.assertLessEqual(len(c.text), 300)
            self.assertTrue(c.text.startswith("| 项 | 值 |\n|---|---|"), c.text[:30])
        body = "\n".join(c.text for c in chunks)
        self.assertEqual(body.count("| 行39 |"), 1)  # 没有丢行也没有重复

    def test_requires_title(self):
        with self.assertRaises(ValueError):
            chunk_markdown("## 只有二级标题\n\n正文", "doc-01", "01-x.md")


class EmbeddingClientTest(KbTestCase):
    def test_requires_config(self):
        bare = load_settings(environ={}, env_file=None)
        with self.assertRaises(EmbeddingError):
            EmbeddingClient(bare)

    def test_timeout_and_batch_from_config(self):
        def make(extra):
            s = load_settings(environ={**self.env, **extra}, env_file=None)
            c = EmbeddingClient(s, transport=httpx.MockTransport(self.endpoint))
            self.addCleanup(c.close)
            return c
        d = make({})
        self.assertEqual((d._http.timeout.read, d._batch), (60.0, 16))
        c = make({"KBTA_EMBED_TIMEOUT": "5", "KBTA_EMBED_BATCH_SIZE": "3"})
        self.assertEqual((c._http.timeout.read, c._batch), (5.0, 3))
        c.embed(["a", "b", "c", "d", "e"])
        self.assertEqual([len(x) for x in self.endpoint.calls], [3, 2])
        self.assertEqual(make({"KBTA_EMBED_TIMEOUT": "2.5"})._http.timeout.read, 2.5)
        # 显式参数优先于配置
        self.assertEqual(self.client(batch_size=7, timeout=9)._batch, 7)

    def test_invalid_embed_tuning_rejected(self):
        for key, bad in [("KBTA_EMBED_TIMEOUT", "abc"), ("KBTA_EMBED_TIMEOUT", "0"),
                         ("KBTA_EMBED_TIMEOUT", "-1"), ("KBTA_EMBED_TIMEOUT", "nan"),
                         ("KBTA_EMBED_BATCH_SIZE", "x"), ("KBTA_EMBED_BATCH_SIZE", "0"),
                         ("KBTA_EMBED_BATCH_SIZE", "2.5")]:
            with self.assertRaises(ConfigError, msg=f"{key}={bad}"):
                load_settings(environ={key: bad}, env_file=None)

    def test_batches_and_order(self):
        client = self.client(batch_size=2)
        result = client.embed(["aa", "bb", "cc", "dd", "ee"])
        self.assertEqual([len(c) for c in self.endpoint.calls], [2, 2, 1])
        self.assertEqual(len(result.vectors), 5)
        self.assertEqual(result.dim, DIM)
        self.assertEqual(result.model, "fake-embed")
        self.assertEqual(result.vectors[3], fake_vector("dd"))

    def test_url_accepts_full_endpoint(self):
        s = dataclasses.replace(self.settings, embed_base_url="https://e.example.invalid/v1/embeddings/")
        seen = []
        c = EmbeddingClient(s, transport=httpx.MockTransport(
            lambda r: (seen.append(str(r.url)), httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]}))[1]))
        c.embed(["x"])
        c.close()
        self.assertEqual(seen, ["https://e.example.invalid/v1/embeddings"])

    def test_retry_then_success(self):
        self.endpoint.status_queue = [httpx.Response(503, text="busy"), httpx.Response(429, text="slow down")]
        result = self.client().embed(["aa"])
        self.assertEqual(len(result.vectors), 1)

    def test_error_message_scrubs_url_and_key(self):
        body = ("bad request to https://embed.example.invalid/v1/embeddings "
                "auth sk-fake-test-key see https://other.example.invalid/doc")
        self.endpoint.status_queue = [httpx.Response(400, text=body)]
        with self.assertRaises(EmbeddingError) as ctx:
            self.client().embed(["aa"])
        msg = str(ctx.exception)
        self.assertNotIn("sk-fake-test-key", msg)
        self.assertNotIn("embed.example.invalid", msg)
        self.assertNotIn("https://", msg)
        self.assertIn("***", msg)

    def test_non_object_json_raises_embedding_error(self):
        for payload in ([], [{"embedding": [1.0]}], "x", 5, None):
            c = EmbeddingClient(self.settings, transport=httpx.MockTransport(
                lambda r, p=payload: httpx.Response(200, json=p)), sleep=lambda s: None)
            self.addCleanup(c.close)
            with self.assertRaises(EmbeddingError, msg=repr(payload)):
                c.embed(["aa"])

    def test_non_finite_vector_rejected(self):
        for raw in ('{"data":[{"index":0,"embedding":[1.0,NaN]}]}',
                    '{"data":[{"index":0,"embedding":[Infinity,1.0]}]}',
                    '{"data":[{"index":0,"embedding":[-Infinity]}]}',
                    '{"data":[{"index":0,"embedding":[1e999]}]}'):
            c = EmbeddingClient(self.settings, transport=httpx.MockTransport(
                lambda r, t=raw: httpx.Response(200, content=t.encode(),
                                                headers={"content-type": "application/json"})),
                sleep=lambda s: None)
            self.addCleanup(c.close)
            with self.assertRaises(EmbeddingError, msg=raw):
                c.embed(["aa"])

    def test_malformed_items_raise_embedding_error(self):
        for data in ([5], [{"index": 0, "embedding": ["a"]}]):
            c = EmbeddingClient(self.settings, transport=httpx.MockTransport(
                lambda r, d=data: httpx.Response(200, json={"data": d})), sleep=lambda s: None)
            self.addCleanup(c.close)
            with self.assertRaises(EmbeddingError, msg=repr(data)):
                c.embed(["aa"])

    def test_quota_error_not_retried(self):
        self.endpoint.status_queue = [httpx.Response(429, text='{"error":{"code":"1113","message":"余额不足"}}')] * 5
        with self.assertRaises(EmbeddingError) as ctx:
            self.client().embed(["aa"])
        self.assertIn("余额不足", str(ctx.exception))
        self.assertEqual(len(self.endpoint.status_queue), 4, "余额不足不应重试")

    def test_auth_error_message_has_no_key(self):
        self.endpoint.status_queue = [httpx.Response(401, text="bad key")]
        with self.assertRaises(EmbeddingError) as ctx:
            self.client().embed(["aa"])
        self.assertNotIn("sk-fake-test-key", str(ctx.exception))

    def test_vector_pack_roundtrip_and_cosine(self):
        vec = [0.5, -1.25, 3.0]
        self.assertEqual(list(unpack_vector(pack_vector(vec))), vec)
        self.assertAlmostEqual(cosine([1, 0], [1, 0]), 1.0)
        self.assertAlmostEqual(cosine([1, 0], [0, 1]), 0.0)
        self.assertEqual(cosine([0, 0], [1, 1]), 0.0)
        with self.assertRaises(ValueError):
            cosine([1], [1, 2])

    def test_key_not_in_settings_repr(self):
        self.assertNotIn("sk-fake-test-key", repr(self.settings))


class IndexBuildTest(KbTestCase):
    def test_build_and_idempotent(self):
        first = self.build()
        self.assertEqual((first.documents, first.chunks, first.dim, first.model), (2, 6, DIM, "fake-embed"))
        self.assertEqual((first.embedded, first.reused), (6, 0))
        before = self.rows()
        calls = len(self.endpoint.calls)

        second = self.build()
        self.assertEqual((second.embedded, second.reused, second.removed), (0, 6, 0))
        self.assertEqual(len(self.endpoint.calls), calls, "未变化时不应再调用端点")
        self.assertEqual(self.rows(), before, "重复构建后表内容（含向量与时间戳）不变")

    def test_changed_doc_only_reembeds_changed_and_removes_stale(self):
        self.build()
        (self.corpus / "02-乙.md").write_text(DOC_B.replace("卡纸时", "缺纸时"), encoding="utf-8")
        s = self.build()
        self.assertEqual((s.embedded, s.reused, s.removed), (1, 5, 0))
        (self.corpus / "01-甲.md").write_text(DOC_A.split("## 二、流程")[0], encoding="utf-8")
        s = self.build()
        self.assertEqual((s.chunks, s.removed), (4, 2))

    def test_force_reembeds_all(self):
        self.build()
        s = self.build(force=True)
        self.assertEqual((s.embedded, s.reused), (6, 0))

    def test_failure_leaves_db_untouched(self):
        self.build()
        before = self.rows()
        (self.corpus / "02-乙.md").write_text(DOC_B + "\n新增一句。\n", encoding="utf-8")
        self.endpoint.status_queue = [httpx.Response(500, text="boom")] * 10
        with self.assertRaises(EmbeddingError):
            self.build()
        self.assertEqual(self.rows(), before)

    def test_model_change_reembeds_everything(self):
        self.build()
        self.settings = dataclasses.replace(self.settings, embed_model="fake-embed-2")
        s = self.build()
        self.assertEqual((s.embedded, s.model), (6, "fake-embed-2"))

    def test_rows_record_model_dim_metadata(self):
        self.build()
        conn = connect(self.settings.db_path)
        try:
            row = conn.execute("SELECT * FROM kb_chunks WHERE chunk_id = 'doc-02#01'").fetchone()
        finally:
            conn.close()
        self.assertEqual((row["doc_id"], row["doc_no"], row["model"], row["dim"], row["chunk_idx"]),
                         ("doc-02", "T-B-002", "fake-embed", DIM, 1))
        self.assertEqual(row["section_path"], "测试文档乙 > 一、打印机")
        self.assertEqual(len(row["embedding"]), DIM * 4)


class RetrieverTest(KbTestCase):
    def search(self, query, top_k=3):
        return retriever.search(query, top_k, settings=self.settings, client=self.client())

    def test_search_before_build(self):
        r = self.search("年假")
        self.assertFalse(r["ok"])
        self.assertEqual(r["error_code"], "INDEX_NOT_BUILT")

    def test_search_ranks_by_cosine(self):
        self.build()
        r = self.search("卡纸时打开盖板取出纸张。", top_k=2)
        self.assertTrue(r["ok"])
        self.assertEqual(r["dim"], DIM)
        top = r["results"][0]
        self.assertEqual((top["rank"], top["doc_id"], top["chunk_id"]), (1, "doc-02", "doc-02#01"))
        self.assertEqual(top["doc_name"], "测试文档乙")
        self.assertIn("卡纸时打开盖板", top["snippet"])
        self.assertGreater(top["score"], r["results"][1]["score"])
        self.assertEqual(len(r["results"]), 2)
        self.assertGreaterEqual(r["results"][0]["score"], r["results"][1]["score"])

    def test_search_argument_validation(self):
        self.build()
        for q, k in (("", 3), ("  ", 3), ("x", 0), ("x", 21), ("x", True), ("x", "3")):
            r = self.search(q, k)
            self.assertEqual((r["ok"], r["error_code"]), (False, "INVALID_ARGUMENT"), (q, k))

    def test_search_model_mismatch(self):
        self.build()
        self.settings = dataclasses.replace(self.settings, embed_model="other-model")
        r = self.search("年假")
        self.assertEqual(r["error_code"], "INDEX_MODEL_MISMATCH")

    def test_search_endpoint_down(self):
        self.build()
        self.endpoint.status_queue = [httpx.Response(500, text="boom")] * 10
        r = self.search("年假")
        self.assertEqual(r["error_code"], "EMBED_UNAVAILABLE")

    def test_get_doc_whole_and_chunk(self):
        self.build()
        whole = retriever.get_doc("doc-01", settings=self.settings, corpus_dir=self.corpus)
        self.assertTrue(whole["ok"])
        self.assertEqual((whole["doc_name"], whole["doc_no"]), ("测试文档甲", "T-A-001"))
        self.assertEqual(whole["content"], DOC_A)
        alias = retriever.get_doc("1", settings=self.settings, corpus_dir=self.corpus)
        self.assertEqual(alias["doc_id"], "doc-01")

        one = retriever.get_doc("doc-01", 2, settings=self.settings, corpus_dir=self.corpus)
        self.assertTrue(one["ok"])
        self.assertEqual(one["chunk_count"], 4)
        self.assertEqual(one["chunk"]["chunk_id"], "doc-01#02")
        self.assertIn("提交申请单", one["chunk"]["content"])

    def test_get_doc_errors(self):
        self.build()
        g = lambda *a: retriever.get_doc(*a, settings=self.settings, corpus_dir=self.corpus)
        self.assertEqual(g("doc-99")["error_code"], "DOC_NOT_FOUND")
        self.assertEqual(g("abc")["error_code"], "INVALID_ARGUMENT")
        self.assertEqual(g("doc-01", 99)["error_code"], "CHUNK_NOT_FOUND")
        self.assertEqual(g("doc-01", -1)["error_code"], "INVALID_ARGUMENT")
        self.assertEqual(g("doc-99", 0)["error_code"], "DOC_NOT_FOUND")


if __name__ == "__main__":
    unittest.main()
