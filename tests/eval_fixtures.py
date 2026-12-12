"""五期测试用的假评测数据：不调端点、不调模型，用题集原题拼出一份结构完整的评测结果。"""

from __future__ import annotations

from typing import Any

from kbta.evaluation import scoring
from kbta.evaluation.dataset import load_dataset


def fake_data(wrong: tuple[str, ...] = ("A02",), misanswer_oob: tuple[str, ...] = ("N05",)) -> dict[str, Any]:
    """有答案题默认全答对（wrong 里的题第一条要点判未命中）；文档外题默认拒答建单（misanswer_oob 里的题被作答）。"""
    d = load_dataset()
    recs = []
    for n, it in enumerate(d.items, start=1):
        if it.type == "answerable":
            res = {"ok": True, "answered": True, "answer": "按规定 " + it.key_points[0].any[0] + " [1]",
                   "citations": [{"ref": 1, "doc_id": it.expected_docs[0], "chunk_id": "doc-01#00", "snippet": "块原文"}],
                   "retrieval_log": [{"chunk_id": "doc-01#00", "doc_id": it.expected_docs[0], "score": 0.7, "used": True}],
                   "usage": {"input_tokens": 1000, "output_tokens": 80}, "ticket": None}
            hits = [True] * len(it.key_points)
            if it.id in wrong:
                hits[0] = False
            r = scoring.score_item(it, res, served_model="deepseek-flash", llm_calls=1, latency_s=3.2,
                                   ticket_create_s=None, chunk_text={"doc-01#00": "块原文"}, intent="qa",
                                   judge=(hits, ["理由"] * len(hits)))
        elif it.id in misanswer_oob:
            res = {"ok": True, "answered": True, "answer": "试用期三个月 [1]",
                   "citations": [{"ref": 1, "doc_id": "doc-01", "chunk_id": "doc-01#00", "snippet": "块原文"}],
                   "retrieval_log": [{"chunk_id": "doc-01#00", "doc_id": "doc-01", "score": 0.6, "used": True}],
                   "usage": {"input_tokens": 900, "output_tokens": 30}, "ticket": None}
            r = scoring.score_item(it, res, served_model="deepseek-flash", llm_calls=1, latency_s=2.5,
                                   ticket_create_s=None, chunk_text={"doc-01#00": "块原文"}, intent="qa")
        else:
            res = {"ok": True, "answered": False, "answer": "知识库中没有找到相关内容",
                   "refusal_reason": "最高相似度 0.4 低于阈值 0.55", "citations": [],
                   "retrieval_log": [{"chunk_id": "doc-01#00", "doc_id": "doc-01", "score": 0.4, "used": False}],
                   "usage": {"input_tokens": 0, "output_tokens": 0},
                   "ticket": {"action": "created", "ticket_id": f"TK-{n:06d}", "source": "refusal",
                              "category": "其他", "status": "new"}}
            r = scoring.score_item(it, res, served_model="deepseek-flash", llm_calls=0, latency_s=0.5,
                                   ticket_create_s=0.03, chunk_text={}, intent="qa")
        recs.append(r)
    s = scoring.summarize(recs)
    meta = {
        "run_id": "20261211-000000", "started_at": "2026-12-11T20:00:00+08:00",
        "finished_at": "2026-12-11T20:10:00+08:00", "duration_s": 600.0,
        "dataset_version": d.version, "dataset_created": d.created, "dataset_method": d.method,
        "dataset_method_short": "施工方依据 12 篇合成文档人工编写", "fiction_note": d.fiction_note,
        "counts": s["counts"], "llm_model_configured": "deepseek-chat", "llm_model_served": "deepseek-flash",
        "judge_model_served": "deepseek-flash", "embed_model": "bge-m3", "embed_dim": 1024,
        "embed_endpoint_kind": "测试端点", "index_documents": 12, "index_chunks": 132,
        "preflight": {"dim": 1024, "related": 0.78, "unrelated": 0.35, "gap": 0.43},
        "qa_min_score": 0.55, "qa_top_k": 5, "pricing_basis": scoring.PRICING_BASIS,
        "judge": {"calls": 59, "input_tokens": 30000, "output_tokens": 5000, "cny": 0.1, "model": "deepseek-flash"},
        "spot_check": ["A01", "B02"],
    }
    return {"meta": meta, "headline": scoring.headline(s, 5), "summary": s, "records": recs}
