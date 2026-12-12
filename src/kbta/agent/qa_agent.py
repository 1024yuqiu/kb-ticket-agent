"""问答 Agent：带出处的问答与拒答（二期第 2 单真实现）。

流程：kb_search 同一检索函数取 top-k 块 → 最高相似度低于阈值（KBTA_QA_MIN_SCORE）则不调模型、直接拒答 →
只把达到阈值的块（含文档名、章节路径、块编号）交给问答模型，要求只依据片段作答并用 [n] 标注出处 →
按回答里实际出现的 [n] 生成引用列表。模型自己判断片段不含答案时（回复 NO_ANSWER）同样拒答。
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Any

from kbta.agent.llm import LLMClient, LLMError
from kbta.config import Settings, load_settings
from kbta.kb import retriever
from kbta.kb.embedding import EmbeddingClient

REFUSAL_TEXT = "知识库中没有找到相关内容"
NO_ANSWER_MARK = "NO_ANSWER"
MAX_QUESTION_LEN = 200

SYSTEM_PROMPT = (
    "你是企业服务台的知识库问答助手。只能依据用户消息里给出的【参考片段】回答，不得使用片段以外的常识或推测。\n"
    "规则：\n"
    "1. 回答用中文，简洁直接；每个关键结论后面紧跟它所依据的片段编号，写成 [1] 或 [1][2]。\n"
    "2. 数字、天数、金额、流程步骤必须与片段原文一致，不要改写或补充片段里没有的内容。\n"
    f"3. 如果片段不足以回答问题，只回复 {NO_ANSWER_MARK}，不要写别的。"
)

_CITE = re.compile(r"\[(\d{1,4})\]")
_NO_ANSWER = re.compile(r"(?<![A-Za-z0-9_])NO_ANSWER(?![A-Za-z0-9_])")


def _fail(code: str, message: str, **extra: Any) -> dict[str, Any]:
    return {"ok": False, "error_code": code, "message": message, **extra}


def _refusal(reason: str, log: list[dict[str, Any]], started: float,
             usage: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "ok": True, "answered": False, "answer": REFUSAL_TEXT, "citations": [],
        "refusal_reason": reason, "retrieval_log": log,
        "usage": usage or {"input_tokens": 0, "output_tokens": 0,
                           "latency_ms": int((time.monotonic() - started) * 1000)},
    }


def _build_user_message(question: str, hits: list[dict[str, Any]]) -> str:
    parts = ["【参考片段】"]
    for i, h in enumerate(hits, start=1):
        parts.append(f"[{i}] 文档：{h['doc_name']}｜章节：{h['section']}｜块：{h['chunk_id']}\n{h['snippet']}")
    parts.append(f"【问题】\n{question}")
    return "\n\n".join(parts)


def answer(
    question: str,
    requester: str,
    *,
    settings: Settings | None = None,
    embed_client: EmbeddingClient | None = None,
    llm_client: LLMClient | None = None,
    trace: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """返回结构：
    {
      ok: True, answered: bool,       # True=作答，False=拒答
      answer: str,                    # 作答正文（关键结论后带 [n]）；拒答时为拒答文案
      citations: [{ref, doc_id, doc_name, doc_title, section, chunk_id, score, snippet}],
      refusal_reason: str | None,     # 拒答原因，answered=False 时必填
      retrieval_log: [{chunk_id, doc_id, section, score, used}],  # 本次检索记录，拒答后建单时原样传入工单
      usage: {input_tokens, output_tokens, latency_ms}
    }
    失败时 {ok: False, error_code, message}：INVALID_ARGUMENT、INDEX_NOT_BUILT、INDEX_MODEL_MISMATCH、
    EMBED_UNAVAILABLE、LLM_UNAVAILABLE。
    trace：可选的调用链回调 trace(步骤名, 数据)，记录检索原始结果与模型输入输出；不影响判定。
    """
    started = time.monotonic()
    record = trace or (lambda step, data: None)
    if not isinstance(question, str) or not question.strip():
        return _fail("INVALID_ARGUMENT", "question 不能为空")
    question = question.strip()
    if len(question) > MAX_QUESTION_LEN:
        return _fail("INVALID_ARGUMENT", f"question 不能超过 {MAX_QUESTION_LEN} 字")
    if not isinstance(requester, str) or not requester.strip():
        return _fail("INVALID_ARGUMENT", "requester 不能为空")
    settings = settings or load_settings()

    found = retriever.search(question, settings.qa_top_k, settings=settings, client=embed_client)
    record("retrieval", {"query": question, "top_k": settings.qa_top_k,
                         "threshold": settings.qa_min_score, "result": found})
    if not found.get("ok"):
        return {k: found[k] for k in ("ok", "error_code", "message") if k in found}

    threshold = settings.qa_min_score
    results = found["results"]
    log = [{"chunk_id": r["chunk_id"], "doc_id": r["doc_id"], "section": r["section"],
            "score": r["score"], "used": r["score"] >= threshold} for r in results]
    hits = [r for r in results if r["score"] >= threshold]
    if not hits:
        best = results[0]["score"] if results else None
        why = "检索没有返回任何块" if best is None else f"最高相似度 {best} 低于阈值 {threshold}"
        return _refusal(why, log, started)

    own_client = llm_client is None
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_message(question, hits)},
    ]
    try:
        llm_client = llm_client or LLMClient(settings)
        reply = llm_client.chat(messages)
    except LLMError as exc:
        record("llm_call", {"messages": messages, "error": str(exc)})
        return _fail("LLM_UNAVAILABLE", f"问答模型不可用：{exc}", retrieval_log=log)
    finally:
        if own_client and llm_client is not None:
            llm_client.close()
    record("llm_call", {"model": reply.model, "messages": messages, "reply_text": reply.text,
                        "input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens})

    usage = {"input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens,
             "latency_ms": int((time.monotonic() - started) * 1000)}
    text = reply.text
    if _NO_ANSWER.search(text):
        return _refusal("检索到的片段不足以回答该问题（模型判定无答案）", log, started, usage)

    refs: list[int] = []

    def _keep_valid(m: re.Match[str]) -> str:
        n = int(m.group(1))
        if not 1 <= n <= len(hits):
            return ""  # 越界编号是无效引用，从回答里去掉
        if n not in refs:
            refs.append(n)
        return m.group(0)

    text = re.sub(r" {2,}", " ", _CITE.sub(_keep_valid, text)).strip()
    if not refs:
        # 模型没按要求标注出处：不能给出无法核对的回答，按拒答处理
        return _refusal("模型回答未标注任何有效出处，无法核对，按拒答处理", log, started, usage)

    citations = []
    for n in refs:
        h = hits[n - 1]
        citations.append({
            "ref": n, "doc_id": h["doc_id"], "doc_name": h["doc_name"], "doc_title": h["doc_name"],
            "section": h["section"], "chunk_id": h["chunk_id"], "score": h["score"],
            "snippet": h["snippet"],
        })
    return {"ok": True, "answered": True, "answer": text, "citations": citations,
            "refusal_reason": None, "retrieval_log": log, "usage": usage}
