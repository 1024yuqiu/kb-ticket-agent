"""知识库类 MCP 工具：kb_search、kb_get_doc（二期第 1 单）、kb_answer（二期第 2 单；三期起拒答自动建单）。"""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from kbta.agent import qa_agent
from kbta.agent.desk import ServiceDesk
from kbta.config import Settings
from kbta.kb import retriever


def register(mcp: FastMCP, settings: Settings, desk: ServiceDesk | None = None) -> None:
    @mcp.tool()
    def kb_search(query: str, top_k: int = 5) -> dict[str, Any]:
        """在企业文档集中按语义检索与 query 最相关的文档块（向量余弦相似度）。

        输入：
        - query：检索语句（自然语言问题即可）
        - top_k：返回块数，1 到 20，默认 5
        输出：{ok, query, top_k, model, dim, results: [{rank, doc_id, doc_name, doc_no, chunk_id,
        section, snippet, score}]}，按 score（余弦相似度）从高到低。snippet 是该块的原文。
        失败时 {ok: false, error_code, message}，如 INDEX_NOT_BUILT（索引未构建）、
        EMBED_UNAVAILABLE（向量端点不可用）。
        """
        return retriever.search(query, top_k, settings=settings)

    @mcp.tool()
    def kb_get_doc(doc_id: str, chunk_idx: int | None = None) -> dict[str, Any]:
        """按 doc_id 取文档原文，用于核对答案出处；可只取其中一块。

        输入：
        - doc_id：文档编号，如 doc-03（kb_search 结果中的 doc_id）
        - chunk_idx：可选，块序号（从 0 起，kb_search 的 chunk_id 末尾数字）；不填返回整篇
        输出：整篇 {ok, doc_id, doc_name, doc_no, file_name, content}；
        指定块 {ok, doc_id, doc_name, doc_no, file_name, chunk_count, chunk: {chunk_id, chunk_idx,
        section, content}}。失败时 {ok: false, error_code, message}。
        """
        return retriever.get_doc(doc_id, chunk_idx, settings=settings)

    @mcp.tool()
    def kb_answer(question: str, requester: str) -> dict[str, Any]:
        """对员工的问题给出带出处的回答；知识库里查不到或相似度低于阈值时明确拒答，不编造，并自动建单。

        先用 kb_search 同一检索取 top-k 块，再把块原文连同文档名、章节路径、块编号交给问答模型，
        回答里的关键结论后带 [n]，对应 citations 里 ref=n 的那一条。
        拒答（任一层闸）后自动建单：工单带原问题、提问人、检索记录（命中片段与相似度）、最高相似度、
        拒答原因、自动分类；同一提问人对同一问题（归一化后）已有未关闭工单时不重复建单，追问挂到原单。
        该问题的工单已被人工接管时，不调问答、不自动回复，追问转交处理人（handled_by_human=true）。
        输入：
        - question：员工原问题（不超过 200 字）
        - requester：提问人标识（大小写敏感、精确比较）
        输出：{ok, answered, answer, citations: [{ref, doc_id, doc_name, doc_title, section, chunk_id,
               score, snippet}], refusal_reason, retrieval_log: [{chunk_id, doc_id, section, score, used}],
               usage: {input_tokens, output_tokens, latency_ms},
               ticket: 拒答时 {action: created | follow_up, ticket_id, status, status_label, category, ...}，作答时 null,
               reply: 给用户看的完整回复, trace_id: 调用链关联号（可按它回放全链）}
        answered=False 是拒答：answer 为「知识库中没有找到相关内容」，refusal_reason 写明原因。
        失败时 {ok: false, error_code, message}：INVALID_ARGUMENT、INDEX_NOT_BUILT、INDEX_MODEL_MISMATCH、
        EMBED_UNAVAILABLE（向量端点不可用）、LLM_UNAVAILABLE（问答模型不可用）；失败不是拒答，不建单。
        """
        if desk is None:
            return qa_agent.answer(question, requester, settings=settings)
        return desk.ask(question, requester, channel="mcp")