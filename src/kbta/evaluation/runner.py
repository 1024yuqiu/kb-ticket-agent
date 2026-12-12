"""评测运行器：全量跑 eval/dataset.json，落 results/eval-report.md|json，并刷新 README 数字表。

流程：
1. 配置自检：向量端点与问答模型都已配置，KBTA_EMBED_BASE_URL 以 /v1 结尾；
2. 端点自检：向量维度等于预期（bge-m3 为 1024），相关 / 无关探针相似度差不小于 0.15；
   问答模型试调一次，取接口实际服务的模型名（用于按单价折算）；任何一项不过就停，不拿假向量或桩模型凑数；
3. 建评测专用库 data/eval-run.db：删掉上次的评测库，重新调向量端点把 corpus/ 全部块向量化（不沿用旧向量），
   工单表为空；不碰演示库 data/kbta.db；
4. 逐题调 ServiceDesk.ask（即 MCP 工具 kb_answer 与演示台问答的同一个服务函数），每题独立提问人；
   端点 / 模型临时错误最多重试 2 次并记下次数，拒答与作答结果不重试、不挑轮次；
5. 作答的有答案题交 LLM 裁判逐条判定要点（裁判输出格式不对最多重试 2 次）；
6. 汇总 → 写报告 → 刷新 README 里的数字表。
"""

from __future__ import annotations

import argparse
import dataclasses
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from kbta.agent import qa_agent
from kbta.agent.desk import route_intent
from kbta.agent.llm import LLMClient, LLMError
from kbta.clock import SystemClock
from kbta.config import PROJECT_ROOT, Settings, load_settings
from kbta.data.db import connect, read_tx
from kbta.evaluation import report, scoring
from kbta.evaluation.dataset import DATASET_PATH, load_dataset
from kbta.kb.doc_index import CORPUS_DIR
from kbta.kb.embedding import EmbeddingClient, EmbeddingError, cosine
from kbta.kb.indexer import build_index
from kbta.runtime import build_runtime

EVAL_DB = PROJECT_ROOT / "data" / "eval-run.db"
PROBE = ("出差住宿报销标准是多少",
         "差旅住宿费用按城市等级报销，一线城市每晚住宿费有上限",
         "今天晚饭吃红烧肉还是清蒸鱼")
MIN_PROBE_GAP = 0.15
RETRY_CODES = {"EMBED_UNAVAILABLE", "LLM_UNAVAILABLE"}
SPOT_CHECK_SEED = 20261211


class PreflightError(RuntimeError):
    """开跑前自检不过（端点不可用、维度不对、探针分不开、模型未配置）。"""


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def endpoint_kind(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    if host.endswith("trycloudflare.com"):
        return "Colab 临时会话自建端点（cloudflared 临时隧道，会话重启后地址会变）"
    return "兼容 OpenAI /embeddings 接口的端点"


def preflight(settings: Settings, expected_dim: int, log) -> dict[str, Any]:
    if not settings.embed_configured:
        raise PreflightError("向量端点未配置：.env 里需要 KBTA_EMBED_BASE_URL / KBTA_EMBED_API_KEY / KBTA_EMBED_MODEL")
    if not settings.embed_base_url.rstrip("/").endswith("/v1"):
        raise PreflightError("KBTA_EMBED_BASE_URL 须写到 /v1 结尾（程序会补 /embeddings）")
    if not settings.llm_configured:
        raise PreflightError("问答模型未配置：.env 里需要 KBTA_LLM_BASE_URL / KBTA_LLM_API_KEY / KBTA_LLM_MODEL")
    try:
        with EmbeddingClient(settings) as client:
            vecs = client.embed(list(PROBE)).vectors
    except EmbeddingError as exc:
        raise PreflightError(f"向量端点不可用：{exc}") from exc
    dims = {len(v) for v in vecs}
    if dims != {expected_dim}:
        raise PreflightError(f"向量维度 {sorted(dims)} 与预期 {expected_dim} 不符")
    related, unrelated = cosine(vecs[0], vecs[1]), cosine(vecs[0], vecs[2])
    gap = related - unrelated
    if gap < MIN_PROBE_GAP:
        raise PreflightError(f"相关 / 无关探针相似度差 {gap:.4f} 小于 {MIN_PROBE_GAP}，端点输出不像真实语义向量")
    try:
        with LLMClient(settings) as llm:
            served = llm.chat([{"role": "user", "content": "只回复 OK"}], temperature=0.0).model
    except LLMError as exc:
        raise PreflightError(f"问答模型不可用：{exc}") from exc
    if served not in scoring.PRICING:
        raise PreflightError(f"接口实际服务模型 {served} 没有登记单价（evaluation/scoring.py PRICING）")
    log(f"端点自检通过：维度 {expected_dim}，相关 {related:.4f} / 无关 {unrelated:.4f}（差 {gap:.4f}）；"
        f"问答模型 {settings.llm_model} → 实际服务 {served}")
    return {"dim": expected_dim, "related": related, "unrelated": unrelated, "gap": gap, "served_model": served}


def prepare_db(settings: Settings, db_path: Path, log) -> tuple[Settings, dict[str, Any]]:
    # 每次评测会删掉并重建这个库：只认文件名以 eval 开头的库，且不能是演示库
    if db_path.resolve() == Path(settings.db_path).resolve() or not db_path.name.startswith("eval"):
        raise PreflightError(f"评测库 {db_path.name} 会被删掉重建：文件名须以 eval 开头，且不能是演示库 KBTA_DB_PATH")
    for suffix in ("", "-wal", "-shm", "-journal"):
        p = Path(f"{db_path}{suffix}")
        if p.exists():
            p.unlink()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    eval_settings = dataclasses.replace(settings, db_path=db_path)
    summary = build_index(eval_settings, CORPUS_DIR, force=True, log=log)
    if summary.embedded != summary.chunks:
        raise PreflightError("评测索引没有全部重新向量化")
    return eval_settings, {"documents": summary.documents, "chunks": summary.chunks, "dim": summary.dim,
                           "model": summary.model}


def chunk_texts(db_path: Path) -> dict[str, str]:
    conn = connect(db_path)
    try:
        with read_tx(conn):
            return {r["chunk_id"]: r["content"] for r in conn.execute("SELECT chunk_id, content FROM kb_chunks")}
    finally:
        conn.close()


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="全量评测：60 道有答案题 + 20 道文档外题")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--db", type=Path, default=EVAL_DB, help="评测专用库（每次重建），默认 data/eval-run.db")
    parser.add_argument("--results", type=Path, default=report.RESULTS_DIR)
    parser.add_argument("--expected-dim", type=int, default=1024, help="向量维度预期值（bge-m3 为 1024）")
    parser.add_argument("--no-readme", action="store_true", help="不刷新 README 数字表")
    parser.add_argument("--render-only", action="store_true",
                        help="不重跑，只按已有 results/eval-report.json 重新渲染报告 md 与 README 数字表")
    args = parser.parse_args(argv)

    def log(msg: str) -> None:
        print(msg, flush=True)

    if args.render_only:
        data = report.load_report(args.results)
        if data is None:
            log("没有 results/eval-report.json，先完整跑一次评测")
            return 2
        md = report.render_markdown(data)
        (Path(args.results) / report.REPORT_MD).write_text(md + "\n", encoding="utf-8", newline="\n")
        if not args.no_readme and Path(args.results).resolve() == report.RESULTS_DIR.resolve():
            log("README 数字表已刷新" if report.update_readme(data) else "README 里没有数字表标记，未改")
        log(f"已按运行 {data['meta']['run_id']} 的数据重新渲染")
        return 0

    started_at, t_start = _now(), time.monotonic()
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    settings = load_settings()
    dataset = load_dataset(args.dataset)
    try:
        pre = preflight(settings, args.expected_dim, log)
        eval_settings, index = prepare_db(settings, args.db.resolve(), log)
    except (PreflightError, EmbeddingError) as exc:
        log(f"评测未开跑：{exc}")
        return 2
    texts = chunk_texts(eval_settings.db_path)

    cur: dict[str, Any] = {}

    def qa_fn(question: str, requester: str, *, settings: Settings, trace=None, **kw: Any) -> dict[str, Any]:
        def tr(step: str, payload: dict[str, Any]) -> None:
            if step == "llm_call":
                cur["llm_calls"] += 1
                cur["model"] = payload.get("model") or cur.get("model")
            if trace is not None:
                trace(step, payload)

        result = qa_agent.answer(question, requester, settings=settings, trace=tr, **kw)
        cur["qa_done"] = time.monotonic()
        return result

    rt = build_runtime(eval_settings, clock=SystemClock(), qa_fn=qa_fn)
    judge_usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cny": 0.0, "model": None}
    judge_client = LLMClient(settings)
    records: list[dict[str, Any]] = []
    try:
        for n, item in enumerate(dataset.items, start=1):
            attempts = 0
            cur.clear()
            cur.update({"llm_calls": 0, "model": None})  # 模型调用次数跨重试累计，重试前失败的调用也算
            while True:
                attempts += 1
                cur["qa_done"] = None
                t0 = time.monotonic()
                result = rt.desk.ask(item.question, f"评测-{item.id}", channel="eval")
                t1 = time.monotonic()
                if result.get("ok") or result.get("error_code") not in RETRY_CODES or attempts >= 3:
                    break
                log(f"  {item.id} 第 {attempts} 次出错 {result.get('error_code')}，5 秒后重试")
                time.sleep(5)
            ticket = result.get("ticket") if isinstance(result.get("ticket"), dict) else None
            create_s = (t1 - cur["qa_done"]) if ticket and ticket.get("action") == "created" and cur["qa_done"] else None
            judge = judge_error = None
            if item.type == "answerable" and result.get("ok") and result.get("answered"):
                for _ in range(3):
                    try:
                        reply = judge_client.chat(scoring.judge_messages(item, result["answer"]), temperature=0.0)
                    except LLMError as exc:
                        judge_error = f"裁判调用失败：{exc}"
                        continue
                    judge_usage["calls"] += 1
                    judge_usage["model"] = reply.model
                    judge_usage["input_tokens"] += reply.input_tokens or 0
                    judge_usage["output_tokens"] += reply.output_tokens or 0
                    judge_usage["cny"] += scoring.cost_cny(reply.model, reply.input_tokens or 0, reply.output_tokens or 0)
                    try:
                        judge = scoring.parse_judge(reply.text, len(item.key_points))
                        judge_error = None
                        break
                    except ValueError as exc:
                        judge_error = f"裁判输出解析失败：{exc}"
            rec = scoring.score_item(
                item, result, served_model=cur["model"] or pre["served_model"], llm_calls=cur["llm_calls"],
                latency_s=t1 - t0, ticket_create_s=create_s, chunk_text=texts,
                intent=route_intent(item.question)[0], judge=judge, judge_error=judge_error, attempts=attempts)
            records.append(rec)
            state = ("错误 " + str(rec["error_code"])) if not rec["ok"] else ("作答" if rec["answered"] else f"拒答/{rec['gate']}")
            extra = (f"要点 {rec['points_hit']}/{rec['points_total']}" if item.type == "answerable"
                     else ("建单 " + rec["ticket"]["ticket_id"] if rec["routing_ok"] else "未按预期建单"))
            log(f"[{n:02d}/{len(dataset.items)}] {item.id} {state} {extra} {rec['latency_s']:.2f}s")
    finally:
        judge_client.close()

    summary = scoring.summarize(records)
    answerable_ids = [i.id for i in dataset.of_type("answerable")]
    spot = sorted(random.Random(SPOT_CHECK_SEED).sample(answerable_ids, max(1, round(len(answerable_ids) * 0.2))))
    meta = {
        "run_id": run_id, "started_at": started_at, "finished_at": _now(),
        "duration_s": time.monotonic() - t_start,
        "dataset_version": dataset.version, "dataset_created": dataset.created, "dataset_method": dataset.method,
        "dataset_method_short": "施工方依据 12 篇合成文档人工编写", "fiction_note": dataset.fiction_note,
        "counts": summary["counts"],
        "llm_model_configured": settings.llm_model, "llm_model_served": pre["served_model"],
        "judge_model_served": judge_usage["model"] or pre["served_model"],
        "embed_model": index["model"], "embed_dim": index["dim"],
        "embed_endpoint_kind": endpoint_kind(settings.embed_base_url),
        "index_documents": index["documents"], "index_chunks": index["chunks"],
        "preflight": {k: pre[k] for k in ("dim", "related", "unrelated", "gap")},
        "qa_min_score": settings.qa_min_score, "qa_top_k": settings.qa_top_k,
        "pricing_basis": scoring.PRICING_BASIS, "judge": judge_usage, "spot_check": spot,
    }
    data = {"meta": meta, "headline": scoring.headline(summary, settings.qa_top_k), "summary": summary,
            "records": records}
    paths = report.write_reports(data, args.results)
    if not args.no_readme and Path(args.results).resolve() == report.RESULTS_DIR.resolve():
        updated = report.update_readme(data)
        log("README 数字表已刷新" if updated else "README 里没有数字表标记，未改")
    log("")
    for h in data["headline"]:
        log(f"{h['label']}：{h['value']}（{h['sample']}）")
    log(f"报告：{paths['md']}")
    return 0 if summary["counts"]["errors"] == 0 else 1


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    return run(argv)
