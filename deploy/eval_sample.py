r"""部署联调抽测：用 deploy/data 索引 + 本机小模型向量服务 + 主线问答链路（真调问答模型）跑五期评测集抽样题，
并与主线 bge-m3 那一轮全量评测（results/eval-report.json）逐题对比。

用法（在仓库根目录，主线虚拟环境；先起好 deploy/embed_server.py、跑过 deploy/rebuild_index.py）：
    python deploy/eval_sample.py --out <结果 JSON 路径>

抽题：有答案题、文档外题各抽 10 道，用固定种子 random.Random(20261212).sample 从题集原顺序里抽，种子写死在本文件，
开跑前就定好，不按结果换种子、不挑题。
口径与主线评测运行器（src/kbta/evaluation/runner.py）一致：同一 preflight 自检（维度、探针相似度差、问答模型实际服务名）、
同一 ServiceDesk.ask 服务函数、同一重试规则（端点 / 模型临时错误最多重试 2 次，拒答与作答不重试）、同一 LLM 裁判与计分
（scoring.score_item / summarize）。拒答阈值与 top-k 用主线配置（KBTA_QA_MIN_SCORE / KBTA_QA_TOP_K），本脚本不改。
不同之处只有两点：向量端点换成本机小模型服务；索引不重建，而是把 deploy/data 索引的 kb_chunks 原样拷进临时评测库
（工单表为空，跑完即删），所以评测建的工单不进部署库。不刷新 README、不写 results/。
问答模型凭据从仓库 .env 读，只在本进程内用，不写进任何输出。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
try:
    import kbta  # noqa: F401
except ImportError:
    sys.path.insert(0, str(ROOT / "src"))

from kbta.agent import qa_agent  # noqa: E402
from kbta.agent.desk import route_intent  # noqa: E402
from kbta.agent.llm import LLMClient, LLMError  # noqa: E402
from kbta.clock import SystemClock  # noqa: E402
from kbta.config import Settings, load_settings  # noqa: E402
from kbta.data.db import connect  # noqa: E402
from kbta.evaluation import scoring  # noqa: E402
from kbta.evaluation.dataset import load_dataset  # noqa: E402
from kbta.evaluation.runner import RETRY_CODES, PreflightError, chunk_texts, preflight  # noqa: E402
from kbta.runtime import build_runtime  # noqa: E402

SEED = 20261212
N_ANSWERABLE = 10
N_OUT_OF_KB = 10
MODEL = "bge-small-zh-v1.5"
DIM = 512
DEPLOY_DB = ROOT / "deploy" / "data" / "kbta.db"
M3_REPORT = ROOT / "results" / "eval-report.json"


def sample_ids(dataset) -> list[str]:
    rng = random.Random(SEED)
    ans = [i.id for i in dataset.of_type("answerable")]
    oob = [i.id for i in dataset.of_type("out_of_kb")]
    return sorted(rng.sample(ans, N_ANSWERABLE)) + sorted(rng.sample(oob, N_OUT_OF_KB))


def copy_index(src: Path, dst: Path) -> int:
    """建空的评测库（主线建表逻辑），再把部署索引的 kb_chunks 原样拷进来。"""
    connect(dst).close()
    conn = sqlite3.connect(f"file:{dst.as_posix()}", uri=True)
    try:
        conn.execute("ATTACH DATABASE ? AS src", (f"file:{src.as_posix()}?mode=ro",))
        with conn:
            conn.execute("INSERT INTO kb_chunks SELECT * FROM src.kb_chunks")
        n = conn.execute("SELECT COUNT(*) FROM kb_chunks").fetchone()[0]
        conn.execute("DETACH DATABASE src")
    finally:
        conn.close()
    return n


def check_index(src: Path, expected_chunks: int = 132) -> None:
    """开跑前（任何付费调用之前）核对部署索引：块数、模型名、维度都对才往下走。"""
    if not src.is_file():
        raise PreflightError(f"部署索引不存在：{src}（先跑 deploy/rebuild_index.py）")
    conn = sqlite3.connect(f"file:{src.as_posix()}?mode=ro", uri=True)
    try:
        n, models, dims = conn.execute(
            "SELECT COUNT(*), GROUP_CONCAT(DISTINCT model), GROUP_CONCAT(DISTINCT dim) FROM kb_chunks").fetchone()
    finally:
        conn.close()
    if (n, models, str(dims)) != (expected_chunks, MODEL, str(DIM)):
        raise PreflightError(f"部署索引不对：{n} 块、模型 {models}、维度 {dims}，预期 {expected_chunks} / {MODEL} / {DIM}")


def run_items(settings: Settings, items, served_model: str, log) -> list[dict[str, Any]]:
    """逐题跑；与 runner.run 的逐题循环同一写法。"""
    texts = chunk_texts(settings.db_path)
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

    rt = build_runtime(settings, clock=SystemClock(), qa_fn=qa_fn)
    judge_client = LLMClient(settings)
    records = []
    try:
        for n, item in enumerate(items, start=1):
            attempts = 0
            cur.clear()
            cur.update({"llm_calls": 0, "model": None})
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
                    try:
                        judge = scoring.parse_judge(reply.text, len(item.key_points))
                        judge_error = None
                        break
                    except ValueError as exc:
                        judge_error = f"裁判输出解析失败：{exc}"
            rec = scoring.score_item(
                item, result, served_model=cur["model"] or served_model, llm_calls=cur["llm_calls"],
                latency_s=t1 - t0, ticket_create_s=create_s, chunk_text=texts,
                intent=route_intent(item.question)[0], judge=judge, judge_error=judge_error, attempts=attempts)
            records.append(rec)
            state = ("错误 " + str(rec["error_code"])) if not rec["ok"] else (
                "作答" if rec["answered"] else f"拒答/{rec['gate']}")
            extra = (f"要点 {rec['points_hit']}/{rec['points_total']}" if item.type == "answerable"
                     else ("建单 " + rec["ticket"]["ticket_id"] if rec["routing_ok"] else "未按预期建单"))
            log(f"[{n:02d}/{len(items)}] {item.id} {state} {extra} top={rec['top_score']} {rec['latency_s']:.2f}s")
    finally:
        judge_client.close()
    return records


def outcome(rec: dict[str, Any] | None) -> str:
    if rec is None:
        return "—"
    if not rec["ok"]:
        return f"错误 {rec['error_code']}"
    if rec["type"] == "answerable":
        if not rec["answered"]:
            return f"误拒答（{rec['gate']}）"
        return "答对" if rec["correct"] else f"答错（要点 {rec['points_hit']}/{rec['points_total']}）"
    if rec["answered"]:
        return "误作答"
    return f"拒答建单（{rec['gate']}）" if rec["routing_ok"] else f"拒答未建单（{rec['gate']}）"


def compare(records: list[dict[str, Any]], m3: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for r in records:
        o = m3.get(r["id"])
        rows.append({
            "id": r["id"], "type": r["type"], "control": r["control"], "question": r["question"],
            "expected_docs": r["expected_docs"],
            "small": outcome(r), "m3": outcome(o),
            "small_ok": bool(r["correct"]) if r["type"] == "answerable" else bool(r["routing_ok"]),
            "m3_ok": (bool(o["correct"]) if r["type"] == "answerable" else bool(o["routing_ok"])) if o else None,
            "small_top": r["top_score"], "m3_top": o["top_score"] if o else None,
            "small_top1_doc": r["retrieval_top1_doc"], "m3_top1_doc": o["retrieval_top1_doc"] if o else None,
            "small_hit": r["retrieval_hit"], "m3_hit": o["retrieval_hit"] if o else None,
            "small_answer": r["answer"] if r["answered"] else None,
            "small_refusal": r["refusal_reason"],
        })
    return rows


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="部署联调抽测（小模型索引 + 真实问答链路），与 bge-m3 口径逐题对比")
    parser.add_argument("--embed-url", default="http://127.0.0.1:8090/v1")
    parser.add_argument("--index", type=Path, default=DEPLOY_DB, help="部署索引库，默认 deploy/data/kbta.db")
    parser.add_argument("--m3-report", type=Path, default=M3_REPORT)
    parser.add_argument("--out", type=Path, required=True, help="结果 JSON 写到哪里")
    args = parser.parse_args(argv)

    def log(msg: str) -> None:
        print(msg, flush=True)

    import os
    token = os.environ.get("KBTA_EMBED_SERVER_TOKEN") or "local-no-token"
    base = load_settings()
    settings = dataclasses.replace(base, embed_base_url=args.embed_url.rstrip("/"), embed_api_key=token,
                                   embed_model=MODEL, embed_timeout=60.0, embed_batch_size=16)
    dataset = load_dataset()
    ids = sample_ids(dataset)
    by_id = {i.id: i for i in dataset.items}
    items = [by_id[i] for i in ids]
    log(f"抽题（种子 {SEED}）：有答案 {', '.join(ids[:N_ANSWERABLE])}；文档外 {', '.join(ids[N_ANSWERABLE:])}")
    log(f"拒答阈值 {settings.qa_min_score}，top-k {settings.qa_top_k}（主线配置，未改）")
    try:
        check_index(args.index.resolve())
        pre = preflight(settings, DIM, log)
    except PreflightError as exc:
        log(f"抽测未开跑：{exc}")
        return 2
    m3_data = json.loads(args.m3_report.read_text(encoding="utf-8"))
    m3 = {r["id"]: r for r in m3_data["records"]}

    with tempfile.TemporaryDirectory(prefix="kbta-deploy-eval-", ignore_cleanup_errors=True) as tmp:
        db = Path(tmp) / "eval-deploy.db"
        n = copy_index(args.index.resolve(), db)
        log(f"临时评测库：拷入部署索引 {n} 块（工单表为空，跑完即删）")
        started = time.monotonic()
        records = run_items(dataclasses.replace(settings, db_path=db), items, pre["served_model"], log)
        duration = time.monotonic() - started

    small = scoring.summarize(records)
    m3_sub = scoring.summarize([m3[i] for i in ids])
    rows = compare(records, m3)
    out = {
        "seed": SEED, "ids": ids, "embed_model": MODEL, "embed_dim": DIM,
        "qa_min_score": settings.qa_min_score, "qa_top_k": settings.qa_top_k,
        "preflight": {k: pre[k] for k in ("dim", "related", "unrelated", "gap", "served_model")},
        "m3_run_id": m3_data["meta"]["run_id"], "duration_s": round(duration, 1),
        "small_summary": small, "m3_subset_summary": m3_sub, "compare": rows, "records": records,
    }
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    a, ma = small["answer"], m3_sub["answer"]
    rf, mrf = small["refusal"], m3_sub["refusal"]
    log("")
    log(f"小模型：有答案 答对 {a['correct']}/{a['total']}（误拒答 {a['misrefused']}），"
        f"检索命中 {small['retrieval']['hit']}/{small['retrieval']['total']}；文档外 正确拒答建单 {rf['correct']}/{rf['total']}"
        f"（误作答 {rf['answered_wrongly']}，闸门 {rf['gates']}）；错误 {small['counts']['errors']}")
    log(f"bge-m3 同 20 题（运行 {m3_data['meta']['run_id']}）：答对 {ma['correct']}/{ma['total']}，"
        f"检索命中 {m3_sub['retrieval']['hit']}/{m3_sub['retrieval']['total']}；正确拒答建单 {mrf['correct']}/{mrf['total']}"
        f"（闸门 {mrf['gates']}）")
    for r in rows:
        mark = "" if r["small_ok"] == r["m3_ok"] else "  ← 不一致"
        log(f"  {r['id']} 小模型 {r['small']} top={r['small_top']} | m3 {r['m3']} top={r['m3_top']}{mark}")
    log(f"结果：{args.out}")
    return 0 if small["counts"]["errors"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
