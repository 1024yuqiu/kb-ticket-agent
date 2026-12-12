r"""部署配置全量评测：五期正式评测运行器（src/kbta/evaluation/runner.py）原样跑 80 题，跑两轮，按开跑前写定的规则取正式口径。

用法（在仓库根目录，主线虚拟环境；先起好 deploy/embed_server.py，并跑过 calibrate_threshold.py）：
    python deploy/eval_full.py run --round 1 --out-dir deploy/results/<目录>
    python deploy/eval_full.py run --round 2 --out-dir deploy/results/<目录>
    python deploy/eval_full.py pick --out-dir deploy/results/<目录>

run：部署配置全部走环境变量（与 deploy/README 第 5 步同一组 KBTA_EMBED_* / KBTA_DB_PATH / KBTA_QA_MIN_SCORE），本脚本只核对、不改：
  向量模型须为 bge-small-zh-v1.5、端点须在本机、KBTA_DB_PATH 须为 deploy/data/kbta.db、
  KBTA_QA_MIN_SCORE 须等于同目录 calibration.json 里重标出的阈值；任何一项不对就不开跑（不花钱）。
  之后调 runner.run 原样跑（同一 preflight、每轮把 corpus 全部块重新向量化进一次性评测库、同一重试规则、同一 LLM 裁判与计分），
  结果写 <目录>/round-<N>/；不写主线 results/、不刷新 README。
  跑完核对这轮评测库的 132 块与 deploy/data 部署索引逐块一致（块号、送嵌文本哈希、模型、维度、向量字节），
  核对结果写 <目录>/round-<N>/index-check.json；评测库放系统临时目录，跑完即删。
pick：两轮都跑完才取。取「略低一轮」的规则开跑前写定：依次比 答对题数 → 拒答正确数 → 检索 top-5 命中数 → 引用正确数，
  先出现更少的那轮为正式口径；都相同再比每问成本，高的那轮为正式口径；仍全相同取第 2 轮。
  并与主线 bge-m3 正式成绩（results/eval-report.json，只读）逐项、逐题对照，写 <目录>/official.json。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
try:
    import kbta  # noqa: F401
except ImportError:
    sys.path.insert(0, str(ROOT / "src"))

from kbta.config import load_settings  # noqa: E402
from kbta.evaluation import runner  # noqa: E402

sys.path.insert(0, str(ROOT / "deploy"))
from eval_sample import DEPLOY_DB, DIM, MODEL, check_index  # noqa: E402

M3_REPORT = ROOT / "results" / "eval-report.json"


def _rows(db: Path) -> dict[str, tuple]:
    conn = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        return {r[0]: r[1:] for r in conn.execute(
            "SELECT chunk_id, doc_id, chunk_idx, section_path, content, embed_sha256, model, dim, embedding FROM kb_chunks")}
    finally:
        conn.close()


def index_check(eval_db: Path, deploy_db: Path) -> dict:
    a, b = _rows(eval_db), _rows(deploy_db)
    same_ids = set(a) == set(b)
    diff_text = [k for k in a if k in b and a[k][:7] != b[k][:7]]
    diff_vec = [k for k in a if k in b and a[k][7] != b[k][7]]
    return {"eval_chunks": len(a), "deploy_chunks": len(b), "same_chunk_ids": same_ids,
            "text_or_meta_diff": diff_text, "vector_bytes_diff": diff_vec,
            "identical": same_ids and not diff_text and not diff_vec}


def cmd_run(args) -> int:
    out_dir = args.out_dir.resolve()
    cal = json.loads((out_dir / "calibration.json").read_text(encoding="utf-8"))
    s = load_settings()
    host = (urlparse(s.embed_base_url or "").hostname or "").lower()
    problems = []
    if cal.get("threshold") is None:
        problems.append("calibration.json 没有出阈值")
    if s.qa_min_score != cal.get("threshold"):
        problems.append(f"KBTA_QA_MIN_SCORE={s.qa_min_score}，与重标值 {cal.get('threshold')} 不一致")
    if s.embed_model != MODEL:
        problems.append(f"KBTA_EMBED_MODEL={s.embed_model}，应为 {MODEL}")
    if host not in ("127.0.0.1", "localhost"):
        problems.append("KBTA_EMBED_BASE_URL 不是本机向量服务")
    if Path(s.db_path).resolve() != DEPLOY_DB.resolve():
        problems.append("KBTA_DB_PATH 不是 deploy/data/kbta.db")
    if problems:
        for p in problems:
            print("不开跑：" + p, flush=True)
        return 2
    try:
        check_index(DEPLOY_DB)
    except runner.PreflightError as exc:
        print(f"不开跑：{exc}", flush=True)
        return 2
    print(f"部署配置核对通过：{MODEL} @ 本机，KBTA_DB_PATH=deploy/data/kbta.db，KBTA_QA_MIN_SCORE={s.qa_min_score}，"
          f"top-k {s.qa_top_k}；第 {args.round} 轮", flush=True)
    round_dir = out_dir / f"round-{args.round}"
    if (round_dir / "eval-report.json").exists():
        print(f"不开跑：{round_dir} 已有结果，不覆盖", flush=True)
        return 2
    tmp = Path(tempfile.mkdtemp(prefix="kbta-eval-full-"))
    try:
        db = tmp / f"eval-round{args.round}.db"
        rc = runner.run(["--db", str(db), "--results", str(round_dir), "--expected-dim", str(DIM), "--no-readme"])
        if db.exists():
            chk = index_check(db, DEPLOY_DB)
            (round_dir / "index-check.json").write_text(json.dumps(chk, ensure_ascii=False, indent=2) + "\n",
                                                        encoding="utf-8", newline="\n")
            print(f"评测库与部署索引逐块核对：{'一致' if chk['identical'] else '不一致'}"
                  f"（{chk['eval_chunks']} / {chk['deploy_chunks']} 块）", flush=True)
            if not chk["identical"]:
                rc = rc or 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return rc


def _key(data: dict) -> tuple:
    s = data["summary"]
    return (s["answer"]["correct"], s["refusal"]["correct"], s["retrieval"]["hit"], s["citation"]["hit"],
            -s["cost"]["qa_cny_per"])


def classify(r: dict) -> str:
    """有答案题答错的错因（只看本轮记录）。"""
    if not r["ok"]:
        return f"运行错误 {r['error_code']}"
    expected = set(r["expected_docs"])
    top5 = {x["doc_id"] for x in r["retrieval"]}
    if not r["answered"]:
        where = "应命中文档在 top-5" if r["retrieval_hit"] else "应命中文档不在 top-5"
        return f"误拒答（{r['gate']}，{where}）"
    if not r["retrieval_hit"]:
        return "检索未命中（top-5 无应命中文档）"
    if not expected <= top5:
        return "召回不全（多文档题只召回部分应命中文档），漏要点"
    return "检索已命中，作答漏要点"


def _brief(r: dict | None) -> dict | None:
    if r is None:
        return None
    ok = bool(r["correct"]) if r["type"] == "answerable" else bool(r["routing_ok"])
    return {"ok": ok, "answered": r["answered"], "gate": r["gate"], "top_score": r["top_score"],
            "top1_doc": r["retrieval_top1_doc"], "hit": r["retrieval_hit"],
            "points": f"{r['points_hit']}/{r['points_total']}" if r["type"] == "answerable" else None,
            "cause": classify(r) if r["type"] == "answerable" and not ok else None}


def cmd_pick(args) -> int:
    out_dir = args.out_dir.resolve()
    rounds = {}
    for n in (1, 2):
        p = out_dir / f"round-{n}" / "eval-report.json"
        if not p.exists():
            print(f"第 {n} 轮还没跑完，不取", flush=True)
            return 2
        rounds[n] = json.loads(p.read_text(encoding="utf-8"))
    official = 1 if _key(rounds[1]) < _key(rounds[2]) else 2
    m3 = json.loads(M3_REPORT.read_text(encoding="utf-8"))
    m3_by = {r["id"]: r for r in m3["records"]}
    by = {n: {r["id"]: r for r in d["records"]} for n, d in rounds.items()}
    items = []
    for r in rounds[official]["records"]:
        rid = r["id"]
        items.append({"id": rid, "type": r["type"], "question": r["question"], "expected_docs": r["expected_docs"],
                      "m3": _brief(m3_by.get(rid)), "round_1": _brief(by[1].get(rid)), "round_2": _brief(by[2].get(rid))})

    def head(d):
        return {h["key"]: {"label": h["label"], "value": h["value"], "sample": h["sample"], "basis": h["basis"]}
                for h in d["headline"]}

    out = {
        "rule": "依次比 答对题数 → 拒答正确数 → 检索 top-5 命中数 → 引用正确数，更少的那轮为正式口径；"
                "都相同再比每问成本，高的那轮为正式；仍全相同取第 2 轮（开跑前写定）",
        "official_round": official,
        "rounds": {n: {"run_id": d["meta"]["run_id"], "qa_min_score": d["meta"]["qa_min_score"],
                       "embed_model": d["meta"]["embed_model"], "embed_dim": d["meta"]["embed_dim"],
                       "counts": d["summary"]["counts"], "headline": head(d), "judge": d["meta"]["judge"]}
                   for n, d in rounds.items()},
        "m3": {"run_id": m3["meta"]["run_id"], "qa_min_score": m3["meta"]["qa_min_score"],
               "embed_model": m3["meta"]["embed_model"], "headline": head(m3)},
        "items": items,
        "m3_right_small_wrong": {n: [i["id"] for i in items if i["m3"] and i["m3"]["ok"] and not i[f"round_{n}"]["ok"]]
                                 for n in (1, 2)},
        "small_right_m3_wrong": {n: [i["id"] for i in items if i["m3"] and not i["m3"]["ok"] and i[f"round_{n}"]["ok"]]
                                 for n in (1, 2)},
    }
    (out_dir / "official.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8", newline="\n")
    print(f"正式口径取第 {official} 轮（运行 {rounds[official]['meta']['run_id']}）", flush=True)
    for key in ("answer_accuracy", "retrieval_hit", "citation_accuracy", "refusal_accuracy", "routing_accuracy", "qa_cost"):
        print(f"  {out['m3']['headline'][key]['label']}：m3 {out['m3']['headline'][key]['value']} | "
              f"第1轮 {out['rounds'][1]['headline'][key]['value']} | 第2轮 {out['rounds'][2]['headline'][key]['value']}",
              flush=True)
    for n in (1, 2):
        print(f"  第 {n} 轮 m3 对小模型错：{out['m3_right_small_wrong'][n]}；小模型对 m3 错：{out['small_right_m3_wrong'][n]}",
              flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="部署配置全量评测（两轮）与正式口径选取")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--round", type=int, choices=(1, 2), required=True)
    p_run.add_argument("--out-dir", type=Path, required=True)
    p_pick = sub.add_parser("pick")
    p_pick.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    return cmd_run(args) if args.cmd == "run" else cmd_pick(args)


if __name__ == "__main__":
    sys.exit(main())
