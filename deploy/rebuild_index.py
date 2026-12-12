r"""用本机小模型向量服务（deploy/embed_server.py）重建部署用索引，落到 deploy/data/，不碰主线数据。

用法（在仓库根目录，用主线虚拟环境；先起好 embed_server）：
    python deploy/rebuild_index.py                                   # 写 deploy/data/kbta.db
    python deploy/rebuild_index.py --embed-url http://127.0.0.1:8091/v1
    python deploy/rebuild_index.py --incremental                     # 送嵌文本与模型都没变的块沿用旧向量

做的事：
1. 切块：调主线同一个 kbta.kb.indexer.collect_chunks（同一切分器、同一 600 字上限），应为 12 篇 / 132 块；
   若仓库里有主线 bge-m3 索引（data/kbta.db，只读打开），逐块核对块号、章节、原文与送嵌文本哈希是否一致，
   不一致就停（文档改过、主线索引没跟着重建时加 --allow-reference-diff）；
2. 端点自检：/healthz 的模型名与维度对上、相关 / 无关探针相似度差不小于 0.15，不过就停；
3. 调主线同一个 build_index 全量重新向量化（默认 --force 口径），写 deploy/data/ 下的库；
4. 落库后复核：块数、模型名唯一、维度唯一且等于预期、每个向量都是单位长度。

只认 deploy/data/ 目录下的库，指向主线 data/ 的库会直接拒绝。
向量端点地址、模型名只认本脚本参数（默认本机服务），不读仓库 .env 里的 KBTA_EMBED_*，
避免误用主线 bge-m3 端点；令牌取环境变量 KBTA_EMBED_SERVER_TOKEN（服务未设令牌时随便填一个占位值）。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DATA = ROOT / "deploy" / "data"
try:
    import kbta  # noqa: F401
except ImportError:  # 未做可编辑安装时，直接从源码目录导入
    sys.path.insert(0, str(ROOT / "src"))

import httpx  # noqa: E402

from kbta.config import ConfigError, load_settings  # noqa: E402
from kbta.kb.chunker import DEFAULT_MAX_CHARS  # noqa: E402
from kbta.kb.doc_index import CORPUS_DIR  # noqa: E402
from kbta.kb.embedding import EmbeddingClient, EmbeddingError, cosine, unpack_vector  # noqa: E402
from kbta.kb.indexer import _sha256, build_index, collect_chunks  # noqa: E402

DEFAULT_URL = "http://127.0.0.1:8090/v1"
DEFAULT_MODEL = "bge-small-zh-v1.5"
DEFAULT_DIM = 512
EXPECTED_CHUNKS = 132
MAIN_INDEX = ROOT / "data" / "kbta.db"
PROBE = ("出差住宿报销标准是多少",
         "差旅住宿费用按城市等级报销，一线城市每晚住宿费有上限",
         "今天晚饭吃红烧肉还是清蒸鱼")
MIN_PROBE_GAP = 0.15


class RebuildError(RuntimeError):
    pass


def guard_db_path(db: Path) -> Path:
    """只认 deploy/data/ 下的库（解析符号链接后再判断），主线 data/ 下的任何库都拒绝。
    部署机上 KBTA_DB_PATH 本来就指 deploy/data/kbta.db，所以这里不拿 KBTA_DB_PATH 当「主线库」比。"""
    db = db.resolve()
    if DEPLOY_DATA.resolve() not in db.parents:
        raise RebuildError(f"部署索引只能写在 deploy/data/ 下，当前：{db}")
    if (ROOT / "data").resolve() in db.parents or db == MAIN_INDEX.resolve():
        raise RebuildError("目标库在主线 data/ 目录下，拒绝覆盖")
    return db


def compare_with_main(chunks, reference: Path, log) -> dict:
    """只读打开主线索引，逐块比对切块结果；返回核对摘要。"""
    if not reference.is_file():
        log(f"未找到主线索引 {reference.name}，跳过逐块核对")
        return {"reference": None}
    conn = sqlite3.connect(f"file:{reference.as_posix()}?mode=ro", uri=True)
    try:
        rows = {r[0]: r[1:] for r in conn.execute(
            "SELECT chunk_id, section_path, content, embed_sha256, model, dim FROM kb_chunks")}
    finally:
        conn.close()
    mine = {c.chunk_id: (c.section_path, c.text, _sha256(c.embed_text)) for c in chunks}
    only_new = sorted(set(mine) - set(rows))
    only_old = sorted(set(rows) - set(mine))
    differ = sorted(cid for cid in set(mine) & set(rows) if mine[cid] != rows[cid][:3])
    models = sorted({(r[3], r[4]) for r in rows.values()})
    summary = {"reference": str(reference.relative_to(ROOT)), "reference_chunks": len(rows),
               "reference_models": models, "only_new": only_new, "only_reference": only_old,
               "differ": differ, "identical": not (only_new or only_old or differ)}
    log(f"与主线索引逐块核对（{summary['reference']}，{len(rows)} 块，模型/维度 {models}）："
        + ("块号、章节、原文、送嵌文本哈希全部一致" if summary["identical"]
           else f"新多出 {only_new}；主线独有 {only_old}；内容不同 {differ}"))
    return summary


def preflight(base_url: str, model: str, dim: int, settings, log) -> dict:
    url = base_url.rstrip("/")
    if not url.endswith("/v1"):
        raise RebuildError("--embed-url 须写到 /v1 结尾")
    health_url = url[: -len("/v1")] + "/healthz"
    try:
        with httpx.Client(timeout=10, trust_env=False) as http:  # 本机回环，不走代理
            health = http.get(health_url).json()
    except (httpx.HTTPError, ValueError) as exc:
        raise RebuildError(f"本机向量服务不可达（{type(exc).__name__}）：先起 deploy/embed_server.py") from exc
    if not health.get("ok") or health.get("model") != model or health.get("dim") != dim:
        raise RebuildError(f"向量服务状态不符：{json.dumps(health, ensure_ascii=False)}，预期 {model} / {dim} 维")
    with EmbeddingClient(settings) as client:
        result = client.embed(list(PROBE))
    if result.dim != dim:
        raise RebuildError(f"探针向量维度 {result.dim} ≠ {dim}")
    related, unrelated = cosine(result.vectors[0], result.vectors[1]), cosine(result.vectors[0], result.vectors[2])
    if related - unrelated < MIN_PROBE_GAP:
        raise RebuildError(f"相关 / 无关探针相似度差 {related - unrelated:.4f} 小于 {MIN_PROBE_GAP}")
    log(f"端点自检通过：{model}，维度 {dim}，相关 {related:.4f} / 无关 {unrelated:.4f}（差 {related - unrelated:.4f}）；"
        f"服务 RSS {health.get('rss_mb')} MB")
    return {"related": related, "unrelated": unrelated, "gap": related - unrelated}


def verify_db(db: Path, model: str, dim: int, expected: int) -> dict:
    conn = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        rows = conn.execute("SELECT chunk_id, model, dim, embedding FROM kb_chunks").fetchall()
    finally:
        conn.close()
    models = {r[1] for r in rows}
    dims = {r[2] for r in rows}
    bad_norm = [r[0] for r in rows if abs(math.sqrt(sum(x * x for x in unpack_vector(r[3]))) - 1.0) > 1e-3]
    bad_len = [r[0] for r in rows if len(r[3]) != dim * 4]
    problems = []
    if len(rows) != expected:
        problems.append(f"块数 {len(rows)} ≠ {expected}")
    if models != {model}:
        problems.append(f"模型名 {sorted(models)} ≠ {model}")
    if dims != {dim} or bad_len:
        problems.append(f"维度 {sorted(dims)}，向量长度不符 {bad_len[:5]}")
    if bad_norm:
        problems.append(f"非单位向量 {bad_norm[:5]}")
    if problems:
        raise RebuildError("落库复核不过：" + "；".join(problems))
    return {"chunks": len(rows), "model": model, "dim": dim}


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="用本机小模型向量服务重建部署用索引（deploy/data/）")
    parser.add_argument("--db", type=Path, default=DEPLOY_DATA / "kbta.db", help="默认 deploy/data/kbta.db")
    parser.add_argument("--embed-url", default=DEFAULT_URL, help=f"本机向量服务地址，默认 {DEFAULT_URL}")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--expected-dim", type=int, default=DEFAULT_DIM)
    parser.add_argument("--expected-chunks", type=int, default=EXPECTED_CHUNKS)
    parser.add_argument("--reference", type=Path, default=MAIN_INDEX, help="只读比对的主线索引，默认 data/kbta.db")
    parser.add_argument("--incremental", action="store_true", help="沿用未变块的旧向量（默认全部重新向量化）")
    parser.add_argument("--allow-reference-diff", action="store_true",
                        help="切块与主线索引不一致时只记录、不停（文档改过而主线索引未重建时用）")
    parser.add_argument("--summary-json", type=Path, help="把核对摘要另存为 JSON")
    args = parser.parse_args(argv)

    def log(msg: str) -> None:
        print(msg, flush=True)

    try:
        # 主线配置只用来拿默认值与 KBTA_DB_PATH（用于防覆盖）；向量端点三项全部改成本脚本的参数
        base = load_settings()
        db = guard_db_path(args.db)
        token = os.environ.get("KBTA_EMBED_SERVER_TOKEN") or "local-no-token"
        settings = dataclasses.replace(base, db_path=db, embed_base_url=args.embed_url.rstrip("/"),
                                       embed_api_key=token, embed_model=args.model,
                                       embed_timeout=120.0, embed_batch_size=16)
        documents, chunks = collect_chunks(CORPUS_DIR, DEFAULT_MAX_CHARS)
        log(f"切块（主线同一切分器、上限 {DEFAULT_MAX_CHARS} 字）：{documents} 篇 → {len(chunks)} 块")
        if len(chunks) != args.expected_chunks:
            raise RebuildError(f"切块数 {len(chunks)} 与预期 {args.expected_chunks} 不一致，先查清原因")
        parity = compare_with_main(chunks, args.reference.resolve(), log)
        if parity.get("reference") and not parity["identical"] and not args.allow_reference_diff:
            raise RebuildError("切块结果与主线索引不一致（见上一行明细）；文档确实改过、主线索引未重建时加 "
                               "--allow-reference-diff 重跑")
        probe = preflight(settings.embed_base_url, args.model, args.expected_dim, settings, log)
        db.parent.mkdir(parents=True, exist_ok=True)
        summary = build_index(settings, CORPUS_DIR, force=not args.incremental, log=log)
        checked = verify_db(db, args.model, args.expected_dim, args.expected_chunks)
        log(f"落库复核通过：{checked['chunks']} 块 / 模型 {checked['model']} / 维度 {checked['dim']} / 全部单位向量；"
            f"库：{db.relative_to(ROOT)}")
    except (RebuildError, ConfigError, EmbeddingError, ValueError) as exc:
        print(f"重建失败：{exc}", file=sys.stderr)
        return 1
    if args.summary_json:
        args.summary_json.write_text(json.dumps({
            "documents": documents, "chunks": len(chunks), "parity": parity, "probe": probe,
            "index": dataclasses.asdict(summary), "verify": checked}, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
