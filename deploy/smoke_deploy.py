r"""部署联调冒烟：真实 MCP 服务子进程（stdio）+ 部署索引 + 本机小模型向量服务 + 真实问答模型。

用法（在仓库根目录，主线虚拟环境；先起好 deploy/embed_server.py、跑过 deploy/rebuild_index.py）：
    python deploy/smoke_deploy.py
    python deploy/smoke_deploy.py --embed-url http://127.0.0.1:8091/v1

把 deploy/data/kbta.db 的索引拷进临时库再起 MCP 服务（拒答会建单，不往部署库里写测试工单）；
MCP 子进程的向量端点三项由本脚本按部署口径设置（本机服务、bge-small-zh-v1.5），问答模型凭据由子进程自己从
仓库 .env 读，本脚本不经手。核对：13 个工具、kb_search 用小模型索引且 top-1 命中、kb_get_doc 取块、
kb_answer 有答案题带出处作答、文档外题拒答并自动建单、向量模型配错时报 INDEX_MODEL_MISMATCH 而不是乱答。
退出码 0 表示全部通过。会真调问答模型 2 次左右（按 deepseek-flash 单价不到 1 分钱）。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import kbta  # noqa: F401
except ImportError:
    sys.path.insert(0, str(ROOT / "src"))

from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402

from eval_sample import DEPLOY_DB, DIM, MODEL, copy_index  # noqa: E402

ANSWERABLE = "出差住宿报销标准是多少？"
OUT_OF_KB = "会议室投影仪的灯泡是什么型号？"
failures: list[str] = []


def check(name: str, ok: bool, detail: Any = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + ("" if ok else f" :: {str(detail)[:500]}"))
    if not ok:
        failures.append(name)


async def call(session: ClientSession, tool: str, **args: Any) -> dict[str, Any]:
    result = await session.call_tool(tool, args)
    if result.isError:
        raise RuntimeError(f"{tool} 协议层报错：{result.content}")
    return result.structuredContent if result.structuredContent is not None else json.loads(result.content[0].text)


async def run(env: dict[str, str], wrong_model_env: dict[str, str]) -> None:
    params = StdioServerParameters(command=sys.executable, args=["-m", "kbta.mcp_server"], env=env)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = {t.name for t in (await session.list_tools()).tools}
            check("MCP 服务起得来、列出 13 个工具", len(tools) == 13 and {"kb_search", "kb_answer"} <= tools, tools)

            s = await call(session, "kb_search", query=ANSWERABLE, top_k=5)
            top = (s.get("results") or [{}])[0]
            print(f"kb_search：model={s.get('model')} dim={s.get('dim')} top1={top.get('chunk_id')} "
                  f"{top.get('section')} score={top.get('score')}")
            check("kb_search 走小模型索引（bge-small-zh-v1.5 / 512 维），top-1 命中差旅文档 doc-02",
                  s.get("ok") and s["model"] == MODEL and s["dim"] == DIM and top.get("doc_id") == "doc-02", s)

            doc = await call(session, "kb_get_doc", doc_id=top.get("doc_id", "doc-02"),
                             chunk_idx=int(str(top.get("chunk_id", "doc-02#00")).split("#")[1]))
            check("kb_get_doc 按检索结果取回同一块原文", doc.get("ok") and doc["chunk"]["content"] == top.get("snippet"), doc)

            a = await call(session, "kb_answer", question=ANSWERABLE, requester="部署冒烟-甲")
            print(f"kb_answer（有答案）：answered={a.get('answered')} 引用={[c['chunk_id'] for c in a.get('citations') or []]}"
                  f"\n  回答：{(a.get('answer') or '')[:200]}")
            check("kb_answer 有答案题：真调问答模型作答、带出处、引用来自 doc-02、不建单",
                  a.get("ok") and a.get("answered") and a.get("citations")
                  and any(c["doc_id"] == "doc-02" for c in a["citations"]) and not a.get("ticket")
                  and (a.get("usage") or {}).get("input_tokens", 0) > 0, a)

            r = await call(session, "kb_answer", question=OUT_OF_KB, requester="部署冒烟-乙")
            print(f"kb_answer（文档外）：answered={r.get('answered')} 原因={r.get('refusal_reason')} 工单={r.get('ticket')}")
            check("kb_answer 文档外题：拒答并自动建单（source=refusal）",
                  r.get("ok") and not r.get("answered") and (r.get("ticket") or {}).get("action") == "created", r)

    params = StdioServerParameters(command=sys.executable, args=["-m", "kbta.mcp_server"], env=wrong_model_env)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            s = await call(session, "kb_search", query=ANSWERABLE)
            check("向量模型配错（KBTA_EMBED_MODEL=bge-m3 对小模型索引）时报 INDEX_MODEL_MISMATCH",
                  not s.get("ok") and s.get("error_code") == "INDEX_MODEL_MISMATCH", s)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="部署联调冒烟（真实 MCP + 小模型 + 问答模型）")
    parser.add_argument("--embed-url", default="http://127.0.0.1:8090/v1")
    parser.add_argument("--index", type=Path, default=DEPLOY_DB)
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="kbta-deploy-smoke-", ignore_cleanup_errors=True) as tmp:
        db = Path(tmp) / "smoke.db"
        n = copy_index(args.index.resolve(), db)
        print(f"临时库：拷入部署索引 {n} 块")
        env = dict(os.environ)
        env.update({
            "KBTA_DB_PATH": str(db), "KBTA_MCP_TRANSPORT": "stdio", "KBTA_SWEEP_INTERVAL_SECONDS": "0",
            "KBTA_EMBED_BASE_URL": args.embed_url.rstrip("/"),
            "KBTA_EMBED_API_KEY": os.environ.get("KBTA_EMBED_SERVER_TOKEN") or "local-no-token",
            "KBTA_EMBED_MODEL": MODEL, "KBTA_EMBED_TIMEOUT": "60", "KBTA_EMBED_BATCH_SIZE": "16",
            "PYTHONIOENCODING": "utf-8",
        })
        wrong = dict(env, KBTA_EMBED_MODEL="bge-m3")
        asyncio.run(run(env, wrong))
    print(f"\n部署冒烟：失败 {len(failures)} 项" + (f"：{'；'.join(failures)}" if failures else "，全部通过"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
