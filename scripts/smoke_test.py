"""冒烟自检（可重复执行）。

做法：用临时库启动真实的 MCP 服务子进程（stdio 传输），以 MCP 客户端身份调用工具，证明：
1. MCP 骨架能启动并列出全部 13 个工具；
2. 工单能建单、走完一遍合法流转；
3. 非法流转被拒绝并给出原因；
4. 同一提问人 + 同一问题未关单时不重复建单、能查到既有单；关单后可重新建单；
5. 查单播报、催办节流、升级按状态机拒绝（原接口桩已接真实现）；
6. 审计表记下了成功与被拒绝的写操作；
7. 演示台空架子能响应。

每次运行使用全新临时目录，不碰 data/ 下的正式库。退出码 0 表示全部通过。
用法：python scripts/smoke_test.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

EXPECTED_TOOLS = {
    "kb_search", "kb_get_doc", "kb_answer",
    "ticket_create", "ticket_get", "ticket_list", "ticket_update",
    "ticket_query_by_user", "ticket_remind", "ticket_escalate",
    # 三期：人工接管、关单；四期：调用链回放
    "ticket_takeover", "ticket_close", "trace_replay",
}

# 合成演示身份与问题
REQUESTER = "员工-演示甲"
QUESTION = "会议室投影仪的灯泡是什么型号？"
QUESTION_VARIANT = "会议室投影仪的灯泡是什么型号 ?"  # 仅标点空白不同，归一化后同一问题
OTHER_QUESTION = "内部报销系统提交后一直显示审批中怎么办？"
HANDLER = "处理人-演示乙"

failures: list[str] = []
passes = 0


def check(name: str, condition: bool, detail: Any = "") -> None:
    global passes
    if condition:
        passes += 1
        print(f"[PASS] {name}")
    else:
        failures.append(name)
        print(f"[FAIL] {name} :: {detail}")


async def call(session: ClientSession, tool: str, **args: Any) -> dict[str, Any]:
    result = await session.call_tool(tool, args)
    if result.isError:
        raise RuntimeError(f"{tool} 协议层报错：{result.content}")
    data = result.structuredContent
    if data is None:  # 兼容只返回文本的情况
        data = json.loads(result.content[0].text)
    return data


async def run_mcp_checks(db_path: Path) -> None:
    env = dict(os.environ)
    env.update({"KBTA_DB_PATH": str(db_path), "KBTA_MCP_TRANSPORT": "stdio",
                "KBTA_SWEEP_INTERVAL_SECONDS": "0",  # 冒烟只验工具本身，不起后台巡检
                "PYTHONIOENCODING": "utf-8"})
    params = StdioServerParameters(command=sys.executable, args=["-m", "kbta.mcp_server"], env=env)

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            print(f"MCP 服务已启动：{init.serverInfo.name}")

            # ---- 1. 列工具 ----
            tools = (await session.list_tools()).tools
            names = [t.name for t in tools]
            print(f"工具数：{len(names)}；{', '.join(names)}")
            check(f"列出 {len(EXPECTED_TOOLS)} 个工具且名称与清单一致",
                  set(names) == EXPECTED_TOOLS and len(names) == len(EXPECTED_TOOLS), names)
            check("每个工具都有 docstring 描述", all((t.description or "").strip() for t in tools))

            # ---- 2. 建单 + 合法流转 ----
            created = await call(session, "ticket_create", requester=REQUESTER, question=QUESTION,
                                 retrieval_log=[{"query": QUESTION, "hits": 0}],
                                 category="会议室", source="refusal")
            print(f"建单：{created}")
            check("建单成功、初始状态为新建", created.get("ok") and created.get("status") == "new", created)
            t1 = created["ticket_id"]

            steps = [
                ("in_progress", {"assignee": HANDLER, "note": "已接单"}),
                ("pending_info", {"note": "请提供投影仪所在会议室编号"}),
                ("in_progress", {"note": "提问人已补充：3 号会议室"}),
                ("resolved", {"note": "已答复灯泡型号"}),
                ("closed", {"note": "提问人确认，关单"}),
            ]
            path = ["new"]
            for target, extra in steps:
                r = await call(session, "ticket_update", ticket_id=t1, to_status=target,
                               actor=HANDLER, **extra)
                ok = r.get("ok") and r.get("status") == target
                check(f"合法流转 {path[-1]} → {target}", ok, r)
                path.append(target)
            print(f"合法流转路径：{' → '.join(path)}")

            detail = await call(session, "ticket_get", ticket_id=t1)
            ticket = detail["ticket"]
            timeline = detail["timeline"]
            print("时间线：")
            for e in timeline:
                print(f"  {e['created_at']} {e['event_type']:<15} {e['from_status'] or '':<12}"
                      f" → {e['to_status'] or '':<12} {e['actor']}：{e['content'] or ''}")
            check("ticket_get 返回详情：状态已关闭、处理人已记录",
                  ticket["status"] == "closed" and ticket["assignee"] == HANDLER, ticket)
            check("时间点字段已写：首次响应/解决/关闭",
                  all(ticket[k] for k in ("first_response_at", "resolved_at", "closed_at")), ticket)
            check("时间线 7 条（建单 1 + 分派 1 + 流转 5）", len(timeline) == 7, len(timeline))
            check("检索记录原样保存", ticket["retrieval_log"] == [{"query": QUESTION, "hits": 0}],
                  ticket["retrieval_log"])

            # ---- 3. 非法流转 ----
            r = await call(session, "ticket_update", ticket_id=t1, to_status="in_progress")
            print(f"已关闭 → 处理中：{r}")
            check("已关闭工单不能再流转", not r["ok"] and r["error_code"] == "ILLEGAL_TRANSITION", r)
            r = await call(session, "ticket_update", ticket_id=t1, note="补一句")
            check("已关闭工单不接受处理记录", not r["ok"] and r["error_code"] == "TICKET_CLOSED", r)

            t2 = (await call(session, "ticket_create", requester=REQUESTER,
                             question=OTHER_QUESTION, source="user_request"))["ticket_id"]
            r = await call(session, "ticket_update", ticket_id=t2, to_status="resolved")
            print(f"新建 → 已解决：{r}")
            check("新建不能直接跳到已解决，原因里列出可去状态",
                  not r["ok"] and r["error_code"] == "ILLEGAL_TRANSITION" and "处理中" in r["message"], r)
            r = await call(session, "ticket_update", ticket_id=t2, to_status="处理中-不存在")
            check("未知状态被拒绝", not r["ok"] and r["error_code"] == "INVALID_ARGUMENT", r)
            r = await call(session, "ticket_update", ticket_id="TK-999999", to_status="in_progress")
            check("不存在的工单被拒绝", not r["ok"] and r["error_code"] == "TICKET_NOT_FOUND", r)

            # 任一未关状态 → 已升级；已升级不能再升级、不能直接关闭
            r = await call(session, "ticket_update", ticket_id=t2, to_status="已升级", note="超时升级")
            check("新建 → 已升级（中文状态名）", r["ok"] and r["status"] == "escalated", r)
            r = await call(session, "ticket_update", ticket_id=t2, to_status="escalated")
            check("已升级 → 已升级 被拒绝", not r["ok"] and r["error_code"] == "ILLEGAL_TRANSITION", r)
            r = await call(session, "ticket_update", ticket_id=t2, to_status="closed")
            check("已升级不能直接关闭", not r["ok"] and r["error_code"] == "ILLEGAL_TRANSITION", r)

            # ---- 4. 去重基础 ----
            t3 = (await call(session, "ticket_create", requester=REQUESTER, question=QUESTION))
            check("原单关闭后，同一问题可以重新建单", t3.get("ok") and t3["ticket_id"] != t1, t3)
            dup = await call(session, "ticket_create", requester=REQUESTER, question=QUESTION_VARIANT)
            print(f"重复建单：{dup}")
            check("未关单时同一问题（仅标点不同）不重复建单并指回既有单",
                  not dup["ok"] and dup["error_code"] == "DUPLICATE_OPEN_TICKET"
                  and dup["existing_ticket_id"] == t3["ticket_id"], dup)
            other_user = await call(session, "ticket_create", requester="员工-演示丙", question=QUESTION)
            check("不同提问人的同一问题各自建单", other_user.get("ok"), other_user)

            listed = await call(session, "ticket_list", requester=REQUESTER, open_only=True)
            print("提问人未关闭工单：" + ", ".join(
                f"{t['ticket_id']}({t['status_label']})" for t in listed["tickets"]))
            check("按提问人 + 未关闭过滤能查到既有单",
                  {t["ticket_id"] for t in listed["tickets"]} == {t2, t3["ticket_id"]}, listed)
            closed = await call(session, "ticket_list", status="已关闭")
            check("按状态过滤", [t["ticket_id"] for t in closed["tickets"]] == [t1], closed)

            # ---- 5. 知识库工具（kb_search / kb_get_doc 已实现）与其余接口桩 ----
            doc = await call(session, "kb_get_doc", doc_id="doc-02")
            check("kb_get_doc 返回整篇原文", doc.get("ok") and doc.get("doc_id") == "doc-02"
                  and "差旅" in doc.get("doc_name", "") and len(doc.get("content", "")) > 500, doc.get("doc_name"))
            r = await call(session, "kb_get_doc", doc_id="doc-99")
            check("kb_get_doc 不存在的文档被拒绝", not r["ok"] and r["error_code"] == "DOC_NOT_FOUND", r)
            r = await call(session, "kb_search", query="出差住宿标准", top_k=0)
            check("kb_search 拒绝不合法的 top_k", not r["ok"] and r["error_code"] == "INVALID_ARGUMENT", r)
            r = await call(session, "kb_search", query="出差住宿标准")
            check("kb_search 在索引未构建的临时库上返回 INDEX_NOT_BUILT（不联网）",
                  not r["ok"] and r["error_code"] == "INDEX_NOT_BUILT" and not r.get("placeholder"), r)

            r = await call(session, "kb_answer", question="出差住宿标准", requester=REQUESTER)
            check("kb_answer 在索引未构建的临时库上返回 INDEX_NOT_BUILT（不联网、不是占位）",
                  not r["ok"] and r["error_code"] == "INDEX_NOT_BUILT" and not r.get("placeholder"), r)

            # 三期 / 四期：原三个接口桩已接真实现，占位检查换成真实行为检查（逐项一对一替换，不少于原项数）
            r = await call(session, "ticket_query_by_user", requester=REQUESTER)
            got = await call(session, "ticket_get", ticket_id=r.get("target_ticket_id") or "TK-999999")
            check("ticket_query_by_user 播报与库内状态一致（不是占位）",
                  r.get("ok") and not r.get("placeholder") and got.get("ok")
                  and f"当前状态：{got['ticket']['status_label']}" in r["speech"]
                  and f"处理人：{got['ticket']['assignee'] or '待分派'}" in r["speech"], r)
            r = await call(session, "ticket_remind", ticket_id=t2)
            again = await call(session, "ticket_remind", ticket_id=t2)
            print(f"重复催办：{again.get('message')}")
            check("ticket_remind 首次成功、间隔内重复催办被拒并提示剩余时间",
                  r.get("ok") and r.get("remind_count") == 1 and not again["ok"]
                  and again["error_code"] == "REMIND_THROTTLED" and "还需等待" in again["message"], (r, again))
            r = await call(session, "ticket_escalate", ticket_id=t2, reason="演示")
            check("ticket_escalate 对已升级工单按状态机拒绝（不是占位）",
                  not r["ok"] and r["error_code"] == "ILLEGAL_TRANSITION" and not r.get("placeholder"), r)


def run_audit_checks(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT action, outcome, COUNT(*) FROM audit_log GROUP BY action, outcome ORDER BY action, outcome"
        ).fetchall()
    finally:
        conn.close()
    print("审计汇总：" + "；".join(f"{a}/{o}={n}" for a, o, n in rows))
    counts = {(a, o): n for a, o, n in rows}
    check("审计记下成功的建单与更新",
          counts.get(("ticket_create", "ok"), 0) == 4 and counts.get(("ticket_update", "ok"), 0) == 6,
          counts)
    check("审计记下被拒绝的写操作",
          counts.get(("ticket_update", "rejected"), 0) == 7
          and counts.get(("ticket_create", "rejected"), 0) == 1, counts)


async def run_web_check() -> None:
    import httpx

    from kbta.web.app import app

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://demo.local") as client:
        page = await client.get("/")
        health = await client.get("/healthz")
    check("演示台首页与健康检查可访问",
          page.status_code == 200 and "演示台" in page.text and health.json().get("ok") is True,
          (page.status_code, health.text))


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="kbta-smoke-", ignore_cleanup_errors=True) as tmp:
        db_path = Path(tmp) / "smoke.db"
        asyncio.run(run_mcp_checks(db_path))
        run_audit_checks(db_path)
    asyncio.run(run_web_check())
    print(f"\n结果：通过 {passes} 项，失败 {len(failures)} 项")
    if failures:
        print("失败项：" + "；".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
