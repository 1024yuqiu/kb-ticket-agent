"""三期 / 四期端到端冒烟（可重复执行，不联网、不花钱）。

做法：本进程起一个本机假模型服务（/v1/embeddings 用字二元组哈希出向量，/v1/chat/completions 按规则回复），
用它给真实 corpus/ 12 篇建临时索引；一键重置灌示例工单；再起真实 MCP 服务子进程（stdio），
以 MCP 客户端身份按第二幕、第三幕的顺序调工具：
- kb_answer 拒答 → 自动建单（带检索记录、最高相似度、拒答原因、分类）；同题再问 → 挂到原单不重复建单；
- ticket_query_by_user 播报与 ticket_get 逐字段一致；ticket_takeover 后 kb_answer 不再自动回复；
- ticket_remind 首次成功、间隔内被拒并给剩余时间；ticket_escalate 上调优先级并通知；ticket_close 只能从已解决关；
- 演示时钟在本进程拨快后，MCP 子进程读到同一虚拟时间（跨进程共享）；拨快触发自动催办 / 升级；
- trace_replay 按关联号回放全链；一键重置后重演，工单号与关联号从头编号、结果相同。
退出码 0 表示全部通过。用法：python scripts/smoke_phase34.py
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
try:
    import kbta  # noqa: F401
except ImportError:
    sys.path.insert(0, str(ROOT / "src"))

from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402

from kbta import demo  # noqa: E402
from kbta.config import load_settings  # noqa: E402
from kbta.kb.doc_index import CORPUS_DIR  # noqa: E402
from kbta.kb.indexer import build_index  # noqa: E402
from kbta.runtime import build_runtime  # noqa: E402

DIM = 256
Q_PROJECTOR = "会议室投影仪的灯泡是什么型号？"
Q_PARTY = "公司年会抽奖的奖品有哪些？"
failures: list[str] = []
passes = 0


def check(name: str, ok: bool, detail: Any = "") -> None:
    global passes
    if ok:
        passes += 1
        print(f"[PASS] {name}")
    else:
        failures.append(name)
        print(f"[FAIL] {name} :: {str(detail)[:600]}")


def fake_vector(text: str) -> list[float]:
    vec = [0.0] * DIM
    for a, b in zip(text, text[1:]):
        vec[int(hashlib.md5((a + b).encode("utf-8")).hexdigest(), 16) % DIM] += 1.0
    return vec


class FakeModels(BaseHTTPRequestHandler):
    def log_message(self, *args: Any) -> None:  # 安静
        pass

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.endswith("/embeddings"):
            data = [{"index": i, "embedding": fake_vector(t)} for i, t in enumerate(body["input"])]
            out = {"data": data, "model": body["model"], "usage": {"total_tokens": len(data)}}
        else:  # chat/completions：片段里没有「灯泡」「年会」时才作答
            user = body["messages"][-1]["content"]
            question = user.split("【问题】")[-1]
            text = "NO_ANSWER" if any(k in question for k in ("灯泡", "年会")) else "依据片段作答 [1]。"
            out = {"model": body["model"], "choices": [{"message": {"content": text}}],
                   "usage": {"prompt_tokens": 50, "completion_tokens": 8}}
        raw = json.dumps(out).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


async def call(session: ClientSession, tool: str, **args: Any) -> dict[str, Any]:
    result = await session.call_tool(tool, args)
    if result.isError:
        raise RuntimeError(f"{tool} 协议层报错：{result.content}")
    return result.structuredContent if result.structuredContent is not None else json.loads(result.content[0].text)


async def act_two_and_three(session: ClientSession, rt, round_no: int) -> dict[str, Any]:
    tag = f"（第 {round_no} 遍）"
    # ---- 第二幕 ----
    r1 = await call(session, "kb_answer", question=Q_PROJECTOR, requester="罗放")
    print(f"拒答建单{tag}：answered={r1.get('answered')} reason={r1.get('refusal_reason')} "
          f"ticket={r1.get('ticket')} trace={r1.get('trace_id')}")
    tid = (r1.get("ticket") or {}).get("ticket_id")
    check(f"kb_answer 拒答后自动建单{tag}", r1.get("ok") and not r1["answered"]
          and r1["ticket"]["action"] == "created" and tid == "TK-000008", r1)
    t = (await call(session, "ticket_get", ticket_id=tid))["ticket"]
    check(f"工单带原问题/提问人/检索片段与相似度/最高相似度/拒答原因/分类{tag}",
          t["question"] == Q_PROJECTOR and t["requester"] == "罗放" and t["source"] == "refusal"
          and t["retrieval_log"] and all(x.get("snippet") and isinstance(x.get("score"), float) for x in t["retrieval_log"])
          and t["top_score"] == max(x["score"] for x in t["retrieval_log"])
          and t["refusal_reason"] == r1["refusal_reason"] and t["category"] == "会议室", t)
    r2 = await call(session, "kb_answer", question="会议室投影仪的灯泡 是什么型号", requester="罗放")
    check(f"同题再问挂到原单、不重复建单{tag}",
          r2["ticket"]["action"] == "follow_up" and r2["ticket"]["ticket_id"] == tid
          and (await call(session, "ticket_list", requester="罗放", open_only=True))["count"] == 2, r2)

    q = await call(session, "ticket_query_by_user", requester="罗放", question_description="投影仪那个单子")
    t = (await call(session, "ticket_get", ticket_id=tid))["ticket"]
    print(f"播报{tag}：{q.get('speech')}")
    check(f"查单播报与库内状态逐字一致{tag}",
          q["target_ticket_id"] == tid
          and f"当前状态：{t['status_label']}；优先级：{t['priority_label']}；处理人：{t['assignee'] or '待分派'}"
          in q["speech"], q)

    tk = await call(session, "ticket_takeover", ticket_id=tid, operator="苏晴", note="电话联系")
    r3 = await call(session, "kb_answer", question=Q_PROJECTOR, requester="罗放")
    print(f"接管后追问{tag}：{r3.get('reply')}")
    check(f"人工接管合法流转并记审计、之后不再自动回复{tag}",
          tk.get("ok") and tk["from_status"] == "new" and tk["status"] == "in_progress"
          and r3.get("handled_by_human") and r3["ticket"]["ticket_id"] == tid and not r3.get("usage", {}).get("input_tokens")
          , (tk, r3))

    # ---- 第三幕 ----
    r4 = await call(session, "kb_answer", question=Q_PARTY, requester="白露")
    t2 = r4["ticket"]["ticket_id"]
    first = await call(session, "ticket_remind", ticket_id=t2, actor="白露")
    again = await call(session, "ticket_remind", ticket_id=t2, actor="白露")
    print(f"重复催办{tag}：{again.get('message')}")
    check(f"催办节流：首次成功、间隔内被拒并提示剩余时间{tag}",
          first.get("ok") and first["remind_count"] == 1 and again["error_code"] == "REMIND_THROTTLED"
          and again["remaining_text"] and "还需等待" in again["message"], (first, again))

    adv = demo.advance(rt, working_hours=5)
    q2 = await call(session, "ticket_query_by_user", ticket_id=t2)
    print(f"拨快后{tag}：{adv['clock']['now_local']}；巡检 {[(a['ticket_id'], a['action']) for a in adv['sweep']['actions']]}")
    swept = [(a["ticket_id"], a["action"]) for a in adv["sweep"]["actions"]]
    check(f"演示时钟跨进程共享、拨快后自动巡检催办{tag}",
          adv["ok"] and ("TK-000009", "remind") in swept
          and "已催办 2 次" in q2["speech"] and "已等待 6 小时" in q2["speech"], (adv, q2))

    esc = await call(session, "ticket_escalate", ticket_id=t2, reason="提问人反映影响年会筹备", actor="苏晴")
    print(f"升级{tag}：{esc.get('message')}")
    check(f"升级：优先级上调、升级次数 +1、通知运维负责人{tag}",
          esc.get("ok") and (esc["from_priority"], esc["priority"], esc["escalation_level"]) == ("normal", "high", 1)
          and esc["notified"] == ["陈默（技术中心运维部负责人）"], esc)
    bad_close = await call(session, "ticket_close", ticket_id=t2)
    await call(session, "ticket_update", ticket_id=t2, to_status="resolved", note="已答复", actor="陈默")
    closed = await call(session, "ticket_close", ticket_id=t2, actor="白露")
    check(f"关单只能从已解决关闭{tag}", bad_close["error_code"] == "ILLEGAL_TRANSITION" and closed["status"] == "closed",
          (bad_close, closed))

    replay = await call(session, "trace_replay", trace_id=r4["trace_id"])
    steps = [s["step"] for s in replay["steps"]]
    print(f"调用链 {r4['trace_id']}{tag}：{' → '.join(steps)}")
    reply_step = next(s for s in replay["steps"] if s["step"] == "reply")
    check(f"按关联号回放全链（检索→问答/拒答→建单→催办/升级），回复原文逐字一致{tag}",
          steps[:2] == ["request", "dedupe"] and {"retrieval", "qa_result", "classify", "ticket_create",
                                                 "reply", "remind", "escalate", "broadcast"} <= set(steps)
          and "llm_call" not in steps  # 第一层闸拒答不调模型
          and json.loads(reply_step["payload_json"]) == r4
          and [a["action"] for a in replay["audit"]][:2] == ["ticket_create", "ticket_remind"], replay)
    return {"r1": r1, "speech": q["speech"], "r3": r3, "esc": esc, "steps": steps}


async def run(env: dict[str, str], rt) -> None:
    params = StdioServerParameters(command=sys.executable, args=["-m", "kbta.mcp_server"], env=env)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = {t.name for t in (await session.list_tools()).tools}
            check("13 个工具同一服务器可列出", len(tools) == 13 and {"ticket_takeover", "ticket_close",
                                                                 "trace_replay"} <= tools, tools)
            r = await call(session, "kb_answer", question="出差住宿报销标准是多少？", requester="罗放")
            print(f"第一幕作答：answered={r.get('answered')} citations={len(r.get('citations') or [])} "
                  f"reason={r.get('refusal_reason')}")
            demo.reset_demo(rt)  # 第一幕不论答否都不该留下与第二幕冲突的单：先重置
            first = await act_two_and_three(session, rt, 1)
            reset = demo.reset_demo(rt)
            check("一键重置恢复 7 张示例工单、时钟回到起始", reset["tickets"] == 7
                  and reset["clock"]["now_local"].startswith("2026-12-11 09:0"), reset)
            second = await act_two_and_three(session, rt, 2)
            check("重置后重演：工单号、关联号、拒答原因、调用链步骤与第一遍相同",
                  first["r1"]["ticket"] == second["r1"]["ticket"] and first["r1"]["trace_id"] == second["r1"]["trace_id"]
                  and first["r1"]["refusal_reason"] == second["r1"]["refusal_reason"]
                  and first["steps"] == second["steps"] and first["esc"]["notified"] == second["esc"]["notified"],
                  (first, second))


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeModels)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}/v1"
    with tempfile.TemporaryDirectory(prefix="kbta-p34-", ignore_cleanup_errors=True) as tmp:
        env = dict(os.environ)
        env.update({
            "KBTA_DB_PATH": str(Path(tmp) / "p34.db"), "KBTA_MCP_TRANSPORT": "stdio",
            "KBTA_EMBED_BASE_URL": base, "KBTA_EMBED_API_KEY": "sk-fake-local", "KBTA_EMBED_MODEL": "fake-bigram-256",
            "KBTA_LLM_BASE_URL": base, "KBTA_LLM_API_KEY": "sk-fake-local", "KBTA_LLM_MODEL": "fake-chat",
            "KBTA_EMBED_TIMEOUT": "10", "KBTA_DEMO_CLOCK_SPEED": "1", "KBTA_SWEEP_INTERVAL_SECONDS": "0",
            "PYTHONIOENCODING": "utf-8",
        })
        settings = load_settings(environ=env, env_file=None)
        built = build_index(settings, CORPUS_DIR, log=lambda m: None)
        print(f"临时索引：{built}")
        rt = build_runtime(settings)
        asyncio.run(run(env, rt))
    server.shutdown()
    print(f"\n结果：通过 {passes} 项，失败 {len(failures)} 项")
    if failures:
        print("失败项：" + "；".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
