"""MCP 服务组装与启动入口。"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from kbta.config import Settings, load_settings
from kbta.mcp_server import tools_kb, tools_ticket
from kbta.runtime import Runtime, build_runtime, start_sweeper

INSTRUCTIONS = (
    "企业服务台工具集（演示环境，数据全合成，均为虚构）。"
    "kb_* 用于带出处的文档问答（kb_answer 拒答时自动建单）；ticket_* 用于建单、查单播报、流转、"
    "人工接管、关单、催办与升级；trace_replay 按关联号回放一次问答的全链。"
    "工具业务错误以 {ok: false, error_code, message} 返回，请读 message 后再决定下一步。"
)


def build_server(settings: Settings | None = None, runtime: Runtime | None = None) -> FastMCP:
    settings = settings or load_settings()
    rt = runtime or build_runtime(settings)
    mcp = FastMCP(
        "kb-ticket-agent",
        instructions=INSTRUCTIONS,
        host=settings.mcp_host,
        port=settings.mcp_port,
        log_level="WARNING",
    )
    tools_kb.register(mcp, settings, rt.desk)
    tools_ticket.register(mcp, rt.service, rt.steward, rt.recorder)
    return mcp


def main() -> None:
    settings = load_settings()
    rt = build_runtime(settings)
    start_sweeper(rt)  # 后台巡检：自动催办与超时升级（KBTA_SWEEP_INTERVAL_SECONDS=0 时不起）
    build_server(settings, rt).run(transport=settings.mcp_transport)  # type: ignore[arg-type]


if __name__ == "__main__":
    main()
