"""MCP 工具层：10 个工具的注册与服务入口。演示台与任何 MCP 客户端共用这一套工具。"""

# 工具清单（与任务书第 4 章一致），自检脚本另行硬编码比对
TOOL_NAMES = (
    "kb_search",
    "kb_get_doc",
    "kb_answer",
    "ticket_create",
    "ticket_get",
    "ticket_list",
    "ticket_update",
    "ticket_query_by_user",
    "ticket_remind",
    "ticket_escalate",
)
