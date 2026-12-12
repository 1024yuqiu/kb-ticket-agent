"""python -m kbta.mcp_server 启动 MCP 服务（传输方式由 KBTA_MCP_TRANSPORT 决定，默认 stdio）。"""

from kbta.mcp_server.server import main

main()
