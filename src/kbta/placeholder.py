"""接口桩的统一占位结果。

尚未实现的工具返回与正式结构同形的结果，并带：
- ok=False、error_code="NOT_IMPLEMENTED"：调用方不会把占位当成真实成功；
- placeholder=True、planned_phase：说明哪一期接实现。
"""

from __future__ import annotations

from typing import Any


def placeholder_result(tool: str, planned_phase: str, **shape: Any) -> dict[str, Any]:
    return {
        "ok": False,
        "placeholder": True,
        "error_code": "NOT_IMPLEMENTED",
        "tool": tool,
        "planned_phase": planned_phase,
        "message": f"{tool} 是接口桩，计划在{planned_phase}接入实现；以下字段为正式返回结构的空占位。",
        **shape,
    }
