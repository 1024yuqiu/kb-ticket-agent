"""错误信息脱敏：上游响应体拼进异常消息前，先抹掉端点地址与密钥。"""

from __future__ import annotations

import re
from collections.abc import Iterable

_URL = re.compile(r"https?://[^\s\"'<>)\]]+", re.IGNORECASE)


def scrub(text: str, secrets: Iterable[str]) -> str:
    """把 secrets 里的每个值（端点地址、密钥等）替换为 ***，并抹掉文本里任何完整 URL。"""
    for s in sorted({s.strip() for s in secrets if s and s.strip()}, key=len, reverse=True):
        text = text.replace(s, "***")
        text = text.replace(s.rstrip("/"), "***")
    return _URL.sub("***", text)
