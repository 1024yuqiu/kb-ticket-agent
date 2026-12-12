"""问答模型客户端：调兼容 OpenAI `/chat/completions` 的服务。

端点、密钥、模型名全部来自配置（KBTA_LLM_BASE_URL / KBTA_LLM_API_KEY / KBTA_LLM_MODEL）。
错误信息里不带密钥与请求头。
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import httpx

from kbta.config import Settings
from kbta.redact import scrub

_RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """问答模型调用失败（未配置、网络、鉴权、返回结构不对）。"""


@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str
    input_tokens: int | None
    output_tokens: int | None


def _endpoint(base_url: str) -> str:
    url = base_url.strip().rstrip("/")
    return url if url.endswith("/chat/completions") else f"{url}/chat/completions"


class LLMClient:
    def __init__(
        self,
        settings: Settings,
        *,
        timeout: float = 60.0,
        max_attempts: int = 3,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not settings.llm_configured:
            raise LLMError(
                "问答模型未配置：需要设置 KBTA_LLM_BASE_URL、KBTA_LLM_API_KEY、KBTA_LLM_MODEL"
                "（写进 .env 或环境变量，示例见 .env.example）"
            )
        self.model = settings.llm_model
        self._url = _endpoint(settings.llm_base_url)
        self._key = settings.llm_api_key
        self._secrets = (settings.llm_base_url, self._url, self._key)
        self._attempts = max(1, max_attempts)
        self._sleep = sleep
        self._http = httpx.Client(timeout=timeout, transport=transport)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "LLMClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def chat(self, messages: Sequence[dict[str, str]], *, temperature: float = 0.1) -> LLMResult:
        payload = {"model": self.model, "messages": list(messages), "temperature": temperature}
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}
        last = "未知错误"
        body: dict | None = None
        for attempt in range(1, self._attempts + 1):
            try:
                resp = self._http.post(self._url, json=payload, headers=headers)
            except httpx.HTTPError as exc:
                last = f"网络错误：{type(exc).__name__}"
            else:
                if resp.status_code == 200:
                    try:
                        body = resp.json()
                    except ValueError as exc:
                        raise LLMError("问答模型返回的不是 JSON") from exc
                    break
                last = f"HTTP {resp.status_code}：{scrub(resp.text[:200], self._secrets)}"
                if resp.status_code not in _RETRY_STATUS:
                    raise LLMError(f"问答模型拒绝请求，{last}")
            if attempt < self._attempts:
                self._sleep(min(2.0 ** attempt, 10.0))
        if body is None:
            raise LLMError(f"问答模型调用失败（已重试 {self._attempts} 次），{last}")
        try:
            text = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("问答模型返回缺少 choices[0].message.content") from exc
        if not isinstance(text, str) or not text.strip():
            raise LLMError("问答模型返回了空回答")
        usage = body.get("usage") or {}
        return LLMResult(
            text=text.strip(),
            model=str(body.get("model") or self.model),
            input_tokens=usage.get("prompt_tokens") if isinstance(usage.get("prompt_tokens"), int) else None,
            output_tokens=usage.get("completion_tokens") if isinstance(usage.get("completion_tokens"), int) else None,
        )
