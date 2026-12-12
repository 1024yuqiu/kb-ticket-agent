"""向量端点客户端：调兼容 OpenAI `/embeddings` 接口的服务，把文本变成向量。

端点、密钥、模型名全部来自配置（KBTA_EMBED_BASE_URL / KBTA_EMBED_API_KEY / KBTA_EMBED_MODEL），
本模块不写死任何值。错误信息里不带密钥与请求头。
"""

from __future__ import annotations

import math
import struct
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import httpx

from kbta.config import Settings
from kbta.redact import scrub

# 一次请求带多少条文本。常见服务对单次条数有上限，取保守值。
DEFAULT_BATCH_SIZE = 16
_RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class EmbeddingError(RuntimeError):
    """向量端点调用失败（未配置、网络、鉴权、返回结构不对）。"""


@dataclass(frozen=True)
class EmbeddingResult:
    vectors: list[list[float]]
    model: str
    dim: int
    total_tokens: int | None


def _is_quota_error(body: str) -> bool:
    """余额/配额耗尽属于重试也不会好的错误（有的服务用 429 返回它），直接报出。"""
    lowered = body.lower()
    return any(k in lowered for k in ("余额不足", "insufficient", "quota", "billing", "\"1113\""))


def _endpoint(base_url: str) -> str:
    url = base_url.strip().rstrip("/")
    return url if url.endswith("/embeddings") else f"{url}/embeddings"


class EmbeddingClient:
    def __init__(
        self,
        settings: Settings,
        *,
        batch_size: int | None = None,
        timeout: float | None = None,
        max_attempts: int = 4,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not settings.embed_configured:
            raise EmbeddingError(
                "向量端点未配置：需要设置 KBTA_EMBED_BASE_URL、KBTA_EMBED_API_KEY、KBTA_EMBED_MODEL"
                "（写进 .env 或环境变量，示例见 .env.example）"
            )
        self.model = settings.embed_model
        self._url = _endpoint(settings.embed_base_url)
        self._key = settings.embed_api_key
        self._secrets = (settings.embed_base_url, self._url, self._key)
        # 未显式传参时取配置（KBTA_EMBED_BATCH_SIZE / KBTA_EMBED_TIMEOUT，默认 16 / 60）
        self._batch = max(1, settings.embed_batch_size if batch_size is None else batch_size)
        self._attempts = max(1, max_attempts)
        self._sleep = sleep
        self._timeout = settings.embed_timeout if timeout is None else timeout
        self._http = httpx.Client(timeout=self._timeout, transport=transport)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "EmbeddingClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _post(self, texts: Sequence[str]) -> dict:
        payload = {"model": self.model, "input": list(texts)}
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}
        last = "未知错误"
        for attempt in range(1, self._attempts + 1):
            try:
                resp = self._http.post(self._url, json=payload, headers=headers)
            except httpx.HTTPError as exc:
                last = f"网络错误：{type(exc).__name__}"
            else:
                if resp.status_code == 200:
                    try:
                        parsed = resp.json()
                    except ValueError as exc:
                        raise EmbeddingError("向量端点返回的不是 JSON") from exc
                    if not isinstance(parsed, dict):
                        raise EmbeddingError("向量端点返回的 JSON 顶层不是对象")
                    return parsed
                last = f"HTTP {resp.status_code}：{scrub(resp.text[:200], self._secrets)}"
                if resp.status_code not in _RETRY_STATUS or _is_quota_error(resp.text):
                    raise EmbeddingError(f"向量端点拒绝请求，{last}")
            if attempt < self._attempts:
                self._sleep(min(2.0 ** attempt, 20.0))
        raise EmbeddingError(f"向量端点调用失败（已重试 {self._attempts} 次），{last}")

    def embed(self, texts: Sequence[str]) -> EmbeddingResult:
        """按批请求，返回与 texts 一一对应的向量。"""
        vectors: list[list[float]] = []
        tokens: int | None = 0
        for start in range(0, len(texts), self._batch):
            batch = texts[start:start + self._batch]
            body = self._post(batch)
            data = body.get("data")
            if not isinstance(data, list) or len(data) != len(batch):
                raise EmbeddingError(f"向量端点返回条数与请求不符：请求 {len(batch)} 条")
            if not all(isinstance(d, dict) for d in data):
                raise EmbeddingError("向量端点返回的 data 项不是对象")
            for item in sorted(data, key=lambda d: d.get("index", 0) if isinstance(d.get("index", 0), int) else 0):
                vec = item.get("embedding")
                if not isinstance(vec, list) or not vec:
                    raise EmbeddingError("向量端点返回缺少 embedding 数组")
                try:
                    floats = [float(x) for x in vec]
                except (TypeError, ValueError) as exc:
                    raise EmbeddingError("向量端点返回的 embedding 含非数值") from exc
                if not all(math.isfinite(x) for x in floats):
                    raise EmbeddingError("向量端点返回的 embedding 含 NaN/Inf")
                vectors.append(floats)
            used = (body.get("usage") or {}).get("total_tokens")
            tokens = tokens + used if isinstance(used, int) and tokens is not None else None
        dims = {len(v) for v in vectors}
        if len(dims) > 1:
            raise EmbeddingError(f"向量维度不一致：{sorted(dims)}")
        return EmbeddingResult(vectors, self.model, dims.pop() if dims else 0, tokens)


def pack_vector(vec: Sequence[float]) -> bytes:
    """向量 → 小端 float32 字节串（存 SQLite BLOB）。"""
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack_vector(blob: bytes) -> tuple[float, ...]:
    if len(blob) % 4:
        raise ValueError("向量 BLOB 长度不是 4 的倍数")
    return struct.unpack(f"<{len(blob) // 4}f", blob)


def normalize(vec: Sequence[float]) -> list[float]:
    """单位化；零向量原样返回（余弦相似度记 0）。"""
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm else list(vec)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """余弦相似度；维度不同或有零向量时抛错/返回 0。"""
    if len(a) != len(b):
        raise ValueError(f"向量维度不同：{len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0
