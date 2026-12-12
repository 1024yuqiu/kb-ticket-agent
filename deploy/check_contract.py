r"""部署联调第一步：核对本机向量服务与主线客户端的接口契约（不改主线代码，用主线 EmbeddingClient 真调）。

用法（在仓库根目录，主线虚拟环境；先起好 deploy/embed_server.py）：
    python deploy/check_contract.py
    python deploy/check_contract.py --embed-url http://127.0.0.1:8091/v1

令牌取环境变量 KBTA_EMBED_SERVER_TOKEN（与服务端同一个）；设了令牌时另外核对错令牌 / 无令牌被 401 拒绝。
逐项打印 [PASS]/[FAIL]，全部通过退出码 0。
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import math
import os
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
try:
    import kbta  # noqa: F401
except ImportError:
    sys.path.insert(0, str(ROOT / "src"))

import httpx  # noqa: E402

from kbta.config import load_settings  # noqa: E402
from kbta.kb.embedding import EmbeddingClient, EmbeddingError, cosine  # noqa: E402

MODEL = "bge-small-zh-v1.5"
DIM = 512
failures: list[str] = []


def check(name: str, ok: bool, detail: object = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + ("" if ok else f" :: {str(detail)[:300]}"))
    if not ok:
        failures.append(name)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="核对本机向量服务接口契约")
    parser.add_argument("--embed-url", default="http://127.0.0.1:8090/v1")
    args = parser.parse_args(argv)
    base = args.embed_url.rstrip("/")
    root = base[: -len("/v1")]
    token = os.environ.get("KBTA_EMBED_SERVER_TOKEN", "")
    settings = dataclasses.replace(load_settings(), embed_base_url=base, embed_api_key=token or "local-no-token",
                                   embed_model=MODEL, embed_timeout=120.0, embed_batch_size=16)
    auth = {"Authorization": f"Bearer {token or 'local-no-token'}"}
    http = httpx.Client(timeout=60, trust_env=False)
    try:
        h = http.get(f"{root}/healthz").json()
        check("healthz：就绪、模型名与维度对上", h.get("ok") is True and h.get("model") == MODEL and h.get("dim") == DIM, h)
        m = http.get(f"{root}/v1/models").json()
        check("/v1/models 列出本模型", [x.get("id") for x in m.get("data", [])] == [MODEL], m)

        texts = [f"第 {i} 条：差旅住宿标准与 VPN 申请流程说明" * (1 + i % 5) for i in range(20)]
        with EmbeddingClient(dataclasses.replace(settings, embed_batch_size=8)) as client:
            batched = client.embed(texts)
        with EmbeddingClient(settings) as client:
            single = [client.embed([t]).vectors[0] for t in texts[:5]]
            one = client.embed(["出差住宿报销标准是多少"])
        check("主线客户端批量调用：20 条分 3 批、维度 512、模型名回显", len(batched.vectors) == 20
              and batched.dim == DIM and batched.model == MODEL and isinstance(batched.total_tokens, int)
              and batched.total_tokens > 0, (batched.dim, batched.model, batched.total_tokens))
        check("批量与逐条结果一致、顺序不乱（逐条与批量 cos ≥ 0.99999；服务 sub-batch>1 时同时覆盖补齐）",
              all(cosine(a, b) >= 0.99999 for a, b in zip(single, batched.vectors[:5])),
              [round(cosine(a, b), 6) for a, b in zip(single, batched.vectors[:5])])
        check("向量是单位长度", all(abs(math.sqrt(sum(x * x for x in v)) - 1) < 1e-3 for v in batched.vectors))

        r = http.post(f"{base}/embeddings", headers=auth, json={"model": MODEL, "input": "出差住宿报销标准是多少"})
        check("input 为单个字符串也能应答（OpenAI 写法）", r.status_code == 200 and len(r.json()["data"]) == 1
              and cosine(r.json()["data"][0]["embedding"], one.vectors[0]) > 0.99999, r.text[:200])
        r = http.post(f"{base}/embeddings", headers=auth,
                      json={"model": MODEL, "input": ["出差住宿报销标准是多少"], "encoding_format": "base64"})
        raw = base64.b64decode(r.json()["data"][0]["embedding"]) if r.status_code == 200 else b""
        vec = list(struct.unpack(f"<{len(raw) // 4}f", raw)) if raw else []
        check("encoding_format=base64 解码后与 float 一致", len(vec) == DIM and cosine(vec, one.vectors[0]) > 0.99999)

        long_text = "差旅住宿标准" * 400
        r = http.post(f"{base}/embeddings", headers=auth, json={"model": MODEL, "input": [long_text]})
        check("超过 512 token 的文本按 BGE 上限截断后照常出 512 维", r.status_code == 200
              and len(r.json()["data"][0]["embedding"]) == DIM and r.json()["usage"]["total_tokens"] == 512, r.text[:200])

        try:
            with EmbeddingClient(dataclasses.replace(settings, embed_model="bge-m3")) as client:
                client.embed(["x"])
            check("模型名不符（客户端还写 bge-m3）被 404 拒绝", False, "未报错")
        except EmbeddingError as exc:
            check("模型名不符（客户端还写 bge-m3）被 404 拒绝、客户端报出原因", "HTTP 404" in str(exc), exc)
        for name, body in [("空数组", {"model": MODEL, "input": []}), ("空字符串", {"model": MODEL, "input": ["  "]}),
                           ("token 数组", {"model": MODEL, "input": [[1, 2, 3]]}), ("缺 model", {"input": ["x"]}),
                           ("dimensions 不符", {"model": MODEL, "input": ["x"], "dimensions": 256})]:
            r = http.post(f"{base}/embeddings", headers=auth, json=body)
            check(f"非法请求（{name}）返回 400 与 OpenAI 风格 error", r.status_code == 400
                  and isinstance(r.json().get("error", {}).get("message"), str), (r.status_code, r.text[:200]))
        r = http.post(f"{base}/embeddings", headers=auth, json={"model": MODEL, "input": ["x"] * 65})
        check("超过单次条数上限（65 > 64）返回 400", r.status_code == 400, r.status_code)
        r = http.post(f"{root}/embeddings", headers=auth, json={"model": MODEL, "input": ["x"]})
        check("错路径返回 404", r.status_code == 404, r.status_code)
        if token:
            r1 = http.post(f"{base}/embeddings", headers={"Authorization": "Bearer wrong"}, json={"model": MODEL, "input": ["x"]})
            r2 = http.post(f"{base}/embeddings", json={"model": MODEL, "input": ["x"]})
            check("设了令牌：错令牌与无令牌都被 401 拒绝", r1.status_code == 401 and r2.status_code == 401,
                  (r1.status_code, r2.status_code))
            big = {"model": MODEL, "input": ["差旅住宿标准" * 1000] * 10}  # 约 200 KB
            r3 = http.post(f"{base}/embeddings", headers={"Authorization": "Bearer wrong"}, json=big)
            r4 = http.post(f"{base}/embeddings", headers=auth, json={"model": MODEL, "input": ["x"]})
            check("约 200 KB 的错令牌请求拿到 401，同一客户端下一条正常请求不受影响",
                  r3.status_code == 401 and r4.status_code == 200, (r3.status_code, r4.status_code))
            try:
                with EmbeddingClient(dataclasses.replace(settings, embed_api_key="wrong")) as client:
                    client.embed(["x"])
                check("主线客户端错令牌报 401 且不重试", False, "未报错")
            except EmbeddingError as exc:
                check("主线客户端错令牌报 401 且不重试", "HTTP 401" in str(exc) and "已重试" not in str(exc), exc)
        else:
            print("（未设 KBTA_EMBED_SERVER_TOKEN，跳过令牌校验项）")
        check("所有请求之后服务仍就绪", http.get(f"{root}/healthz").json().get("ok") is True)
    except httpx.HTTPError as exc:
        check("向量服务可达", False, f"{type(exc).__name__}：先起 deploy/embed_server.py")
    finally:
        http.close()
    print(f"\n契约核对：失败 {len(failures)} 项" + (f"：{'；'.join(failures)}" if failures else "，全部通过"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
