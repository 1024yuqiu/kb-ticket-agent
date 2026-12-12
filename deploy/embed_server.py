r"""本机向量服务：bge-small-zh-v1.5（ONNX，onnxruntime CPU 推理），接口形状兼容 OpenAI `POST /v1/embeddings`。

给 2 核 2G 的部署机用，替代临时 Colab 会话里的 bge-m3 端点。现有客户端（src/kbta/kb/embedding.py）
按 `KBTA_EMBED_BASE_URL + /embeddings` 发 `{"model", "input": [...]}`、带 `Authorization: Bearer <KBTA_EMBED_API_KEY>`，
读回 `data[i].index / data[i].embedding` 与 `usage.total_tokens`；本服务照这个契约应答。

用法（在仓库根目录，用 deploy/.venv 里装了 deploy/requirements-embed.txt 的解释器）：
    deploy/.venv/bin/python deploy/embed_server.py                 # 默认端口 8090
    deploy/.venv/bin/python deploy/embed_server.py --port 8091
    deploy/.venv/bin/python deploy/embed_server.py --check-only    # 只加载模型并自检，不起服务

启动顺序：校验模型文件 SHA-256（deploy/models/MANIFEST.json）→ 加载分词器与 ONNX 模型 → 进程内探针自检
（维度、单位长度、相关 / 无关探针相似度差）→ 只绑 127.0.0.1 监听 → 经 HTTP 自己调一发探针 → 打印 READY 后才对外服务。
自检之前到达的请求一律 503；任何一步不过就退出（退出码 2），不带病对外。

环境变量（命令行参数优先）：
- KBTA_EMBED_SERVER_PORT     监听端口，默认 8090（地址固定 127.0.0.1，不提供改绑外网的开关）
- KBTA_EMBED_SERVER_TOKEN    设了就要求请求头 `Authorization: Bearer <令牌>`，问答侧 KBTA_EMBED_API_KEY 填同一个值；
                             不设则不校验（仍只有本机能连），启动时打警告
- KBTA_EMBED_SERVER_THREADS  onnxruntime 单次推理线程数，默认 2（对应 2 核机器）
- KBTA_EMBED_SERVER_MAX_BATCH 单次请求最多几条文本，默认 64
- KBTA_EMBED_SERVER_SUB_BATCH 一次前向送几条，默认 1（实测逐条送最快、内存最低：同批要补齐到最长一条，补齐的空位白算）
- KBTA_EMBED_SERVER_MEM_ARENA onnxruntime 内存竞技场，默认 0 关（开着时 RSS 停在见过的最大批次不回落，2G 机器上不划算）
- KBTA_EMBED_SERVER_MODEL_DIR 模型目录，默认 deploy/models/bge-small-zh-v1.5

日志只记条数、token 数、耗时与截断条数，不记请求原文与请求头。
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import hmac
import json
import logging
import os
import secrets
import signal
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fetch_model  # noqa: E402  同目录的模型清单与校验

HOST = "127.0.0.1"
DEFAULT_PORT = 8090
MAX_BODY_BYTES = 4 * 1024 * 1024
MAX_INPUT_CHARS = 8192
# 实测（132 块全量向量化，2 线程）：逐条 + 关竞技场 10.2 秒、峰值 RSS 196 MB；16 条一批 + 开竞技场 27.1 秒、RSS 432 MB 且不回落
SUB_BATCH = 1
# 与评测运行器（src/kbta/evaluation/runner.py PROBE / MIN_PROBE_GAP）同一组探针与门槛
PROBE = ("出差住宿报销标准是多少",
         "差旅住宿费用按城市等级报销，一线城市每晚住宿费有上限",
         "今天晚饭吃红烧肉还是清蒸鱼")
MIN_PROBE_GAP = 0.15
SELF_PROBE_HEADER = "X-Embed-Self-Probe"

log = logging.getLogger("embed_server")


class SelfCheckError(RuntimeError):
    """启动自检不过。"""


# ---------- 进程内存（RSS） ----------

def rss_bytes() -> tuple[int | None, int | None]:
    """返回（当前 RSS，峰值 RSS）字节数。Linux 读 /proc/self/status（VmRSS / VmHWM），
    Windows 取工作集（WorkingSetSize / PeakWorkingSetSize）。取不到时为 None。"""
    status = Path("/proc/self/status")
    if status.is_file():
        cur = peak = None
        for line in status.read_text().splitlines():
            if line.startswith("VmRSS:"):
                cur = int(line.split()[1]) * 1024
            elif line.startswith("VmHWM:"):
                peak = int(line.split()[1]) * 1024
        return cur, peak
    if sys.platform == "win32":
        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        kernel32.K32GetProcessMemoryInfo.restype = ctypes.c_int
        if kernel32.K32GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return int(pmc.WorkingSetSize), int(pmc.PeakWorkingSetSize)
    return None, None


def _mb(n: int | None) -> float | None:
    return None if n is None else round(n / 1024 / 1024, 1)


# ---------- 模型 ----------

class Encoder:
    """分词 → ONNX 前向 → 取 [CLS] 位置 → L2 单位化（与 BGE 官方 sentence-transformers 配置一致：CLS 池化、归一化）。"""

    def __init__(self, model_dir: Path, manifest: dict, threads: int, *,
                 sub_batch: int = SUB_BATCH, mem_arena: bool = False) -> None:
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        pooling = json.loads((model_dir / "pooling_config.json").read_text(encoding="utf-8"))
        self.model_id = manifest["model_id"]
        self.dim = int(manifest["dim"])
        self.max_tokens = int(manifest["max_tokens"])
        if config.get("hidden_size") != self.dim or pooling.get("word_embedding_dimension") != self.dim:
            raise SelfCheckError(f"模型配置维度 {config.get('hidden_size')} 与清单 {self.dim} 不一致")
        if not pooling.get("pooling_mode_cls_token"):
            raise SelfCheckError("池化配置不是 CLS 池化，与本服务实现不符")
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=self.max_tokens)
        self.tokenizer.enable_padding(pad_id=config.get("pad_token_id", 0), pad_token="[PAD]")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # 内存竞技场：开着时 onnxruntime 按见过的最大批次留住内存，RSS 不回落；关掉后每次推理现申请现释放
        opts.enable_cpu_mem_arena = mem_arena
        self.sub_batch = max(1, sub_batch)
        self.mem_arena = mem_arena
        self.session = ort.InferenceSession(str(model_dir / "model.onnx"), sess_options=opts,
                                            providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}
        need = {"input_ids", "attention_mask"}
        if not need <= self.input_names:
            raise SelfCheckError(f"ONNX 模型输入缺 {sorted(need - self.input_names)}")
        self._lock = threading.Lock()  # 推理串行：2 核机器上并发推理只会抢核、抬内存

    def encode(self, texts: list[str]) -> tuple[np.ndarray, int, int]:
        """返回（[n, dim] float32 单位向量，实际计入的 token 数，被截断的条数）。"""
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        tokens = truncated = 0
        with self._lock:
            for start in range(0, len(order), self.sub_batch):
                idx = order[start:start + self.sub_batch]
                encs = self.tokenizer.encode_batch([texts[i] for i in idx])
                ids = np.array([e.ids for e in encs], dtype=np.int64)
                mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
                feed = {"input_ids": ids, "attention_mask": mask}
                if "token_type_ids" in self.input_names:
                    feed["token_type_ids"] = np.zeros_like(ids)
                hidden = self.session.run(None, feed)[0]
                if hidden.ndim != 3 or hidden.shape[-1] != self.dim:
                    raise SelfCheckError(f"模型输出形状 {hidden.shape} 与维度 {self.dim} 不符")
                cls = hidden[:, 0, :].astype(np.float32)
                norms = np.linalg.norm(cls, axis=1, keepdims=True)
                out[idx] = cls / np.where(norms == 0, 1.0, norms)
                tokens += int(mask.sum())
                truncated += sum(1 for e in encs if e.overflowing)
        return out, tokens, truncated


def self_check(encoder: Encoder) -> dict[str, float]:
    vecs, _, _ = encoder.encode(list(PROBE))
    if vecs.shape != (3, encoder.dim):
        raise SelfCheckError(f"探针向量形状 {vecs.shape}，预期 (3, {encoder.dim})")
    if not np.all(np.isfinite(vecs)):
        raise SelfCheckError("探针向量含 NaN/Inf")
    norms = np.linalg.norm(vecs, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise SelfCheckError(f"探针向量没有单位化：{norms.tolist()}")
    related, unrelated = float(vecs[0] @ vecs[1]), float(vecs[0] @ vecs[2])
    if related - unrelated < MIN_PROBE_GAP:
        raise SelfCheckError(f"相关 / 无关探针相似度差 {related - unrelated:.4f} 小于 {MIN_PROBE_GAP}")
    return {"related": related, "unrelated": unrelated, "gap": related - unrelated}


# ---------- HTTP ----------

class State:
    def __init__(self, encoder: Encoder, token: str, max_batch: int) -> None:
        self.encoder = encoder
        self.token = token
        self.max_batch = max_batch
        self.ready = False
        self.probe_nonce = secrets.token_hex(16)
        self.started = time.time()
        self.requests = 0
        self.inputs = 0
        self.truncated = 0
        self.stat_lock = threading.Lock()
        self.aliases = {encoder.model_id, f"BAAI/{encoder.model_id}"}


class ApiError(Exception):
    def __init__(self, status: int, message: str, *, kind: str = "invalid_request_error",
                 param: str | None = None, code: str | None = None) -> None:
        super().__init__(message)
        self.status, self.kind, self.param, self.code = status, kind, param, code


def parse_request(body: dict[str, Any], state: State) -> tuple[list[str], str, str]:
    """校验 OpenAI 风格请求，返回（文本列表，应答里的模型名，编码格式）。"""
    model = body.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ApiError(400, "缺少 model 字段", param="model")
    if model.strip() not in state.aliases:
        raise ApiError(404, f"本服务只提供 {state.encoder.model_id}，请求的模型 {model!r} 不存在",
                       param="model", code="model_not_found")
    raw = body.get("input")
    texts = [raw] if isinstance(raw, str) else raw
    if not isinstance(texts, list) or not texts:
        raise ApiError(400, "input 须是非空字符串或非空字符串数组", param="input")
    if len(texts) > state.max_batch:
        raise ApiError(400, f"单次最多 {state.max_batch} 条文本，本次 {len(texts)} 条", param="input")
    for t in texts:
        if not isinstance(t, str):
            raise ApiError(400, "input 只接受字符串（不接受 token 数组）", param="input")
        if not t.strip():
            raise ApiError(400, "input 里不能有空字符串", param="input")
        if len(t) > MAX_INPUT_CHARS:
            raise ApiError(400, f"单条文本不能超过 {MAX_INPUT_CHARS} 字", param="input")
    fmt = body.get("encoding_format") or "float"
    if fmt not in ("float", "base64"):
        raise ApiError(400, "encoding_format 只能是 float 或 base64", param="encoding_format")
    dims = body.get("dimensions")
    if dims is not None and dims != state.encoder.dim:
        raise ApiError(400, f"本模型只输出 {state.encoder.dim} 维，不支持 dimensions={dims!r}", param="dimensions")
    return texts, model.strip(), fmt


def make_handler(state: State) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "kbta-embed/1"
        protocol_version = "HTTP/1.1"
        timeout = 60  # 套接字读写超时：卡住或空闲的连接 60 秒后断开，不长期占线程

        def log_message(self, fmt: str, *args: Any) -> None:  # 访问日志由业务日志代替，不记原始请求行以外的内容
            pass

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _error(self, err: ApiError) -> None:
            # 出错的请求一律应答后关连接（带 Connection: close），不让残留字节污染长连接上的下一条请求
            self.close_connection = True
            self._send(err.status, {"error": {"message": str(err), "type": err.kind,
                                              "param": err.param, "code": err.code}})

        def _is_self_probe(self) -> bool:
            got = self.headers.get(SELF_PROBE_HEADER, "")
            return bool(got) and hmac.compare_digest(got, state.probe_nonce)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/healthz":
                cur, peak = rss_bytes()
                self._send(200 if state.ready else 503, {
                    "ok": state.ready, "model": state.encoder.model_id, "dim": state.encoder.dim,
                    "max_tokens": state.encoder.max_tokens, "uptime_s": round(time.time() - state.started, 1),
                    "requests": state.requests, "inputs": state.inputs, "truncated_inputs": state.truncated,
                    "rss_mb": _mb(cur), "peak_rss_mb": _mb(peak)})
            elif self.path == "/v1/models":
                self._send(200, {"object": "list", "data": [
                    {"id": state.encoder.model_id, "object": "model", "owned_by": "local"}]})
            else:
                self._error(ApiError(404, f"没有 {self.path}", code="not_found"))

        def do_POST(self) -> None:  # noqa: N802
            started = time.monotonic()
            if self.path != "/v1/embeddings":
                self._error(ApiError(404, f"没有 {self.path}，向量接口是 POST /v1/embeddings", code="not_found"))
                return
            # 先把请求体按 Content-Length 读完（上限 MAX_BODY_BYTES），再做就绪 / 鉴权判断：
            # 不然对方还在发送时这边就应答并关连接，客户端拿到的是连接错误而不是 401 / 503
            try:
                length = int(self.headers.get("Content-Length") or -1)
            except ValueError:
                length = -1
            if length < 0:
                self._error(ApiError(411, "需要 Content-Length"))
                return
            if length > MAX_BODY_BYTES:
                self._error(ApiError(413, f"请求体超过 {MAX_BODY_BYTES} 字节"))
                return
            raw_body = self.rfile.read(length)
            if not state.ready and not self._is_self_probe():
                self._error(ApiError(503, "服务自检尚未完成", kind="server_error", code="not_ready"))
                return
            if state.token:
                auth = self.headers.get("Authorization", "")
                if not hmac.compare_digest(auth.encode("utf-8"), f"Bearer {state.token}".encode("utf-8")):
                    self._error(ApiError(401, "令牌不对或缺少 Authorization 头", kind="authentication_error",
                                         code="invalid_api_key"))
                    return
            try:
                body = json.loads(raw_body.decode("utf-8"))
                if not isinstance(body, dict):
                    raise ApiError(400, "请求体须是 JSON 对象")
                texts, model, fmt = parse_request(body, state)
            except ApiError as err:
                self._error(err)
                return
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._error(ApiError(400, "请求体不是合法的 UTF-8 JSON"))
                return
            try:
                vecs, tokens, truncated = state.encoder.encode(texts)
            except Exception as exc:  # 推理失败按 500 报出，客户端会重试
                log.exception("推理失败")
                self._error(ApiError(500, f"推理失败：{type(exc).__name__}", kind="server_error"))
                return
            if fmt == "base64":
                items = [base64.b64encode(v.astype("<f4").tobytes()).decode("ascii") for v in vecs]
            else:
                items = [v.tolist() for v in vecs]
            self._send(200, {
                "object": "list",
                "data": [{"object": "embedding", "index": i, "embedding": e} for i, e in enumerate(items)],
                "model": model,
                "usage": {"prompt_tokens": tokens, "total_tokens": tokens}})
            with state.stat_lock:
                state.requests += 1
                state.inputs += len(texts)
                state.truncated += truncated
            log.info("embeddings 条数=%d tokens=%d 截断=%d 耗时=%.0fms", len(texts), tokens, truncated,
                     (time.monotonic() - started) * 1000)
            if truncated:
                log.warning("本次有 %d 条超过 %d token 被截断（BGE 模型上限）", truncated, state.encoder.max_tokens)

    return Handler


def http_self_probe(port: int, state: State) -> None:
    """服务绑好端口后，经 HTTP 走一遍完整请求路径（含鉴权），结果与进程内探针一致才算通过。"""
    payload = json.dumps({"model": state.encoder.model_id, "input": list(PROBE)}).encode("utf-8")
    headers = {"Content-Type": "application/json", SELF_PROBE_HEADER: state.probe_nonce}
    if state.token:
        headers["Authorization"] = f"Bearer {state.token}"
    req = urllib.request.Request(f"http://{HOST}:{port}/v1/embeddings", data=payload, headers=headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # 本机回环，不走代理
    with opener.open(req, timeout=60) as resp:
        body = json.loads(resp.read())
    data = sorted(body["data"], key=lambda d: d["index"])
    if len(data) != 3 or any(len(d["embedding"]) != state.encoder.dim for d in data):
        raise SelfCheckError("HTTP 探针返回条数或维度不对")
    v = np.array([d["embedding"] for d in data], dtype=np.float32)
    gap = float(v[0] @ v[1]) - float(v[0] @ v[2])
    if gap < MIN_PROBE_GAP or not isinstance(body.get("usage", {}).get("total_tokens"), int):
        raise SelfCheckError(f"HTTP 探针结果不对：相似度差 {gap:.4f}")


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    try:
        number = int(value)
    except ValueError as exc:
        raise SystemExit(f"{name} 必须是整数，当前值：{value!r}") from exc
    if number <= 0:
        raise SystemExit(f"{name} 必须大于 0，当前值：{value!r}")
    return number


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    parser = argparse.ArgumentParser(description="本机向量服务（bge-small-zh-v1.5 ONNX，OpenAI /v1/embeddings 兼容）")
    parser.add_argument("--port", type=int, default=_env_int("KBTA_EMBED_SERVER_PORT", DEFAULT_PORT))
    parser.add_argument("--threads", type=int, default=_env_int("KBTA_EMBED_SERVER_THREADS", 2))
    parser.add_argument("--max-batch", type=int, default=_env_int("KBTA_EMBED_SERVER_MAX_BATCH", 64))
    parser.add_argument("--sub-batch", type=int, default=_env_int("KBTA_EMBED_SERVER_SUB_BATCH", SUB_BATCH))
    parser.add_argument("--mem-arena", action="store_true",
                        default=os.environ.get("KBTA_EMBED_SERVER_MEM_ARENA", "0").strip() == "1",
                        help="打开 onnxruntime 内存竞技场（默认关）")
    parser.add_argument("--model-dir", type=Path,
                        default=Path(os.environ.get("KBTA_EMBED_SERVER_MODEL_DIR") or fetch_model.model_dir(
                            fetch_model.load_manifest())))
    parser.add_argument("--check-only", action="store_true", help="只加载模型并自检，不起服务")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("端口须在 1–65535")

    manifest = fetch_model.load_manifest()
    rss0, _ = rss_bytes()
    try:
        if Path(args.model_dir).resolve() == fetch_model.model_dir(manifest).resolve():
            problems = fetch_model.verify(manifest)
            if problems:
                raise SelfCheckError("模型文件校验不过：" + "；".join(problems) + "（先跑 deploy/fetch_model.py）")
            log.info("模型文件 SHA-256 校验通过（%d 个文件）", len(manifest["files"]))
        else:
            log.warning("使用清单外的模型目录 %s，跳过 SHA-256 校验", args.model_dir)
        t0 = time.monotonic()
        encoder = Encoder(Path(args.model_dir), manifest, args.threads, sub_batch=args.sub_batch,
                          mem_arena=args.mem_arena)
        rss1, _ = rss_bytes()
        log.info("模型已加载：%s，维度 %d，线程 %d，每次前向 %d 条，内存竞技场 %s，用时 %.1fs；RSS %s MB（加载前 %s MB）",
                 encoder.model_id, encoder.dim, args.threads, encoder.sub_batch, "开" if encoder.mem_arena else "关",
                 time.monotonic() - t0, _mb(rss1), _mb(rss0))
        probe = self_check(encoder)
        log.info("进程内探针自检通过：相关 %.4f / 无关 %.4f（差 %.4f，门槛 %.2f）",
                 probe["related"], probe["unrelated"], probe["gap"], MIN_PROBE_GAP)
    except SelfCheckError as exc:
        log.error("自检不过，不起服务：%s", exc)
        return 2
    if args.check_only:
        cur, peak = rss_bytes()
        log.info("仅自检模式结束；RSS %s MB，峰值 %s MB", _mb(cur), _mb(peak))
        return 0

    token = os.environ.get("KBTA_EMBED_SERVER_TOKEN", "")
    if not token:
        log.warning("未设置 KBTA_EMBED_SERVER_TOKEN：不校验令牌（只绑 127.0.0.1，仅本机可连）")
    state = State(encoder, token, args.max_batch)
    try:
        server = ThreadingHTTPServer((HOST, args.port), make_handler(state))
    except OSError as exc:
        log.error("绑定 %s:%d 失败：%s", HOST, args.port, exc)
        return 2
    server.daemon_threads = True
    worker = threading.Thread(target=server.serve_forever, name="http", daemon=True)
    worker.start()
    try:
        http_self_probe(args.port, state)
    except Exception as exc:  # 任何形式的 HTTP 自检失败都不对外
        log.error("HTTP 探针自检不过，不对外服务：%s", exc)
        server.shutdown()
        server.server_close()
        return 2
    state.ready = True
    cur, peak = rss_bytes()
    log.info("READY http://%s:%d/v1 model=%s dim=%d；RSS %s MB，峰值 %s MB",
             HOST, args.port, encoder.model_id, encoder.dim, _mb(cur), _mb(peak))

    stop = threading.Event()

    def _stop(signum: int, _frame: Any) -> None:
        log.info("收到信号 %d，停止服务", signum)
        stop.set()

    signal.signal(signal.SIGINT, _stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _stop)
    while not stop.wait(0.5):
        pass
    server.shutdown()
    server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
