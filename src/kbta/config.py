"""配置加载：读环境变量，缺省取默认值。

读取顺序（前者优先）：
1. 进程环境变量；
2. 仓库根目录下的 .env 文件（只补缺，不覆盖已有环境变量）；
3. 本模块里的默认值。

凭据（KBTA_LLM_API_KEY、KBTA_EMBED_API_KEY）只从环境变量或 .env 来，不在代码里写任何真实值，
Settings 的 repr 里也不显示它。
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

# src/kbta/config.py -> 仓库根目录（以可编辑安装 / 源码运行为前提）
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MCP_TRANSPORTS = ("stdio", "sse", "streamable-http")

DEFAULTS: dict[str, str] = {
    "KBTA_DB_PATH": "data/kbta.db",
    "KBTA_LOG_DIR": "logs",
    "KBTA_MCP_TRANSPORT": "stdio",
    "KBTA_MCP_HOST": "127.0.0.1",
    "KBTA_MCP_PORT": "8765",
    "KBTA_WEB_HOST": "127.0.0.1",
    "KBTA_WEB_PORT": "8080",
    "KBTA_LLM_BASE_URL": "",
    "KBTA_LLM_API_KEY": "",
    "KBTA_LLM_MODEL": "",
    "KBTA_EMBED_BASE_URL": "",
    "KBTA_EMBED_API_KEY": "",
    "KBTA_EMBED_MODEL": "",
    "KBTA_EMBED_TIMEOUT": "60",
    "KBTA_EMBED_BATCH_SIZE": "16",
    "KBTA_QA_MIN_SCORE": "0.55",
    "KBTA_QA_TOP_K": "5",
    "KBTA_DEMO_CLOCK_SPEED": "1",
    # 以下四项《服务台工单提交规范》（OPS-TKT-2026-012）没有明文，在这里显式给默认值：
    # 公司所在时区（工作时间 09:00–18:00 按此时区计；演示设定与示例工单均为 UTC+8）
    "KBTA_BUSINESS_UTC_OFFSET": "+08:00",
    # 催办满 3 次后再等多少个工作小时仍未接手即升级（规范只写「催办满 3 次后仍未接手」，取催办间隔 2 小时）
    "KBTA_ESCALATE_AFTER_LAST_REMIND_HOURS": "2",
    # 自动催办 / 升级巡检间隔（真实秒）；0 表示不起后台巡检。5 秒是演示默认值，生产按工单量级调整（记账第 16 条）
    "KBTA_SWEEP_INTERVAL_SECONDS": "5",
    # 一键重置后演示时钟拨到的虚拟时间（周五上午，紧接示例工单时间线之后）
    "KBTA_DEMO_START": "2026-12-11T09:00:00+08:00",
}


class ConfigError(ValueError):
    """配置值不合法（例如端口不是整数）。"""


@dataclass(frozen=True)
class Settings:
    db_path: Path
    log_dir: Path
    mcp_transport: str
    mcp_host: str
    mcp_port: int
    web_host: str
    web_port: int
    llm_base_url: str
    llm_api_key: str = field(repr=False)
    llm_model: str
    embed_base_url: str
    embed_api_key: str = field(repr=False)
    embed_model: str
    demo_clock_speed: float
    # 向量请求超时（秒）与每批条数；慢端点可调大超时、调小批量
    embed_timeout: float = 60.0
    embed_batch_size: int = 16
    # 问答：最高相似度低于 qa_min_score 即拒答；每次问答检索 qa_top_k 块
    qa_min_score: float = 0.55
    qa_top_k: int = 5
    # 四期：催办升级与演示时钟（含义见 DEFAULTS 注释）
    business_tz: timezone = timezone(timedelta(hours=8))
    escalate_after_last_remind_hours: float = 2.0
    sweep_interval_seconds: float = 5.0
    demo_start: datetime = datetime(2026, 12, 11, 9, 0, tzinfo=timezone(timedelta(hours=8)))

    @property
    def llm_configured(self) -> bool:
        """模型凭据是否已配置（二期起问答链会用到）。"""
        return bool(self.llm_base_url and self.llm_api_key and self.llm_model)

    @property
    def embed_configured(self) -> bool:
        """向量端点是否已配置（建索引与 kb_search 需要三项都有）。"""
        return bool(self.embed_base_url and self.embed_api_key and self.embed_model)


def parse_dotenv(path: Path) -> dict[str, str]:
    """极简 .env 解析：每行 KEY=VALUE，# 开头为注释，值两端的成对引号会去掉。"""
    result: dict[str, str] = {}
    if not path.is_file():
        return result
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key:
            result[key] = value
    return result


def _resolve_path(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _to_int(name: str, value: str) -> int:
    try:
        return int(value)
    except ValueError as exc:
        raise ConfigError(f"{name} 必须是整数，当前值：{value!r}") from exc


def _to_positive_int(name: str, value: str) -> int:
    number = _to_int(name, value)
    if number <= 0:
        raise ConfigError(f"{name} 必须是大于 0 的整数，当前值：{value!r}")
    return number


def _to_float(name: str, value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise ConfigError(f"{name} 必须是数字，当前值：{value!r}") from exc
    if not math.isfinite(number) or number <= 0:
        raise ConfigError(f"{name} 必须是大于 0 的有限数字，当前值：{value!r}")
    return number


def _to_score(name: str, value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise ConfigError(f"{name} 必须是数字，当前值：{value!r}") from exc
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise ConfigError(f"{name} 必须在 0 到 1 之间，当前值：{value!r}")
    return number


def _to_top_k(name: str, value: str) -> int:
    number = _to_positive_int(name, value)
    if number > 20:
        raise ConfigError(f"{name} 不能大于 20，当前值：{value!r}")
    return number


_OFFSET = re.compile(r"^([+-])(\d{2}):(\d{2})$")


def _to_offset(name: str, value: str) -> timezone:
    m = _OFFSET.match(value.strip())
    if not m or int(m.group(2)) > 14 or int(m.group(3)) > 59:
        raise ConfigError(f"{name} 必须写成 +08:00 这样的 UTC 偏移，当前值：{value!r}")
    delta = timedelta(hours=int(m.group(2)), minutes=int(m.group(3)))
    return timezone(delta if m.group(1) == "+" else -delta)


def _to_non_negative(name: str, value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise ConfigError(f"{name} 必须是数字，当前值：{value!r}") from exc
    if not math.isfinite(number) or number < 0:
        raise ConfigError(f"{name} 必须是不小于 0 的有限数字，当前值：{value!r}")
    return number


def _to_datetime(name: str, value: str) -> datetime:
    try:
        moment = datetime.fromisoformat(value.strip())
    except ValueError as exc:
        raise ConfigError(f"{name} 必须是带时区的 ISO 时间，如 2026-12-11T09:00:00+08:00，当前值：{value!r}") from exc
    if moment.tzinfo is None:
        raise ConfigError(f"{name} 必须带时区偏移，当前值：{value!r}")
    return moment


def load_settings(
    environ: Mapping[str, str] | None = None,
    env_file: Path | None = PROJECT_ROOT / ".env",
) -> Settings:
    """组装配置。environ 缺省取 os.environ；env_file 传 None 表示不读 .env。"""
    env = dict(os.environ if environ is None else environ)
    file_values = parse_dotenv(env_file) if env_file is not None else {}

    def get(name: str) -> str:
        if name in env:
            return env[name]
        if name in file_values:
            return file_values[name]
        return DEFAULTS[name]

    transport = get("KBTA_MCP_TRANSPORT").strip()
    if transport not in MCP_TRANSPORTS:
        raise ConfigError(
            f"KBTA_MCP_TRANSPORT 只能是 {', '.join(MCP_TRANSPORTS)}，当前值：{transport!r}"
        )

    return Settings(
        db_path=_resolve_path(get("KBTA_DB_PATH")),
        log_dir=_resolve_path(get("KBTA_LOG_DIR")),
        mcp_transport=transport,
        mcp_host=get("KBTA_MCP_HOST"),
        mcp_port=_to_int("KBTA_MCP_PORT", get("KBTA_MCP_PORT")),
        web_host=get("KBTA_WEB_HOST"),
        web_port=_to_int("KBTA_WEB_PORT", get("KBTA_WEB_PORT")),
        llm_base_url=get("KBTA_LLM_BASE_URL"),
        llm_api_key=get("KBTA_LLM_API_KEY"),
        llm_model=get("KBTA_LLM_MODEL"),
        embed_base_url=get("KBTA_EMBED_BASE_URL"),
        embed_api_key=get("KBTA_EMBED_API_KEY"),
        embed_model=get("KBTA_EMBED_MODEL"),
        demo_clock_speed=_to_float("KBTA_DEMO_CLOCK_SPEED", get("KBTA_DEMO_CLOCK_SPEED")),
        embed_timeout=_to_float("KBTA_EMBED_TIMEOUT", get("KBTA_EMBED_TIMEOUT")),
        embed_batch_size=_to_positive_int("KBTA_EMBED_BATCH_SIZE", get("KBTA_EMBED_BATCH_SIZE")),
        qa_min_score=_to_score("KBTA_QA_MIN_SCORE", get("KBTA_QA_MIN_SCORE")),
        qa_top_k=_to_top_k("KBTA_QA_TOP_K", get("KBTA_QA_TOP_K")),
        business_tz=_to_offset("KBTA_BUSINESS_UTC_OFFSET", get("KBTA_BUSINESS_UTC_OFFSET")),
        escalate_after_last_remind_hours=_to_float(
            "KBTA_ESCALATE_AFTER_LAST_REMIND_HOURS", get("KBTA_ESCALATE_AFTER_LAST_REMIND_HOURS")),
        sweep_interval_seconds=_to_non_negative(
            "KBTA_SWEEP_INTERVAL_SECONDS", get("KBTA_SWEEP_INTERVAL_SECONDS")),
        demo_start=_to_datetime("KBTA_DEMO_START", get("KBTA_DEMO_START")),
    )
