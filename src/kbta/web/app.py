"""演示台后端：托管页面、健康检查、问答与工单接口、演示控制台。

页面：
- /        问答页（提交消息调 POST /api/ask：问答 / 拒答自动建单 / 查单 / 催办 / 转人工）
- /board   工单看板 + 演示控制台（演示时钟、拨快、一键重置、人工接管、关单、催办、升级、播报、调用链回放）
- /scorecard 成绩单面板（读 results/eval-report.json，与评测报告、README 数字表同一份数据）

只读接口（GET）：
- /healthz                       健康检查
- /api/tickets                   工单列表，可按 status / requester 过滤
- /api/tickets/{id}              单张工单详情与时间线
- /api/tickets/{id}/traces       与该工单相关的调用链关联号
- /api/query                     查单播报（requester / ticket_id / q）
- /api/notifications             播报（催办、升级通知）
- /api/trace/{trace_id}          调用链回放
- /api/docs                      已登记的知识库文档
- /api/clock                     演示时钟
- /api/scorecard                 最近一次评测结果（results/eval-report.json 原样）

写接口（POST，演示控制台用；工单写路径全部经工单服务 / 工单管家，与 MCP 工具同一套函数）：
- /api/ask                       {question, requester?}
- /api/tickets/{id}/takeover     {operator, note?}      人工接管
- /api/tickets/{id}/transition   {to_status, note?, assignee?, actor?}  状态流转（同 ticket_update）
- /api/tickets/{id}/close        {actor?, note?}        关单
- /api/tickets/{id}/remind       {actor?}               催办（服务端节流）
- /api/tickets/{id}/escalate     {reason, actor?}       升级
- /api/demo/advance              {hours | working_hours} 拨快演示时钟并立即巡检
- /api/demo/sweep                立即巡检一次
- /api/demo/reset                一键重置演示数据

/api/tickets 与 /api/tickets/{id} 本身只接受 GET。
演示台直接调用与 MCP 工具相同的服务函数（同一进程内），没有另写业务逻辑。
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from kbta import __version__
from kbta.kb.doc_index import list_documents
from kbta.tickets import TicketError

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEMO_REQUESTER = "demo-web"
NO_STORE = {"Cache-Control": "no-store"}
DEMO_OPERATOR = "苏晴"

_ERROR_STATUS = {"TICKET_NOT_FOUND": 404, "TRACE_NOT_FOUND": 404, "INVALID_ARGUMENT": 400,
                 "EMBED_UNAVAILABLE": 503, "LLM_UNAVAILABLE": 503, "INDEX_NOT_BUILT": 503,
                 "INDEX_MODEL_MISMATCH": 503, "ILLEGAL_TRANSITION": 409, "TICKET_CLOSED": 409,
                 "DUPLICATE_OPEN_TICKET": 409, "REMIND_THROTTLED": 429, "REMIND_LIMIT_REACHED": 409,
                 "REMIND_NOT_ALLOWED": 409}


def _runtime(request: Request):
    rt = getattr(request.app.state, "runtime", None)
    if rt is None:  # 首次请求时才读配置，避免导入模块就依赖本机配置
        rt = _build_runtime(request.app)
    return rt


def _build_runtime(app: Starlette):
    from kbta.config import load_settings
    from kbta.runtime import build_runtime

    state = app.state
    settings = state.settings or load_settings()
    if state.db_path is not None:  # 自定义库路径透传给问答、工单、调用链全部组件（二期记账第 9 条）
        settings = dataclasses.replace(settings, db_path=Path(state.db_path))
    state.runtime = build_runtime(settings, clock=state.clock, qa_fn=state.qa_fn)
    return state.runtime


def _db_path(request: Request) -> Path:
    return _runtime(request).settings.db_path


def _json(data: Any, status: int = 200) -> JSONResponse:
    return JSONResponse(data, status_code=status, headers=NO_STORE)


def _error(exc: TicketError) -> JSONResponse:
    return _json(exc.to_dict(), _ERROR_STATUS.get(exc.code, 400))


def _result(data: dict[str, Any]) -> JSONResponse:
    return _json(data, 200 if data.get("ok") else _ERROR_STATUS.get(data.get("error_code"), 400))


async def _body(request: Request) -> dict[str, Any] | None:
    try:
        body = await request.json()
    except ValueError:
        return None
    return body if isinstance(body, dict) else None


def _bad(message: str) -> JSONResponse:
    return _json({"ok": False, "error_code": "INVALID_ARGUMENT", "message": message}, 400)


def _json_only(handler):
    """演示控制台写接口只收 application/json：浏览器跨站表单提交带不了这个类型（跨站 fetch 会先被预检拦下），
    防止别的网页静默触发清库、接管、关单。"""
    async def wrapped(request: Request) -> JSONResponse:
        ctype = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if ctype != "application/json":
            return _json({"ok": False, "error_code": "UNSUPPORTED_MEDIA_TYPE",
                          "message": "写接口只接受 Content-Type: application/json"}, 415)
        return await handler(request)

    wrapped.__name__ = handler.__name__
    return wrapped


async def _ticket_call(fn, *args, **kwargs) -> JSONResponse:
    try:
        result = await run_in_threadpool(fn, *args, **kwargs)
    except TicketError as exc:
        return _error(exc)
    return _result(result)


async def qa_page(request: Request) -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html; charset=utf-8", headers=NO_STORE)


async def scorecard_page(request: Request) -> FileResponse:
    return FileResponse(STATIC_DIR / "scorecard.html", media_type="text/html; charset=utf-8", headers=NO_STORE)


async def api_scorecard(request: Request) -> JSONResponse:
    """成绩单面板的数据：最近一次评测落的 results/eval-report.json 原样返回（面板不重新计算任何数字）。"""
    from kbta.evaluation.report import load_report

    data = await run_in_threadpool(load_report, request.app.state.results_dir)
    if data is None:
        return _json({"ok": False, "error_code": "EVAL_NOT_RUN",
                      "message": "还没有评测结果：先运行 scripts/run_eval.py"}, 404)
    return _json({"ok": True, **data})


async def board_page(request: Request) -> FileResponse:
    return FileResponse(STATIC_DIR / "board.html", media_type="text/html; charset=utf-8", headers=NO_STORE)


async def healthz(request: Request) -> JSONResponse:
    return JSONResponse({"ok": True, "service": "kb-ticket-agent-web", "version": __version__})


async def api_tickets(request: Request) -> JSONResponse:
    return await _ticket_call(_runtime(request).service.list_tickets,
                              status=request.query_params.get("status"),
                              requester=request.query_params.get("requester"), limit=200)


async def api_ticket_detail(request: Request) -> JSONResponse:
    return await _ticket_call(_runtime(request).service.get_ticket, request.path_params["ticket_id"])


async def api_ticket_traces(request: Request) -> JSONResponse:
    ids = await run_in_threadpool(_runtime(request).recorder.traces_for_ticket, request.path_params["ticket_id"])
    return _json({"ok": True, "trace_ids": ids})


async def api_ask(request: Request) -> JSONResponse:
    """问答窗口：消息走服务台 Agent（问答与 kb_answer 同一个服务函数，拒答自动建单；另识别查单 / 催办 / 转人工）。"""
    body = await _body(request)
    question = body.get("question") if body else None
    if not isinstance(question, str) or not question.strip():
        return _bad("question 不能为空")
    requester = body.get("requester") if body else None
    if requester is not None and (not isinstance(requester, str) or not requester.strip()):
        return _bad("requester 必须是非空字符串")
    requester = requester.strip() if requester else DEMO_REQUESTER
    answer_fn = getattr(request.app.state, "answer_fn", None)
    if answer_fn is not None:  # 测试注入的整条问答替身：原样透传
        result = await run_in_threadpool(answer_fn, question, requester)
    else:
        result = await run_in_threadpool(_runtime(request).desk.handle_message, question, requester, "web")
    return _json(result, 200 if result.get("ok") or result.get("intent") in ("status", "remind", "transfer")
                 else _ERROR_STATUS.get(result.get("error_code"), 500))


async def api_query(request: Request) -> JSONResponse:
    q = request.query_params
    result = await run_in_threadpool(_runtime(request).steward.query_status,
                                     q.get("requester"), q.get("q"), q.get("ticket_id"))
    return _result(result)


async def api_takeover(request: Request) -> JSONResponse:
    body = await _body(request) or {}
    result = await run_in_threadpool(_runtime(request).steward.takeover, request.path_params["ticket_id"],
                                     body.get("operator") or DEMO_OPERATOR, body.get("note"))
    return _result(result)


async def api_transition(request: Request) -> JSONResponse:
    body = await _body(request) or {}
    return await _ticket_call(_runtime(request).steward.update, request.path_params["ticket_id"],
                              to_status=body.get("to_status"), note=body.get("note"),
                              assignee=body.get("assignee"), actor=body.get("actor") or DEMO_OPERATOR)


async def api_close(request: Request) -> JSONResponse:
    body = await _body(request) or {}
    return await _ticket_call(_runtime(request).steward.close, request.path_params["ticket_id"],
                              body.get("actor") or "提问人", body.get("note"))


async def api_remind(request: Request) -> JSONResponse:
    body = await _body(request) or {}
    result = await run_in_threadpool(_runtime(request).steward.remind, request.path_params["ticket_id"],
                                     body.get("actor") or "提问人")
    return _result(result)


async def api_escalate(request: Request) -> JSONResponse:
    body = await _body(request) or {}
    reason = body.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        return _bad("reason 不能为空")
    result = await run_in_threadpool(_runtime(request).steward.escalate, request.path_params["ticket_id"],
                                     reason, body.get("actor") or DEMO_OPERATOR)
    return _result(result)


async def api_notifications(request: Request) -> JSONResponse:
    return await _ticket_call(_runtime(request).service.list_notifications, limit=50,
                              ticket_id=request.query_params.get("ticket_id"))


async def api_trace(request: Request) -> JSONResponse:
    result = await run_in_threadpool(_runtime(request).recorder.replay,
                                     request.path_params["trace_id"].strip().upper())
    return _result(result)


async def api_clock(request: Request) -> JSONResponse:
    from kbta import demo

    return _json(await run_in_threadpool(demo.clock_info, _runtime(request)))


async def api_demo_advance(request: Request) -> JSONResponse:
    from kbta import demo

    body = await _body(request) or {}
    result = await run_in_threadpool(demo.advance, _runtime(request),
                                     hours=body.get("hours") or 0, working_hours=body.get("working_hours") or 0)
    return _result(result)


async def api_demo_sweep(request: Request) -> JSONResponse:
    from kbta.runtime import sweep_once

    return _json(await run_in_threadpool(sweep_once, _runtime(request)))


async def api_demo_reset(request: Request) -> JSONResponse:
    from kbta import demo

    return _result(await run_in_threadpool(demo.reset_demo, _runtime(request)))


async def api_docs(request: Request) -> JSONResponse:
    docs = await run_in_threadpool(list_documents, _db_path(request))
    return _json({"ok": True, "count": len(docs), "documents": docs})


@contextlib.asynccontextmanager
async def _lifespan(app: Starlette) -> AsyncIterator[None]:
    """真实起服务（uvicorn）时启动后台巡检；测试用 ASGITransport 不走 lifespan，不会起线程。"""
    stop = None
    if app.state.background_sweep:
        from kbta.runtime import start_sweeper

        rt = app.state.runtime or await asyncio.to_thread(_build_runtime, app)
        stop = start_sweeper(rt)
    try:
        yield
    finally:
        if stop is not None:
            stop.set()


def create_app(
    db_path: Path | None = None,
    answer_fn: Any = None,
    *,
    qa_fn: Any = None,
    clock: Any = None,
    settings: Any = None,
    background_sweep: bool = True,
    results_dir: Path | None = None,
) -> Starlette:
    """组装演示台应用。

    - db_path：库路径，缺省取配置 KBTA_DB_PATH；给了就透传给问答、工单、调用链（测试可传临时库）；
    - answer_fn：测试注入的整条问答替身 answer_fn(question, requester)，给了就原样透传、不建单；
    - qa_fn：替换服务台 Agent 内部的问答函数（签名同 qa_agent.answer），其余链路照常；
    - clock / settings：测试注入时钟与配置；
    - results_dir：评测结果目录，缺省 results/（成绩单面板读其中的 eval-report.json）。
    """
    application = Starlette(
        routes=[
            Route("/", qa_page),
            Route("/board", board_page),
            Route("/scorecard", scorecard_page),
            Route("/api/scorecard", api_scorecard),
            Route("/healthz", healthz),
            Route("/api/tickets", api_tickets),
            Route("/api/tickets/{ticket_id}", api_ticket_detail),
            Route("/api/tickets/{ticket_id}/traces", api_ticket_traces),
            Route("/api/tickets/{ticket_id}/takeover", _json_only(api_takeover), methods=["POST"]),
            Route("/api/tickets/{ticket_id}/transition", _json_only(api_transition), methods=["POST"]),
            Route("/api/tickets/{ticket_id}/close", _json_only(api_close), methods=["POST"]),
            Route("/api/tickets/{ticket_id}/remind", _json_only(api_remind), methods=["POST"]),
            Route("/api/tickets/{ticket_id}/escalate", _json_only(api_escalate), methods=["POST"]),
            Route("/api/query", api_query),
            Route("/api/notifications", api_notifications),
            Route("/api/trace/{trace_id}", api_trace),
            Route("/api/clock", api_clock),
            Route("/api/demo/advance", _json_only(api_demo_advance), methods=["POST"]),
            Route("/api/demo/sweep", _json_only(api_demo_sweep), methods=["POST"]),
            Route("/api/demo/reset", _json_only(api_demo_reset), methods=["POST"]),
            Route("/api/docs", api_docs),
            Route("/api/ask", _json_only(api_ask), methods=["POST"]),
            Mount("/static", app=StaticFiles(directory=STATIC_DIR), name="static"),
        ],
        lifespan=_lifespan,
    )
    application.state.db_path = db_path
    application.state.answer_fn = answer_fn
    application.state.qa_fn = qa_fn
    application.state.clock = clock
    application.state.settings = settings
    application.state.runtime = None
    application.state.background_sweep = background_sweep
    if results_dir is None:
        from kbta.evaluation.report import RESULTS_DIR as results_dir
    application.state.results_dir = Path(results_dir)
    return application


app = create_app()


def main() -> None:
    import uvicorn

    from kbta.config import load_settings

    settings = load_settings()
    uvicorn.run(app, host=settings.web_host, port=settings.web_port, log_level="warning")


if __name__ == "__main__":
    main()
