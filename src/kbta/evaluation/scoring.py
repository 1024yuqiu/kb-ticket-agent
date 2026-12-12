"""逐题计分与汇总（纯计算，不调模型、不读写库）。

口径（TASKBOOK-B 第 6 章）：
- 答案正确率：60 道有答案题，按要点命中计分；以 LLM 裁判逐条判定为准，规则匹配（要点的同义写法是否出现在回答里）
  作交叉核对，两者分歧的题列入报告供人工抽检。一道题的全部要点都命中才算答对；被拒答的题全部要点记未命中。
- 检索命中率：应命中的来源文档是否进入检索结果（top-k，k = KBTA_QA_TOP_K）；另给 top-1 命中率。
- 引用正确率：作答的有答案题里，引用列表至少有一条来自应命中文档的题数占比。另核对引用片段与索引块原文逐字一致，
  但片段本来就由代码从索引块原样取出，这一项只是防回归检查，不进主数字。
- 拒答正确率：20 道文档外题里，正确拒答且自动建单（source=refusal）的题数占比。
- 转工单准确率：该转的转了（文档外题拒答并建单）+ 不该转的没乱转（有答案题正常作答、没建单），80 题合并计分。
- 成本：问答单成本按每题的模型调用次数与输入 / 输出 token、按单价折算；工单侧成本是建单链路里的模型调用（本作品
  分类为规则分类、不调模型，如实记 0）。耗时取运行器在 kb_answer 同一服务函数外层量的墙钟时间。
"""

from __future__ import annotations

import json
import math
import re
import statistics
import unicodedata
from typing import Any

from kbta.evaluation.dataset import EvalItem

# 单价（人民币元 / 百万 token）。来源：DeepSeek 官方价目页 https://api-docs.deepseek.com/zh-cn/quick_start/pricing
# （2026-12-11 查阅）。.env 配置的 deepseek-chat 实际由 deepseek-flash 提供服务（接口返回的 model 字段）。
# 按上限口径折算：一律按高峰时段、缓存未命中单价，不计缓存命中与空闲时段半价。
PRICING = {
    "deepseek-flash": {"input_per_m": 2.0, "output_per_m": 8.0},
}
PRICING_BASIS = ("DeepSeek 官方价目页（api-docs.deepseek.com/zh-cn/quick_start/pricing，2026-12-11 查阅）"
                 "deepseek-flash 高峰时段、缓存未命中单价：输入 2 元 / 百万 token、输出 8 元 / 百万 token；"
                 "按上限口径折算，不计缓存命中与空闲时段半价")

_CITE = re.compile(r"\[\d{1,4}\]")
_SPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """规则匹配用：NFKC 全半角统一、大小写统一、去掉空白。"""
    return _SPACE.sub("", unicodedata.normalize("NFKC", text or "").casefold())


def strip_citations(text: str) -> str:
    return _CITE.sub("", text or "").strip()


def rule_hits(item: EvalItem, answer: str) -> list[bool]:
    body = normalize(strip_citations(answer))
    return [any(normalize(a) in body for a in kp.any) for kp in item.key_points]


# ---------- LLM 裁判 ----------

JUDGE_SYSTEM = (
    "你是严格的问答评测裁判。给你一道员工提问、系统的回答和若干条标准答案要点，"
    "逐条判断回答是否包含该要点的实质内容。\n"
    "判定规则：\n"
    "1. 数字、天数、金额、时限、审批人等关键信息必须与要点一致，同义改写算命中；\n"
    "2. 回答里与要点矛盾、或只说了一半（如漏了要点里的条件）算未命中；\n"
    "3. 只看回答文字本身，不替回答补充；回答里的 [1] 之类是出处编号，忽略即可。\n"
    "只输出一个 JSON 对象，不要输出别的文字：{\"hits\": [true 或 false，与要点逐条对应], "
    "\"notes\": [每条要点一句话理由]}"
)


def judge_messages(item: EvalItem, answer: str) -> list[dict[str, str]]:
    points = "\n".join(f"{n}. {kp.point}" for n, kp in enumerate(item.key_points, start=1))
    user = (f"【提问】\n{item.question}\n\n【回答】\n{strip_citations(answer)}\n\n"
            f"【标准答案要点】（共 {len(item.key_points)} 条）\n{points}")
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def parse_judge(text: str, n_points: int) -> tuple[list[bool], list[str]]:
    """解析裁判输出；格式不对抛 ValueError（由运行器重试）。"""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("裁判输出里没有 JSON 对象")
    data = json.loads(text[start:end + 1])
    hits = data.get("hits")
    if not isinstance(hits, list) or len(hits) != n_points or not all(isinstance(h, bool) for h in hits):
        raise ValueError(f"裁判 hits 须是 {n_points} 个布尔值")
    notes = data.get("notes")
    notes = [str(x) for x in notes] if isinstance(notes, list) else []
    notes = (notes + [""] * n_points)[:n_points]
    return hits, notes


# ---------- 逐题 ----------

def refusal_gate(reason: str | None) -> str | None:
    if not reason:
        return None
    if "低于阈值" in reason or "没有返回任何块" in reason:
        return "阈值闸"
    if "无答案" in reason:
        return "模型闸"
    if "出处" in reason:
        return "引用闸"
    return "其他"


def cost_cny(model: str | None, input_tokens: int, output_tokens: int) -> float:
    price = PRICING.get(model or "")
    if price is None:
        raise KeyError(f"没有模型 {model!r} 的单价，请在 evaluation/scoring.py 的 PRICING 补上并注明来源")
    return input_tokens / 1e6 * price["input_per_m"] + output_tokens / 1e6 * price["output_per_m"]


def _safe_cost(model: str | None, input_tokens: int, output_tokens: int) -> float | None:
    """逐题记录里用：没登记单价时记 None（汇总时单独计数并在报告里写明），不让一题拖垮整轮结果。"""
    try:
        return cost_cny(model, input_tokens, output_tokens)
    except KeyError:
        return None


def score_item(
    item: EvalItem,
    result: dict[str, Any],
    *,
    served_model: str | None,
    llm_calls: int,
    latency_s: float,
    ticket_create_s: float | None,
    chunk_text: dict[str, str],
    intent: str,
    judge: tuple[list[bool], list[str]] | None = None,
    judge_error: str | None = None,
    attempts: int = 1,
) -> dict[str, Any]:
    """把一次 kb_answer 的返回整理成逐题记录（judge 为 LLM 裁判结果，拒答或文档外题为 None）。"""
    ok = bool(result.get("ok"))
    answered = ok and bool(result.get("answered"))
    retrieval = [{"rank": n, "doc_id": r.get("doc_id"), "chunk_id": r.get("chunk_id"),
                  "score": r.get("score"), "used": bool(r.get("used"))}
                 for n, r in enumerate(result.get("retrieval_log") or [], start=1)]
    docs = [r["doc_id"] for r in retrieval]
    expected = set(item.expected_docs)
    citations = [{"ref": c.get("ref"), "doc_id": c.get("doc_id"), "chunk_id": c.get("chunk_id"),
                  "verbatim": chunk_text.get(c.get("chunk_id")) == c.get("snippet")}
                 for c in result.get("citations") or []]
    ticket = result.get("ticket")
    ticket = ({k: ticket.get(k) for k in ("action", "ticket_id", "source", "category", "status")}
              if isinstance(ticket, dict) else None)
    usage = result.get("usage") or {}
    in_tok = int(usage.get("input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    scores = [r["score"] for r in retrieval if isinstance(r["score"], (int, float))]

    rec: dict[str, Any] = {
        "id": item.id, "type": item.type, "control": item.control, "question": item.question,
        "expected_docs": list(item.expected_docs),
        "ok": ok, "error_code": None if ok else result.get("error_code"),
        "error_message": None if ok else result.get("message"), "attempts": attempts,
        "answered": answered, "answer": result.get("answer") if ok else None,
        "refusal_reason": result.get("refusal_reason") if ok else None,
        "gate": refusal_gate(result.get("refusal_reason")) if ok and not answered else None,
        "top_score": max(scores) if scores else None,
        "retrieval": retrieval,
        "retrieval_top1_doc": docs[0] if docs else None,
        "retrieval_hit": bool(expected & set(docs)) if expected else None,
        "retrieval_top1_hit": (bool(docs) and docs[0] in expected) if expected else None,
        "citations": citations,
        "citation_hit": (any(c["doc_id"] in expected for c in citations) if answered else None)
        if expected else None,
        "citations_verbatim": all(c["verbatim"] for c in citations) if citations else None,
        "ticket": ticket,
        "llm_calls": llm_calls, "input_tokens": in_tok, "output_tokens": out_tok,
        "served_model": served_model,
        "cost_cny": _safe_cost(served_model, in_tok, out_tok) if llm_calls else 0.0,
        "latency_s": round(latency_s, 3),
        "ticket_create_s": round(ticket_create_s, 3) if ticket_create_s is not None else None,
        "intent": intent,
    }
    created = bool(ticket and ticket.get("action") == "created" and ticket.get("source") == "refusal")
    if item.type == "out_of_kb":
        rec["routing_ok"] = ok and not answered and created
        rec["key_points"], rec["points_hit"], rec["points_total"], rec["correct"] = [], None, 0, None
        rec["judge_error"] = None
        return rec

    rule = rule_hits(item, rec["answer"] or "") if answered else [False] * len(item.key_points)
    if answered and judge is not None:
        jh, notes = judge
    else:
        jh, notes = [False] * len(item.key_points), [""] * len(item.key_points)
    rec["key_points"] = [{"point": kp.point, "rule_hit": r, "judge_hit": j, "judge_note": nt}
                         for kp, r, j, nt in zip(item.key_points, rule, jh, notes)]
    rec["points_total"] = len(item.key_points)
    rec["points_hit"] = sum(jh)
    rec["points_rule_hit"] = sum(rule)
    rec["judge_error"] = judge_error
    rec["correct"] = answered and judge is not None and all(jh)
    rec["rule_correct"] = answered and all(rule)
    rec["routing_ok"] = ok and answered and ticket is None
    return rec


# ---------- 汇总 ----------

def pct(n: int, d: int) -> str:
    return f"{100 * n / d:.1f}%" if d else "—"


def ratio(n: int, d: int) -> str:
    return f"{pct(n, d)}（{n}/{d}）"


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = max(0, math.ceil(q * len(s)) - 1)
    return s[idx]


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    ans = [r for r in records if r["type"] == "answerable"]
    oob = [r for r in records if r["type"] == "out_of_kb"]
    ctrl = [r for r in ans if r["control"]]
    answered = [r for r in ans if r["answered"]]
    judged = [r for r in answered if not r["judge_error"]]
    points = [kp for r in ans for kp in r["key_points"]]
    agree = [kp for r in answered for kp in r["key_points"] if kp["rule_hit"] == kp["judge_hit"]]
    cites = [c for r in records for c in r["citations"]]
    refused_oob = [r for r in oob if r["ok"] and not r["answered"]]
    gates: dict[str, int] = {}
    for r in refused_oob:
        gates[r["gate"]] = gates.get(r["gate"], 0) + 1
    qa_latency = [r["latency_s"] for r in answered]
    all_latency = [r["latency_s"] for r in records if r["ok"]]
    created = [r for r in oob if r["routing_ok"]]
    create_total = [r["latency_s"] for r in created]
    create_part = [r["ticket_create_s"] for r in created if r["ticket_create_s"] is not None]
    n = len(records)
    in_tok = sum(r["input_tokens"] for r in records)
    out_tok = sum(r["output_tokens"] for r in records)
    calls = sum(r["llm_calls"] for r in records)
    cost = sum(r["cost_cny"] for r in records if r["cost_cny"] is not None)
    return {
        "counts": {"total": n, "answerable": len(ans), "out_of_kb": len(oob), "control": len(ctrl),
                   "errors": sum(1 for r in records if not r["ok"]),
                   "retried": sum(1 for r in records if r["attempts"] > 1)},
        "answer": {"correct": sum(1 for r in ans if r["correct"]), "total": len(ans),
                   "points_hit": sum(1 for kp in points if kp["judge_hit"]), "points_total": len(points),
                   "answered": len(answered), "misrefused": len(ans) - len(answered) - sum(1 for r in ans if not r["ok"]),
                   "rule_correct": sum(1 for r in ans if r.get("rule_correct")),
                   "judge_errors": sum(1 for r in answered if r["judge_error"]), "judged": len(judged),
                   "judge_rule_agree": len(agree),
                   "judge_rule_points": sum(len(r["key_points"]) for r in answered)},
        "retrieval": {"hit": sum(1 for r in ans if r["retrieval_hit"]),
                      "top1": sum(1 for r in ans if r["retrieval_top1_hit"]), "total": len(ans)},
        "citation": {"hit": sum(1 for r in answered if r["citation_hit"]), "answered": len(answered),
                     "items": len(cites), "verbatim": sum(1 for c in cites if c["verbatim"])},
        "refusal": {"correct": len(created), "total": len(oob), "refused": len(refused_oob),
                    "answered_wrongly": sum(1 for r in oob if r["answered"]), "gates": gates},
        "routing": {"correct": sum(1 for r in records if r["routing_ok"]), "total": n,
                    "control_correct": sum(1 for r in ctrl if r["routing_ok"]), "control_total": len(ctrl),
                    "wrong_tickets_on_answerable": sum(1 for r in ans if r["ticket"]),
                    "intent_misrouted": [r["id"] for r in records if r["intent"] != "qa"]},
        "latency": {"qa_mean_s": _mean(qa_latency), "qa_p50_s": _quantile(qa_latency, 0.5),
                    "qa_p90_s": _quantile(qa_latency, 0.9), "qa_n": len(qa_latency),
                    "all_mean_s": _mean(all_latency), "all_n": len(all_latency),
                    "ticket_total_mean_s": _mean(create_total), "ticket_create_mean_s": _mean(create_part),
                    "ticket_n": len(create_total)},
        "cost": {"qa_calls": calls, "qa_input_tokens": in_tok, "qa_output_tokens": out_tok, "qa_cny": cost,
                 "qa_n": n, "qa_calls_per": calls / n if n else 0, "qa_input_per": in_tok / n if n else 0,
                 "qa_output_per": out_tok / n if n else 0, "qa_cny_per": cost / n if n else 0,
                 "ticket_llm_calls": 0, "ticket_cny": 0.0, "ticket_n": len(created),
                 "price_missing": sum(1 for r in records if r["cost_cny"] is None)},
    }


def _sec(v: float | None) -> str:
    return "—" if v is None else f"{v:.2f} 秒"


def headline(s: dict[str, Any], top_k: int) -> list[dict[str, str]]:
    """成绩单主数字：README 数字表、演示台成绩单面板、评测报告三处都用这里生成的同一批文字。"""
    a, rt, c, rf, ro, lt, co = (s["answer"], s["retrieval"], s["citation"], s["refusal"], s["routing"],
                                s["latency"], s["cost"])
    return [
        {"key": "answer_accuracy", "label": "答案正确率", "value": ratio(a["correct"], a["total"]),
         "sample": f"有答案题 {a['total']} 道",
         "basis": "LLM 裁判逐条判定答案要点，全部要点命中才算答对；被拒答记答错"},
        {"key": "retrieval_hit", "label": f"检索命中率（top-{top_k}）", "value": ratio(rt["hit"], rt["total"]),
         "sample": f"有答案题 {rt['total']} 道",
         "basis": f"应命中的来源文档进入检索前 {top_k} 名；top-1 命中 {ratio(rt['top1'], rt['total'])}"},
        {"key": "citation_accuracy", "label": "引用正确率", "value": ratio(c["hit"], c["answered"]),
         "sample": f"作答的有答案题 {c['answered']} 道",
         "basis": "作答题的引用列表里至少一条来自应命中文档"},
        {"key": "refusal_accuracy", "label": "拒答正确率", "value": ratio(rf["correct"], rf["total"]),
         "sample": f"文档外题 {rf['total']} 道", "basis": "正确拒答且自动建单（source=refusal）"},
        {"key": "routing_accuracy", "label": "转工单准确率", "value": ratio(ro["correct"], ro["total"]),
         "sample": f"全部 {ro['total']} 道",
         "basis": (f"文档外题拒答并建单 + 有答案题作答且不建单；其中不该转单对照题 "
                   f"{ro['control_correct']}/{ro['control_total']}")},
        {"key": "qa_cost", "label": "平均每单成本（问答）", "value": f"¥{co['qa_cny_per']:.5f}",
         "sample": f"全部 {co['qa_n']} 次问答",
         "basis": (f"每次平均调模型 {co['qa_calls_per']:.2f} 次、输入 {co['qa_input_per']:.0f} / 输出 "
                   f"{co['qa_output_per']:.0f} token；按 deepseek-flash 公开单价上限口径折算")},
        {"key": "ticket_cost", "label": "平均每单成本（工单侧）", "value": f"¥{co['ticket_cny']:.2f}",
         "sample": f"自动建单 {co['ticket_n']} 张",
         "basis": "建单 / 分类 / 去重全是规则与工具调用，建单链路调模型 0 次（拒答前的问答调用已计入问答成本）"},
        {"key": "qa_latency", "label": "平均响应耗时（问答）", "value": _sec(lt["qa_mean_s"]),
         "sample": f"作答题 {lt['qa_n']} 道",
         "basis": f"提问 → 答案完成；P50 {_sec(lt['qa_p50_s'])}、P90 {_sec(lt['qa_p90_s'])}"},
        {"key": "ticket_latency", "label": "平均建单耗时", "value": _sec(lt["ticket_total_mean_s"]),
         "sample": f"文档外题自动建单 {lt['ticket_n']} 张",
         "basis": f"提问 → 拒答 → 建单成功；其中拒答判定后到建单成功平均 {_sec(lt['ticket_create_mean_s'])}"},
    ]
