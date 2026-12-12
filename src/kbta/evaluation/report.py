"""评测报告渲染：同一份评测数据（results/eval-report.json）生成三处对外数字。

- results/eval-report.md：人读报告，含核心数字、分层指标、裁判校准、抽检清单与逐题明细；
- README.md 里 <!-- EVAL-SCORECARD:BEGIN --> 与 <!-- EVAL-SCORECARD:END --> 之间的数字表；
- 演示台成绩单面板（/scorecard 与问答页成绩单卡片）直接读 eval-report.json 里的 headline。
三处的数字文字都取自 headline 同一批字符串，不各自格式化，保证逐字一致。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from kbta.config import PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "results"
REPORT_JSON = "eval-report.json"
REPORT_MD = "eval-report.md"
README_PATH = PROJECT_ROOT / "README.md"
README_BEGIN = "<!-- EVAL-SCORECARD:BEGIN（由 scripts/run_eval.py 生成，勿手改） -->"
README_END = "<!-- EVAL-SCORECARD:END -->"
FICTION = "数据均为虚构，仅做演示用途"


def load_report(results_dir: Path = RESULTS_DIR) -> dict[str, Any] | None:
    path = Path(results_dir) / REPORT_JSON
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _cell(text: Any) -> str:
    return str(text if text is not None else "—").replace("|", "\\|").replace("\n", " ")


def _yn(v: bool | None) -> str:
    return "—" if v is None else ("✓" if v else "✗")


def headline_table(data: dict[str, Any]) -> list[str]:
    lines = ["| 指标 | 数值 | 样本量 | 口径 |", "|---|---|---|---|"]
    for h in data["headline"]:
        lines.append(f"| {h['label']} | **{h['value']}** | {h['sample']} | {_cell(h['basis'])} |")
    return lines


def run_line(data: dict[str, Any]) -> str:
    m = data["meta"]
    return (f"评测运行 {m['run_id']}（{m['finished_at']}），题集 v{m['dataset_version']}："
            f"{m['counts']['answerable']} 道有答案题（含 {m['counts']['control']} 道不该转单对照题）"
            f"+ {m['counts']['out_of_kb']} 道文档外题，共 {m['counts']['total']} 道，{m['dataset_method_short']}")


def render_readme_block(data: dict[str, Any]) -> str:
    m = data["meta"]
    lines = [README_BEGIN, "", f"> {FICTION}：以下数字是合成数据环境（虚构公司「屿杉科技」的 12 篇合成文档）里的实跑结果。", "",
             *headline_table(data), "",
             f"- {run_line(data)}。",
             f"- 问答模型 {m['llm_model_configured']}（接口实际服务模型 {m['llm_model_served']}），"
             f"裁判模型 {m['judge_model_served']}；向量模型 {m['embed_model']}（维度 {m['embed_dim']}，"
             f"{m['embed_endpoint_kind']}）；拒答阈值 {m['qa_min_score']}，检索 top-{m['qa_top_k']}。",
             f"- 完整报告与逐题明细：[results/eval-report.md](results/eval-report.md)；"
             f"演示台成绩单面板 `/scorecard` 读同一份 `results/eval-report.json`。",
             "", README_END]
    return "\n".join(lines)


def update_readme(data: dict[str, Any], readme: Path = README_PATH) -> bool:
    """把 README 里两个标记之间的内容换成本次数字表；没有标记时不改，返回 False。"""
    text = readme.read_text(encoding="utf-8")
    begin, end = text.find(README_BEGIN), text.find(README_END)
    if begin < 0 or end < begin:
        return False
    new = text[:begin] + render_readme_block(data) + text[end + len(README_END):]
    if new != text:
        readme.write_text(new, encoding="utf-8", newline="\n")
    return True


def readme_block(readme: Path = README_PATH) -> str | None:
    text = readme.read_text(encoding="utf-8")
    begin, end = text.find(README_BEGIN), text.find(README_END)
    if begin < 0 or end < begin:
        return None
    return text[begin:end + len(README_END)]


def _sec(v: float | None) -> str:
    return "—" if v is None else f"{v:.2f}"


def render_markdown(data: dict[str, Any]) -> str:
    m, s, recs = data["meta"], data["summary"], data["records"]
    a, rt, c, rf, ro, lt, co = (s["answer"], s["retrieval"], s["citation"], s["refusal"], s["routing"],
                                s["latency"], s["cost"])
    out: list[str] = [
        "# 评测报告（eval-report）", "",
        f"> **{FICTION}。** 题目、文档、工单全部是虚构公司「屿杉科技有限公司」的合成数据，"
        "数字只说明本作品在该合成环境里的表现。", "",
        "## 运行信息", "",
        f"- 运行编号：{m['run_id']}；开始 {m['started_at']}，结束 {m['finished_at']}，用时 {m['duration_s']:.0f} 秒",
        f"- 题集：`eval/dataset.json` v{m['dataset_version']}（{m['dataset_created']} 编写），"
        f"{m['counts']['answerable']} 道有答案题（含 {m['counts']['control']} 道不该转单对照题）"
        f"+ {m['counts']['out_of_kb']} 道文档外题，共 {m['counts']['total']} 道",
        f"- 出题方式：{m['dataset_method']}",
        f"- 评测入口：`ServiceDesk.ask`，即 MCP 工具 `kb_answer` 与演示台问答同一个服务函数（检索 → 三层拒答闸 → "
        f"带出处作答 / 拒答自动建单）；每题用独立提问人，互不去重",
        f"- 问答模型：配置 `{m['llm_model_configured']}`，接口实际服务模型 `{m['llm_model_served']}`；"
        f"裁判模型 `{m['judge_model_served']}`（temperature 0）",
        f"- 向量模型：`{m['embed_model']}`，维度 {m['embed_dim']}，{m['embed_endpoint_kind']}；"
        f"本次运行重新向量化 {m['index_chunks']} 块建索引（{m['index_documents']} 篇文档）",
        f"- 开跑前端点自检：维度 {m['preflight']['dim']}，相关探针相似度 {m['preflight']['related']:.4f}、"
        f"无关探针 {m['preflight']['unrelated']:.4f}，差 {m['preflight']['gap']:.4f}",
        f"- 判定参数：拒答阈值 {m['qa_min_score']}，检索 top-{m['qa_top_k']}（未为评测改动）",
        f"- 错误与重试：{s['counts']['errors']} 题最终出错，{s['counts']['retried']} 题因端点 / 模型临时错误重试过",
        "",
        "## 核心数字", "", *headline_table(data), "",
        "## 检索层", "",
        f"- 检索命中率（top-{m['qa_top_k']}）：{rt['hit']}/{rt['total']}；top-1 命中：{rt['top1']}/{rt['total']}",
        "",
        "## 问答层", "",
        f"- 答对（全部要点命中）：{a['correct']}/{a['total']}；要点命中：{a['points_hit']}/{a['points_total']}"
        f"（{a['points_hit'] / a['points_total'] * 100:.1f}%）" if a["points_total"] else "- 无要点",
        f"- 作答 {a['answered']} 道，误拒答 {a['misrefused']} 道",
        f"- 引用正确（作答题里至少一条引用来自应命中文档）：{c['hit']}/{c['answered']}；"
        f"引用片段与索引块原文逐字一致：{c['verbatim']}/{c['items']} 条（片段由代码从索引块原样取出，此项只是防回归检查）",
        f"- 文档外题：拒答 {rf['refused']}/{rf['total']}，其中拒答且建单 {rf['correct']}；"
        f"被作答（应拒未拒）{rf['answered_wrongly']} 道；拒答落在 "
        + ("、".join(f"{k} {v} 道" for k, v in sorted(rf["gates"].items())) or "—"),
        "",
        "## 转工单", "",
        f"- 转工单准确率：{ro['correct']}/{ro['total']}（文档外题拒答并建单 {rf['correct']}/{rf['total']}；"
        f"有答案题作答且未建单 {ro['correct'] - rf['correct']}/{a['total']}）",
        f"- 不该转单对照题：{ro['control_correct']}/{ro['control_total']} 正常作答且未建单",
        f"- 有答案题被误建单：{ro['wrong_tickets_on_answerable']} 道",
        f"- 问答窗口意图路由（纯规则，不调模型）：80 道题里被截成查单 / 催办 / 转人工的 "
        f"{len(ro['intent_misrouted'])} 道" + (f"（{'、'.join(ro['intent_misrouted'])}）" if ro["intent_misrouted"] else ""),
        "",
        "## 成本与耗时", "",
        f"- 问答侧：{co['qa_n']} 次问答共调模型 {co['qa_calls']} 次，输入 {co['qa_input_tokens']} / 输出 "
        f"{co['qa_output_tokens']} token，合计 ¥{co['qa_cny']:.4f}，平均每次 ¥{co['qa_cny_per']:.5f}"
        + (f"（{co['price_missing']} 题的实际服务模型没有登记单价，未计入）" if co.get("price_missing") else ""),
        f"- 单价口径：{m['pricing_basis']}",
        f"- 工单侧：自动建单 {co['ticket_n']} 张，建单链路（分类、去重、建单、回复）调模型 {co['ticket_llm_calls']} 次，"
        f"成本 ¥{co['ticket_cny']:.2f}；拒答前若调过问答模型，已计入问答侧",
        f"- 问答耗时（作答题 {lt['qa_n']} 道，提问 → 答案完成）：平均 {_sec(lt['qa_mean_s'])} 秒，"
        f"P50 {_sec(lt['qa_p50_s'])} 秒，P90 {_sec(lt['qa_p90_s'])} 秒；全部 {lt['all_n']} 题平均 {_sec(lt['all_mean_s'])} 秒",
        f"- 建单耗时（文档外题 {lt['ticket_n']} 张）：提问 → 建单成功平均 {_sec(lt['ticket_total_mean_s'])} 秒，"
        f"其中拒答判定后到建单成功平均 {_sec(lt['ticket_create_mean_s'])} 秒",
        f"- 评测开销（不计入作品成本）：裁判调模型 {m['judge']['calls']} 次，输入 {m['judge']['input_tokens']} / "
        f"输出 {m['judge']['output_tokens']} token，¥{m['judge']['cny']:.4f}",
        "",
        "## 裁判校准", "",
        f"- LLM 裁判判了 {a['judged']} 道作答题，解析失败 {a['judge_errors']} 道",
        f"- 规则匹配（要点同义写法是否出现在回答里）与裁判逐条一致：{a['judge_rule_agree']}/{a['judge_rule_points']} 条；"
        f"按规则匹配算的答对题数 {a['rule_correct']}/{a['total']}（仅作交叉核对，正式口径以裁判为准）",
        f"- 人工抽检清单（20%，{len(m['spot_check'])} 题，固定随机种子抽样）：{'、'.join(m['spot_check'])}。"
        "抽检时对照下方逐题明细里的回答原文与要点判定。",
        "",
    ]
    disagree = [r for r in recs if r["type"] == "answerable" and r["answered"]
                and any(kp["rule_hit"] != kp["judge_hit"] for kp in r["key_points"])]
    if disagree:
        out += ["规则与裁判判定不一致的题：", "", "| 题号 | 要点 | 规则 | 裁判 | 裁判理由 |", "|---|---|---|---|---|"]
        for r in disagree:
            for kp in r["key_points"]:
                if kp["rule_hit"] != kp["judge_hit"]:
                    out.append(f"| {r['id']} | {_cell(kp['point'])} | {_yn(kp['rule_hit'])} | {_yn(kp['judge_hit'])} "
                               f"| {_cell(kp['judge_note'])} |")
        out.append("")
    out += ["## 逐题明细", "",
            "| 题号 | 类型 | 问题 | 结果 | 要点（裁判） | 检索 top-1 | 检索命中 | 引用命中 | 工单 | 耗时（秒） | token 入/出 |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in recs:
        kind = "有答案" + ("（对照）" if r["control"] else "") if r["type"] == "answerable" else "文档外"
        if not r["ok"]:
            res = f"错误 {r['error_code']}"
        elif r["answered"]:
            res = "作答"
        else:
            res = f"拒答（{r['gate']}）"
        if r["type"] == "answerable":
            res += "，答对" if r["correct"] else "，未答对"
            pts = f"{r['points_hit']}/{r['points_total']}"
        else:
            res += "，正确" if r["routing_ok"] else "，错误"
            pts = "—"
        t = r["ticket"]
        tk = f"{t['action']} {t['ticket_id']}" if t else "无"
        out.append(f"| {r['id']} | {kind} | {_cell(r['question'])} | {res} | {pts} | {_cell(r['retrieval_top1_doc'])} "
                   f"| {_yn(r['retrieval_hit'])} | {_yn(r['citation_hit'])} | {tk} | {r['latency_s']:.2f} "
                   f"| {r['input_tokens']}/{r['output_tokens']} |")
    out += ["", "## 回答原文与要点判定", "", "<details><summary>展开全部 80 题</summary>", ""]
    for r in recs:
        out.append(f"### {r['id']} {r['question']}")
        out.append("")
        if not r["ok"]:
            out.append(f"- 错误：{r['error_code']} {r['error_message']}")
        elif r["answered"]:
            out.append(f"- 回答：{_cell(r['answer'])}")
            refs = "、".join(f"[{x['ref']}] {x['chunk_id']}" for x in r["citations"]) or "无"
            out.append(f"- 引用：{refs}")
        else:
            out.append(f"- 拒答：{r['refusal_reason']}（最高相似度 {r['top_score']}）")
        for kp in r["key_points"]:
            out.append(f"- 要点「{kp['point']}」：裁判 {_yn(kp['judge_hit'])}，规则 {_yn(kp['rule_hit'])}"
                       + (f"；{kp['judge_note']}" if kp["judge_note"] else ""))
        if r.get("judge_error"):
            out.append(f"- 裁判解析失败：{r['judge_error']}")
        out.append("")
    out += ["</details>", "", "## 复跑", "", "```powershell", ".venv\\Scripts\\python.exe scripts\\run_eval.py", "```", "",
            "每次运行会重建评测专用库 `data/eval-run.db`（重新调向量端点建索引、空工单表），不碰演示库；"
            "结果覆盖 `results/eval-report.md|json`，同时在 `results/history/` 留一份带运行编号的副本。", ""]
    return "\n".join(out)


def write_reports(data: dict[str, Any], results_dir: Path = RESULTS_DIR) -> dict[str, Path]:
    results_dir = Path(results_dir)
    history = results_dir / "history"
    history.mkdir(parents=True, exist_ok=True)
    js = json.dumps(data, ensure_ascii=False, indent=1)
    paths = {"json": results_dir / REPORT_JSON, "md": results_dir / REPORT_MD,
             "history_json": history / f"eval-{data['meta']['run_id']}.json",
             "history_md": history / f"eval-{data['meta']['run_id']}.md"}
    for key in ("history_json", "json"):  # 先落原始数据，渲染出错也不丢结果
        paths[key].write_text(js + "\n", encoding="utf-8", newline="\n")
    md = render_markdown(data)
    for key in ("history_md", "md"):
        paths[key].write_text(md + "\n", encoding="utf-8", newline="\n")
    return paths
