// 成绩单面板：读 GET /api/scorecard（即 results/eval-report.json 原样），数字文字直接用 headline 里的字符串，
// 不在前端重新格式化，保证与评测报告、README 数字表逐字一致。所有文本用 textContent 写入。
(function () {
  "use strict";

  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) { e.className = cls; }
    if (text !== undefined && text !== null) { e.textContent = String(text); }
    return e;
  }

  function yn(v) { return v === null || v === undefined ? "—" : (v ? "✓" : "✗"); }

  var status = document.getElementById("sc-status");

  function renderMeta(m) {
    var ul = document.getElementById("sc-meta");
    var items = [
      "运行编号 " + m.run_id + "，结束于 " + m.finished_at,
      "题集 v" + m.dataset_version + "：有答案题 " + m.counts.answerable + " 道（含不该转单对照题 " + m.counts.control +
        " 道）+ 文档外题 " + m.counts.out_of_kb + " 道，共 " + m.counts.total + " 道；" + m.dataset_method_short,
      "问答模型 " + m.llm_model_configured + "（实际服务 " + m.llm_model_served + "），裁判 " + m.judge_model_served,
      "向量模型 " + m.embed_model + "（维度 " + m.embed_dim + "，" + m.embed_endpoint_kind + "）；拒答阈值 " +
        m.qa_min_score + "，检索 top-" + m.qa_top_k,
      m.fiction_note
    ];
    items.forEach(function (t) { ul.appendChild(el("li", null, t)); });
  }

  function renderHeadline(list) {
    var grid = document.getElementById("sc-grid");
    list.forEach(function (h) {
      var box = el("div", "sc-item");
      box.setAttribute("data-key", h.key);
      box.appendChild(el("div", "sc-label", h.label));
      box.appendChild(el("div", "sc-value", h.value));
      box.appendChild(el("div", "sc-sample", h.sample));
      box.appendChild(el("div", "sc-basis", h.basis));
      grid.appendChild(box);
    });
  }

  function renderRows(recs) {
    var body = document.getElementById("sc-rows");
    document.getElementById("sc-count").textContent = "共 " + recs.length + " 道";
    recs.forEach(function (r) {
      var tr = el("tr");
      var kind = r.type === "answerable" ? (r.control ? "有答案（对照）" : "有答案") : "文档外";
      var res;
      if (!r.ok) { res = "错误 " + r.error_code; }
      else if (r.answered) { res = "作答"; }
      else { res = "拒答（" + r.gate + "）"; }
      if (r.type === "answerable") { res += r.correct ? "，答对" : "，未答对"; }
      else { res += r.routing_ok ? "，正确" : "，错误"; }
      var pts = r.type === "answerable" ? (r.points_hit + "/" + r.points_total) : "—";
      var tk = r.ticket ? (r.ticket.action + " " + r.ticket.ticket_id) : "无";
      [r.id, kind, r.question, res, pts, (r.retrieval_top1_doc || "—") + " " + yn(r.retrieval_hit),
        yn(r.citation_hit), tk, r.latency_s.toFixed(2) + " 秒"].forEach(function (v, i) {
        var td = el("td", null, v);
        if (i === 3) { td.className = (r.type === "answerable" ? r.correct : r.routing_ok) ? "ok" : "bad"; }
        tr.appendChild(td);
      });
      body.appendChild(tr);
    });
  }

  fetch("/api/scorecard", { cache: "no-store" })
    .then(function (resp) { return resp.json(); })
    .then(function (data) {
      if (!data.ok) { status.textContent = data.message || "还没有评测结果"; return; }
      status.textContent = "数据均为虚构，仅做演示用途。以下为最近一次评测的实跑结果。";
      renderMeta(data.meta);
      renderHeadline(data.headline);
      renderRows(data.records);
    })
    .catch(function () { status.textContent = "成绩单加载失败，请检查演示台服务是否在运行。"; });
})();
