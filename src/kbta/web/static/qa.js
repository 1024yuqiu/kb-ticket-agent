// 问答页：提交消息调 POST /api/ask（问答与 kb_answer 同一个服务函数；拒答自动建单；另识别查单 / 催办 / 转人工），
// 展示回答与出处、拒答文案与工单、查单播报。所有文本用 textContent 写入，不拼 HTML。
(function () {
  "use strict";

  var input = document.getElementById("question");
  var who = document.getElementById("requester");
  var btn = document.getElementById("ask-btn");
  var box = document.getElementById("answer-box");
  var label = document.getElementById("answer-label");
  var answerText = document.getElementById("answer-text");
  var cites = document.getElementById("cites");
  var metrics = document.getElementById("metrics");
  var refusal = document.getElementById("refusal");
  var refusalText = document.getElementById("refusal-text");
  var refusalReason = document.getElementById("refusal-reason");
  var ticketCard = document.getElementById("ticket-card");
  var ticketBox = document.getElementById("ticket-box");
  var ACTION = { created: "已自动建单", follow_up: "已挂到原工单（不重复建单）", failed: "建单失败" };

  document.getElementById("chips").addEventListener("click", function (ev) {
    var q = ev.target && ev.target.getAttribute("data-q");
    if (q) { input.value = q; input.focus(); }
  });

  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) { e.className = cls; }
    if (text !== undefined) { e.textContent = text; }
    return e;
  }

  function reset(labelText, text, state) {
    box.className = "answer-box " + (state || "idle");
    label.textContent = labelText;
    answerText.textContent = text;
    cites.textContent = "";
    metrics.textContent = "";
    refusal.hidden = true;
    ticketCard.hidden = true;
    ticketBox.textContent = "";
  }

  function showMetrics(data) {
    var usage = data.usage;
    var parts = [];
    if (usage && typeof usage.latency_ms === "number") { parts.push("响应 " + (usage.latency_ms / 1000).toFixed(1) + " 秒"); }
    if (usage && typeof usage.input_tokens === "number") {
      parts.push("token 输入 " + usage.input_tokens + " / 输出 " + (usage.output_tokens || 0));
    }
    if (data.trace_id) { parts.push("调用链 " + data.trace_id); }
    metrics.textContent = "";
    parts.forEach(function (t) { metrics.appendChild(el("span", null, t)); });
  }

  function showTicket(t, reply) {
    if (!t) { return; }
    ticketCard.hidden = false;
    var head = el("div", "label", ACTION[t.action] || t.action);
    ticketBox.appendChild(head);
    if (t.ticket_id) {
      var a = el("a", "tid", t.ticket_id);
      a.href = "/board#" + t.ticket_id;
      ticketBox.appendChild(a);
      ticketBox.appendChild(el("span", "muted", "　状态 " + t.status_label + " · 分类 " + t.category +
        " · 优先级 " + t.priority_label + " · 处理人 " + (t.assignee || "待分派") +
        (t.human_takeover ? " · 已人工接管" : "")));
    }
    if (reply) { ticketBox.appendChild(el("p", null, reply)); }
  }

  function render(data) {
    if (!data) { reset("出错", "问答服务暂时不可用，请稍后再试。", "err"); return; }
    if (data.intent && data.intent !== "qa") {
      var title = { status: "工单进度播报", remind: "催办", transfer: "转人工" }[data.intent] || "工单助手";
      reset(title, data.reply || data.message || "", "intent");
      if (data.ticket) { showTicket(data.ticket, null); }
      showMetrics(data);
      return;
    }
    if (!data.ok) {
      reset("出错", data.message || "问答服务暂时不可用，请稍后再试。", "err");
      showMetrics(data);
      return;
    }
    if (data.handled_by_human) {
      reset("已转人工", data.reply || data.answer, "human");
      showTicket(data.ticket, null);
      showMetrics(data);
      return;
    }
    if (!data.answered) {
      reset("本次未作答", "", "refused");
      refusal.hidden = false;
      refusalText.textContent = data.answer || "知识库中没有找到相关内容";
      refusalReason.textContent = data.refusal_reason ? "原因：" + data.refusal_reason : "";
      showTicket(data.ticket, data.reply);
      showMetrics(data);
      return;
    }
    reset("回答（依据公司文档）", data.answer, "ok");
    (data.citations || []).forEach(function (c) {
      var li = el("li");
      li.appendChild(el("span", "meta", "[" + c.ref + "] "));
      li.appendChild(el("span", "doc", c.doc_title || c.doc_name));
      li.appendChild(el("span", "sec", " · " + (c.section || "")));
      li.appendChild(el("span", "meta", "（" + c.doc_id + " / " + c.chunk_id + "，相似度 " + c.score + "）"));
      var d = el("details");
      d.appendChild(el("summary", "meta", "查看原文片段"));
      d.appendChild(el("pre", "", c.snippet || ""));
      li.appendChild(d);
      cites.appendChild(li);
    });
    showMetrics(data);
  }

  document.getElementById("ask-form").addEventListener("submit", function (ev) {
    ev.preventDefault();
    var q = input.value.trim();
    var r = who.value.trim() || "demo-web";
    if (!q) { reset("等待提问", "请先输入问题。"); return; }
    btn.disabled = true;
    reset("查询中…", "正在检索文档并生成回答，请稍候。", "loading");
    fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q, requester: r }),
      cache: "no-store"
    })
      .then(function (resp) { return resp.json(); })
      .then(render)
      .catch(function () { reset("出错", "请求失败，请检查演示台服务是否在运行。", "err"); })
      .then(function () { btn.disabled = false; loadClock(); });
  });

  var list = document.getElementById("doc-list");
  var count = document.getElementById("docs-count");
  var clockNow = document.getElementById("clock-now");

  function loadClock() {
    fetch("/api/clock", { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(function (c) { clockNow.textContent = c.now_local + "（周" + c.weekday + "，倍率 " + c.speed + "）"; })
      .catch(function () { clockNow.textContent = "读取失败"; });
  }

  function showMessage(text) {
    list.textContent = "";
    var li = document.createElement("li");
    li.className = "muted";
    li.textContent = text;
    list.appendChild(li);
  }

  fetch("/api/docs", { cache: "no-store" })
    .then(function (r) { return r.json(); })
    .then(function (data) {
      var docs = data.documents || [];
      count.textContent = docs.length ? "已登记 " + docs.length + " 篇" : "";
      if (!docs.length) {
        showMessage("尚未登记文档，请先运行 scripts/seed_demo.py。");
        return;
      }
      list.textContent = "";
      docs.forEach(function (d) {
        var li = document.createElement("li");
        li.appendChild(el("span", "t", d.title));
        var no = document.createElement("span");
        no.className = "no";
        no.textContent = d.doc_no || "";
        li.appendChild(no);
        list.appendChild(li);
      });
    })
    .catch(function () { showMessage("文档列表加载失败。"); });

  loadClock();
  setInterval(loadClock, 10000);

  // 成绩单卡片：读 /api/scorecard 的 headline 原样展示（与评测报告、README 数字表同一份文字）
  var scMini = document.getElementById("sc-mini");
  var scNote = document.getElementById("sc-note");
  fetch("/api/scorecard", { cache: "no-store" })
    .then(function (r) { return r.json(); })
    .then(function (data) {
      if (!data.ok) { scNote.textContent = data.message || "还没有评测结果"; return; }
      document.getElementById("sc-run-id").textContent = "运行 " + data.meta.run_id;
      scNote.textContent = "合成数据环境实跑：" + data.meta.counts.total + " 道评测题（有答案 " +
        data.meta.counts.answerable + " + 文档外 " + data.meta.counts.out_of_kb + "）";
      data.headline.forEach(function (h) {
        var li = document.createElement("li");
        li.appendChild(document.createTextNode(h.label));
        var b = document.createElement("b");
        b.textContent = h.value;
        li.appendChild(b);
        scMini.appendChild(li);
      });
    })
    .catch(function () { scNote.textContent = "成绩单加载失败。"; });
})();
