// 工单看板 + 演示控制台：按状态分列展示工单，点开看详情、时间线与操作（人工接管 / 已解决 / 关单 / 催办 / 升级），
// 控制台拨快演示时钟、立即巡检、一键重置；播报栏展示催办与升级通知；调用链按关联号逐步回放。
// 所有文本一律用 textContent 写入，不拼 HTML。
(function () {
  "use strict";

  var COLUMNS = [
    ["new", "新建"],
    ["in_progress", "处理中"],
    ["pending_info", "待补充"],
    ["escalated", "已升级"],
    ["resolved", "已解决"],
    ["closed", "已关闭"]
  ];
  var PRIORITY = { normal: "一般", high: "高", urgent: "紧急" };
  var SOURCE = { refusal: "拒答转单", user_request: "用户报障/转人工", manual: "手工建单" };
  var EVENT = {
    created: "建单", status_changed: "状态流转", note: "处理记录", assigned: "分派",
    follow_up: "追问", reminded: "催办", escalated: "升级"
  };
  var STATUS_LABEL = {};
  COLUMNS.forEach(function (c) { STATUS_LABEL[c[0]] = c[1]; });

  var boardEl = document.getElementById("board");
  var detailEl = document.getElementById("detail");
  var summaryEl = document.getElementById("summary");
  var updatedEl = document.getElementById("updated");
  var errorEl = document.getElementById("error");
  var clockEl = document.getElementById("clock-now");
  var msgEl = document.getElementById("console-msg");
  var feedEl = document.getElementById("feed");
  var traceEl = document.getElementById("trace");
  var traceTitle = document.getElementById("trace-title");
  var traceSteps = document.getElementById("trace-steps");
  var selected = null;

  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }

  function fmt(iso) {
    if (!iso) return "—";
    var d = new Date(iso);
    if (isNaN(d.getTime())) return iso;
    var p = function (n) { return (n < 10 ? "0" : "") + n; };
    return d.getFullYear() + "-" + p(d.getMonth() + 1) + "-" + p(d.getDate()) +
      " " + p(d.getHours()) + ":" + p(d.getMinutes());
  }

  function getJSON(url) {
    return fetch(url, { cache: "no-store" })
      .then(function (r) { return r.json().then(function (j) { return [r.ok, j]; }); });
  }

  function postJSON(url, body) {
    return fetch(url, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}), cache: "no-store"
    }).then(function (r) { return r.json().then(function (j) { return [r.ok, j]; }); });
  }

  function priorityBadge(priority) {
    return el("span", "badge " + priority, "优先级 " + (PRIORITY[priority] || priority));
  }

  function showError(msg) {
    errorEl.hidden = !msg;
    errorEl.textContent = msg || "";
  }

  function say(text) { msgEl.textContent = text || ""; }

  function card(t) {
    var node = el("div", "tk st-" + t.status + (t.status === "escalated" ? " escalated" : "") +
      (t.ticket_id === selected ? " selected" : ""));
    node.tabIndex = 0;
    node.setAttribute("role", "button");
    node.setAttribute("data-id", t.ticket_id);
    var head = el("div", "id", t.ticket_id);
    head.appendChild(priorityBadge(t.priority));
    if (t.human_takeover) head.appendChild(el("span", "badge human", "人工接管"));
    node.appendChild(head);
    node.appendChild(el("div", "q", t.question));
    node.appendChild(el("div", "meta", "提问人 " + t.requester + " · 处理人 " + (t.assignee || "待分派")));
    node.appendChild(el("div", "meta", t.category + " · " + fmt(t.updated_at)));
    var open = function () { openDetail(t.ticket_id); };
    node.addEventListener("click", open);
    node.addEventListener("keydown", function (ev) {
      if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); open(); }
    });
    return node;
  }

  function renderBoard(tickets) {
    boardEl.textContent = "";
    COLUMNS.forEach(function (c) {
      var items = tickets.filter(function (t) { return t.status === c[0]; });
      var col = el("div", "col st-" + c[0] + (c[0] === "escalated" ? " escalated" : ""));
      var h = el("h3", null, c[1]);
      h.appendChild(el("span", "n", String(items.length)));
      col.appendChild(h);
      if (!items.length) col.appendChild(el("div", "empty", "暂无工单"));
      items.forEach(function (t) { col.appendChild(card(t)); });
      boardEl.appendChild(col);
    });
    if (!tickets.length) {
      boardEl.appendChild(el("div", "board-empty", "当前没有工单。提问时文档里查不到的问题会自动建单；" +
        "也可以用上方「一键重置演示数据」恢复示例工单。"));
    }
    summaryEl.textContent = "共 " + tickets.length + " 张工单";
  }

  function loadClock() {
    return getJSON("/api/clock").then(function (res) {
      var c = res[1];
      clockEl.textContent = c.now_local + "（周" + c.weekday + "，倍率 " + c.speed + "）";
    }).catch(function () { clockEl.textContent = "读取失败"; });
  }

  function loadFeed() {
    return getJSON("/api/notifications").then(function (res) {
      var items = (res[1] && res[1].notifications) || [];
      feedEl.textContent = "";
      if (!items.length) { feedEl.appendChild(el("li", "muted", "暂无播报")); return; }
      items.forEach(function (n) {
        var li = el("li", n.kind === "escalate" ? "escalate" : "remind");
        li.appendChild(el("span", "what", (n.kind === "escalate" ? "升级" : "催办") + " · " + n.ticket_id));
        li.appendChild(el("span", "when", "　" + fmt(n.created_at) + " → " + n.recipients.join("、")));
        li.appendChild(el("div", null, n.message));
        feedEl.appendChild(li);
      });
    });
  }

  function load() {
    loadClock();
    loadFeed();
    return getJSON("/api/tickets")
      .then(function (res) {
        if (!res[0] || !res[1].ok) throw new Error(res[1].message || "读取工单失败");
        showError("");
        renderBoard(res[1].tickets);
        updatedEl.textContent = "最近刷新 " + fmt(new Date().toISOString());
      })
      .catch(function (e) {
        if (boardEl.querySelector(".loading-row")) boardEl.textContent = "";
        showError("工单列表加载失败：" + e.message);
      });
  }

  function refreshAll() {
    return load().then(function () { if (selected) return openDetail(selected, true); });
  }

  function kv(table, key, value) {
    var tr = el("tr");
    tr.appendChild(el("th", null, key));
    tr.appendChild(el("td", null, value));
    table.appendChild(tr);
  }

  function action(label, fn, cls) {
    var b = el("button", cls || null, label);
    b.type = "button";
    b.addEventListener("click", function () {
      b.disabled = true;
      fn().then(function (res) {
        var j = res[1];
        say(label + "：" + (j.ok ? (j.message || j.status_label || "完成") : (j.message || j.error_code)));
        return refreshAll();
      }).catch(function (e) { say(label + "失败：" + e.message); })
        .then(function () { b.disabled = false; });
    });
    return b;
  }

  function renderActions(t) {
    var box = el("div", "actions");
    var base = "/api/tickets/" + encodeURIComponent(t.ticket_id);
    if (t.status !== "closed" && !t.human_takeover) {
      box.appendChild(action("人工接管（苏晴）", function () {
        return postJSON(base + "/takeover", { operator: "苏晴", note: "演示台切人工处理" });
      }, "ghost"));
    }
    if (t.status === "in_progress" || t.status === "pending_info" || t.status === "escalated") {
      box.appendChild(action("标记已解决", function () {
        return postJSON(base + "/transition", { to_status: "resolved", note: "已给出处理方案" });
      }, "ok"));
    }
    if (t.status === "resolved") {
      box.appendChild(action("提问人确认关单", function () { return postJSON(base + "/close", { actor: t.requester }); }, "ok"));
    }
    if (t.status !== "closed") {
      box.appendChild(action("催办", function () { return postJSON(base + "/remind", { actor: t.requester }); }, "warn"));
    }
    if (t.status !== "closed" && t.status !== "escalated") {
      box.appendChild(action("升级", function () {
        return postJSON(base + "/escalate", { reason: "演示台人工升级", actor: "苏晴" });
      }, "danger"));
    }
    if (t.trace_id) {
      var b = el("button", null, "回放调用链 " + t.trace_id);
      b.type = "button";
      b.addEventListener("click", function () { showTrace(t.trace_id); });
      box.appendChild(b);
    }
    var q = el("button", null, "生成状态播报");
    q.type = "button";
    q.addEventListener("click", function () {
      getJSON("/api/query?ticket_id=" + encodeURIComponent(t.ticket_id)).then(function (res) {
        say(res[1].speech || res[1].message);
      });
    });
    box.appendChild(q);
    return box;
  }

  function renderDetail(data) {
    var t = data.ticket;
    detailEl.textContent = "";
    detailEl.hidden = false;

    var h = el("h2", null, t.ticket_id);
    h.appendChild(el("span", "badge st-" + t.status, t.status_label));
    h.appendChild(priorityBadge(t.priority));
    if (t.human_takeover) h.appendChild(el("span", "badge human", "人工接管"));
    detailEl.appendChild(h);
    detailEl.appendChild(el("p", null, t.question));
    detailEl.appendChild(renderActions(t));

    var table = el("table", "kv");
    kv(table, "提问人", t.requester);
    kv(table, "处理人", t.assignee || "待分派");
    kv(table, "初步分类", t.category);
    kv(table, "来源", SOURCE[t.source] || t.source);
    if (t.refusal_reason) kv(table, "拒答原因", t.refusal_reason);
    if (typeof t.top_score === "number") kv(table, "最高相似度", t.top_score.toFixed(4));
    kv(table, "创建时间", fmt(t.created_at));
    kv(table, "最近更新", fmt(t.updated_at));
    kv(table, "首次响应", fmt(t.first_response_at));
    kv(table, "解决时间", fmt(t.resolved_at));
    kv(table, "关闭时间", fmt(t.closed_at));
    kv(table, "升级时间", fmt(t.escalated_at));
    kv(table, "催办次数", String(t.remind_count) + (t.last_reminded_at ? "（最近 " + fmt(t.last_reminded_at) + "）" : ""));
    kv(table, "升级级数", String(t.escalation_level));
    if (t.human_takeover) kv(table, "人工接管", t.taken_over_by + "，" + fmt(t.taken_over_at));
    kv(table, "调用链关联号", t.trace_id || "—（示例工单）");
    detailEl.appendChild(table);

    detailEl.appendChild(el("h3", null, "已尝试的检索记录"));
    if (!t.retrieval_log.length) {
      detailEl.appendChild(el("p", "muted", "无检索记录"));
    }
    t.retrieval_log.forEach(function (r) {
      var box = el("div", "retr");
      box.appendChild(el("span", "doc", (r.doc_name || r.doc_id || "文档") + (r.section ? " · " + r.section : "")));
      if (typeof r.score === "number") box.appendChild(el("span", "muted", "　相似度 " + r.score.toFixed(4)));
      box.appendChild(el("div", null, r.snippet || ""));
      detailEl.appendChild(box);
    });

    detailEl.appendChild(el("h3", null, "时间线"));
    var ol = el("ol", "timeline");
    data.timeline.forEach(function (e) {
      var li = el("li", e.event_type === "escalated" ? "escalated" : "");
      var what = (EVENT[e.event_type] || e.event_type);
      if (e.to_status) {
        what += "：" + (e.from_status ? STATUS_LABEL[e.from_status] + " → " : "") + STATUS_LABEL[e.to_status];
      }
      var line = el("div");
      line.appendChild(el("span", "what", what));
      line.appendChild(el("span", "when", "　" + fmt(e.created_at) + " · " + e.actor));
      li.appendChild(line);
      if (e.content) li.appendChild(el("div", "content", e.content));
      ol.appendChild(li);
    });
    detailEl.appendChild(ol);
  }

  function openDetail(id, quiet) {
    selected = id;
    if (location.hash !== "#" + id) history.replaceState(null, "", "#" + id);
    Array.prototype.forEach.call(boardEl.querySelectorAll(".tk"), function (n) {
      n.classList.toggle("selected", n.getAttribute("data-id") === id);
    });
    return getJSON("/api/tickets/" + encodeURIComponent(id))
      .then(function (res) {
        if (!res[0] || !res[1].ok) throw new Error(res[1].message || "读取详情失败");
        renderDetail(res[1]);
        if (!quiet) detailEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
      })
      .catch(function (e) {
        detailEl.hidden = false;
        detailEl.textContent = "";
        detailEl.appendChild(el("p", "error", "工单详情加载失败：" + e.message));
      });
  }

  function showTrace(traceId) {
    getJSON("/api/trace/" + encodeURIComponent(traceId)).then(function (res) {
      var data = res[1];
      traceEl.hidden = false;
      traceSteps.textContent = "";
      if (!data.ok) { traceTitle.textContent = "调用链回放：" + (data.message || data.error_code); return; }
      traceTitle.textContent = "调用链回放 " + data.trace.trace_id + " · " + data.trace.requester + "：" +
        (data.trace.question || "");
      data.steps.forEach(function (s) {
        var li = el("li");
        li.appendChild(el("span", "what", s.seq + ". " + s.step + (s.ticket_id ? " · " + s.ticket_id : "")));
        li.appendChild(el("span", "when", "　" + fmt(s.created_at)));
        var d = el("details");
        d.appendChild(el("summary", "meta", "输入输出原文"));
        d.appendChild(el("pre", null, s.payload_json));
        li.appendChild(d);
        traceSteps.appendChild(li);
      });
      traceEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
  }

  Array.prototype.forEach.call(document.querySelectorAll("[data-adv]"), function (b) {
    b.addEventListener("click", function () {
      var parts = b.getAttribute("data-adv").split(":");
      var body = {};
      body[parts[0]] = Number(parts[1]);
      postJSON("/api/demo/advance", body).then(function (res) {
        var j = res[1];
        if (!j.ok) { say(j.message); return; }
        var acts = j.sweep.actions.map(function (a) {
          return a.ticket_id + (a.action === "escalate" ? " 升级" : " 催办");
        });
        say("已拨到 " + j.clock.now_local + "；巡检：" + (acts.length ? acts.join("、") : "无到期工单"));
        return refreshAll();
      });
    });
  });

  document.getElementById("sweep").addEventListener("click", function () {
    postJSON("/api/demo/sweep").then(function (res) {
      var acts = (res[1].actions || []).map(function (a) { return a.ticket_id + " " + a.action; });
      say("巡检完成：" + (acts.length ? acts.join("、") : "无到期工单"));
      return refreshAll();
    });
  });

  document.getElementById("reset").addEventListener("click", function () {
    if (!window.confirm("一键重置会清空全部工单、审计、调用链与播报，恢复 7 张示例工单，并把演示时钟拨回起始时间。继续？")) return;
    postJSON("/api/demo/reset").then(function (res) {
      var j = res[1];
      selected = null;
      detailEl.hidden = true;
      traceEl.hidden = true;
      say(j.ok ? "已重置：示例工单 " + j.tickets + " 张，时钟 " + j.clock.now_local : (j.message || "重置失败"));
      return refreshAll();
    });
  });

  document.getElementById("refresh").addEventListener("click", refreshAll);

  load().then(function () {
    var m = /^#(TK-\d+)$/.exec(location.hash);
    if (m) openDetail(m[1]);
  });
  setInterval(refreshAll, 10000);
})();
