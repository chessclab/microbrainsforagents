"""Zero-dependency single-page HTML/JS dashboard ("Observatory Lite") for ``bb serve``."""

from __future__ import annotations

__all__ = ["OBSERVATORY_HTML"]

OBSERVATORY_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Black Box Observatory</title>
  <style>
    :root {
      --bg: #0b0e14;
      --panel: #121824;
      --panel-alt: #182030;
      --border: #253047;
      --text: #e6edf7;
      --muted: #8b9bb4;
      --accent: #5ccfe6;
      --ok: #3ad29f;
      --warn: #f5b942;
      --bad: #ff6b6b;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: var(--sans);
      line-height: 1.45;
    }
    header {
      padding: 18px 24px;
      border-bottom: 1px solid var(--border);
      background: var(--panel);
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 16px;
    }
    .brand { display: flex; align-items: baseline; gap: 12px; }
    .brand h1 { margin: 0; font-size: 18px; letter-spacing: 0.4px; }
    .brand span { color: var(--muted); font-size: 13px; }
    .kpis { display: flex; gap: 12px; flex-wrap: wrap; }
    .kpi {
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 14px;
      min-width: 115px;
    }
    .kpi .label { font-size: 11px; color: var(--muted); text-transform: uppercase; }
    .kpi .val { font-size: 18px; font-weight: 700; font-family: var(--mono); }
    main {
      display: grid;
      grid-template-columns: 360px 1fr;
      min-height: calc(100vh - 76px);
    }
    @media (max-width: 900px) {
      main { grid-template-columns: 1fr; }
    }
    .sidebar {
      border-right: 1px solid var(--border);
      background: var(--panel);
      overflow-y: auto;
      padding: 14px;
    }
    .sidebar h2 {
      margin: 4px 0 12px;
      font-size: 13px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.6px;
    }
    .run-card {
      border: 1px solid var(--border);
      background: var(--panel-alt);
      border-radius: 8px;
      padding: 10px 12px;
      margin-bottom: 10px;
      cursor: pointer;
      transition: border-color 0.15s;
    }
    .run-card:hover, .run-card.active { border-color: var(--accent); }
    .run-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
    .run-id { font-family: var(--mono); font-size: 13px; font-weight: 600; word-break: break-all; }
    .run-meta { font-size: 12px; color: var(--muted); margin-top: 4px; display: flex; gap: 10px; flex-wrap: wrap; }
    .badge {
      display: inline-block;
      padding: 2px 7px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 600;
      font-family: var(--mono);
      border: 1px solid transparent;
    }
    .badge.ok { color: var(--ok); border-color: rgba(58, 210, 159, 0.35); background: rgba(58, 210, 159, 0.1); }
    .badge.bad { color: var(--bad); border-color: rgba(255, 107, 107, 0.35); background: rgba(255, 107, 107, 0.1); }
    .badge.warn { color: var(--warn); border-color: rgba(245, 185, 66, 0.35); background: rgba(245, 185, 66, 0.1); }
    .badge.neutral { color: var(--muted); border-color: var(--border); }
    .detail { padding: 20px 24px; overflow-y: auto; }
    .tabs { display: flex; gap: 8px; border-bottom: 1px solid var(--border); padding-bottom: 10px; margin-bottom: 16px; }
    .tab {
      background: transparent;
      border: 1px solid var(--border);
      color: var(--muted);
      padding: 6px 14px;
      border-radius: 6px;
      cursor: pointer;
      font-size: 13px;
    }
    .tab.active { background: var(--panel-alt); color: var(--accent); border-color: var(--accent); }
    .event-row {
      border: 1px solid var(--border);
      background: var(--panel);
      border-radius: 6px;
      padding: 10px 12px;
      margin-bottom: 8px;
      font-size: 13px;
    }
    .event-head { display: flex; gap: 10px; align-items: center; font-family: var(--mono); font-size: 12px; }
    .event-kind { color: var(--accent); font-weight: 600; }
    pre {
      margin: 8px 0 0;
      padding: 8px 10px;
      background: var(--bg);
      border-radius: 6px;
      overflow-x: auto;
      font-family: var(--mono);
      font-size: 12px;
      color: #c8d6eb;
    }
    .empty { color: var(--muted); font-size: 14px; padding: 24px 0; }
    button.refresh {
      background: var(--panel-alt);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 12px;
      cursor: pointer;
      font-size: 12px;
    }
    button.refresh:hover { border-color: var(--accent); }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <h1>BLACK BOX</h1>
      <span>Observatory Lite (local-first)</span>
    </div>
    <div class="kpis" id="kpis"></div>
    <button class="refresh" id="refreshBtn">Refresh</button>
  </header>
  <main>
    <aside class="sidebar">
      <h2>Recorded Runs</h2>
      <div id="runList"></div>
    </aside>
    <section class="detail">
      <div id="runHeader"></div>
      <div class="tabs" id="tabs" style="display:none">
        <button class="tab active" data-tab="timeline">Timeline</button>
        <button class="tab" data-tab="lineage">Lineage</button>
        <button class="tab" data-tab="failures">Failures</button>
        <button class="tab" data-tab="spend">Spend</button>
      </div>
      <div id="tabBody"><div class="empty">Select a run on the left to inspect its chain, verdicts, failures and spend.</div></div>
    </section>
  </main>
  <script>
    let state = { summary: null, selectedRun: null, activeTab: "timeline" };

    async function api(path) {
      const res = await fetch(path);
      if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
      return res.json();
    }

    function el(tag, cls, text) {
      const node = document.createElement(tag);
      if (cls) node.className = cls;
      if (text !== undefined) node.textContent = text;
      return node;
    }

    function badgeForDecision(dec) {
      if (!dec) return el("span", "badge neutral", "no gate");
      if (dec === "accept") return el("span", "badge ok", "accept");
      if (dec === "reject" || dec === "rollback") return el("span", "badge bad", dec);
      return el("span", "badge warn", dec);
    }

    function renderKpis(summary) {
      const root = document.getElementById("kpis");
      root.innerHTML = "";
      const spendEntries = Object.entries(summary.spend_by_unit || {})
        .map(([u, v]) => `${Number(v).toFixed(2)} ${u}`)
        .join(" / ") || "0";
      const items = [
        ["Runs", String(summary.total_runs)],
        ["Verified", `${summary.verified_runs}/${summary.total_runs}`],
        ["Regressions", String(summary.regressions_caught)],
        ["Failures", String(summary.unique_failures)],
        ["Spend", spendEntries],
      ];
      for (const [label, val] of items) {
        const box = el("div", "kpi");
        box.appendChild(el("div", "label", label));
        box.appendChild(el("div", "val", val));
        root.appendChild(box);
      }
    }

    function renderRuns(summary) {
      const list = document.getElementById("runList");
      list.innerHTML = "";
      const runs = summary.runs || [];
      if (!runs.length) {
        list.appendChild(el("div", "empty", "No runs found in this workspace."));
        return;
      }
      for (const run of runs) {
        const card = el("div", "run-card" + (state.selectedRun === run.run_id ? " active" : ""));
        card.onclick = () => selectRun(run.run_id);
        const top = el("div", "run-top");
        top.appendChild(el("span", "run-id", run.run_id));
        top.appendChild(badgeForDecision(run.decision));
        card.appendChild(top);

        const meta = el("div", "run-meta");
        meta.appendChild(el("span", "", `agent: ${run.agent}`));
        meta.appendChild(el("span", "", `events: ${run.events}`));
        meta.appendChild(el("span", run.verified ? "badge ok" : "badge bad", run.verified ? "chain OK" : "TAMPERED"));
        card.appendChild(meta);
        list.appendChild(card);
      }
    }

    async function selectRun(runId) {
      state.selectedRun = runId;
      renderRuns(state.summary);
      document.getElementById("tabs").style.display = "flex";
      await renderTab();
    }

    async function renderTab() {
      const runId = state.selectedRun;
      if (!runId) return;
      const body = document.getElementById("tabBody");
      const header = document.getElementById("runHeader");
      body.innerHTML = "Loading...";
      header.innerHTML = "";

      const [detail, verify] = await Promise.all([
        api(`/runs/${encodeURIComponent(runId)}`),
        api(`/runs/${encodeURIComponent(runId)}/verify`),
      ]);

      const h = el("div", "run-top");
      h.appendChild(el("h2", "run-id", `${detail.run_id} (${detail.agent})`));
      h.appendChild(el("span", verify.ok ? "badge ok" : "badge bad", verify.ok ? `Chain OK (${verify.events} events)` : `TAMPERED: ${verify.error}`));
      header.appendChild(h);

      body.innerHTML = "";
      if (state.activeTab === "timeline") {
        const data = await api(`/runs/${encodeURIComponent(runId)}/events?limit=200`);
        for (const ev of data.events) {
          const row = el("div", "event-row");
          const head = el("div", "event-head");
          head.appendChild(el("span", "", `#${ev.seq}`));
          head.appendChild(el("span", "event-kind", ev.kind));
          head.appendChild(el("span", "badge neutral", ev.actor));
          row.appendChild(head);
          const pre = el("pre", "", JSON.stringify(ev.payload, null, 2));
          row.appendChild(pre);
          body.appendChild(row);
        }
      } else if (state.activeTab === "lineage") {
        const data = await api(`/runs/${encodeURIComponent(runId)}/lineage`);
        const pre = el("pre", "", data.lineage.join("  ->  "));
        body.appendChild(pre);
      } else if (state.activeTab === "failures") {
        const failures = await api(`/runs/${encodeURIComponent(runId)}/failures`);
        if (!failures.length) {
          body.appendChild(el("div", "empty", "No failures recorded for this run."));
        } else {
          for (const f of failures) {
            const row = el("div", "event-row");
            row.appendChild(el("div", "event-head", `${f.signature.slice(0, 12)} | ${f.taxonomy} | x${f.count} | ${f.summary}`));
            row.appendChild(el("pre", "", JSON.stringify({ detail: f.detail, fix_attempts: f.fix_attempts }, null, 2)));
            body.appendChild(row);
          }
        }
      } else if (state.activeTab === "spend") {
        const spend = await api(`/runs/${encodeURIComponent(runId)}/spend`);
        body.appendChild(el("pre", "", JSON.stringify(spend, null, 2)));
      }
    }

    async function load() {
      const summary = await api("/workspace/summary");
      state.summary = summary;
      renderKpis(summary);
      renderRuns(summary);
      if (!state.selectedRun && summary.runs && summary.runs.length) {
        await selectRun(summary.runs[0].run_id);
      } else if (state.selectedRun) {
        await renderTab();
      }
    }

    for (const btn of document.querySelectorAll(".tab")) {
      btn.onclick = () => {
        for (const b of document.querySelectorAll(".tab")) b.classList.remove("active");
        btn.classList.add("active");
        state.activeTab = btn.dataset.tab;
        renderTab();
      };
    }
    document.getElementById("refreshBtn").onclick = load;
    load().catch(err => {
      document.getElementById("tabBody").textContent = "Failed to load: " + err.message;
    });
  </script>
</body>
</html>
"""
