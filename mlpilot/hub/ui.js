"use strict";
// MLPilot Hub · Command Center. Every value rendered goes through esc(); the token lives in
// an HttpOnly session cookie only (the page never holds the token); no inline handlers (the CSP forbids them) - clicks are delegated by data-act.
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const num = (v, d = 4) => (typeof v === "number" && isFinite(v)) ? (Math.abs(v) >= 1e5 ? v.toExponential(2) : +v.toFixed(d)) : (v ?? "–");
const fmt = (v) => typeof v === "number" ? esc(num(v)) : esc(v);
const pct = (v) => typeof v === "number" ? esc((v * 100).toFixed(1) + "%") : "–";
// the database may hand back UTC timestamps without an offset (SQLite): read those as UTC
const toDate = (iso) => new Date(/[zZ]|[+-]\d\d:?\d\d$/.test(iso) ? iso : iso + "Z");
const when = (iso) => iso ? esc(toDate(iso).toLocaleString()) : "–";
const ago = (iso) => { if (!iso) return "–"; const s = (Date.now() - toDate(iso)) / 1000;
  return `<span style="white-space:nowrap">${esc(s < 60 ? "just now" : s < 3600 ? `${Math.floor(s / 60)} min ago` : s < 86400 ? `${Math.floor(s / 3600)} h ago` : `${Math.floor(s / 86400)} d ago`)}</span>`; };
const csrf = () => { const m = document.cookie.match(/(?:^|; )mlpilot_csrf=([^;]+)/); return m ? decodeURIComponent(m[1]) : ""; };
let me = null, ws = null, view = "dashboard", state = {}, poll = null;

function toast(text, err) {
  const m = $("#msg"); m.textContent = text; m.className = err ? "err" : ""; m.style.display = "block";
  clearTimeout(toast.t); toast.t = setTimeout(() => (m.style.display = "none"), 6000);
}

async function api(method, path, body, isForm) {
  const headers = {"X-CSRF-Token": csrf()};
  if (body && !isForm) headers["Content-Type"] = "application/json";
  const res = await fetch(path, {method, headers, body: body ? (isForm ? body : JSON.stringify(body)) : undefined});
  if (res.status === 401) { signOut(); throw new Error("Session expired"); }
  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch (e) { data = text; }
  if (!res.ok) {
    const d = data && data.detail;
    throw new Error(typeof d === "string" ? d : (d && d.message ? d.message + ": " + (d.failures || []).join("; ")
      : Array.isArray(d) ? d.map((x) => x.msg).join("; ") : res.statusText));
  }
  return data;
}
const W = (p) => `/api/workspaces/${encodeURIComponent(ws)}${p}`;

function signOut() {
  fetch("/api/session", {method: "DELETE", headers: {"X-CSRF-Token": csrf()}}).catch(() => {});
  $("#shell").hidden = true; $("#login").hidden = false;
}

// ── building blocks ─────────────────────────────────────────────────────
function table(cols, rows, opts = {}) {
  if (!rows || !rows.length) return `<div class="empty">${esc(opts.empty || "Nothing here yet.")}</div>`;
  return `<div class="tbl"><table><thead><tr>${cols.map((c) => `<th>${esc(c[0])}</th>`).join("")}</tr></thead><tbody>` +
    rows.map((r, i) => `<tr${opts.click ? ` class="clk${opts.sel && opts.sel(r) ? " sel" : ""}" data-act="${esc(opts.click)}" data-i="${i}"` : ""}>` +
      cols.map((c) => `<td>${c[1](r, i)}</td>`).join("") + "</tr>").join("") + "</tbody></table></div>";
}
const chip = (s, label) => `<span class="chip ${esc(String(s).replace(/\s/g, "_"))}">${esc(label ?? s)}</span>`;
const kpi = (label, value, detail) => `<div class="card kpi"><div class="l">${esc(label)}</div><div class="v">${value}</div>${detail ? `<div class="d">${detail}</div>` : ""}</div>`;
const card = (title, body, extra = "") => `<div class="card"><h2>${esc(title)}<span class="sp"></span>${extra}</h2>${body}</div>`;
const metricList = (m, n = 4) => Object.entries(m || {}).filter(([, v]) => typeof v === "number").slice(0, n)
  .map(([k, v]) => `${esc(k)} <b>${esc(num(v))}</b>`).join("<br>") || "<span class='faint'>–</span>";
const bar = (v, cls) => `<div class="bar ${cls || ""}" title="${esc(v)}"><i style="width:${Math.max(0, Math.min(100, v))}%"></i></div>`;
const qbar = (s) => s == null ? "–" : `<div class="row"><b>${esc(num(s, 1))}</b>${bar(s, s >= 85 ? "ok" : s >= 65 ? "warn" : "bad")}</div>`;
const opt = (v, label, sel) => `<option value="${esc(v)}"${sel ? " selected" : ""}>${esc(label ?? v)}</option>`;
const json = (o) => esc(JSON.stringify(o ?? {}, null, 2));

function sparkline(values, w = 220, h = 46, color = "var(--accent)") {
  const v = values.filter((x) => typeof x === "number");
  if (v.length < 2) return `<span class="faint small">not enough points</span>`;
  const lo = Math.min(...v), hi = Math.max(...v), r = hi - lo || 1;
  const pts = v.map((x, i) => `${(i / (v.length - 1)) * (w - 4) + 2},${h - 4 - ((x - lo) / r) * (h - 8)}`).join(" ");
  return `<svg class="chart" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" role="img" aria-label="trend">` +
    `<polyline fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round" points="${pts}"/></svg>`;
}

function bars(items, {w = 520, h = 200, fmtv = (x) => num(x)} = {}) {
  if (!items.length) return `<div class="empty">No values to chart.</div>`;
  const max = Math.max(...items.map((i) => i.v), 0) || 1, bw = (w - 40) / items.length;
  const g = items.map((it, i) => {
    const bh = (it.v / max) * (h - 50), x = 30 + i * bw + bw * 0.15;
    return `<rect x="${x}" y="${h - 30 - bh}" width="${bw * 0.7}" height="${bh}" rx="3" fill="var(--accent)" opacity="${it.dim ? .45 : .9}"><title>${esc(it.label)}: ${esc(fmtv(it.v))}</title></rect>` +
      `<text x="${x + bw * 0.35}" y="${h - 30 - bh - 4}" text-anchor="middle">${esc(fmtv(it.v))}</text>` +
      `<text x="${x + bw * 0.35}" y="${h - 14}" text-anchor="middle">${esc(String(it.label).slice(0, 12))}</text>`;
  }).join("");
  return `<svg class="chart" viewBox="0 0 ${w} ${h}" width="100%" style="max-width:${w}px" role="img" aria-label="bar chart">` +
    `<g class="grid"><line x1="30" x2="${w - 10}" y1="${h - 30}" y2="${h - 30}"/></g>${g}</svg>`;
}

function dag(steps) {
  // layered layout: depth = longest path from a root
  const byId = Object.fromEntries(steps.map((s) => [s.id, s])), depth = {};
  const d = (id, seen = new Set()) => { if (depth[id] != null) return depth[id]; if (seen.has(id)) return 0; seen.add(id);
    const needs = (byId[id] && byId[id].needs) || []; return (depth[id] = needs.length ? 1 + Math.max(...needs.map((n) => d(n, seen))) : 0); };
  steps.forEach((s) => d(s.id));
  const layers = {}; steps.forEach((s) => (layers[depth[s.id]] = layers[depth[s.id]] || []).push(s));
  // top-to-bottom: one row per stage, parallel steps side by side
  const L = Object.keys(layers).map(Number).sort((a, b) => a - b), nw = 158, nh = 36, gx = 18, gy = 26;
  const cols = Math.max(...L.map((l) => layers[l].length)), W_ = cols * (nw + gx) + 20, H_ = L.length * (nh + gy) + 10, pos = {};
  L.forEach((l, li) => { const row = layers[l], off = (W_ - row.length * (nw + gx)) / 2;
    row.forEach((s, si) => (pos[s.id] = {x: off + si * (nw + gx), y: 6 + li * (nh + gy)})); });
  const edges = steps.flatMap((s) => (s.needs || []).filter((n) => pos[n]).map((n) => {
    const a = pos[n], b = pos[s.id], ax = a.x + nw / 2, bx = b.x + nw / 2;
    return `<path d="M${ax},${a.y + nh} C${ax},${a.y + nh + gy / 2} ${bx},${b.y - gy / 2} ${bx},${b.y}" fill="none" stroke="var(--faint)" stroke-width="1.3"/>`;
  })).join("");
  const nodes = steps.map((s) => { const p = pos[s.id], gate = s.approval_stage ? " · approval" : s.optional ? " · optional" : "";
    return `<g><rect x="${p.x}" y="${p.y}" width="${nw}" height="${nh}" rx="8" fill="var(--panel)" stroke="${s.approval_stage ? "var(--warn)" : "var(--line)"}"/>` +
      `<text x="${p.x + 10}" y="${p.y + 15}" style="fill:var(--text);font-size:12px;font-weight:600">${esc(s.id)}</text>` +
      `<text x="${p.x + 10}" y="${p.y + 28}">${esc(s.tool + gate)}</text><title>${esc(s.id)} needs: ${esc((s.needs || []).join(", ") || "-")}</title></g>`; }).join("");
  return `<div style="overflow:auto"><svg class="chart" width="${W_}" height="${H_}" viewBox="0 0 ${W_} ${H_}" role="img" aria-label="workflow graph">${edges}${nodes}</svg></div>`;
}

function stepsList(steps) {
  if (!steps || !steps.length) return `<div class="empty">No steps yet.</div>`;
  return `<div class="steps">${steps.map((s) => `<div class="step ${esc(s.status)}"><span class="dot"></span><div class="grow">
    <div class="row"><b>${esc(s.id)}</b>${chip(s.status)}<span class="sp grow"></span><span class="faint small">${s.seconds != null ? esc(num(s.seconds, 2)) + " s" : ""}</span></div>
    ${s.error ? `<div class="small" style="color:var(--bad)">${esc(s.error)}</div>` : ""}${s.note ? `<div class="small muted">${esc(s.note)}</div>` : ""}
    ${s.status === "waiting_approval" ? `<div class="row" style="margin-top:6px"><input class="grow" placeholder="Approval note" data-note="${esc(s.id)}">
      <button class="sm" data-act="ap-approve" data-step="${esc(s.id)}">Approve</button></div>` : ""}</div></div>`).join("")}</div>`;
}

const md = (text) => `<pre>${esc(text || "")}</pre>`;
function fill(selector, html) { const el = $(selector); if (el) el.innerHTML = html; }
async function datasetsSelect(id, selected, allowNone = true) {
  const ds = state.datasets || (state.datasets = await api("GET", W("/datasets")));
  return `<select id="${esc(id)}">${allowNone ? opt("", "— no dataset —") : ""}${ds.map((d) => opt(d.id, `${d.name} v${d.version} · ${d.rows} rows`, d.id === selected)).join("")}</select>`;
}
async function projectsSelect(id, selected) {
  const ps = state.projects || (state.projects = await api("GET", W("/projects")));
  return `<select id="${esc(id)}">${opt("", "— no project —")}${ps.map((p) => opt(p.id, p.name, p.id === selected)).join("")}</select>`;
}

// ── views ───────────────────────────────────────────────────────────────
const TITLES = {dashboard: ["Dashboard", "Your workspace at a glance"], autopilot: ["AutoPilot", "Describe the goal; MLPilot plans, runs and asks for approval"],
  projects: ["Projects", "Group datasets, workflows, runs and models"], studio: ["Data Studio", "Preview, apply and version transformations"],
  datasets: ["Datasets", "Versions, profiles, quality, domain intelligence and impact"], workflows: ["Workflow Builder", "Design, validate and save workflows"],
  experiments: ["Experiments", "Track and compare runs"], registry: ["Model Registry", "Versions, stages, approvals and artefacts"],
  deployments: ["Deployments", "Environments, strategies, promotion and rollback"], monitoring: ["Monitoring", "Drift, performance, alerts and root causes"],
  governance: ["Governance", "Policies, risk, compliance and audit"], settings: ["Settings", "Workspace, access, tokens and platform"]};

const views = {
  async dashboard() {
    const o = await api("GET", W("/overview")), c = o.counts;
    setCount("c-waiting", c.waiting_runs); setCount("c-approvals", c.pending_approvals);
    const mon = o.monitoring.map((m) => `<div class="item"><div class="row"><span class="t">${esc(m.model)}</span><span class="sp grow"></span>
      ${m.retrain_recommended ? chip("critical", "retrain") : m.alerts ? chip("warning", `${m.alerts} alert(s)`) : chip("healthy")}</div>
      <div class="m">drift ${pct(m.drift_share)} · ${esc(m.metric || "metric")} ${fmt(m.metric_value)} · ${ago(m.checked_at)}</div></div>`).join("");
    $("#view").innerHTML = `<div class="grid g4">
      ${kpi("Projects", esc(c.projects))}${kpi("Datasets", esc(c.datasets))}${kpi("Models", esc(c.models), `${esc(c.production_models)} in production`)}
      ${kpi("Active deployments", esc(c.active_deployments))}${kpi("AutoPilot runs", esc(c.autopilot_runs), `${esc(c.runs_today)} today`)}
      ${kpi("Waiting for approval", esc(c.waiting_runs + c.pending_approvals), `${esc(c.waiting_runs)} runs · ${esc(c.pending_approvals)} promotions`)}
      ${kpi("Experiment runs", esc(c.experiment_runs))}${kpi("Workflows", esc(c.workflows))}</div>
      <div class="grid g2" style="margin-top:14px">
      ${card("Recent AutoPilot runs", table([["Goal", (r) => esc(r.goal || "–")], ["Status", (r) => chip(r.status)],
        ["Metrics", (r) => metricList(r.metrics, 2)], ["Started", (r) => ago(r.created_at)]], o.recent_runs,
        {empty: "No runs yet - start one in AutoPilot.", click: "dash-run"}), `<button class="sm ghost" data-act="go" data-view="autopilot">Open AutoPilot</button>`)}
      ${card("Model health", mon ? `<div class="list">${mon}</div>` : `<div class="empty">No monitoring results yet. Monitors post them with HubClient.post_monitoring(...).</div>`)}</div>
      ${card("Recent activity", table([["When", (a) => ago(a.ts || a.created_at)], ["Who", (a) => esc(a.actor)], ["Action", (a) => `<code>${esc(a.action)}</code>`],
        ["Target", (a) => esc(a.target || "")]], o.activity, {empty: "No activity yet."}))}`;
    state.dashRuns = o.recent_runs;
  },

  async autopilot() {
    state.datasets = null; state.projects = null;
    const runs = await api("GET", W("/autopilot/runs"));
    state.runs = runs;
    $("#view").innerHTML = `<div class="grid split">
      <div class="grid">${card("1 · Describe the goal", `<div class="form">
        <label>Objective in plain English<textarea id="ap-text" rows="3" placeholder="Predict churned with AUC above 0.8; latency below 50 ms; deploy to staging"></textarea></label>
        <div class="two"><label>Dataset${await datasetsSelect("ap-ds", state.apDataset)}</label><label>Project${await projectsSelect("ap-proj", state.apProject)}</label></div>
        <div class="three"><label>Time budget (s)<input id="ap-budget" type="number" value="60" min="5"></label>
          <label>Deploy to<select id="ap-deploy">${["none", "dev", "staging", "production"].map((s) => opt(s, s, s === "staging")).join("")}</select></label>
          <label>Claude drafts the goal<select id="ap-llm">${opt("0", "No (rules only)")}${opt("1", "Yes (needs API key)")}</select></label></div>
        <div class="row end"><button data-act="ap-plan">Draft the plan</button></div></div>`)}
        <div id="ap-plan"></div></div>
      <div class="grid">${card("Runs", table([["Goal", (r) => esc(r.goal_text || r.name)], ["Status", (r) => chip(r.status)],
          ["Model", (r) => r.model_name ? `${esc(r.model_name)} v${esc(r.model_version)}` : "–"], ["Started", (r) => ago(r.created_at)]], runs,
          {empty: "No AutoPilot runs yet.", click: "ap-open", sel: (r) => r.id === state.apRun}), `<button class="sm ghost" data-act="refresh">Refresh</button>`)}
        <div id="ap-detail"></div></div></div>`;
    if (state.apRun) openRun(state.apRun);
  },

  async projects() {
    const ps = await api("GET", W("/projects"));
    state.projectList = ps;
    const domains = (state.platform || (state.platform = await api("GET", "/api/platform"))).domains;
    $("#view").innerHTML = `<div class="grid split"><div class="grid">
      ${card("New project", `<div class="form"><div class="two"><label>Name<input id="pj-name" placeholder="churn-reduction"></label>
        <label>Industry<select id="pj-domain">${opt("", "— none —")}${domains.map((d) => opt(d.domain, d.title)).join("")}</select></label></div>
        <label>Description<textarea id="pj-desc" rows="2"></textarea></label><div class="row end"><button data-act="pj-create">Create project</button></div></div>`)}
      ${card("All projects", `<input id="pj-filter" placeholder="Search projects" style="width:100%;margin-bottom:8px"><div class="list" id="pj-list">${projectItems(ps)}</div>`)}</div>
      <div id="pj-detail">${ps.length ? "" : `<div class="empty">Create a project to group datasets, workflows and AutoPilot runs.</div>`}</div></div>`;
    if (ps.length) openProject(state.pjSel && ps.some((p) => p.id === state.pjSel) ? state.pjSel : ps[0].id);
  },

  async studio() {
    state.datasets = null;
    const [steps] = await Promise.all([state.studioSteps ? state.studioSteps : api("GET", "/api/studio/steps")]);
    state.studioSteps = steps; state.pipeline = state.pipeline || [];
    $("#view").innerHTML = `<div class="grid" style="grid-template-columns:minmax(0,4fr) minmax(0,8fr)">
      ${card("Step library", `<input id="st-filter" placeholder="Search ${steps.length} steps" style="width:100%;margin-bottom:8px"><div class="lib" id="st-lib">${libItems(steps)}</div>`)}
      <div class="grid">${card("Pipeline", `<div class="form"><label>Dataset${await datasetsSelect("st-ds", state.stDataset, false)}</label>
          <div id="st-pipe"></div>
          <div class="row end"><button class="ghost" data-act="st-clear">Clear</button><button class="ghost" data-act="st-preview">Preview on a sample</button>
          <button data-act="st-save">Apply &amp; save new version</button></div></div>`)}
        <div id="st-result"></div></div></div>`;
    renderPipe();
  },

  async datasets() {
    state.datasets = null;
    const ds = await api("GET", W("/datasets"));
    state.datasets = ds;
    $("#view").innerHTML = `${card("Upload a dataset", `<div class="row"><input type="file" id="ds-file" accept=".csv,.tsv,.parquet,.json,.ndjson,.jsonl,.xlsx">
        <input id="ds-name" placeholder="name (default: file name)">${await projectsSelect("ds-proj")}<button data-act="ds-upload">Upload</button>
        <span class="muted small">Each upload of the same name becomes a new version; MLPilot profiles it, scores quality and detects the industry.</span></div>`)}
      <div style="height:14px"></div>
      ${card("Inventory", table([["Dataset", (d) => `<b>${esc(d.name)}</b>`], ["Version", (d) => `v${esc(d.version)} <span class="faint">of ${esc(d.versions)}</span>`],
        ["Rows", (d) => esc(d.rows.toLocaleString())], ["Columns", (d) => esc(d.columns)], ["Quality", (d) => qbar(d.quality_score)],
        ["Industry", (d) => esc(d.domain_title || "–")], ["Updated", (d) => ago(d.created_at)]], ds,
        {empty: "No datasets yet. Upload a CSV, Parquet, JSON or Excel file.", click: "ds-open", sel: (d) => d.id === state.dsSel}))}
      <div id="ds-detail" style="margin-top:14px"></div>`;
    if (state.dsSel && ds.some((d) => d.id === state.dsSel)) openDataset(state.dsSel); else if (ds.length) openDataset(ds[0].id);
  },

  async workflows() {
    const [tools, wfs] = await Promise.all([api("GET", "/api/tools"), api("GET", W("/workflows"))]);
    state.workflows = wfs; state.datasets = null;
    const domains = (state.platform || (state.platform = await api("GET", "/api/platform"))).domains;
    const g = state.wfGoal || {name: "my-model", target: "", task: "auto", deploy: "staging", time_budget: 60, min_metrics: {}, robustness: true, explain: true, monitor: true, approvals: {production: 1}};
    $("#view").innerHTML = `<div class="grid" style="grid-template-columns:minmax(0,3fr) minmax(0,9fr)">
      ${card("Components", `<div class="lib">${tools.map((t) => `<div class="libitem"><div class="row"><b>${esc(t.name)}</b><span class="sp grow"></span>${t.risk === "high" ? chip("high", "needs approval") : ""}</div><p>${esc(t.description)}</p></div>`).join("")}</div>`)}
      <div class="grid">${card("Workflow definition", `<div class="form">
        <div class="three"><label>Workflow name<input id="wf-wname" value="${esc(state.wfName || g.name)}"></label><label>Model name<input id="wf-name" value="${esc(g.name)}"></label><label>Target column<input id="wf-target" value="${esc(g.target)}"></label></div>
        <div class="three"><label>Task<select id="wf-task">${["auto", "binary", "multiclass", "regression"].map((t) => opt(t, t, t === g.task)).join("")}</select></label>
          <label>Deploy to<select id="wf-deploy">${["none", "dev", "staging", "production"].map((s) => opt(s, s, s === g.deploy)).join("")}</select></label>
          <label>Industry pack<select id="wf-domain">${opt("", "— none —")}${opt("auto", "detect automatically", g.domain === "auto")}${domains.map((d) => opt(d.domain, d.title, d.domain === g.domain)).join("")}</select></label></div>
        <div class="three"><label>Minimum test metrics (JSON)<input id="wf-min" value="${esc(JSON.stringify(g.min_metrics || {}))}" placeholder='{"roc_auc": 0.8}'></label>
          <label>Time budget (s)<input id="wf-budget" type="number" value="${esc(g.time_budget)}"></label><label>Latency limit (ms)<input id="wf-lat" type="number" value="${esc(g.max_latency_ms ?? "")}"></label></div>
        <div class="three"><label>Fairness: sensitive columns<input id="wf-sens" value="${esc((g.sensitive || []).join(", "))}" placeholder="gender, age_band"></label>
          <label>Production approvers<input id="wf-appr" type="number" min="0" value="${esc((g.approvals || {}).production ?? 1)}"></label>
          <label>Schedule (cron, optional)<input id="wf-sched" value="${esc(state.wfSched || "")}" placeholder="0 6 * * 1"></label></div>
        <div class="row"><label class="row"><input type="checkbox" id="wf-rob"${g.robustness !== false ? " checked" : ""}> robustness tests</label>
          <label class="row"><input type="checkbox" id="wf-exp"${g.explain !== false ? " checked" : ""}> explanations</label>
          <label class="row"><input type="checkbox" id="wf-mon"${g.monitor !== false ? " checked" : ""}> monitoring baseline</label></div>
        <div class="row end"><button class="ghost" data-act="wf-validate">Validate &amp; draw</button><button data-act="wf-save">Save version</button></div></div>`)}
        <div id="wf-out"></div>
        ${card("Saved workflows", table([["Name", (w) => `<b>${esc(w.name)}</b>`], ["Version", (w) => `v${esc(w.version)} <span class="faint">of ${esc(w.versions)}</span>`],
          ["Target", (w) => esc(w.goal.target)], ["Steps", (w) => esc(w.steps.length)], ["Runs", (w) => esc(w.runs)], ["Schedule", (w) => esc(w.schedule || "–")],
          ["", (w, i) => `<button class="sm ghost" data-act="wf-load" data-i="${i}">Edit</button> <button class="sm" data-act="wf-run" data-i="${i}">Run…</button>`]], wfs,
          {empty: "No saved workflows yet."}))}</div></div>`;
  },

  async experiments() {
    const ex = await api("GET", W("/experiments"));
    state.experiments = ex;
    $("#view").innerHTML = `${card("Experiments", table([["Experiment", (e) => `<b>${esc(e.experiment)}</b>`], ["Runs", (e) => esc(e.runs)],
      ["Finished", (e) => esc(e.finished || 0)], ["Failed", (e) => esc(e.failed || 0)], ["Best", (e) => metricList(e.best, 3)], ["Last run", (e) => ago(e.last_run)]], ex,
      {empty: "No experiment runs yet. AutoPilot logs one per run; HubClient.start_run(...) logs your own.", click: "ex-open", sel: (e) => e.experiment === state.exSel}))}
      <div id="ex-detail" style="margin-top:14px"></div>`;
    if (ex.length) openExperiment(state.exSel && ex.some((e) => e.experiment === state.exSel) ? state.exSel : ex[0].experiment);
  },

  async registry() {
    const [models, pending] = await Promise.all([api("GET", W("/models")), api("GET", W("/promotions"))]);
    state.models = models; state.pending = pending; setCount("c-approvals", pending.length);
    $("#view").innerHTML = `<div class="grid split">${card("Models", table([["Model", (m) => `<b>${esc(m.name)}</b>`], ["Task", (m) => esc(m.task || "–")],
        ["Versions", (m) => esc(m.versions)], ["Staging", (m) => m.staging ? chip("staging", "v" + m.staging) : "–"],
        ["Production", (m) => m.production ? chip("production", "v" + m.production) : "–"]], models,
        {empty: "No models yet. AutoPilot registers one per successful run.", click: "rg-open", sel: (m) => m.name === state.rgSel}))}
      ${card("Approvals waiting", table([["Model", (r) => `${esc(r.model)} v${esc(r.version)}`], ["To", (r) => chip(r.to_stage)], ["Reason", (r) => esc(r.reason || "–")],
        ["Requested", (r) => ago(r.created_at)], ["", (r) => `<input placeholder="note" data-pnote="${esc(r.id)}" style="width:110px">
        <button class="sm" data-act="rg-approve" data-id="${esc(r.id)}">Approve</button> <button class="sm danger" data-act="rg-reject" data-id="${esc(r.id)}">Reject</button>`]],
        pending, {empty: "Nothing waiting. Production promotions need a second person (four-eyes)."}))}</div>
      <div id="rg-detail" style="margin-top:14px"></div>`;
    if (models.length) openModel(state.rgSel && models.some((m) => m.name === state.rgSel) ? state.rgSel : models[0].name);
  },

  async deployments() {
    const [deps, models] = await Promise.all([api("GET", W("/deployments")), api("GET", W("/models"))]);
    state.deps = deps;
    $("#view").innerHTML = `${card("New deployment", `<div class="form"><div class="three">
        <label>Model<select id="dp-model">${models.map((m) => opt(m.name, m.name)).join("")}</select></label>
        <label>Version<input id="dp-version" type="number" min="1" value="${esc(models[0] ? models[0].latest : 1)}"></label>
        <label>Environment<select id="dp-env">${["dev", "staging", "production"].map((e) => opt(e)).join("")}</select></label></div>
        <div class="three"><label>Strategy<select id="dp-strategy">${["direct", "canary", "shadow", "blue_green"].map((s) => opt(s, s.replace("_", "/"))).join("")}</select></label>
          <label>Canary traffic %<input id="dp-traffic" type="number" min="1" max="99" value="10"></label><label>Endpoint URL<input id="dp-endpoint" placeholder="https://models.internal/churn"></label></div>
        <div class="row"><span class="muted small grow">This records which version serves where. Run the server itself with <code>mlpilot serve</code>, <code>mlpilot docker</code> or <code>mlpilot deploy-sagemaker</code>. Staging and production need the model in that stage; production also passes the workspace policy.</span>
        <button data-act="dp-create">Deploy</button></div></div>`)}
      <div style="height:14px"></div>
      ${card("Deployments", table([["Model", (d) => `<b>${esc(d.model_name)}</b> v${esc(d.version)}`], ["Environment", (d) => chip(d.environment === "production" ? "production" : d.environment === "staging" ? "staging" : "dev", d.environment)],
        ["Strategy", (d) => esc(d.strategy.replace("_", "/"))], ["Status", (d) => chip(d.status)], ["Traffic", (d) => `<div class="row">${esc(d.traffic_pct)}%${bar(d.traffic_pct)}</div>`],
        ["Health", (d) => chip(d.health)], ["Endpoint", (d) => d.endpoint ? `<code>${esc(d.endpoint)}</code>` : "–"], ["Since", (d) => ago(d.created_at)],
        ["", (d) => ["canary", "standby", "shadow"].includes(d.status) ? `<button class="sm" data-act="dp-promote" data-id="${esc(d.id)}">Promote to 100%</button> ` : ""] ,
        ["", (d) => !["retired", "rolled_back"].includes(d.status) ? `<button class="sm danger" data-act="dp-rollback" data-id="${esc(d.id)}">Roll back</button>` : ""]], deps,
        {empty: "No deployments recorded yet."}))}`;
  },

  async monitoring() {
    const ms = await api("GET", W("/monitoring/summary"));
    $("#view").innerHTML = ms.length ? `<div class="grid g2">${ms.map((m) => { const l = m.latest || {};
      const status = l.retrain ? chip("critical", "retrain recommended") : (l.alerts || []).length ? chip("warning", `${l.alerts.length} alert(s)`) : chip("healthy");
      return card(`${m.model}${l.version ? " · v" + l.version : ""}`, `<div class="grid g3">
        <div><div class="muted small">Drift share</div><div style="font-size:20px;font-weight:650">${pct(l.drift_share)}</div>${sparkline(m.history.map((h) => h.drift_share), 160, 40, "var(--warn)")}</div>
        <div><div class="muted small">${esc(l.metric || "metric")}</div><div style="font-size:20px;font-weight:650">${fmt(l.metric_value)}</div>${sparkline(m.history.map((h) => h.metric_value), 160, 40)}</div>
        <div><div class="muted small">Checks · alerts</div><div style="font-size:20px;font-weight:650">${esc(m.checks)} · ${esc(m.alerts)}</div><div class="faint small">last ${ago(l.checked_at)}</div></div></div>
        <h3>Alerts</h3>${(l.alerts || []).length ? `<div class="steps">${l.alerts.map((a) => `<div class="step ${a.severity === "critical" ? "failed" : "waiting_approval"}"><span class="dot"></span><div><b>${esc(a.kind || "alert")}</b> ${chip(a.severity || "warning")}<div class="small muted">${esc(a.message || "")}</div></div></div>`).join("")}</div>` : `<div class="faint small">None in the latest check.</div>`}
        <h3>Likely root cause</h3><div class="notice ${m.diagnosis.cause === "healthy" ? "" : "warn"}"><b>${esc((m.diagnosis.cause || "").replace(/_/g, " "))}</b>
        ${m.diagnosis.confidence ? ` (confidence ${esc(m.diagnosis.confidence)})` : ""}<div class="small">${esc((m.diagnosis.actions || []).join(" · ") || "no action needed")}</div></div>`, status); }).join("")}</div>`
      : `<div class="empty">No monitoring results yet. A Monitor posts each check with <code>HubClient.post_monitoring(...)</code> (or <code>POST /api/workspaces/${esc(ws)}/models/&lt;name&gt;/monitoring</code>).</div>`;
  },

  async governance() {
    const g = await api("GET", W("/governance"));
    const role = me.workspaces[ws], p = g.policy || {};
    $("#view").innerHTML = `<div class="grid g4">${kpi("Compliance", g.compliance.rate == null ? "–" : pct(g.compliance.rate), `${esc(g.compliance.compliant)} of ${esc(g.compliance.checked)} staged/production versions`)}
      ${kpi("High-risk models", esc(g.risk_counts.high))}${kpi("Medium risk", esc(g.risk_counts.medium))}${kpi("Approvals (recent)", esc(g.approvals.length))}</div>
      <div class="grid g2" style="margin-top:14px">
      ${card("Policy engine", `<div class="form"><div class="two"><label>Minimum metrics (JSON)<input id="gv-min" value="${esc(JSON.stringify(p.min_metrics || {}))}"></label>
        <label>Maximum metrics (JSON)<input id="gv-max" value="${esc(JSON.stringify(p.max_metrics || {}))}"></label></div>
        <div class="two"><label>Highest allowed risk<select id="gv-risk">${opt("", "any")}${["low", "medium", "high"].map((r) => opt(r, r, p.max_risk === r)).join("")}</select></label>
          <label>Approvals for production<input disabled value="${g.require_approval ? "required (four-eyes)" : "not required"}"></label></div>
        <div class="row"><label class="row"><input type="checkbox" id="gv-signed"${p.require_signed ? " checked" : ""}> require signed models</label>
          <label class="row"><input type="checkbox" id="gv-review"${p.require_risk_review ? " checked" : ""}> require a risk classification</label></div>
        <div class="row end">${role === "admin" || me.is_admin ? `<button data-act="gv-save">Save policy</button>` : `<span class="muted small">Only workspace admins can change the policy.</span>`}</div></div>`)}
      ${card("Model compliance", table([["Model", (m) => `<b>${esc(m.model)}</b> v${esc(m.version)}`], ["Stage", (m) => chip(m.stage)],
        ["Risk", (m) => `<select data-risk="${esc(m.model)}|${esc(m.version)}" ${["approver", "admin"].includes(role) || me.is_admin ? "" : "disabled"}>${opt("", "unclassified")}${["low", "medium", "high"].map((r) => opt(r, r, m.risk === r)).join("")}</select>`],
        ["Status", (m) => m.compliant ? chip("ok", "compliant") : `${chip("failed", "blocked")}<div class="small muted">${esc(m.failures.join("; "))}</div>`]], g.models,
        {empty: "No staged or production versions to check."}))}</div>
      <div class="grid g2" style="margin-top:14px">${card("Approval history", table([["Model", (a) => `${esc(a.model)} v${esc(a.version)}`], ["Status", (a) => chip(a.status)],
        ["Reason / note", (a) => esc(a.decision_note || a.reason || "–")], ["When", (a) => ago(a.decided_at || a.created_at)]], g.approvals, {empty: "No promotion requests yet."}))}
      ${card("Audit trail", table([["When", (a) => ago(a.ts || a.created_at)], ["Who", (a) => esc(a.actor)], ["Action", (a) => `<code>${esc(a.action)}</code>`], ["Target", (a) => esc(a.target || "")]], g.audit,
        {empty: "No audited actions yet."}), me.is_admin ? `<button class="sm ghost" data-act="gv-verify">Verify chain</button>` : "")}</div>`;
  },

  async settings() {
    const [members, tokens, info] = await Promise.all([api("GET", W("/members")).catch(() => []), api("GET", "/api/tokens").catch(() => []), api("GET", "/api/platform")]);
    state.platform = info;
    const role = me.workspaces[ws];
    $("#view").innerHTML = `<div class="tabs" id="set-tabs">${["Access", "Tokens", "Engines & packages", "Industry packs", "Glossary"].map((t, i) => `<button data-act="set-tab" data-tab="${i}" class="${(state.setTab || 0) === i ? "on" : ""}">${esc(t)}</button>`).join("")}</div>
      <div id="set-body"></div>`;
    const panes = [
      card(`Members of ${ws}`, table([["User", (m) => esc(m.user)], ["Role", (m) => chip(m.role)], ["", (m) => role === "admin" || me.is_admin ? `<button class="sm danger" data-act="mb-remove" data-id="${esc(m.user_id)}">Remove</button>` : ""]], members, {empty: "Only admins can list members."}) +
        (role === "admin" || me.is_admin ? `<div class="row" style="margin-top:10px"><input id="mb-user" placeholder="email or user id" class="grow"><select id="mb-role">${["viewer", "data_scientist", "approver", "admin"].map((r) => opt(r)).join("")}</select><button data-act="mb-set">Set role</button></div>` : "")),
      card("Your API tokens", table([["Name", (t) => esc(t.name)], ["Created", (t) => when(t.created_at)], ["Expires", (t) => when(t.expires_at)], ["Last used", (t) => when(t.last_used_at)],
        ["", (t) => `<button class="sm danger" data-act="tk-revoke" data-id="${esc(t.id)}">Revoke</button>`]], tokens, {empty: "No tokens."}) +
        `<div class="row" style="margin-top:10px"><input id="tk-name" placeholder="token name" class="grow"><input id="tk-days" type="number" value="90" style="width:90px"><button data-act="tk-create">Create token</button></div><div id="tk-new"></div>`),
      card(`Platform ${info.version ? "v" + info.version : ""}`, `<p class="muted small">AutoPilot runs as a ${esc(info.autopilot_mode)}${info.runs_root ? ` in <code>${esc(info.runs_root)}</code>` : ""}.</p>
        <h3>Engines</h3>${table([["Engine", (e) => `<b>${esc(e.engine)}</b>`], ["Installed", (e) => e.installed ? chip("ok", "yes") : chip("failed", "no")], ["Missing", (e) => esc(e.missing || "–")],
          ["Install", (e) => `<code>${esc(e.install)}</code>`], ["What it does", (e) => esc(e.description)]], info.engines)}
        <h3>Capability packages</h3>${table([["Capability", (c) => `<b>${esc(c.capability)}</b>`], ["Installed", (c) => c.installed ? chip("ok", "yes") : chip("pending", "partly")],
          ["Install", (c) => `<code>${esc(c.install)}</code>`], ["Contents", (c) => esc(c.description)]], info.capabilities)}`),
      card("Industry domain packs", table([["Industry", (d) => `<b>${esc(d.title)}</b>`], ["Group", (d) => esc(d.group)], ["Concepts", (d) => esc(d.concepts)], ["KPIs", (d) => esc(d.kpis)],
        ["Rules", (d) => esc(d.rules)], ["Recipes", (d) => esc(d.recipes)], ["Use cases", (d) => esc(d.use_cases)], ["Terms", (d) => esc(d.terms)]], info.domains)),
      card("Glossary", `<div class="row"><input id="gl-q" class="grow" placeholder="Search a term: RevPAR, OEE, NPA, WAPE…"><select id="gl-domain">${opt("", "all industries")}${info.domains.map((d) => opt(d.domain, d.title)).join("")}</select><button data-act="gl-search">Search</button></div><div id="gl-out" style="margin-top:10px"></div>`)];
    $("#set-body").innerHTML = panes[state.setTab || 0];
  },
};

function setCount(id, n) { const el = $("#" + id); if (!el) return; el.hidden = !n; el.textContent = n || ""; }
function projectItems(ps) {
  return ps.map((p) => `<div class="item${p.id === state.pjSel ? " on" : ""}" data-act="pj-open" data-id="${esc(p.id)}"><div class="row"><span class="t">${esc(p.name)}</span><span class="sp grow"></span>${chip(p.status)}</div>
    <div class="m">${esc(p.description || "No description")}</div><div class="m">${esc(p.datasets)} datasets · ${esc(p.runs)} runs · ${esc(p.models)} models${p.domain ? " · " + esc(p.domain) : ""} · ${esc(p.owner || "")}</div></div>`).join("") || `<div class="empty">No projects match.</div>`;
}
function libItems(steps) {
  return steps.map((s) => `<div class="libitem"><div class="row"><b>${esc(s.name)}</b><span class="sp grow"></span><button class="sm ghost" data-act="st-add" data-name="${esc(s.name)}">Add</button></div><p>${esc(s.doc || "")}</p></div>`).join("");
}
function renderPipe() {
  const p = state.pipeline || [];
  fill("#st-pipe", p.length ? `<div class="steps">${p.map((s, i) => `<div class="step done"><span class="dot"></span><div class="grow"><div class="row"><b>${i + 1}. ${esc(s.step)}</b><span class="sp grow"></span>
      <button class="sm ghost" data-act="st-up" data-i="${i}" ${i === 0 ? "disabled" : ""}>↑</button><button class="sm ghost" data-act="st-del" data-i="${i}">Remove</button></div>
      <input data-param="${i}" value="${esc(JSON.stringify(s.params || {}))}" style="width:100%;margin-top:4px" aria-label="parameters"></div></div>`).join("")}</div>`
    : `<div class="empty">Add steps from the library. Each one runs in order; preview shows the effect before you save.</div>`);
}
function readPipe() {
  const p = state.pipeline || [];
  $$("[data-param]").forEach((el) => { try { p[+el.dataset.param].params = JSON.parse(el.value || "{}"); } catch (e) { throw new Error(`Step ${+el.dataset.param + 1}: parameters must be JSON`); } });
  return p;
}

async function openProject(id) {
  state.pjSel = id;
  $$("#pj-list .item").forEach((el) => el.classList.toggle("on", el.dataset.id === id));
  const p = await api("GET", `/api/projects/${id}`);
  fill("#pj-detail", `<div class="grid">${card(p.name, `<p class="muted">${esc(p.description || "No description")}</p>
    <div class="row">${chip(p.status)}${p.domain ? chip("staging", p.domain) : ""}<span class="faint small">created ${ago(p.created_at)}</span></div>
    <div class="row" style="margin-top:12px"><button data-act="pj-autopilot" data-id="${esc(p.id)}">Launch AutoPilot</button>
    <button class="ghost" data-act="pj-status" data-id="${esc(p.id)}" data-status="${p.status === "active" ? "paused" : "active"}">${p.status === "active" ? "Pause" : "Resume"}</button>
    <button class="ghost" data-act="pj-status" data-id="${esc(p.id)}" data-status="archived">Archive</button></div>`)}
    ${card("Datasets", table([["Dataset", (d) => `${esc(d.name)} v${esc(d.version)}`], ["Rows", (d) => esc(d.rows)], ["Quality", (d) => qbar(d.quality_score)], ["Added", (d) => ago(d.created_at)]], p.datasets, {empty: "No datasets linked. Upload one in Datasets and pick this project."}))}
    ${card("AutoPilot runs", table([["Goal", (r) => esc(r.goal_text || r.name)], ["Status", (r) => chip(r.status)], ["Model", (r) => r.model_name ? `${esc(r.model_name)} v${esc(r.model_version)}` : "–"], ["Metrics", (r) => metricList(r.metrics, 2)]], p.runs, {empty: "No runs yet."}))}</div>`);
}

async function openRun(id) {
  state.apRun = id;
  clearInterval(poll);
  const r = await api("GET", `/api/autopilot/runs/${id}`);
  const live = ["queued", "running"].includes(r.status);
  fill("#ap-detail", card(`Run · ${r.goal_text || r.name}`, `<div class="row">${chip(r.status)}${r.cost_usd != null ? `<span class="faint small">$${esc(num(r.cost_usd, 4))}</span>` : ""}
      <span class="faint small">started ${ago(r.created_at)}</span><span class="sp grow"></span>
      <button class="sm ghost" data-act="ap-reproduce" data-id="${esc(r.id)}">Reproduce</button><button class="sm ghost" data-act="ap-manifest" data-id="${esc(r.id)}">Manifest</button></div>
    ${r.error ? `<div class="notice bad" style="margin-top:8px">${esc(r.error.split("\n")[0])}</div>` : ""}
    ${r.status === "waiting_approval" ? `<div class="notice warn" style="margin-top:8px">Waiting for an approver (not the requester). Approve the step below to continue.</div>` : ""}
    <div class="grid g2" style="margin-top:10px"><div><h3>Steps</h3>${stepsList(r.steps)}</div>
    <div><h3>Held-out metrics</h3>${Object.keys(r.metrics || {}).length ? bars(Object.entries(r.metrics).filter(([k]) => !/loss|rmse|mae|mape/.test(k)).slice(0, 6).map(([k, v]) => ({label: k, v}))) + metricList(r.metrics, 8) : `<div class="faint small">Available after evaluation.</div>`}
    ${r.model_name ? `<h3>Model</h3><p><b>${esc(r.model_name)}</b> v${esc(r.model_version)} registered in this workspace. <a href="#" data-act="go" data-view="registry">Open the registry</a></p>` : ""}</div></div>
    <div class="tabs" style="margin-top:12px">${["Report", "Domain report", "Events", "Goal"].map((t, i) => `<button data-act="ap-tab" data-tab="${i}" class="${(state.apTab || 0) === i ? "on" : ""}">${esc(t)}</button>`).join("")}</div>
    <div id="ap-tabbody">${[md(r.report || "The report is written when the run stops."), md(r.domain_report || "No industry pack for this run."),
      md((r.events || []).map((e) => `${e.ts || ""}  ${e.level || ""}  ${e.message || ""}${e.step ? "  [" + e.step + "]" : ""}`).join("\n")), `<pre>${json(r.goal)}</pre>`][state.apTab || 0]}</div>`));
  state.apRunData = r;
  if (live && view === "autopilot") poll = setInterval(async () => { if (view !== "autopilot") return clearInterval(poll);
    const x = await api("GET", `/api/autopilot/runs/${id}`).catch(() => null); if (x && !["queued", "running"].includes(x.status)) { clearInterval(poll); render(); } else if (x) openRun(id); }, 2500);
}

async function openDataset(id) {
  state.dsSel = id;
  const d = await api("GET", `/api/datasets/${id}`);
  const dom = d.domain || {}, q = d.quality || {};
  state.dsDetail = d;
  const tabs = ["Profile", "Quality", "Industry intelligence", "Versions", "Impact", "Preview"];
  fill("#ds-detail", card(`${d.name} · v${d.version}`, `<div class="row"><span class="muted">${esc(d.rows.toLocaleString())} rows × ${esc(d.columns)} columns · ${esc((d.size_bytes / 1024).toFixed(1))} KB · from ${esc(d.source || "upload")}</span>
      <span class="sp grow"></span><button class="sm ghost" data-act="ds-studio" data-id="${esc(d.id)}">Open in Data Studio</button><button class="sm" data-act="ds-autopilot" data-id="${esc(d.id)}">Launch AutoPilot</button></div>
    <div class="tabs" style="margin-top:10px">${tabs.map((t, i) => `<button data-act="ds-tab" data-tab="${i}" class="${(state.dsTab || 0) === i ? "on" : ""}">${esc(t)}</button>`).join("")}</div><div id="ds-tab"></div>`));
  dsTab(state.dsTab || 0);
}
async function dsTab(i) {
  state.dsTab = i; const d = state.dsDetail, dom = d.domain || {}, q = d.quality || {};
  $$("#ds-detail .tabs button").forEach((b) => b.classList.toggle("on", +b.dataset.tab === i));
  if (i === 0) fill("#ds-tab", `${(d.profile.insights || []).length ? `<div class="notice" style="margin-bottom:10px">${(d.profile.insights || []).slice(0, 4).map(esc).join("<br>")}</div>` : ""}` +
    table([["Column", (c) => `<b>${esc(c.name)}</b>`], ["Type", (c) => `<code>${esc(c.dtype)}</code>`], ["Meaning", (c) => esc(c.semantic_type)], ["Missing", (c) => pct((c.null_pct ?? 0) / 100)],
      ["Unique", (c) => esc(c.unique)], ["Top values / stats", (c) => esc(c.top_values && c.top_values.length ? c.top_values.map((t) => (t.value ?? t[0]) + " (" + (t.count ?? t[1]) + ")").slice(0, 3).join(", ") : JSON.stringify(c.stats || {}).slice(0, 120))]], d.profile.columns || []));
  if (i === 1) fill("#ds-tab", `<div class="grid g4">${kpi("Quality score", esc(num(q.score, 1)), `grade ${esc(q.grade || "–")}`)}${Object.entries(q.dimensions || {}).slice(0, 3).map(([k, v]) => kpi(k, esc(num(v, 1)))).join("")}</div><div style="height:10px"></div>` +
    table([["Severity", (x) => chip(x.severity === "critical" || x.severity === "high" ? "failed" : x.severity === "medium" ? "warning" : "pending", x.severity)], ["Check", (x) => `<code>${esc(x.check)}</code>`], ["Column", (x) => esc(x.column || "–")], ["Finding", (x) => esc(x.message)]], q.issues || [], {empty: "No quality issues found."}));
  if (i === 2) fill("#ds-tab", dom.domain ? `<div class="notice">Detected <b>${esc(dom.title)}</b> with ${pct(dom.confidence)} confidence.${(dom.needs_confirmation || []).length ? " Please confirm: " + esc(dom.needs_confirmation.join(", ")) : ""}</div>
      <div class="grid g2" style="margin-top:10px"><div><h3>KPIs</h3>${table([["KPI", (k) => esc(k.title)], ["Value", (k) => k.unit === "ratio" ? pct(k.value) : fmt(k.value)], ["Formula", (k) => `<code>${esc(k.formula)}</code>`]], dom.kpis || [], {empty: "No KPI could be computed."})}</div>
      <div><h3>Business-rule violations</h3>${table([["Rule", (r) => esc(r.rule)], ["Severity", (r) => chip(r.severity)], ["Rows", (r) => esc(r.violations)], ["Why", (r) => esc(r.message || "")]], dom.violations || [], {empty: "Every applicable rule holds."})}
      <h3>Recommended ML use cases</h3>${table([["Use case", (u) => esc(u.title)], ["Task", (u) => esc(u.task)], ["Target", (u) => esc(u.target_column || "–")], ["Metrics", (u) => esc(u.metrics)]], dom.use_cases || [], {empty: "None feasible with these columns."})}</div></div>
      <h3>Column mapping</h3>${table([["Concept", (m) => esc(m.concept)], ["Column", (m) => `<code>${esc(m.column)}</code>`], ["Confidence", (m) => pct(m.confidence)], ["Why", (m) => esc(m.reason)]], dom.mapping || [])}`
    : `<div class="empty">No industry pack matched these columns. Set the industry on the project or pass domain= in AutoPilot.</div>`);
  if (i === 3) fill("#ds-tab", table([["Version", (v) => `v${esc(v.version)}`], ["Rows", (v) => esc(v.rows)], ["Columns", (v) => esc(v.columns)], ["Quality", (v) => qbar(v.quality_score)],
      ["Made by", (v) => v.transform && v.transform.length ? `Data Studio: ${esc(v.transform.map((s) => s.step).join(" → "))}` : "upload"], ["When", (v) => ago(v.created_at)],
      ["", (v) => v.id !== d.id ? `<button class="sm ghost" data-act="ds-compare" data-id="${esc(v.id)}">Compare with v${esc(d.version)}</button>` : chip("staging", "this version")]], d.versions) + `<div id="ds-cmp" style="margin-top:10px"></div>`);
  if (i === 4) { const im = await api("GET", `/api/datasets/${d.id}/impact`);
    fill("#ds-tab", `<div class="notice ${im.revalidate ? "warn" : ""}">${esc(im.message)}</div><div class="grid g3" style="margin-top:10px">
      <div><h3>Models trained on it</h3>${table([["Model", (m) => `${esc(m.name)} v${esc(m.version)}`]], im.models, {empty: "None"})}</div>
      <div><h3>Live deployments</h3>${table([["Deployment", (x) => `${esc(x.model_name)} v${esc(x.version)} @ ${esc(x.environment)}`], ["Status", (x) => chip(x.status)]], im.live_deployments, {empty: "None"})}</div>
      <div><h3>Workflows &amp; derived data</h3>${table([["Item", (x) => esc(x.name ? `${x.name} v${x.version}` : x.id)]], [...im.workflows, ...im.derived_datasets], {empty: "None"})}</div></div>`); }
  if (i === 5) { const p = await api("GET", `/api/datasets/${d.id}/preview?rows=50`);
    fill("#ds-tab", table(p.columns.map((c) => [c, (r) => fmt(r[c])]), p.rows)); }
}

async function openExperiment(name) {
  state.exSel = name;
  const c = await api("GET", W(`/experiments/${encodeURIComponent(name)}/compare`));
  state.exCompare = c; const m = state.exMetric && c.metrics.includes(state.exMetric) ? state.exMetric : c.metrics[0];
  fill("#ex-detail", card(`Compare runs · ${name}`, `${c.metrics.length ? `<div class="row"><span class="muted small">Metric</span><select id="ex-metric">${c.metrics.map((x) => opt(x, x, x === m)).join("")}</select></div>
      ${bars(c.runs.filter((r) => typeof (r.metrics || {})[m] === "number").map((r) => ({label: r.name, v: r.metrics[m]})))}` : ""}
    ${table([["Run", (r) => `<b>${esc(r.name)}</b>`], ["Status", (r) => chip(r.status)], ...c.metrics.slice(0, 6).map((k) => [k, (r) => fmt((r.metrics || {})[k])]),
      ...c.params.slice(0, 4).map((k) => [k, (r) => esc(JSON.stringify((r.params || {})[k] ?? "–"))]), ["Started", (r) => ago(r.started_at)]], c.runs)}`));
}

async function openModel(name) {
  state.rgSel = name;
  const vs = await api("GET", W(`/models/${encodeURIComponent(name)}/versions`));
  fill("#rg-detail", card(`${name} · versions`, table([["Version", (v) => `<b>v${esc(v.version)}</b>`], ["Stage", (v) => chip(v.stage)], ["Metrics", (v) => metricList(v.metrics, 3)],
    ["Risk", (v) => v.risk ? chip(v.risk) : "<span class='faint'>–</span>"], ["Signed", (v) => v.signed ? chip("ok", "signed") : "<span class='faint'>no</span>"], ["Size", (v) => v.artifact_bytes ? esc((v.artifact_bytes / 1024).toFixed(0) + " KB") : "–"],
    ["Registered", (v) => ago(v.created_at)], ["Move to", (v) => `<select data-stage="${esc(v.version)}">${["dev", "qa", "staging", "production", "archived"].map((s) => opt(s, s, s === v.stage)).join("")}</select>
      <button class="sm" data-act="rg-move" data-version="${esc(v.version)}">Apply</button>`],
    ["", (v) => `<a href="/api/workspaces/${esc(encodeURIComponent(ws))}/models/${esc(encodeURIComponent(name))}/versions/${esc(v.version)}/artifact" data-act="rg-download" data-version="${esc(v.version)}">Download</a>`]], vs.slice().reverse())));
}

// ── actions (one delegated handler) ─────────────────────────────────────
const ACT = {
  go: (el) => go(el.dataset.view),
  refresh: () => render(),
  "dash-run": (el) => { state.apRun = state.dashRuns[+el.dataset.i].id; go("autopilot"); },
  async "ap-plan"() {
    const text = $("#ap-text").value.trim(); if (!text) return toast("Describe the goal first", true);
    state.apDataset = $("#ap-ds").value || null; state.apProject = $("#ap-proj").value || null;
    const res = await api("POST", W("/autopilot/plan"), {text, dataset_id: state.apDataset, use_llm: $("#ap-llm").value === "1",
      overrides: {time_budget: +$("#ap-budget").value || 60, deploy: $("#ap-deploy").value}});
    state.apGoal = res.goal;
    fill("#ap-plan", card("2 · Review the plan", `<div class="grid g2"><div><h3>Workflow</h3>${dag(res.steps)}</div><div><h3>Goal (editable YAML-equivalent JSON)</h3>
      <textarea id="ap-goal" rows="14">${json(res.goal)}</textarea></div></div>
      <div class="row end" style="margin-top:10px"><span class="muted small grow">Steps that need approval stop the run until someone other than you approves them.</span><button data-act="ap-run">Run it</button></div>`));
  },
  async "ap-run"() {
    let goal; try { goal = JSON.parse($("#ap-goal").value); } catch (e) { return toast("The goal must be valid JSON", true); }
    const r = await api("POST", W("/autopilot/runs"), {goal, dataset_id: state.apDataset, project_id: state.apProject});
    state.apRun = r.id; toast("AutoPilot started"); render();
  },
  "ap-open": (el) => openRun(state.runs[+el.dataset.i].id).then(() => $$("tr.clk").forEach((t) => t.classList.toggle("sel", t.dataset.i === el.dataset.i))),
  async "ap-approve"(el) {
    const step = el.dataset.step, note = ($(`[data-note="${CSS.escape(step)}"]`) || {}).value || "";
    await api("POST", `/api/autopilot/runs/${state.apRun}/approve`, {step, note}); toast(`Approved ${step}; the run continues`); setTimeout(() => openRun(state.apRun), 800);
  },
  async "ap-reproduce"(el) { const r = await api("POST", `/api/autopilot/runs/${el.dataset.id}/reproduce`); state.apRun = r.id; toast("Reproduction started"); render(); },
  async "ap-manifest"(el) { const m = await api("GET", `/api/autopilot/runs/${el.dataset.id}/manifest`); fill("#ap-tabbody", `<pre>${json(m)}</pre>`); },
  "ap-tab": (el) => { state.apTab = +el.dataset.tab; openRun(state.apRun); },
  async "pj-create"() {
    const name = $("#pj-name").value.trim(); if (!name) return toast("Give the project a name", true);
    const p = await api("POST", W("/projects"), {name, description: $("#pj-desc").value || null, domain: $("#pj-domain").value || null});
    state.pjSel = p.id; state.projects = null; toast("Project created"); render();
  },
  "pj-open": (el) => openProject(el.dataset.id),
  "pj-autopilot": (el) => { state.apProject = el.dataset.id; go("autopilot"); },
  async "pj-status"(el) { await api("PATCH", `/api/projects/${el.dataset.id}`, {status: el.dataset.status}); toast("Project " + el.dataset.status); render(); },
  "st-add": (el) => { readPipeSafe(); state.pipeline.push({step: el.dataset.name, params: {}}); renderPipe(); },
  "st-del": (el) => { readPipeSafe(); state.pipeline.splice(+el.dataset.i, 1); renderPipe(); },
  "st-up": (el) => { readPipeSafe(); const i = +el.dataset.i, p = state.pipeline; [p[i - 1], p[i]] = [p[i], p[i - 1]]; renderPipe(); },
  "st-clear": () => { state.pipeline = []; renderPipe(); fill("#st-result", ""); },
  async "st-preview"() {
    const id = $("#st-ds").value; if (!id) return toast("Upload a dataset first", true); state.stDataset = id;
    const res = await api("POST", `/api/datasets/${id}/studio/preview`, {steps: readPipe(), sample: 2000});
    fill("#st-result", card("Preview (first 2,000 rows)", `<div class="grid g4">${kpi("Rows", `${esc(res.before.rows)} → ${esc(res.after.rows)}`)}${kpi("Columns", `${esc(res.before.columns)} → ${esc(res.after.columns)}`)}
      ${kpi("Missing cells", `${esc(res.before.missing_cells)} → ${esc(res.after.missing_cells)}`)}${kpi("Duplicate rows", `${esc(res.before.duplicates)} → ${esc(res.after.duplicates)}`)}</div>
      ${res.added.length || res.removed.length ? `<p class="small">${res.added.length ? "Added: <code>" + esc(res.added.join(", ")) + "</code> " : ""}${res.removed.length ? "Removed: <code>" + esc(res.removed.join(", ")) + "</code>" : ""}</p>` : ""}
      <h3>What each step did</h3>${table([["Step", (s) => `<b>${esc(s.step)}</b>`], ["Rows", (s) => `${esc(s.rows_in)} → ${esc(s.rows_out)}`], ["Missing", (s) => `${esc(s.nulls_in)} → ${esc(s.nulls_out)}`],
        ["Columns added / removed", (s) => esc([...(s.added || []).map((c) => "+" + c), ...(s.removed || []).map((c) => "−" + c)].join(" ") || "–")], ["Time", (s) => esc(s.seconds) + " s"]], res.report, {empty: "No steps."})}
      <h3>Result sample</h3>${table(res.columns.slice(0, 14).map((c) => [c, (r) => fmt(r[c])]), res.rows.slice(0, 15))}`));
  },
  async "st-save"() {
    const id = $("#st-ds").value; if (!id) return toast("Upload a dataset first", true);
    const ds = await api("POST", `/api/datasets/${id}/studio/save`, {steps: readPipe()});
    state.stDataset = ds.id; state.datasets = null; toast(`Saved ${ds.name} v${ds.version} (quality ${num(ds.quality_score, 1)})`); render();
  },
  async "ds-upload"() {
    const f = $("#ds-file").files[0]; if (!f) return toast("Choose a file", true);
    const fd = new FormData(); fd.append("file", f); if ($("#ds-name").value) fd.append("name", $("#ds-name").value); if ($("#ds-proj").value) fd.append("project_id", $("#ds-proj").value);
    toast("Uploading and profiling…"); const d = await api("POST", W("/datasets"), fd, true);
    state.dsSel = d.id; state.datasets = null; toast(`${d.name} v${d.version}: ${d.rows} rows, quality ${num(d.quality_score, 1)}${d.domain && d.domain.title ? ", " + d.domain.title : ""}`); render();
  },
  "ds-open": (el) => openDataset(state.datasets[+el.dataset.i].id).then(() => $$("tr.clk").forEach((t) => t.classList.toggle("sel", t.dataset.i === el.dataset.i))),
  "ds-tab": (el) => dsTab(+el.dataset.tab),
  async "ds-compare"(el) { const c = await api("GET", `/api/datasets/${el.dataset.id}/compare/${state.dsSel}`);
    fill("#ds-cmp", `<pre>${esc(`${c.from} → ${c.to}\nrows: ${c.rows.from} → ${c.rows.to} (${c.rows.change >= 0 ? "+" : ""}${c.rows.change})\nquality: ${c.quality.from} → ${c.quality.to}\n` + JSON.stringify(c.schema, null, 2))}</pre>`); },
  "ds-studio": (el) => { state.stDataset = el.dataset.id; go("studio"); },
  "ds-autopilot": (el) => { state.apDataset = el.dataset.id; go("autopilot"); },
  "wf-validate": async () => { const g = wfGoal(); const v = await api("POST", "/api/workflows/validate", {goal: g});
    fill("#wf-out", card("Workflow graph", `${dag(v.steps)}<div class="tabs" style="margin-top:10px"><button class="on">YAML</button></div><pre>${esc(v.yaml)}</pre>`)); },
  async "wf-save"() { const g = wfGoal(); const r = await api("POST", W("/workflows"), {name: $("#wf-wname").value.trim() || g.name, goal: g, schedule: $("#wf-sched").value || null});
    toast(`Saved ${r.name} v${r.version}`); render(); },
  "wf-load": (el) => { const w = state.workflows[+el.dataset.i]; state.wfGoal = w.goal; state.wfName = w.name; state.wfSched = w.schedule; render(); },
  async "wf-run"(el) { const w = state.workflows[+el.dataset.i];
    fill("#wf-out", card(`Run ${w.name} v${w.version}`, `<div class="row"><span class="muted">on dataset</span>${await datasetsSelect("wf-run-ds", null, false)}<button data-act="wf-run-go" data-i="${el.dataset.i}">Start AutoPilot run</button></div>`)); },
  async "wf-run-go"(el) { const w = state.workflows[+el.dataset.i], ds = $("#wf-run-ds").value; if (!ds) return toast("Choose a dataset", true);
    const r = await api("POST", W("/autopilot/runs"), {goal: w.goal, dataset_id: ds, project_id: w.project_id, workflow_id: w.id}); state.apRun = r.id; toast("Run started"); go("autopilot"); },
  "ex-open": (el) => openExperiment(state.experiments[+el.dataset.i].experiment),
  "rg-open": (el) => openModel(state.models[+el.dataset.i].name),
  async "rg-move"(el) { const v = el.dataset.version, stage = $(`[data-stage="${v}"]`).value;
    const r = await api("POST", W(`/models/${encodeURIComponent(state.rgSel)}/versions/${v}/transitions`), {stage, reason: "via Command Center"});
    toast(r.status === "pending_approval" ? "Promotion requested - a second approver must approve it" : `Moved to ${stage}`); render(); },
  async "rg-approve"(el) { await api("POST", `/api/promotions/${el.dataset.id}/approve`, {note: ($(`[data-pnote="${el.dataset.id}"]`) || {}).value || null}); toast("Approved"); render(); },
  async "rg-reject"(el) { await api("POST", `/api/promotions/${el.dataset.id}/reject`, {note: ($(`[data-pnote="${el.dataset.id}"]`) || {}).value || null}); toast("Rejected"); render(); },
  async "rg-download"(el, e) { e.preventDefault(); const res = await fetch(el.getAttribute("href"));
    if (!res.ok) return toast("Download failed", true); const url = URL.createObjectURL(await res.blob()); const a = document.createElement("a");
    a.href = url; a.download = `${state.rgSel}-v${el.dataset.version}.tar.gz`; a.click(); setTimeout(() => URL.revokeObjectURL(url), 2000); },
  async "dp-create"() { const strategy = $("#dp-strategy").value;
    const d = await api("POST", W("/deployments"), {model_name: $("#dp-model").value, version: +$("#dp-version").value, environment: $("#dp-env").value,
      strategy, traffic_pct: strategy === "canary" ? +$("#dp-traffic").value : 100, endpoint: $("#dp-endpoint").value || null});
    toast(`Deployed ${d.model_name} v${d.version} to ${d.environment} (${d.status})`); render(); },
  async "dp-promote"(el) { await api("POST", `/api/deployments/${el.dataset.id}/promote`); toast("Promoted to 100% of traffic"); render(); },
  async "dp-rollback"(el) { const r = await api("POST", `/api/deployments/${el.dataset.id}/rollback`); toast(r.restored ? `Rolled back; v${r.restored.version} is live again` : "Rolled back"); render(); },
  async "gv-save"() { let min, max; try { min = JSON.parse($("#gv-min").value || "{}"); max = JSON.parse($("#gv-max").value || "{}"); } catch (e) { return toast("Metric limits must be JSON", true); }
    const policy = {min_metrics: min, max_metrics: max}; if ($("#gv-risk").value) policy.max_risk = $("#gv-risk").value;
    if ($("#gv-signed").checked) policy.require_signed = true; if ($("#gv-review").checked) policy.require_risk_review = true;
    await api("PUT", W("/policy"), {policy}); toast("Policy saved"); render(); },
  async "gv-verify"() { const v = await api("GET", "/api/audit/verify"); toast(v.valid ? `Audit chain intact (${v.entries} entries)` : `Audit chain BROKEN at entry ${v.broken_at}`, !v.valid); },
  "set-tab": (el) => { state.setTab = +el.dataset.tab; render(); },
  async "mb-set"() { await api("PUT", W("/members"), {user: $("#mb-user").value.trim(), role: $("#mb-role").value}); toast("Role set"); render(); },
  async "mb-remove"(el) { await api("DELETE", W(`/members/${el.dataset.id}`)); toast("Removed"); render(); },
  async "tk-create"() { const t = await api("POST", "/api/tokens", {name: $("#tk-name").value.trim() || "token", days: +$("#tk-days").value || 90});
    fill("#tk-new", `<div class="notice warn" style="margin-top:10px">Copy it now - it won't be shown again:<br><code>${esc(t.token)}</code></div>`); },
  async "tk-revoke"(el) { await api("DELETE", `/api/tokens/${el.dataset.id}`); toast("Token revoked"); render(); },
  async "gl-search"() { const q = $("#gl-q").value.trim(), d = $("#gl-domain").value;
    const rows = await api("GET", `/api/glossary?q=${encodeURIComponent(q)}${d ? "&domain=" + encodeURIComponent(d) : ""}&limit=60`);
    fill("#gl-out", table([["Term", (t) => `<b>${esc(t.term)}</b>${t.full_form ? `<div class="faint small">${esc(t.full_form)}</div>` : ""}`], ["Industry", (t) => esc(t.domain)], ["Section", (t) => esc((t.section || "").replace(/_/g, " "))],
      ["Definition", (t) => esc(t.definition) + (t.formula ? `<div class="small"><code>${esc(t.formula)}</code></div>` : "")]], rows, {empty: "No matching terms."})); },
};
function readPipeSafe() { try { readPipe(); } catch (e) { /* keep the last valid params */ } }
function wfGoal() {
  let min; try { min = JSON.parse($("#wf-min").value || "{}"); } catch (e) { throw new Error("Minimum metrics must be JSON, e.g. {\"roc_auc\": 0.8}"); }
  const g = {...(state.wfGoal || {}), name: $("#wf-name").value.trim(), target: $("#wf-target").value.trim(), data: null, task: $("#wf-task").value,
    deploy: $("#wf-deploy").value, domain: $("#wf-domain").value || null, min_metrics: min, time_budget: +$("#wf-budget").value || 60,
    max_latency_ms: $("#wf-lat").value ? +$("#wf-lat").value : null, sensitive: $("#wf-sens").value.split(",").map((s) => s.trim()).filter(Boolean),
    approvals: {...((state.wfGoal || {}).approvals || {}), production: +$("#wf-appr").value || 0}, robustness: $("#wf-rob").checked, explain: $("#wf-exp").checked, monitor: $("#wf-mon").checked};
  state.wfGoal = g; state.wfName = $("#wf-wname").value; state.wfSched = $("#wf-sched").value; return g;
}

document.addEventListener("click", async (e) => {
  const el = e.target.closest("[data-act]");
  if (el && ACT[el.dataset.act]) {
    if (el.tagName === "A") e.preventDefault();
    try { el.disabled = el.tagName === "BUTTON"; await ACT[el.dataset.act](el, e); } catch (err) { toast(err.message, true); } finally { if (el.tagName === "BUTTON") el.disabled = false; }
    return;
  }
  const nav = e.target.closest("#nav [data-view]");
  if (nav) { go(nav.dataset.view); $("#side").classList.remove("open"); }
});
document.addEventListener("change", async (e) => {
  try {
    if (e.target.id === "ws") { ws = e.target.value; state = {}; sessionStorage.setItem("ach_ws", ws); render(); }
    if (e.target.id === "ex-metric") { state.exMetric = e.target.value; openExperiment(state.exSel); }
    if (e.target.dataset && e.target.dataset.risk) { const [m, v] = e.target.dataset.risk.split("|");
      if (e.target.value) { await api("PUT", W(`/models/${encodeURIComponent(m)}/versions/${v}/risk`), {risk: e.target.value}); toast(`${m} v${v} classified ${e.target.value} risk`); render(); } }
  } catch (err) { toast(err.message, true); }
});
document.addEventListener("input", (e) => {
  if (e.target.id === "pj-filter") { const q = e.target.value.toLowerCase(); fill("#pj-list", projectItems(state.projectList.filter((p) => (p.name + " " + (p.description || "")).toLowerCase().includes(q)))); }
  if (e.target.id === "st-filter") { const q = e.target.value.toLowerCase(); fill("#st-lib", libItems(state.studioSteps.filter((s) => (s.name + " " + s.doc).toLowerCase().includes(q)))); }
});
document.addEventListener("keydown", (e) => { if (e.key === "Enter" && e.target.id === "gl-q") ACT["gl-search"]().catch((err) => toast(err.message, true)); });

function go(v) { view = v; location.hash = v; render(); }
async function render() {
  clearInterval(poll);
  $$("#nav [data-view]").forEach((b) => b.classList.toggle("on", b.dataset.view === view));
  const [t, s] = TITLES[view] || TITLES.dashboard; $("#title").textContent = t; $("#subtitle").textContent = s; $("#wsname").textContent = ws ? "workspace · " + ws : "";
  if (!ws) { $("#view").innerHTML = `<div class="empty">You aren't a member of any workspace yet. A platform admin can add you.</div>`; return; }
  $("#view").innerHTML = `<div class="empty">Loading…</div>`;
  try { await views[view](); } catch (e) { $("#view").innerHTML = `<div class="notice bad">${esc(e.message)}</div>`; }
}

async function start() {
  if (!csrf()) { $("#login").hidden = false; return; }
  try { me = await api("GET", "/api/me"); } catch (e) { return; }
  $("#login").hidden = true; $("#shell").hidden = false;
  $("#who").textContent = (me.email || me.name || me.subject) + (me.is_admin ? " · platform admin" : "");
  const names = Object.keys(me.workspaces).sort(), saved = sessionStorage.getItem("ach_ws");
  ws = names.includes(saved) ? saved : names[0] || null;
  $("#ws").innerHTML = names.map((n) => opt(n, n, n === ws)).join("") || "<option disabled>No workspaces</option>";
  const h = location.hash.slice(1); if (TITLES[h]) view = h;
  render();
}
$("#signin").addEventListener("click", async () => {
  const t = $("#token").value.trim(); if (!t) return;
  const res = await fetch("/api/session", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({token: t})});
  $("#token").value = "";
  if (!res.ok) { toast("That token was not accepted", true); return; }
  start();
});
$("#token").addEventListener("keydown", (e) => { if (e.key === "Enter") $("#signin").click(); });
$("#signout").addEventListener("click", signOut);
$("#menu").addEventListener("click", () => $("#side").classList.toggle("open"));
window.addEventListener("hashchange", () => { const h = location.hash.slice(1); if (TITLES[h] && h !== view) { view = h; render(); } });
start();
