import { useState } from "react";
import { AlertCircle, AlertTriangle, Bell, CheckCircle2, Clock, Cpu, Database, FileClock, Gauge, Info, LineChart, Link2, MessageSquare,
  MoreHorizontal, Play, Plus, Search, Settings2, Sparkles, Target, Timer, Users, Box, BarChart3 } from "lucide-react";
import { useConsole, useAction, api, wsPath, useHub } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { ago, dateTime, dayLabel, minutes, num, title as tt } from "../lib/format";
import { AreaLines } from "../components/charts";
import { Avatar, Badge, Button, C, Card, DataTable, Delta, Donut, ErrorBox, KpiCard, KpiRow, KV, Legend, Loading, PageHeader, Select,
  StatusBadge, Tabs, cx, InlineLegend } from "../components/ui";
import { Field, inputCls, Modal, PeriodSelect, RefreshButton, Toast } from "../components/controls";

const CAT: Record<string, { label: string; color: string; icon: any }> = {
  model: { label: "Model Performance", color: C.blue, icon: Box }, data_drift: { label: "Data Drift", color: C.purple, icon: BarChart3 },
  data_quality: { label: "Data Quality", color: C.green, icon: Database }, infrastructure: { label: "Infrastructure", color: C.amber, icon: Cpu },
  pipeline: { label: "Pipeline", color: C.pink, icon: LineChart }, other: { label: "Other", color: C.gray, icon: Info },
};
const SEV_TONE: Record<string, any> = { critical: "red", high: "red", medium: "amber", low: "green" };

export default function Incidents() {
  const { days } = useWorkspace();
  const [tab, setTab] = useState("overview");
  const [selected, setSelected] = useState<number | null>(null);
  const [filters, setFilters] = useState({ severity: "", status: "", category: "", q: "" });
  const [create, setCreate] = useState(false);
  const [comment, setComment] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const q = useConsole<any>("incidents", { days, selected, ...filters });
  const members = useHub<any[]>("/api/workspaces/{ws}/members");
  const patch = useAction((v: { id: number; body: any }) => api("PATCH", `/api/incidents/${v.id}`, v.body));
  const analyze = useAction((id: number) => api("POST", `/api/incidents/${id}/analyze`));
  const remediate = useAction((id: number) => api("POST", `/api/incidents/${id}/remediate`));
  if (q.isLoading) return <Loading />;
  if (q.error) return <ErrorBox error={q.error} />;
  const d = q.data;
  const k = d.kpis;
  const s = d.selected;
  const catTotal = Object.values(d.by_category as Record<string, number>).reduce((a, b) => a + b, 0);
  const setF = (key: string, v: string) => setFilters((f) => ({ ...f, [key]: v }));

  const incidentTable = (
    <DataTable checkbox rows={d.incidents} rowKey={(r: any) => String(r.id)} selected={s ? String(s.id) : null} onRowClick={(r: any) => setSelected(r.id)}
      empty="No open incidents." columns={[
        { key: "key", header: "ID", render: (r: any) => <span className="font-medium">{r.key}</span> },
        { key: "title", header: "Title", render: (r: any) => <span className="line-clamp-1 max-w-[340px]">{r.title}</span> },
        { key: "category", header: "Category", render: (r: any) => { const c = CAT[r.category] || CAT.other; return <span className="flex items-center gap-1.5"><c.icon className="h-4 w-4 text-brand-600" />{tt(r.category === "data_drift" ? "Data Drift" : r.category === "data_quality" ? "Data Quality" : r.category)}</span>; } },
        { key: "severity", header: "Severity", render: (r: any) => <Badge tone={SEV_TONE[r.severity]} className="min-w-[70px] justify-center">{tt(r.severity)}</Badge> },
        { key: "status", header: "Status", render: (r: any) => <StatusBadge status={r.status} /> },
        { key: "opened", header: "Opened", render: (r: any) => dateTime(r.created_at) },
        { key: "assignee", header: "Assignee", render: (r: any) => r.assignee ? <Avatar name={r.assignee.name} initials={r.assignee.initials} size={26} /> : <span className="text-ink-500">–</span> },
        { key: "sla", header: "SLA", render: (r: any) => r.sla_minutes_left == null ? "–" : <Badge tone={r.sla_minutes_left < 60 ? "red" : r.sla_minutes_left < 180 ? "orange" : "amber"}>{r.sla_minutes_left < 0 ? "Breached" : minutes(r.sla_minutes_left)}</Badge> },
        { key: "a", header: "Actions", render: () => <MoreHorizontal className="h-4 w-4 text-ink-500" /> },
      ]} />
  );

  return (
    <>
      <PageHeader crumbs={[{ label: "Monitoring", to: "/monitoring/models" }, { label: "Alerts & Incidents" }]} title="Alerts & Incidents"
        subtitle="Real-time alerts, incident management, and resolution for your ML systems."
        actions={<><PeriodSelect /><RefreshButton /><Button variant="primary" icon={Plus} onClick={() => setCreate(true)}>Create Incident</Button></>} />
      <KpiRow cols={8}>
        <KpiCard icon={Bell} label="Total Alerts" value={num(k.alerts)} delta={k.alerts_change} invert />
        <KpiCard icon={AlertTriangle} label="Critical" value={num(k.critical)} tone="red" highlight="red" />
        <KpiCard icon={AlertCircle} label="High" value={num(k.high)} tone="red" highlight="red" />
        <KpiCard icon={AlertTriangle} label="Medium" value={num(k.medium)} tone="amber" highlight="amber" />
        <KpiCard icon={Info} label="Low" value={num(k.low)} />
        <KpiCard icon={FileClock} label="Open Incidents" value={num(k.open_incidents)} tone="purple" />
        <KpiCard icon={CheckCircle2} label={`Resolved (${days}d)`} value={num(k.resolved)} delta={k.resolved_change} tone="green" />
        <KpiCard icon={Clock} label="MTTR (Avg)" value={k.mttr_min == null ? "–" : minutes(k.mttr_min)} delta={k.mttr_change} invert />
      </KpiRow>
      <Tabs active={tab} onChange={setTab} tabs={[
        { key: "overview", label: "Overview", icon: Gauge }, { key: "active", label: "Active Incidents", icon: FileClock }, { key: "alerts", label: "Alerts", icon: Bell },
        { key: "history", label: "Incident History", icon: Clock }, { key: "rules", label: "Alert Rules", icon: Settings2 },
        { key: "sla", label: "SLA & Metrics", icon: BarChart3 }, { key: "integrations", label: "Integrations", icon: Link2 }, { key: "config", label: "Configuration", icon: Settings2 }]} />
      <div className="grid gap-4 xl:grid-cols-[1fr_340px]">
        <div className="min-w-0 space-y-4">
          {(tab === "overview") && (
            <div className="grid gap-4 md:grid-cols-2 2xl:grid-cols-[minmax(0,1.3fr)_minmax(0,1.15fr)_minmax(0,0.85fr)]">
              <Card className="md:col-span-2 2xl:col-span-1" title="Alerts Trend" action={<InlineLegend items={[{ label: "Critical", color: C.red }, { label: "High", color: C.orange }, { label: "Medium", color: "#facc15" }, { label: "Low", color: C.blue }]} />}>
                <AreaLines labels={d.trend.days.map(dayLabel)} height={170} series={[{ key: "low", label: "Low", color: C.blue }, { key: "medium", label: "Medium", color: "#facc15" },
                  { key: "high", label: "High", color: C.orange }, { key: "critical", label: "Critical", color: C.red }]} data={d.trend} />
              </Card>
              <Card title="Alerts by Category">
                <div className="flex flex-wrap items-center gap-4">
                  <Donut size={130} thickness={18} data={Object.entries(d.by_category).map(([c, v]) => ({ name: c, value: v as number, color: (CAT[c] || CAT.other).color }))}
                    center={<div><div className="text-[22px] font-bold leading-none">{catTotal}</div><div className="text-[12px] text-ink-700">Alerts</div></div>} />
                  <Legend className="min-w-[150px] flex-1" items={Object.entries(d.by_category).sort((a: any, b: any) => b[1] - a[1]).map(([c, v]: any) => ({ label: (CAT[c] || CAT.other).label, color: (CAT[c] || CAT.other).color, value: `${Math.round((v / (catTotal || 1)) * 100)}% (${v})` }))} />
                </div>
              </Card>
              <Card title="Incident Status">
                <div className="flex flex-wrap items-center gap-4">
                  <Donut size={110} thickness={12} data={[{ name: "open", value: d.status.open, color: C.red }, { name: "ip", value: d.status.in_progress, color: C.blue }]}
                    center={<div><div className="text-[22px] font-bold leading-none">{d.status.total_open}</div><div className="text-[11.5px] text-ink-700">Incidents</div></div>} />
                  <Legend className="min-w-[150px] flex-1" items={[{ label: "Open", color: C.red, value: d.status.open }, { label: "In Progress", color: C.blue, value: d.status.in_progress }, { label: `Resolved (${days}d)`, color: C.green, value: d.status.resolved }]} />
                </div>
              </Card>
            </div>
          )}
          {(tab === "overview" || tab === "active") && (
            <Card title={`Active Incidents (${d.incidents.length})`} action={<div className="flex flex-wrap items-center gap-2">
              <label className="relative"><Search className="absolute left-2.5 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-500" />
                <input value={filters.q} onChange={(e) => setF("q", e.target.value)} placeholder="Search incidents..." className="h-9 w-48 rounded-lg border border-line pl-8 pr-2 text-[13px] outline-none" /></label>
              <Select label="Severity:" value={filters.severity} onChange={(v) => setF("severity", v)} options={[{ value: "", label: "All" }, ...["critical", "high", "medium", "low"].map((x) => ({ value: x, label: tt(x) }))]} />
              <Select label="Status:" value={filters.status} onChange={(v) => setF("status", v)} options={[{ value: "", label: "All" }, { value: "open", label: "Open" }, { value: "in_progress", label: "In Progress" }]} />
              <Select label="Category:" value={filters.category} onChange={(v) => setF("category", v)} options={[{ value: "", label: "All" }, ...Object.entries(CAT).map(([kk, c]) => ({ value: kk, label: c.label }))]} />
            </div>}>{incidentTable}</Card>
          )}
          {(tab === "overview" || tab === "alerts") && (
            <div className="grid gap-4 lg:grid-cols-[1fr_1.15fr]">
              <Card title="Recent Alerts" subtitle="(Last 24 Hours)">
                <ul className="space-y-2.5 text-[13px]">
                  {d.recent_alerts.map((a: any) => (
                    <li key={a.id} className="flex items-center gap-2.5">
                      {a.severity === "critical" || a.severity === "high" ? <AlertTriangle className="h-4 w-4 shrink-0 text-red-500" /> : a.severity === "medium" ? <AlertTriangle className="h-4 w-4 shrink-0 text-amber-500" /> : <Info className="h-4 w-4 shrink-0 text-blue-500" />}
                      <span className="min-w-0 flex-1 truncate">{a.title}</span><span className="shrink-0 text-ink-500">{ago(a.at)}</span>
                    </li>
                  ))}
                  {d.recent_alerts.length === 0 && <li className="text-ink-500">No alerts in the last 24 hours.</li>}
                </ul>
              </Card>
              <Card title={`Incident Metrics (Last ${days} Days)`}>
                <div className="grid grid-cols-4 gap-2 text-center">
                  {[[Timer, "MTTA", minutes(d.metrics.mtta_min), d.metrics.mtta_change, true, "%"], [Timer, "MTTR", minutes(d.metrics.mttr_min), d.metrics.mttr_change, true, "%"],
                    [CheckCircle2, "Resolution Rate", d.metrics.resolution_rate == null ? "–" : `${d.metrics.resolution_rate}%`, d.metrics.resolution_rate != null && d.metrics.resolution_rate_prev != null ? d.metrics.resolution_rate - d.metrics.resolution_rate_prev : null, false, " pp"],
                    [Target, "SLA Compliance", d.metrics.sla_compliance == null ? "–" : `${d.metrics.sla_compliance}%`, d.metrics.sla_compliance != null && d.metrics.sla_compliance_prev != null ? d.metrics.sla_compliance - d.metrics.sla_compliance_prev : null, false, " pp"]].map(([I, l, v, ch, inv, suf]: any) => (
                    <div key={l} className="border-r border-line last:border-0"><I className="mx-auto mb-1 h-6 w-6 text-brand-600" /><div className="text-[13px] text-ink-700">{l}</div>
                      <div className="text-[20px] font-bold">{v}</div><Delta value={ch} invert={inv} suffix={suf} /></div>
                  ))}
                </div>
              </Card>
            </div>
          )}
          {["history", "rules", "sla", "integrations", "config"].includes(tab) && <Card title={tt(tab)}><p className="max-w-3xl text-[14px] leading-relaxed text-ink-700">{{
            history: `Resolved incidents in the last ${days} days: ${d.status.resolved}. Every change to an incident (assignment, status, comments, remediation) is kept in its timeline and in the audit log.`,
            rules: "Alerts come from drift reports (high PSI), monitoring checks, the console and any external system posting to POST /api/workspaces/{ws}/alerts; critical and high alerts open an incident automatically.",
            sla: "SLA targets by severity: critical 3 h, high 6 h, medium 24 h, low 72 h (or a custom sla_minutes per incident). MTTA counts from creation to first acknowledgement, MTTR to resolution.",
            integrations: "PagerDuty and Opsgenie alerting through mlpilot.monitoring.ops (keys as secret references); Prometheus alert rules ship in deploy/monitoring.",
            config: "Root cause analysis ranks evidence from the drift reports, monitoring results and recent releases of the incident's model; remediation queues a retraining job for drift.",
          }[tab]}</p></Card>}
        </div>
        <IncidentDetail s={s} members={members.data || []} onAssign={(id: number, uid: string) => patch.mutate({ id, body: { assignee_id: uid } })}
          onStatus={(id: number, st: string) => patch.mutate({ id, body: { status: st } }, { onSuccess: () => setToast(st === "resolved" ? "Incident resolved" : "Status updated") })}
          onAnalyze={(id: number) => analyze.mutate(id)} onRemediate={(id: number) => remediate.mutate(id, { onSuccess: (r: any) => setToast(r.action) })}
          onComment={() => setComment(true)} busy={remediate.isPending || analyze.isPending} />
      </div>
      <CreateIncident open={create} onClose={() => setCreate(false)} onDone={(key) => { setCreate(false); setToast(`${key} created`); }} />
      <CommentModal open={comment} onClose={() => setComment(false)} onSave={(text) => s && patch.mutate({ id: s.id, body: { comment: text } }, { onSuccess: () => { setComment(false); setToast("Comment added"); } })} />
      <Toast message={toast} onClose={() => setToast(null)} />
    </>
  );
}

function IncidentDetail({ s, members, onAssign, onStatus, onAnalyze, onRemediate, onComment, busy }: any) {
  if (!s) return <Card title="Incident Details"><p className="text-[13px] text-ink-500">Select an incident.</p></Card>;
  const rc = s.root_cause || {};
  return (
    <Card title="Incident Details" action={<Badge tone="gray">{s.key}</Badge>} className="self-start">
      <div className="mb-3 flex items-start gap-2"><AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-red-500" /><h4 className="text-[15px] font-semibold leading-snug">{s.title}</h4></div>
      <div className="mb-3 flex flex-wrap items-center gap-x-4 gap-y-2 text-[13px]">
        <span className="flex items-center gap-1.5">Status: <StatusBadge status={s.status} /></span>
        <span className="flex items-center gap-1.5">Severity: <Badge tone={SEV_TONE[s.severity]}>{tt(s.severity)}</Badge></span>
      </div>
      <KV rows={[
        ["Model", s.model_name || "–", Box], ["Environment", s.environment ? <Badge tone="green">{tt(s.environment)}</Badge> : "–", Settings2],
        ["Impact", s.impact || "–", Info], ["Opened", `${dateTime(s.created_at)} (${ago(s.created_at)})`, Clock],
        ["Assignee", (
          <select aria-label="Assignee" value={s.assignee?.id || ""} onChange={(e) => onAssign(s.id, e.target.value)} className="max-w-[170px] rounded-md border border-line px-1.5 py-1 text-[13px]">
            <option value="">Unassigned</option>
            {members.map((m: any) => <option key={m.user_id || m.id} value={m.user_id || m.id}>{m.name || m.user}</option>)}
          </select>), Users],
        ["SLA", s.sla_minutes_left == null ? "–" : <Badge tone={s.sla_minutes_left < 60 ? "red" : "amber"}>{s.sla_minutes_left < 0 ? "Breached" : `Due in ${minutes(s.sla_minutes_left)}`}</Badge>, Timer],
      ]} />
      <div className="mt-4 border-t border-line pt-3">
        <div className="mb-1.5 flex items-center justify-between"><span className="flex items-center gap-1.5 text-[14px] font-semibold"><Sparkles className="h-4 w-4 text-violet-500" />Root Cause Analysis</span>
          {rc.confidence ? <Badge tone="purple">{Math.round(rc.confidence * 100)}% Confidence</Badge> : <button onClick={() => onAnalyze(s.id)} className="text-[12.5px] font-semibold text-brand-600">Analyze</button>}</div>
        <p className="text-[13px] leading-relaxed text-ink-700">{rc.summary || "Not analyzed yet: the analysis ranks evidence from drift reports, monitoring and recent releases."}</p>
      </div>
      <div className="mt-4 border-t border-line pt-3">
        <div className="mb-2 flex items-center gap-1.5 text-[14px] font-semibold"><Clock className="h-4 w-4" />Timeline</div>
        <ol className="space-y-2.5">
          {(s.timeline || []).slice(-6).map((t: any, i: number, arr: any[]) => (
            <li key={i} className="flex gap-2.5 text-[13px]">
              <span className={cx("mt-1 h-3 w-3 shrink-0 rounded-full border-2", i === 0 ? "border-green-500 bg-green-500" : i === arr.length - 1 ? "border-slate-300" : "border-brand-600")} />
              <span><span className="block font-medium">{t.event}</span>{t.comment && <span className="block text-ink-700">“{t.comment}”</span>}<span className="text-ink-500">{dateTime(t.at)}</span></span>
            </li>
          ))}
        </ol>
      </div>
      <div className="mt-4 grid grid-cols-3 gap-2">
        <Button variant="secondary" icon={Play} className="!px-2 text-brand-600" loading={busy} onClick={() => onRemediate(s.id)}>Run Remediation</Button>
        <Button icon={MessageSquare} className="!px-2" onClick={onComment}>Comment</Button>
        <Button icon={CheckCircle2} className="!px-2" onClick={() => onStatus(s.id, s.status === "resolved" ? "open" : "resolved")}>{s.status === "resolved" ? "Reopen" : "Resolve"}</Button>
      </div>
    </Card>
  );
}

function CreateIncident({ open, onClose, onDone }: { open: boolean; onClose: () => void; onDone: (key: string) => void }) {
  const { workspace } = useWorkspace();
  const [f, setF] = useState({ title: "", category: "model", severity: "high", model_name: "", environment: "production", impact: "" });
  const set = (k: string, v: string) => setF((o) => ({ ...o, [k]: v }));
  const m = useAction(() => api("POST", wsPath(workspace, "/incidents"), { ...f, model_name: f.model_name || null, impact: f.impact || null }));
  return (
    <Modal open={open} onClose={onClose} title="Create incident" footer={<><Button onClick={onClose}>Cancel</Button>
      <Button variant="primary" disabled={f.title.length < 3} loading={m.isPending} onClick={() => m.mutate(undefined, { onSuccess: (r: any) => onDone(r.key) })}>Create</Button></>}>
      <div className="grid grid-cols-2 gap-3">
        <div className="col-span-2"><Field label="Title" required><input className={inputCls} value={f.title} onChange={(e) => set("title", e.target.value)} /></Field></div>
        <Field label="Category"><select className={inputCls} value={f.category} onChange={(e) => set("category", e.target.value)}>{Object.entries(CAT).map(([k, c]) => <option key={k} value={k}>{c.label}</option>)}</select></Field>
        <Field label="Severity"><select className={inputCls} value={f.severity} onChange={(e) => set("severity", e.target.value)}>{["critical", "high", "medium", "low"].map((x) => <option key={x}>{x}</option>)}</select></Field>
        <Field label="Model (optional)"><input className={inputCls} value={f.model_name} onChange={(e) => set("model_name", e.target.value)} /></Field>
        <Field label="Environment"><select className={inputCls} value={f.environment} onChange={(e) => set("environment", e.target.value)}>{["production", "staging", "dev"].map((x) => <option key={x}>{x}</option>)}</select></Field>
        <div className="col-span-2"><Field label="Impact"><input className={inputCls} value={f.impact} onChange={(e) => set("impact", e.target.value)} placeholder="Degraded predictions (~6% users)" /></Field></div>
      </div>
      {m.error && <p className="mt-3 text-[13px] text-red-600">{m.error.message}</p>}
    </Modal>
  );
}

function CommentModal({ open, onClose, onSave }: { open: boolean; onClose: () => void; onSave: (t: string) => void }) {
  const [t, setT] = useState("");
  return (
    <Modal open={open} onClose={onClose} title="Add comment" footer={<><Button onClick={onClose}>Cancel</Button><Button variant="primary" disabled={!t.trim()} onClick={() => { onSave(t); setT(""); }}>Add</Button></>}>
      <textarea className={cx(inputCls, "h-28")} value={t} onChange={(e) => setT(e.target.value)} />
    </Modal>
  );
}
