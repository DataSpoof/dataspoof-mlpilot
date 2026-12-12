import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { AlertTriangle, CalendarClock, CalendarDays, CheckCircle2, ChevronLeft, ChevronRight, Clock, Edit3, Gauge, GitBranch, Layers,
  ListChecks, PauseCircle, PlayCircle, Plus, RotateCcw, Timer, TrendingUp, User as UserIcon, XCircle } from "lucide-react";
import { useConsole, useAction, api, wsPath } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { compact, dateTime, dayLabel, duration, num, title as tt } from "../lib/format";
import { StackedBars } from "../components/charts";
import { Badge, Button, C, Card, DataTable, Donut, Empty, ErrorBox, InlineLegend, KV, KpiCard, KpiRow, Legend, Loading, PageHeader,
  StatusBadge, Tabs, cx } from "../components/ui";
import { Field, inputCls, Modal, PeriodSelect, RefreshButton, RowMenu, SearchInput, Toast } from "../components/controls";
import { KIND_LABEL, KIND_TONE } from "./Compute";
import { NewJob } from "./BatchJobs";

const OVERVIEW: Record<string, [string, string]> = { active: ["Active", C.green], paused: ["Paused", C.blue], one_time: ["One-time", C.amber],
  disabled: ["Disabled", C.purple], draft: ["Draft", C.gray], done: ["Done", C.slate] };
const SCHED_STATUS: Record<string, any> = { active: "active", paused: "paused", disabled: "stopped", draft: "draft", done: "completed" };

function until(iso: string | null | undefined): string {
  if (!iso) return "–";
  const s = (new Date(iso).getTime() - Date.now()) / 1000;
  if (s <= 0) return "due now";
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  return h >= 48 ? `in ${Math.floor(h / 24)}d` : `in ${h ? `${h}h ` : ""}${m}m`;
}

function whenLabel(iso: string | null | undefined): string {
  if (!iso) return "–";
  const d = new Date(iso);
  const today = new Date();
  const tomorrow = new Date(); tomorrow.setDate(today.getDate() + 1);
  const t = d.toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit" });
  if (d.toDateString() === today.toDateString()) return `Today, ${t}`;
  if (d.toDateString() === tomorrow.toDateString()) return `Tomorrow, ${t}`;
  return `${d.toLocaleDateString("en-US", { month: "short", day: "numeric" })}, ${t}`;
}

export default function Scheduling() {
  const { days, workspace } = useWorkspace();
  const nav = useNavigate();
  const [selected, setSelected] = useState<string | null>(null);
  const [month, setMonth] = useState<string | null>(null);
  const [f, setF] = useState({ q: "", kind: "", status: "", cluster: "" });
  const [create, setCreate] = useState(false);
  const [batch, setBatch] = useState(false);
  const [edit, setEdit] = useState<any>(null);
  const [toast, setToast] = useState<string | null>(null);
  const query = useConsole<any>("scheduling", { days, selected, month }, { placeholderData: (p: any) => p } as any);
  const act = useAction((v: { id: string; action: string }) => api("POST", `/api/schedules/${v.id}/action`, { action: v.action }));
  const tick = useAction(() => api("POST", wsPath(workspace, "/schedules/tick")));
  if (query.isLoading) return <Loading />;
  if (query.error) return <ErrorBox error={query.error} />;
  const d = query.data;
  const k = d.kpis;
  const s = d.selected;
  const run = (id: string, action: string, name: string) => act.mutate({ id, action }, {
    onSuccess: (r: any) => setToast(action === "run_now" ? `${name}: ${r.runs_in_hub ? "running in the Hub" : "run queued for its cluster's worker"}` : `${name} ${action}d`),
    onError: (e) => setToast(e.message) });
  const rows = d.schedules.filter((r: any) => (!f.q || r.name.toLowerCase().includes(f.q.toLowerCase()) || r.target.toLowerCase().includes(f.q.toLowerCase()))
    && (!f.kind || r.kind === f.kind) && (!f.status || r.status === f.status) && (!f.cluster || r.cluster_id === f.cluster));
  const ovTotal = d.overview.reduce((a: number, o: any) => a + o.count, 0) - (d.overview.find((o: any) => o.key === "one_time")?.count || 0);
  const sel = "h-9 rounded-lg border border-line bg-white px-2 text-[13px]";
  const h = d.health;

  return (
    <>
      <PageHeader crumbs={[{ label: "Compute", to: "/compute" }, { label: "Scheduling" }]} title="Scheduling"
        subtitle="Create, manage, and automate recurring or time-based jobs for training, batch processing, ETL, inference, and data pipelines."
        actions={<><PeriodSelect /><RefreshButton /><Button variant="primary" icon={Plus} onClick={() => setCreate(true)}>Create Schedule</Button></>} />
      <KpiRow cols={8}>
        <KpiCard icon={CalendarDays} label="Total Schedules" value={num(k.total)} delta={k.total_change} />
        <KpiCard icon={PlayCircle} label="Active" value={num(k.active)} tone="green" />
        <KpiCard icon={PauseCircle} label="Paused" value={num(k.paused)} tone="amber" />
        <KpiCard icon={CalendarClock} label="Upcoming (24h)" value={num(k.upcoming_24h)} tone="purple" />
        <KpiCard icon={CheckCircle2} label={`Completed (${days}d)`} value={num(k.completed)} delta={k.completed_change} tone="purple" />
        <KpiCard icon={XCircle} label={`Failed (${days}d)`} value={num(k.failed)} tone="red" />
        <KpiCard icon={CalendarDays} label="Next Run" value={<span className="text-[16px]">{k.next_run ? whenLabel(k.next_run.at) : "–"}</span>} />
        <KpiCard icon={Timer} label="Avg. Duration" value={duration(k.avg_duration_s)} delta={k.avg_duration_change} invert />
      </KpiRow>
      <Tabs active="scheduling" onChange={(t) => nav(t === "overview" ? "/compute" : t === "jobs" ? "/compute/jobs" : "/compute/scheduling")} tabs={[
        { key: "overview", label: "Overview", icon: Gauge }, { key: "jobs", label: "Jobs", icon: ListChecks }, { key: "scheduling", label: "Scheduling", icon: CalendarClock }]} />

      <div className="mb-4 grid gap-4 xl:grid-cols-[1fr_1.35fr_1.35fr]">
        <Card title="Schedule Overview">
          <div className="flex flex-wrap items-center gap-4">
            <Donut size={132} thickness={18} data={d.overview.filter((o: any) => o.key !== "one_time").map((o: any) => ({ name: o.key, value: o.count, color: OVERVIEW[o.key][1] }))}
              center={<div><div className="text-[24px] font-bold leading-none">{num(ovTotal)}</div><div className="text-[12px] text-ink-700">Schedules</div></div>} />
            <Legend className="min-w-[160px] flex-1" items={d.overview.filter((o: any) => o.count || ["active", "paused"].includes(o.key)).map((o: any) => ({ label: OVERVIEW[o.key][0],
              color: OVERVIEW[o.key][1], value: `${o.count}${ovTotal ? ` (${((o.count / ovTotal) * 100).toFixed(1)}%)` : ""}` }))} />
          </div>
          <p className="mt-2 text-[11.5px] text-ink-500">One-time schedules are also counted under their status.</p>
        </Card>
        <Card title="Next Scheduled Runs">
          {d.next_runs.length ? <ul className="divide-y divide-line">{d.next_runs.map((r: any, i: number) => (
            <li key={i} className="grid grid-cols-[auto_minmax(0,1fr)_auto_auto] items-center gap-3 py-2 text-[13px]">
              <PlayCircle className="h-5 w-5 text-green-500" /><button className="truncate text-left font-medium hover:underline" onClick={() => setSelected(r.id)}>{r.name}</button>
              <span className="hidden sm:inline"><Badge tone={KIND_TONE[r.kind]}>{KIND_LABEL[r.kind] || tt(r.kind)}</Badge></span>
              <span className="text-right"><span className="block">{whenLabel(r.at)}</span><span className="text-[12px] text-ink-500">{until(r.at)}</span></span>
            </li>))}</ul> : <Empty>Nothing scheduled.</Empty>}
        </Card>
        <Card title="Runs Trend" subtitle={`(Last ${days} Days)`} action={<InlineLegend items={[{ label: "Successful", color: C.green }, { label: "Failed", color: C.red }, { label: "Running", color: C.amber }]} />}>
          <StackedBars height={180} barSize={20} labels={d.trend.days.map(dayLabel)} data={d.trend}
            series={[{ key: "successful", label: "Successful", color: C.green }, { key: "failed", label: "Failed", color: C.red }, { key: "running", label: "Running", color: C.amber }]} />
        </Card>
      </div>

      <div className="mb-4 grid gap-4 xl:grid-cols-[minmax(0,1fr)_380px]">
        <Card title={`Schedules (${d.schedules.length})`} className="min-w-0">
          <div className="mb-3 flex flex-wrap items-center gap-2">
            <SearchInput value={f.q} onChange={(v) => setF((o) => ({ ...o, q: v }))} placeholder="Search schedules…" />
            <select aria-label="Type" className={sel} value={f.kind} onChange={(e) => setF((o) => ({ ...o, kind: e.target.value }))}><option value="">Type: All</option>
              {["etl", "training", "inference", "batch"].map((x) => <option key={x} value={x}>{KIND_LABEL[x]}</option>)}</select>
            <select aria-label="Status" className={sel} value={f.status} onChange={(e) => setF((o) => ({ ...o, status: e.target.value }))}><option value="">Status: All</option>
              {["active", "paused", "disabled", "draft", "done"].map((x) => <option key={x} value={x}>{tt(x)}</option>)}</select>
            <select aria-label="Cluster" className={sel} value={f.cluster} onChange={(e) => setF((o) => ({ ...o, cluster: e.target.value }))}><option value="">Cluster: All</option>
              {d.clusters.map((c: any) => <option key={c.id} value={c.id}>{c.name}</option>)}</select>
          </div>
          <DataTable checkbox rows={rows} rowKey={(r: any) => r.id} selected={s?.id} onRowClick={(r: any) => setSelected(r.id)} empty="No schedules match." columns={[
            { key: "n", header: "Schedule Name", render: (r: any) => <span className="font-medium">{r.name}</span> },
            { key: "k", header: "Type", render: (r: any) => <Badge tone={KIND_TONE[r.kind]}>{KIND_LABEL[r.kind] || tt(r.kind)}</Badge> },
            { key: "c", header: "Cron / Schedule", render: (r: any) => r.cron ? <span><span className="font-mono text-[12px]">{r.cron}</span> <span className="text-ink-500">({r.cron_text})</span></span>
              : <span className="text-ink-700">One-time · {dateTime(r.run_at)}</span> },
            { key: "t", header: "Target Job / Template", render: (r: any) => r.target },
            { key: "cl", header: "Cluster", render: (r: any) => r.cluster ? <span className="flex items-center gap-1.5"><Layers className="h-3.5 w-3.5 text-brand-600" />{r.cluster}</span>
              : <span className="text-ink-500">{r.runs_in_hub ? "Hub" : "–"}</span> },
            { key: "s", header: "Status", render: (r: any) => <StatusBadge status={SCHED_STATUS[r.status] || r.status} label={tt(r.status)} /> },
            { key: "nx", header: "Next Run", render: (r: any) => (r.next_run ? whenLabel(r.next_run) : "–") },
            { key: "a", header: "Actions", align: "center", render: (r: any) => <RowMenu items={[
              { label: "Run now", onClick: () => run(r.id, "run_now", r.name), disabled: r.status === "done" },
              r.status === "paused" ? { label: "Resume", onClick: () => run(r.id, "resume", r.name) } : { label: "Pause", onClick: () => run(r.id, "pause", r.name), disabled: r.status !== "active" },
              r.status === "disabled" || r.status === "draft" ? { label: "Enable", onClick: () => run(r.id, "enable", r.name) } : { label: "Disable", danger: true, onClick: () => run(r.id, "disable", r.name), disabled: r.status === "done" },
              { label: "Edit…", onClick: () => setEdit(r) }]} /> }]} />
        </Card>
        <Card title="Schedule Details" className="min-w-0">
          {s ? <>
            <div className="flex items-center justify-between gap-2"><span className="flex min-w-0 items-center gap-2"><CalendarDays className="h-5 w-5 shrink-0 text-brand-600" />
              <span className="truncate text-[17px] font-bold">{s.name}</span></span><StatusBadge status={SCHED_STATUS[s.status] || s.status} label={tt(s.status)} /></div>
            <div className="mt-3 flex flex-wrap gap-2">
              <Button className="!py-1.5" icon={PlayCircle} disabled={s.status === "done"} loading={act.isPending} onClick={() => run(s.id, "run_now", s.name)}>Run Now</Button>
              {s.status === "paused" ? <Button className="!py-1.5" icon={RotateCcw} onClick={() => run(s.id, "resume", s.name)}>Resume</Button>
                : <Button className="!py-1.5" icon={PauseCircle} disabled={s.status !== "active"} onClick={() => run(s.id, "pause", s.name)}>Pause</Button>}
              <Button className="!py-1.5" icon={Edit3} onClick={() => setEdit(s)}>Edit</Button>
            </div>
            <div className="mt-4"><KV rows={[
              ["Type", KIND_LABEL[s.kind] || tt(s.kind), Layers],
              ["Cron Expression", s.cron ? <span><span className="font-mono">{s.cron}</span> <span className="text-ink-500">({s.cron_text}, UTC)</span></span> : `One-time · ${dateTime(s.run_at)}`, Clock],
              ["Target Job", s.target, ListChecks], ["Runs on", s.runs_in_hub ? "the Hub (batch scoring)" : s.cluster || "–", Layers],
              ["Timeout", `${s.timeout_minutes >= 60 ? `${Math.round(s.timeout_minutes / 6) / 10}h` : `${s.timeout_minutes}m`}`, Timer],
              ["Retry Policy", `${s.retries} retries (${s.retry_backoff_minutes} min backoff)`, RotateCcw],
              ["Depends On", s.depends_on.length ? s.depends_on.join(", ") : "–", GitBranch], ["Created By", s.created_by?.name || "–", UserIcon],
              ["Last Run", s.last_run ? <span>{dateTime(s.last_run.at)} (<span className={s.last_run.status === "completed" ? "text-green-600" : s.last_run.status === "failed" ? "text-red-600" : ""}>
                {tt(s.last_run.status)}</span>{s.last_run.duration_s ? `, ${duration(s.last_run.duration_s)}` : ""})</span> : "Never", CalendarClock],
              ["Next Run", s.next_run ? `${whenLabel(s.next_run)} (${until(s.next_run)})` : "–", CalendarDays]]} /></div>
          </> : <Empty>No schedules yet.</Empty>}
        </Card>
      </div>

      <div className="grid gap-4 xl:grid-cols-[1fr_1.25fr_0.9fr]">
        <Calendar cal={d.calendar} onMonth={setMonth} />
        <Card title="Job Runs" subtitle="(This Schedule)" action={<button className="text-[13px] font-semibold text-brand-600 hover:underline" onClick={() => nav("/compute/jobs")}>View All Runs →</button>}>
          {s?.runs.length ? <DataTable dense rows={s.runs} rowKey={(r: any) => r.id} onRowClick={(r: any) => nav(`/compute/jobs?job=${r.id}`)} columns={[
            { key: "id", header: "Run ID", render: (r: any) => <span className="font-mono text-[12px]">{r.label}</span> },
            { key: "s", header: "Status", render: (r: any) => <StatusBadge status={r.status} label={r.status === "completed" ? "Success" : undefined} /> },
            { key: "t", header: "Start Time", render: (r: any) => dateTime(r.started_at) },
            { key: "d", header: "Duration", render: (r: any) => duration(r.duration_s) },
            { key: "p", header: "Processed", align: "right", render: (r: any) => (r.records ? compact(r.records) : "–") }]} />
            : <Empty>{s ? "This schedule hasn't run yet." : "Select a schedule."}</Empty>}
        </Card>
        <Card title="Scheduling Health">
          <div className="flex items-center gap-2.5">{h.status === "healthy" ? <CheckCircle2 className="h-8 w-8 text-green-500" /> : <AlertTriangle className="h-8 w-8 text-amber-500" />}
            <span className="text-[20px] font-bold">{h.status === "healthy" ? "Healthy" : "Needs attention"}</span></div>
          <p className="mt-1 text-[13px] text-ink-700">{h.status === "healthy" ? `All scheduled jobs ran as expected in the last ${days} days.`
            : [h.failed ? `${h.failed} failed run${h.failed > 1 ? "s" : ""}` : null, h.missed ? `${h.missed} missed run${h.missed > 1 ? "s" : ""}` : null,
               h.sla_pct != null && h.sla_pct < 95 ? "SLA below 95%" : null].filter(Boolean).join(" · ") + ` in the last ${days} days.`}</p>
          <div className="mt-3 space-y-2.5">
            {([["SLA Compliance", h.sla_pct == null ? "–" : `${h.sla_pct}%`, Clock, "finished within the timeout"], ["On-time Runs", h.on_time_pct == null ? "–" : `${h.on_time_pct}%`, TrendingUp, "started within 5 min"],
              ["Missed Runs", num(h.missed), AlertTriangle, "fire times with no run"]] as const).map(([l, v, I, hint]) => (
              <div key={l} className="flex items-center gap-3"><I className={cx("h-5 w-5", l === "Missed Runs" && h.missed ? "text-amber-500" : "text-brand-600")} />
                <div className="min-w-0 flex-1"><div className="text-[13px] text-ink-700">{l}</div><div className="text-[11.5px] text-ink-500">{hint}</div></div><b className="text-[17px]">{v}</b></div>))}
          </div>
          {!h.ticker && <div className="mt-3 rounded-lg bg-amber-50 px-3 py-2 text-[12px] text-amber-800">
            The Hub's scheduler thread is off (<code>AC_HUB_SCHEDULER=1</code> turns it on). Due runs fire when something calls the tick.
            <button className="ml-1 font-semibold underline" onClick={() => tick.mutate(undefined, { onSuccess: (r: any) => setToast(`${r.fired.length} due run(s) fired`), onError: (e) => setToast(e.message) })}>Run due schedules now</button></div>}
        </Card>
      </div>

      <ScheduleForm open={create} onClose={() => setCreate(false)} clusters={d.clusters} schedules={d.schedules}
        onBatch={() => { setCreate(false); setBatch(true); }} onDone={(n) => { setCreate(false); setToast(`Schedule ${n} created`); }} />
      <EditSchedule sched={edit} onClose={() => setEdit(null)} onDone={(n) => { setEdit(null); setToast(`${n} updated`); }} />
      <NewJob mode={batch ? "schedule" : null} onClose={() => setBatch(false)} onDone={(_, name) => { setBatch(false); setToast(`Batch schedule ${name} created`); }} />
      <Toast message={toast} onClose={() => setToast(null)} />
    </>
  );
}

function Calendar({ cal, onMonth }: { cal: { month: string; days: Record<string, Record<string, number>> }; onMonth: (m: string) => void }) {
  const [y, m] = cal.month.split("-").map(Number);
  const first = new Date(Date.UTC(y, m - 1, 1));
  const daysIn = new Date(Date.UTC(y, m, 0)).getUTCDate();
  const lead = first.getUTCDay();
  const cells: { day: number; key?: string; muted?: boolean }[] = [];
  const prevDays = new Date(Date.UTC(y, m - 1, 0)).getUTCDate();
  for (let i = lead - 1; i >= 0; i--) cells.push({ day: prevDays - i, muted: true });
  for (let dd = 1; dd <= daysIn; dd++) cells.push({ day: dd, key: `${cal.month}-${String(dd).padStart(2, "0")}` });
  for (let i = 1; cells.length % 7; i++) cells.push({ day: i, muted: true });
  const shift = (n: number) => { const d = new Date(Date.UTC(y, m - 1 + n, 1)); onMonth(`${d.getUTCFullYear()}-${String(d.getUTCMonth() + 1).padStart(2, "0")}`); };
  const today = new Date().toISOString().slice(0, 10);
  const dot = { success: "bg-green-500", failed: "bg-red-500", running: "bg-amber-400", scheduled: "bg-blue-500" } as Record<string, string>;
  return (
    <Card title="Calendar View" action={<InlineLegend items={[{ label: "Success", color: C.green }, { label: "Failed", color: C.red }, { label: "Scheduled", color: C.blue }]} />}>
      <div className="mb-2 flex items-center justify-between">
        <button aria-label="Previous month" className="rounded-md p-1 hover:bg-slate-100" onClick={() => shift(-1)}><ChevronLeft className="h-4 w-4" /></button>
        <span className="text-[14px] font-semibold">{first.toLocaleDateString("en-US", { month: "long", year: "numeric", timeZone: "UTC" })}</span>
        <button aria-label="Next month" className="rounded-md p-1 hover:bg-slate-100" onClick={() => shift(1)}><ChevronRight className="h-4 w-4" /></button>
      </div>
      <div className="grid grid-cols-7 gap-y-1 text-center text-[12px]">
        {["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"].map((w) => <div key={w} className="pb-1 font-semibold text-ink-500">{w}</div>)}
        {cells.map((c, i) => {
          const info = c.key ? cal.days[c.key] : undefined;
          const title = info ? Object.entries(info).map(([kk, v]) => `${v} ${kk}`).join(", ") : undefined;
          return (
            <div key={i} title={title} className="flex flex-col items-center gap-0.5 py-0.5">
              <span className={cx("grid h-7 w-7 place-items-center rounded-full", c.muted && "text-ink-400", c.key === today && "bg-brand-600 font-semibold text-white")}>{c.day}</span>
              <span className="flex h-1.5 gap-0.5">{info && Object.keys(dot).filter((kk) => info[kk]).map((kk) => <span key={kk} className={cx("h-1.5 w-1.5 rounded-full", dot[kk])} />)}</span>
            </div>
          );
        })}
      </div>
    </Card>
  );
}

function ScheduleForm({ open, onClose, onDone, onBatch, clusters, schedules }: {
  open: boolean; onClose: () => void; onDone: (n: string) => void; onBatch: () => void; clusters: any[]; schedules: any[];
}) {
  const { workspace } = useWorkspace();
  const [f, setF] = useState({ name: "", kind: "etl", mode: "cron", cron: "0 23 * * *", run_at: "", target: "", cluster_id: "", timeout_minutes: 120, retries: 3,
    retry_backoff_minutes: 10, depends_on: [] as string[], status: "active" });
  const set = (k: string, v: any) => setF((o) => ({ ...o, [k]: v }));
  const m = useAction(() => api("POST", wsPath(workspace, "/schedules"), { name: f.name, kind: f.kind, cron: f.mode === "cron" ? f.cron : null,
    run_at: f.mode === "once" && f.run_at ? new Date(f.run_at).toISOString() : null, target: f.target, cluster_id: f.cluster_id || null,
    timeout_minutes: f.timeout_minutes, retries: f.retries, retry_backoff_minutes: f.retry_backoff_minutes, depends_on: f.depends_on, status: f.status }));
  return (
    <Modal open={open} onClose={onClose} title="Create schedule" width={640}
      footer={<><Button onClick={onClose}>Cancel</Button><Button variant="primary" loading={m.isPending} disabled={!f.name || !f.target || (f.mode === "once" && !f.run_at)}
        onClick={() => m.mutate(undefined, { onSuccess: () => onDone(f.name) })}>Create</Button></>}>
      <div className="mb-3 rounded-lg bg-brand-50 px-3 py-2 text-[13px] text-ink-700">Want the Hub to run it? <button className="font-semibold text-brand-700 underline" onClick={onBatch}>
        Schedule a batch scoring job</button> (model + dataset). Other schedules dispatch a queued job for the cluster's worker.</div>
      <div className="grid grid-cols-2 gap-3">
        <Field label="Name" required><input className={inputCls} value={f.name} onChange={(e) => set("name", e.target.value)} placeholder="daily-data-refresh" /></Field>
        <Field label="Type"><select className={inputCls} value={f.kind} onChange={(e) => set("kind", e.target.value)}>{["etl", "training", "inference", "batch"].map((x) => <option key={x} value={x}>{KIND_LABEL[x]}</option>)}</select></Field>
        <Field label="When"><select className={inputCls} value={f.mode} onChange={(e) => set("mode", e.target.value)}><option value="cron">Recurring (cron)</option><option value="once">One-time</option></select></Field>
        {f.mode === "cron" ? <Field label="Cron expression (UTC)" hint="minute hour day month weekday, e.g. 0 */6 * * *"><input className={inputCls} value={f.cron} onChange={(e) => set("cron", e.target.value)} /></Field>
          : <Field label="Run at" required><input type="datetime-local" className={inputCls} value={f.run_at} onChange={(e) => set("run_at", e.target.value)} /></Field>}
        <Field label="Target job / template" required><input className={inputCls} value={f.target} onChange={(e) => set("target", e.target.value)} placeholder="etl-data-prep" /></Field>
        <Field label="Cluster"><select className={inputCls} value={f.cluster_id} onChange={(e) => set("cluster_id", e.target.value)}><option value="">None</option>
          {clusters.map((c: any) => <option key={c.id} value={c.id}>{c.name}</option>)}</select></Field>
        <Field label="Timeout (minutes)"><input type="number" min={1} className={inputCls} value={f.timeout_minutes} onChange={(e) => set("timeout_minutes", +e.target.value)} /></Field>
        <Field label="Retries"><input type="number" min={0} max={10} className={inputCls} value={f.retries} onChange={(e) => set("retries", +e.target.value)} /></Field>
        <Field label="Retry backoff (minutes)"><input type="number" min={0} className={inputCls} value={f.retry_backoff_minutes} onChange={(e) => set("retry_backoff_minutes", +e.target.value)} /></Field>
        <Field label="Status"><select className={inputCls} value={f.status} onChange={(e) => set("status", e.target.value)}><option value="active">Active</option><option value="draft">Draft</option><option value="paused">Paused</option></select></Field>
        <Field label="Depends on" hint="Runs only after these schedules' latest runs succeeded">
          <select multiple className={cx(inputCls, "h-20")} value={f.depends_on} onChange={(e) => set("depends_on", Array.from(e.target.selectedOptions).map((o) => o.value))}>
            {schedules.map((x: any) => <option key={x.id} value={x.name}>{x.name}</option>)}</select></Field>
      </div>
      {m.error && <p className="mt-3 text-[13px] text-red-600">{m.error.message}</p>}
    </Modal>
  );
}

function EditSchedule({ sched, onClose, onDone }: { sched: any; onClose: () => void; onDone: (n: string) => void }) {
  const [f, setF] = useState<any>({});
  const m = useAction((v: { id: string; body: any }) => api("PATCH", `/api/schedules/${v.id}`, v.body));
  if (!sched) return null;
  const val = (k: string) => (f[k] !== undefined ? f[k] : sched[k]);
  return (
    <Modal open title={`Edit ${sched.name}`} onClose={() => { setF({}); onClose(); }} width={520}
      footer={<><Button onClick={() => { setF({}); onClose(); }}>Cancel</Button><Button variant="primary" loading={m.isPending} disabled={!Object.keys(f).length}
        onClick={() => m.mutate({ id: sched.id, body: f }, { onSuccess: () => { setF({}); onDone(sched.name); } })}>Save</Button></>}>
      <div className="grid grid-cols-2 gap-3">
        {sched.cron && <Field label="Cron expression (UTC)"><input className={inputCls} value={val("cron") || ""} onChange={(e) => setF((o: any) => ({ ...o, cron: e.target.value }))} /></Field>}
        <Field label="Target job"><input className={inputCls} value={val("target") || ""} onChange={(e) => setF((o: any) => ({ ...o, target: e.target.value }))} /></Field>
        {sched.timeout_minutes !== undefined && <Field label="Timeout (minutes)"><input type="number" className={inputCls} value={val("timeout_minutes")} onChange={(e) => setF((o: any) => ({ ...o, timeout_minutes: +e.target.value }))} /></Field>}
        {sched.retries !== undefined && <Field label="Retries"><input type="number" className={inputCls} value={val("retries")} onChange={(e) => setF((o: any) => ({ ...o, retries: +e.target.value }))} /></Field>}
      </div>
      {m.error && <p className="mt-3 text-[13px] text-red-600">{m.error.message}</p>}
    </Modal>
  );
}
