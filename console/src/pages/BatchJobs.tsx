import { useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { BarChart3, CalendarClock, CheckCircle2, Clock, Code2, Copy, Cpu, Database, FileText, Filter, Hourglass, Layers, ListChecks,
  MoreHorizontal, Pause, Play, Plus, RefreshCw, RotateCcw, Search, Server, Settings2, Timer, Upload, Users, Wallet, XCircle,
  Zap } from "lucide-react";
import { useConsole, useAction, api, wsPath, useHub } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { compact, dateTime, dayLabel, duration, num, usd } from "../lib/format";
import { BarLine } from "../components/charts";
import { Button, C, Card, DataTable, Donut, ErrorBox, KpiCard, KpiRow, KV, Legend, Loading, PageHeader, Progress, Ring, StatusBadge,
  cx, Delta, InlineLegend } from "../components/ui";
import { Field, inputCls, Modal, Toast } from "../components/controls";

export default function BatchJobs() {
  const nav = useNavigate();   // in-app moves: a full page load would sign the tab in again and drop its state
  const { days } = useWorkspace();
  const [params] = useSearchParams();
  const [tab, setTab] = useState("all");
  const [selected, setSelected] = useState<string | null>(params.get("selected"));
  const [search, setSearch] = useState("");
  const [create, setCreate] = useState<null | "now" | "schedule">(null);
  const [toast, setToast] = useState<string | null>(null);
  const q = useConsole<any>("batch-jobs", { days, tab, selected, q: search }, { refetchInterval: 5000 });
  const act = useAction((v: { id: string; action: string }) => api("POST", `/api/compute/jobs/${v.id}/action`, { action: v.action }));
  if (q.isLoading) return <Loading />;
  if (q.error) return <ErrorBox error={q.error} />;
  const d = q.data;
  const k = d.kpis;
  const s = d.selected;
  const statusTotal = Object.values(d.by_status as Record<string, number>).reduce((a, b) => a + b, 0) || 1;
  const run = (action: string) => s && act.mutate({ id: s.id, action }, { onSuccess: (r: any) => { setToast(`${s.name}: ${action}`); if (r?.id) setSelected(r.id); }, onError: (e) => setToast(e.message) });

  return (
    <>
      <PageHeader crumbs={[{ label: "Deployments", to: "/deployments" }, { label: "Batch Jobs" }]} title="Batch Jobs" subtitle="Run large-scale, asynchronous inference jobs on your deployed models."
        actions={<><Button icon={CalendarClock} onClick={() => setCreate("schedule")}>Schedule Batch Job</Button><Button icon={Layers} onClick={() => setTab("scheduled")}>Job Templates</Button>
          <Button variant="primary" icon={Plus} onClick={() => setCreate("now")}>New Batch Job</Button></>} />
      <KpiRow cols={8}>
        <KpiCard icon={Users} label="Total Jobs" value={num(k.total)} delta={k.total_change} />
        <KpiCard icon={Play} label="Running" value={num(k.running)} />
        <KpiCard icon={Hourglass} label="Queued" value={num(k.queued)} tone="purple" />
        <KpiCard icon={CheckCircle2} label="Completed" value={num(k.completed)} delta={k.completed_change} tone="green" />
        <KpiCard icon={XCircle} label="Failed" value={num(k.failed)} tone="red" />
        <KpiCard icon={BarChart3} label="Total Records" value={compact(k.records)} />
        <KpiCard icon={Timer} label="Avg. Processing Speed" value={k.speed_per_min == null ? "–" : `${compact(k.speed_per_min)} rec/min`} />
        <KpiCard icon={Wallet} label="Total Compute Cost" value={usd(k.cost, 2)} delta={k.cost_change} invert />
      </KpiRow>
      <div className="grid gap-4 xl:grid-cols-[1fr_400px]">
        <div className="min-w-0 space-y-4">
          <Card bodyClass="pt-1">
            <div className="mb-2 flex flex-wrap items-center gap-2 border-b border-line">
              {[["all", "All Jobs"], ["mine", "My Jobs"], ["scheduled", "Scheduled"], ["failed", "Failed"]].map(([key, l]) => (
                <button key={key} onClick={() => setTab(key)} className={cx("-mb-px border-b-2 px-3 py-2.5 text-[14px] font-medium", tab === key ? "border-brand-600 text-brand-600" : "border-transparent text-ink-700")}>{l} ({d.counts[key]})</button>
              ))}
              <label className="relative ml-auto"><Search className="absolute left-2.5 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-500" />
                <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search jobs..." className="h-9 w-56 rounded-lg border border-line pl-8 pr-2 text-[13px] outline-none" /></label>
              <button aria-label="Filter" className="grid h-9 w-9 place-items-center rounded-lg border border-line"><Filter className="h-4 w-4" /></button>
            </div>
            <DataTable checkbox rows={d.jobs} rowKey={(r: any) => r.id} selected={s?.id} onRowClick={(r: any) => setSelected(r.id)} columns={[
              { key: "name", header: "Job Name", render: (r: any) => <span className="flex items-center gap-2.5"><Layers className="h-5 w-5 text-brand-600" /><span><span className="block font-semibold">{r.name}</span><span className="text-[12px] text-ink-500">{r.description || r.kind}</span></span></span> },
              { key: "model", header: "Model / Version", render: (r: any) => r.model || "–" },
              { key: "input", header: "Input", render: (r: any) => <span className="flex max-w-[150px] items-center gap-1.5 truncate"><Database className="h-3.5 w-3.5 shrink-0 text-orange-500" />{r.input || "–"}</span> },
              { key: "output", header: "Output", render: (r: any) => <span className="flex max-w-[150px] items-center gap-1.5 truncate"><FileText className="h-3.5 w-3.5 shrink-0 text-brand-600" />{r.output || "–"}</span> },
              { key: "records", header: "Records", align: "right" as const, render: (r: any) => num(r.records_total) },
              { key: "status", header: "Status", render: (r: any) => <StatusBadge status={r.status} dot /> },
              { key: "progress", header: "Progress", render: (r: any) => <div className="w-20"><div className="text-[11.5px] font-medium">{Math.round(r.progress * 100)}%</div><Progress value={r.progress * 100} tone={r.status === "failed" ? "red" : r.status === "completed" ? "green" : "blue"} /></div> },
              { key: "started", header: "Started", render: (r: any) => r.started_at ? dateTime(r.started_at) : "–" },
              { key: "duration", header: "Duration", render: (r: any) => duration(r.duration_s) },
              { key: "a", header: "Actions", render: () => <MoreHorizontal className="h-4 w-4 text-ink-500" /> }]} />
          </Card>
          <div className="grid gap-4 lg:grid-cols-[1.3fr_1fr]">
            <Card title={`Batch Job Analytics (Last ${days} Days)`} action={<InlineLegend items={[{ label: "Records Processed (M)", color: C.blue }, { label: "Job Count", color: C.violet }]} />}>
              <BarLine labels={d.analytics.days.map(dayLabel)} bars={d.analytics.records.map((v: number) => v / 1e6)} line={d.analytics.jobs} barLabel="Records (M)" lineLabel="Jobs" barFormat={(v) => `${Math.round(v)}`} />
            </Card>
            <Card title="Resource & Cost Usage">
              <div className="mb-3 grid grid-cols-3 gap-2 rounded-xl border border-line p-2.5 text-[12.5px]">
                <div><Cpu className="mb-1 h-5 w-5 text-brand-600" />Compute Time<div className="text-[15px] font-bold">{num(d.resources.core_hours)} core-hours</div></div>
                <div><Server className="mb-1 h-5 w-5 text-brand-600" />GPU Hours<div className="text-[15px] font-bold">{num(d.resources.gpu_hours)} hours</div></div>
                <div><Wallet className="mb-1 h-5 w-5 text-brand-600" />Total Cost<div className="flex items-center gap-1 text-[15px] font-bold">{usd(d.resources.cost, 2)}<Delta value={d.resources.cost_change} invert /></div></div>
              </div>
              <div className="text-[13.5px] font-semibold">By Status (Jobs)</div>
              <div className="mt-2 flex items-center gap-4">
                <Donut size={120} thickness={16} data={[["completed", C.green], ["running", C.blue], ["queued", C.sky], ["failed", C.red], ["cancelled", C.gray], ["paused", C.amber]].map(([st, c]) => ({ name: st, value: d.by_status[st] || 0, color: c }))}
                  center={<div><div className="text-[20px] font-bold leading-none">{statusTotal}</div><div className="text-[11.5px] text-ink-700">Jobs</div></div>} />
                <Legend className="flex-1" items={[["completed", "Completed", C.green], ["running", "Running", C.blue], ["queued", "Queued", C.sky], ["failed", "Failed", C.red]].map(([st, l, c]) => ({ label: l, color: c, value: `${d.by_status[st] || 0} (${(((d.by_status[st] || 0) / statusTotal) * 100).toFixed(1)}%)` }))} />
              </div>
            </Card>
          </div>
          <div className="grid gap-4 lg:grid-cols-[1.3fr_1fr]">
            <Card title={`Scheduled Batch Jobs`}>
              <DataTable dense rows={d.scheduled} rowKey={(r: any) => r.id} empty="No scheduled jobs." columns={[
                { key: "name", header: "Job Name", render: (r: any) => <span className="flex items-center gap-2"><CalendarClock className="h-4 w-4 text-brand-600" />{r.name}</span> },
                { key: "model", header: "Model" }, { key: "schedule", header: "Schedule", render: (r: any) => <span>{r.schedule}<span className="block text-[11.5px] text-ink-500">next {dateTime(r.next_run)}</span></span> },
                { key: "input", header: "Input" }, { key: "records", header: "Est. Records", render: (r: any) => `~ ${num(r.records)}` },
                { key: "go", header: "", render: (r: any) => <Button className="!py-1" icon={Play} onClick={() => act.mutate({ id: r.id, action: "run_now" }, { onSuccess: (x: any) => { setToast(`${r.name} started`); setSelected(x.id); } })}>Run now</Button> }]} />
            </Card>
            <Card title="Quick Actions">
              <div className="grid grid-cols-5 gap-2 text-center text-[12.5px]">
                {[[Upload, "Upload Data", () => nav("/data-lake")], [Layers, "Use Template", () => setTab("scheduled")], [Code2, "API / SDK", () => window.open("/docs", "_blank")],
                  [CalendarClock, "Schedule", () => setCreate("schedule")], [Settings2, "Settings", () => nav("/compute/clusters")]].map(([I, l, fn]: any) => (
                  <button key={l} onClick={fn} className="rounded-xl border border-line px-1 py-3 hover:border-brand-500"><I className="mx-auto mb-1 h-6 w-6 text-brand-600" />{l}</button>
                ))}
              </div>
            </Card>
          </div>
        </div>
        {s ? (
          <Card className="self-start" title={<span className="flex items-center gap-2.5"><Layers className="h-8 w-8 text-brand-600" /><span><span className="flex items-center gap-2 text-[17px]">{s.name}<StatusBadge status={s.status} dot /></span>
            <span className="block text-[12.5px] font-normal text-ink-700">{s.model} | Batch Inference</span></span></span>}>
            <div className="mb-2 text-[15px] font-semibold">Job Progress</div>
            <div className="flex items-center gap-4">
              <Ring value={s.progress * 100} color={s.status === "failed" ? C.red : C.blue} size={130} thickness={13}>
                <div><div className="text-[24px] font-bold leading-none">{Math.round(s.progress * 100)}%</div><div className="text-[12.5px] text-ink-700">{s.status === "running" ? "Running" : s.status}</div></div>
              </Ring>
              <KV rows={[["Processed", `${num(s.records_done)} / ${num(s.records_total)}`, Play], ["Elapsed Time", duration(s.duration_s), Clock],
                ["Estimated Time Left", s.eta_s ? duration(s.eta_s) : "–", Hourglass], ["Processing Speed", s.speed_per_min ? `${compact(s.speed_per_min)} rec/min` : "–", Zap]]} />
            </div>
            {s.error && <pre className="mt-3 max-h-32 overflow-auto whitespace-pre-wrap rounded-lg bg-red-50 p-2 text-[11.5px] text-red-700">{s.error}</pre>}
            <div className="mb-2 mt-5 text-[15px] font-semibold">Job Configuration</div>
            <KV rows={[["Compute", s.config?.cluster ? `${s.config.cluster} (${s.config.compute})` : s.config?.compute || "local", Cpu], ["Instance Type", s.config?.instance_type || "–", Server],
              ["Parallel Workers", num(s.config?.workers), Users], ["Batch Size", num(s.config?.batch_size), ListChecks], ["Retry Policy", s.config?.retries != null ? `${s.config.retries} retries` : "–", RefreshCw],
              ["Output Format", (s.config?.output_format || "parquet").replace(/^./, (c: string) => c.toUpperCase()), FileText],
              ["Output Location", s.output ? <span className="flex items-center gap-1 text-brand-600">{s.output}<Copy className="h-3.5 w-3.5 cursor-pointer" onClick={() => navigator.clipboard?.writeText(s.output)} /></span> : "–", Database]]} />
            <div className="mb-2 mt-5 text-[15px] font-semibold">Actions</div>
            <div className="grid grid-cols-4 gap-2">
              <Button className="!px-2" icon={s.status === "paused" ? Play : Pause} disabled={!["running", "paused"].includes(s.status)} onClick={() => run(s.status === "paused" ? "resume" : "pause")}>{s.status === "paused" ? "Resume" : "Pause"}</Button>
              <Button className="!px-2" variant="danger" icon={XCircle} disabled={!["running", "queued", "paused"].includes(s.status)} onClick={() => run("cancel")}>Cancel</Button>
              <Button className="!px-2" icon={RotateCcw} disabled={!["failed", "cancelled"].includes(s.status)} onClick={() => run("retry")}>Retry</Button>
              <Button className="!px-2" icon={Play} onClick={() => run("rerun")}>Rerun</Button>
            </div>
          </Card>
        ) : <Card title="Job details"><p className="text-[13px] text-ink-500">No batch jobs yet.</p></Card>}
      </div>
      <NewJob mode={create} onClose={() => setCreate(null)} onDone={(id, name) => { setCreate(null); setSelected(id); setToast(`${name} submitted`); }} />
      <Toast message={toast} onClose={() => setToast(null)} />
    </>
  );
}

export function NewJob({ mode, onClose, onDone }: { mode: null | "now" | "schedule"; onClose: () => void; onDone: (id: string, name: string) => void }) {
  const { workspace } = useWorkspace();
  const models = useConsole<any[]>("deploy/models", undefined, { enabled: !!mode });
  const ds = useHub<any[]>(mode ? "/api/workspaces/{ws}/datasets" : null);
  const clusters = useConsole<any>("compute", { days: 1 }, { enabled: !!mode });
  const [f, setF] = useState({ name: "", description: "", model: "", dataset_id: "", batch_size: 10000, workers: 4, retries: 3, cluster_id: "", schedule: "@daily", keep: "" });
  const set = (k: string, v: any) => setF((o) => ({ ...o, [k]: v }));
  const [mn, mv] = f.model.split("@");
  const m = useAction(() => api("POST", wsPath(workspace, "/batch-jobs"), { name: f.name, description: f.description || null, model_name: mn, version: Number(mv), dataset_id: f.dataset_id,
    batch_size: f.batch_size, workers: f.workers, retries: f.retries, cluster_id: f.cluster_id || null, keep: f.keep ? f.keep.split(",").map((x) => x.trim()) : [],
    schedule: mode === "schedule" ? f.schedule : null, run_now: mode === "now" }));
  return (
    <Modal open={!!mode} onClose={onClose} title={mode === "schedule" ? "Schedule batch job" : "New batch job"} width={640}
      footer={<><Button onClick={onClose}>Cancel</Button><Button variant="primary" loading={m.isPending} disabled={!f.name || !f.model || !f.dataset_id}
        onClick={() => m.mutate(undefined, { onSuccess: (r: any) => onDone(r.id, f.name) })}>{mode === "schedule" ? "Schedule" : "Run job"}</Button></>}>
      <div className="grid grid-cols-2 gap-3">
        <Field label="Job name" required><input className={inputCls} value={f.name} onChange={(e) => set("name", e.target.value)} placeholder="customer-churn-pred" /></Field>
        <Field label="Description"><input className={inputCls} value={f.description} onChange={(e) => set("description", e.target.value)} /></Field>
        <Field label="Model version" required><select className={inputCls} value={f.model} onChange={(e) => set("model", e.target.value)}><option value="">Select…</option>
          {(models.data || []).map((x: any) => <option key={x.model_name} value={`${x.model_name}@${x.version}`}>{x.model_name} v{x.version} ({x.stage})</option>)}</select></Field>
        <Field label="Input dataset" required><select className={inputCls} value={f.dataset_id} onChange={(e) => set("dataset_id", e.target.value)}><option value="">Select…</option>
          {(ds.data || []).map((x: any) => <option key={x.id} value={x.id}>{x.name} v{x.version} · {num(x.rows)} rows</option>)}</select></Field>
        <Field label="Batch size"><input type="number" className={inputCls} value={f.batch_size} onChange={(e) => set("batch_size", +e.target.value)} /></Field>
        <Field label="Parallel workers"><input type="number" className={inputCls} value={f.workers} onChange={(e) => set("workers", +e.target.value)} /></Field>
        <Field label="Retries per batch"><input type="number" className={inputCls} value={f.retries} onChange={(e) => set("retries", +e.target.value)} /></Field>
        <Field label="Cluster"><select className={inputCls} value={f.cluster_id} onChange={(e) => set("cluster_id", e.target.value)}><option value="">Hub (local)</option>
          {(clusters.data?.clusters || []).map((c: any) => <option key={c.id} value={c.id}>{c.name}</option>)}</select></Field>
        <Field label="Keep columns" hint="Copied from the input next to the predictions, e.g. customer_id"><input className={inputCls} value={f.keep} onChange={(e) => set("keep", e.target.value)} /></Field>
        {mode === "schedule" && <Field label="Schedule" hint="@hourly, @daily, @weekly, */15 or a cron expression"><input className={inputCls} value={f.schedule} onChange={(e) => set("schedule", e.target.value)} /></Field>}
      </div>
      {m.error && <p className="mt-3 text-[13px] text-red-600">{m.error.message}</p>}
    </Modal>
  );
}
