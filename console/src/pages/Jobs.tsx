import { useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { Brain, Boxes, CalendarClock, CheckCircle2, CircleDollarSign, Clock, Copy, Cpu, FileText, FolderOpen, Gauge, HardDrive, Layers,
  ListChecks, Microchip, PauseCircle, PlayCircle, Plus, RotateCcw, Square, Tag, Timer, User as UserIcon, Wallet, XCircle } from "lucide-react";
import { useConsole, useAction, useHub, api, wsPath } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { compact, dateTime, dayLabel, duration, gb, num, title as tt, usd } from "../lib/format";
import { AreaLines } from "../components/charts";
import { CartesianGrid, Legend as RLegend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Badge, Button, C, Card, DataTable, Donut, Empty, ErrorBox, InlineLegend, KV, KpiCard, KpiRow, Legend, Loading, PageHeader,
  Progress, Sparkline, StatusBadge, Tabs, cx } from "../components/ui";
import { Field, inputCls, Modal, Pager, PeriodSelect, RefreshButton, RowMenu, SearchInput, Toast } from "../components/controls";
import { KIND_COLOR, KIND_LABEL, KIND_TONE } from "./Compute";
import { NewJob } from "./BatchJobs";

const STATUS_COLOR: Record<string, string> = { completed: C.green, running: C.blue, queued: C.amber, failed: C.red, cancelled: C.gray, paused: C.purple };

/** A compact job table (used on the cluster page too). */
export function JobRows({ rows, onOpen }: { rows: any[]; onOpen?: (id: string) => void }) {
  return (
    <DataTable dense rows={rows} rowKey={(r: any) => r.id} onRowClick={onOpen ? (r: any) => onOpen(r.id) : undefined} empty="No jobs on this cluster yet." columns={[
      { key: "id", header: "Job ID", render: (r: any) => <span className="font-mono text-[12px]">{r.short_id}</span> },
      { key: "name", header: "Job Name", render: (r: any) => <span className="font-medium">{r.name}</span> },
      { key: "kind", header: "Type", render: (r: any) => <Badge tone={KIND_TONE[r.kind]}>{KIND_LABEL[r.kind] || tt(r.kind)}</Badge> },
      { key: "st", header: "Status", render: (r: any) => <StatusBadge status={r.status} /> },
      { key: "p", header: "Progress", render: (r: any) => <span>{Math.round((r.progress || 0) * 100)}%</span> },
      { key: "d", header: "Duration", render: (r: any) => duration(r.duration_s) },
      { key: "s", header: "Started At", render: (r: any) => dateTime(r.started_at || r.created_at) }]} />
  );
}

export default function Jobs() {
  const { days } = useWorkspace();
  const nav = useNavigate();
  const [params, setParams] = useSearchParams();
  const [f, setF] = useState({ q: "", kind: "", status: "", cluster: "", project: "" });
  const [page, setPage] = useState(1);
  const [perPage, setPerPage] = useState(8);
  const [sub, setSub] = useState("overview");
  const [tab, setTab] = useState("jobs");
  const [submit, setSubmit] = useState<null | "choose" | "batch" | "training">(null);
  const [toast, setToast] = useState<string | null>(null);
  const selected = params.get("job");
  const query = useConsole<any>("jobs", { days, ...f, page, per_page: perPage, selected }, { placeholderData: (p: any) => p } as any);
  const act = useAction((v: { id: string; action: string }) => api("POST", `/api/compute/jobs/${v.id}/action`, { action: v.action }));
  if (query.isLoading) return <Loading />;
  if (query.error) return <ErrorBox error={query.error} />;
  const d = query.data;
  const k = d.kpis;
  const s = d.selected;
  const set = (key: string, v: string) => { setF((o) => ({ ...o, [key]: v })); setPage(1); };
  const select = (id: string) => setParams((p) => { p.set("job", id); return p; }, { replace: true });
  const run = (id: string, action: string, name: string, kind?: string) => (kind === "training" && action === "rerun"
    ? api("POST", `/api/compute/jobs/${id}/retrain`).then((r: any) => { setToast(`${name}: training again`); select(r.id); query.refetch(); }, (e: any) => setToast(e.message))
    : act.mutate({ id, action }, {
      onSuccess: (r: any) => { setToast(`${name}: ${action === "cancel" ? "stopped" : action === "rerun" ? "restarted" : `${action}d`}`); if (action === "rerun" && r?.id) select(r.id); },
      onError: (e) => setToast(e.message) }));
  const typeTotal = d.by_type.reduce((a: number, t: any) => a + t.count, 0);
  const statusTotal = d.by_status.reduce((a: number, t: any) => a + t.count, 0);
  const labels = d.trend.days.map(dayLabel);
  const sel = "h-9 rounded-lg border border-line bg-white px-2 text-[13px]";

  const charts = (
    <div className="mb-4 grid gap-4 md:grid-cols-2 2xl:grid-cols-3">
      <Card title={`Jobs by Type (${num(typeTotal)})`}>
        <div className="flex flex-wrap items-center gap-4">
          <Donut size={132} thickness={20} data={d.by_type.map((t: any) => ({ name: t.kind, value: t.count, color: KIND_COLOR[t.kind] || C.slate }))}
            center={<div><div className="text-[24px] font-bold leading-none">{num(typeTotal)}</div><div className="text-[12px] text-ink-700">Total Jobs</div></div>} />
          <Legend className="min-w-[160px] flex-1" items={d.by_type.map((t: any) => ({ label: KIND_LABEL[t.kind] || tt(t.kind), color: KIND_COLOR[t.kind] || C.slate,
            value: `${num(t.count)} (${typeTotal ? ((t.count / typeTotal) * 100).toFixed(1) : 0}%)` }))} />
        </div>
      </Card>
      <Card title={`Job Trend (Last ${days} Days)`} action={<InlineLegend items={[{ label: "Completed", color: C.blue }, { label: "Running", color: C.green }, { label: "Failed", color: C.red }]} />}>
        <AreaLines height={170} labels={labels} series={[{ key: "completed", label: "Completed", color: C.blue }, { key: "running", label: "Running", color: C.green },
          { key: "failed", label: "Failed", color: C.red }]} data={d.trend} />
      </Card>
      <Card title="Job Status">
        <div className="flex flex-wrap items-center gap-4">
          <Donut size={132} thickness={16} data={d.by_status.map((t: any) => ({ name: t.status, value: t.count, color: STATUS_COLOR[t.status] || C.slate }))}
            center={<div><div className="text-[24px] font-bold leading-none">{num(statusTotal)}</div><div className="text-[12px] text-ink-700">Jobs</div></div>} />
          <Legend className="min-w-[160px] flex-1" items={d.by_status.map((t: any) => ({ label: tt(t.status), color: STATUS_COLOR[t.status] || C.slate,
            value: `${num(t.count)} (${statusTotal ? ((t.count / statusTotal) * 100).toFixed(1) : 0}%)` }))} />
        </div>
      </Card>
    </div>
  );

  const table = (
    <Card>
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <SearchInput value={f.q} onChange={(v) => set("q", v)} placeholder="Search jobs by name, ID, or tag…" />
        <select aria-label="Type" className={sel} value={f.kind} onChange={(e) => set("kind", e.target.value)}><option value="">Type: All</option>
          {d.filters.kinds.map((x: string) => <option key={x} value={x}>{KIND_LABEL[x] || tt(x)}</option>)}</select>
        <select aria-label="Status" className={sel} value={f.status} onChange={(e) => set("status", e.target.value)}><option value="">Status: All</option>
          {["running", "queued", "paused", "completed", "failed", "cancelled"].map((x) => <option key={x} value={x}>{tt(x)}</option>)}</select>
        <select aria-label="Cluster" className={sel} value={f.cluster} onChange={(e) => set("cluster", e.target.value)}><option value="">Cluster: All</option>
          {d.filters.clusters.map((x: any) => <option key={x.id} value={x.id}>{x.name}</option>)}</select>
        <select aria-label="Project" className={sel} value={f.project} onChange={(e) => set("project", e.target.value)}><option value="">Project: All</option>
          {d.filters.projects.map((x: any) => <option key={x.id} value={x.id}>{x.name}</option>)}</select>
      </div>
      <DataTable checkbox rows={d.jobs} rowKey={(r: any) => r.id} selected={s?.id} onRowClick={(r: any) => select(r.id)} empty="No jobs match these filters." columns={[
        { key: "id", header: "Job ID", render: (r: any) => <span className="font-mono text-[12px]">{r.short_id}</span> },
        { key: "name", header: "Job Name", render: (r: any) => <span className="font-medium text-brand-700">{r.name}</span> },
        { key: "kind", header: "Type", render: (r: any) => <Badge tone={KIND_TONE[r.kind]}>{KIND_LABEL[r.kind] || tt(r.kind)}</Badge> },
        { key: "cl", header: "Cluster", render: (r: any) => r.cluster ? <span className="flex items-center gap-1.5"><Layers className="h-3.5 w-3.5 text-brand-600" />{r.cluster}</span> : "Hub (local)" },
        { key: "st", header: "Status", render: (r: any) => <StatusBadge status={r.status} /> },
        { key: "p", header: "Progress", render: (r: any) => r.status === "queued" ? <span className="text-ink-500">–</span> : (
          <div className="flex w-32 items-center gap-2"><Progress value={(r.progress || 0) * 100} tone={r.status === "failed" ? "red" : r.status === "completed" ? "green" : "blue"} />
            <span className="w-9 text-right">{Math.round((r.progress || 0) * 100)}%</span></div>) },
        { key: "dur", header: "Duration", render: (r: any) => duration(r.duration_s) },
        { key: "start", header: "Started At", render: (r: any) => r.started_at ? dateTime(r.started_at) : <span className="text-ink-500">–</span> },
        { key: "cost", header: "Compute Cost", align: "right", render: (r: any) => (r.cost_usd ? usd(r.cost_usd) : "–") },
        { key: "a", header: "Actions", align: "center", render: (r: any) => <RowMenu items={[
          { label: "Open", onClick: () => select(r.id) },
          r.status === "paused" ? { label: "Resume", onClick: () => run(r.id, "resume", r.name) } : { label: "Pause", onClick: () => run(r.id, "pause", r.name), disabled: r.status !== "running" },
          { label: "Stop", danger: true, onClick: () => run(r.id, "cancel", r.name), disabled: !["running", "queued", "paused"].includes(r.status) },
          { label: "Restart", onClick: () => run(r.id, "rerun", r.name), disabled: r.kind !== "batch" }]} /> }]} />
      <Pager page={d.page} perPage={d.per_page} total={d.total} noun="jobs" onPage={setPage} onPerPage={(n) => { setPerPage(n); setPage(1); }} />
    </Card>
  );

  const util = s?.utilization;
  const panel = s ? (
    <Card>
      <div className="flex items-start justify-between gap-2"><h2 className="truncate text-[18px] font-bold">{s.name}</h2><StatusBadge status={s.status} /></div>
      <div className="mt-1 flex items-center gap-1.5 text-[13px] text-ink-700">Job ID: <span className="font-mono">{s.short_id}</span>
        <button aria-label="Copy job id" className="rounded p-0.5 hover:bg-slate-100" onClick={() => { navigator.clipboard?.writeText(s.id); setToast("Job id copied"); }}><Copy className="h-3.5 w-3.5" /></button></div>
      <div className="mt-2"><Tabs active={sub} onChange={setSub} tabs={[{ key: "overview", label: "Overview", icon: Gauge }, { key: "logs", label: "Logs", icon: FileText },
        { key: "artifacts", label: "Artifacts", icon: Boxes }, { key: "metrics", label: "Metrics", icon: Cpu }]} /></div>
      {sub === "overview" && <>
        <div className="text-[14px] font-semibold">Job Progress</div>
        <div className="mt-2 flex items-center gap-3"><Progress value={(s.progress || 0) * 100} tone={s.status === "failed" ? "red" : "blue"} className="h-2.5" />
          <span className="text-[18px] font-bold">{Math.round((s.progress || 0) * 100)}%</span></div>
        <div className="mt-1 flex justify-between text-[12.5px] text-ink-700">
          <span>{s.records_total ? `Processed: ${compact(s.records_done)} / ${compact(s.records_total)} records` : "No record counts reported"}</span>
          {s.eta_s ? <span>ETA: {duration(s.eta_s)}</span> : null}</div>
        <div className="mt-4"><KV rows={[
          ["Type", <Badge tone={KIND_TONE[s.kind]}>{KIND_LABEL[s.kind] || tt(s.kind)}</Badge>, Layers],
          ["Cluster", s.cluster?.name || "Hub (local)", Boxes],
          ["Instance", s.cluster ? `${s.cluster.instance_type || tt(s.cluster.backend)} (${s.cluster.nodes} nodes)` : "–", Cpu],
          ["Resources", s.cluster ? `${num(s.cluster.vcpus)} vCPUs | ${num(s.cluster.gpus)} GPUs | ${gb(s.cluster.memory_gb)} RAM` : "–", Microchip],
          ["Duration", `${duration(s.duration_s)}${s.status === "running" ? " (running)" : ""}`, Timer],
          ["Started At", dateTime(s.started_at), Clock], ["Created By", s.user?.name || "–", UserIcon], ["Project", s.project || "–", FolderOpen],
          ["Tags", s.tags.length ? <span className="flex flex-wrap justify-end gap-1">{s.tags.map((t: string) => <Badge key={t}>{t}</Badge>)}</span> : "–", Tag],
          ["Cost", usd(s.cost_usd, 2), CircleDollarSign]]} /></div>
        {util && <>
          <div className="mt-4 text-[14px] font-semibold">Live Resource Utilization <span className="font-normal text-ink-500">({s.cluster.name}, 24h)</span></div>
          <div className="mt-2 grid grid-cols-3 gap-2">
            {([["CPU", "cpu", Cpu], ["GPU", "gpu", Microchip], ["Memory", "memory", HardDrive]] as const).map(([l, key, I]) => (
              <div key={key} className="rounded-lg border border-line p-2"><div className="flex items-center gap-1.5 text-[12px] text-ink-700"><I className="h-3.5 w-3.5" />{l}</div>
                <div className="text-[17px] font-bold">{util[key].current == null ? "–" : `${Math.round(util[key].current)}%`}</div>
                <Sparkline a={util[key].series.map((v: any) => v ?? 0)} width={96} height={24} /></div>))}
          </div></>}
      </>}
      {sub === "logs" && s.logs?.length > 0 && <pre className="mb-3 max-h-72 overflow-auto rounded-lg bg-navy-950 p-2.5 font-mono text-[11.5px] leading-relaxed text-slate-100">{s.logs.join("\n")}</pre>}
      {sub === "logs" && <ul className="space-y-2 text-[12.5px]">{s.log.map((e: any, i: number) => (
        <li key={i} className="rounded-lg bg-slate-50 px-2.5 py-1.5"><div className="flex justify-between gap-2"><b>{e.event}</b><span className="text-ink-500">{dateTime(e.at)}</span></div>
          {e.details?.error && <pre className="mt-1 whitespace-pre-wrap text-[11.5px] text-red-700">{e.details.error}</pre>}
          {e.by && <div className="text-ink-500">by {e.by}</div>}</li>))}</ul>}
      {sub === "artifacts" && (s.artifacts.length ? <ul className="space-y-2 text-[13px]">{s.artifacts.map((a: any) => (
        <li key={a.kind} className="rounded-lg border border-line px-3 py-2"><div className="text-[12px] font-semibold uppercase text-ink-500">{a.kind}</div>
          {a.uri.startsWith("dataset:") ? <button className="break-all text-left text-brand-700 hover:underline" onClick={() => nav("/datasets")}>{a.uri}</button>
            : <span className="break-all font-mono text-[12px]">{a.uri}</span>}</li>))}</ul> : <Empty>This job recorded no input or output.</Empty>)}
      {sub === "metrics" && s.run_id && <EpochCurves runId={s.run_id} live={s.status === "running"} onOpen={() => nav(`/experiments`)} />}
      {sub === "metrics" && <KV rows={[["Records / min", s.speed_per_min ? num(s.speed_per_min) : "–"], ["Core hours", num(s.core_hours, 1)],
        ["GPU hours", num(s.gpu_hours, 1)], ["Cost", usd(s.cost_usd, 2)], ["Batch size", s.config?.batch_size ? num(s.config.batch_size) : "–"],
        ["Workers", s.config?.workers ?? "–"], ["Retries", s.config?.retries ?? "–"], ["Schedule", s.schedule || (s.schedule_id ? "from a schedule" : "–")]]} />}
      <div className="mt-4 flex flex-wrap gap-2 border-t border-line pt-3">
        {s.status === "paused" ? <Button className="!py-1.5" icon={PlayCircle} onClick={() => run(s.id, "resume", s.name)}>Resume</Button>
          : <Button className="!py-1.5" icon={PauseCircle} disabled={s.status !== "running"} onClick={() => run(s.id, "pause", s.name)}>Pause</Button>}
        <Button className="!py-1.5" icon={Square} disabled={!["running", "queued", "paused"].includes(s.status)} onClick={() => run(s.id, "cancel", s.name)}>Stop</Button>
        <Button className="!py-1.5" icon={RotateCcw} disabled={!s.can_restart} title={s.can_restart ? "Run this job again" : "Only batch and training jobs can be re-run from the console"}
          onClick={() => run(s.id, "rerun", s.name, s.kind)}>Restart</Button>
        {s.status === "failed" && s.can_restart && s.kind === "batch" && <Button className="!py-1.5" onClick={() => run(s.id, "retry", s.name)}>Retry</Button>}
      </div>
      {s.worker && <p className="mt-2 text-[12px] text-ink-500">Run by worker <b>{s.worker}</b>.</p>}
      {!s.can_restart && <p className="mt-2 text-[12px] text-ink-500">This {KIND_LABEL[s.kind] || s.kind} job runs on its cluster's worker; the Hub can pause or stop it, and re-runs batch and training jobs itself.</p>}
    </Card>
  ) : <Card><Empty>No job selected.</Empty></Card>;

  return (
    <>
      <PageHeader crumbs={[{ label: "Compute", to: "/compute" }, { label: "Jobs" }]} title="Jobs"
        subtitle="Submit, monitor, and manage training, batch, inference, and data processing jobs across your compute clusters."
        actions={<><PeriodSelect /><RefreshButton /><Button variant="primary" icon={Plus} onClick={() => setSubmit("choose")}>Submit Job</Button></>} />
      <KpiRow cols={7}>
        <KpiCard icon={ListChecks} label="Total Jobs" value={num(k.total)} delta={k.total_change} />
        <KpiCard icon={PlayCircle} label="Running" value={num(k.running)} tone="green" />
        <KpiCard icon={PauseCircle} label="Queued" value={num(k.queued)} tone="amber" />
        <KpiCard icon={CheckCircle2} label={`Completed (${days}d)`} value={num(k.completed)} delta={k.completed_change} tone="purple" />
        <KpiCard icon={XCircle} label={`Failed (${days}d)`} value={num(k.failed)} delta={k.failed_change} invert tone="red" />
        <KpiCard icon={Clock} label="Avg. Runtime" value={duration(k.avg_runtime_s)} delta={k.avg_runtime_change} invert />
        <KpiCard icon={CircleDollarSign} label={`Compute Cost (${days}d)`} value={usd(k.cost)} delta={k.cost_change} invert tone="purple" />
      </KpiRow>
      <Tabs active={tab} onChange={(t) => (t === "overview" ? nav("/compute") : t === "schedules" ? nav("/compute/scheduling") : setTab(t))} tabs={[
        { key: "overview", label: "Overview", icon: Gauge }, { key: "jobs", label: "Jobs", icon: ListChecks }, { key: "schedules", label: "Schedules", icon: CalendarClock },
        { key: "cost", label: "Cost & Usage", icon: Wallet }]} />
      {tab === "jobs" && (
        <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_400px]">
          <div className="min-w-0">{charts}{table}</div>
          <div className="min-w-0">{panel}</div>
        </div>
      )}
      {tab === "cost" && <CostTab d={d} days={days} />}
      <Modal open={submit === "choose"} onClose={() => setSubmit(null)} title="Submit a job" width={560}>
        <div className="grid gap-3 sm:grid-cols-2">
          <button onClick={() => setSubmit("training")} className="rounded-xl border border-line p-4 text-left hover:border-brand-500 hover:bg-brand-50/40">
            <Brain className="mb-2 h-6 w-6 text-violet-600" /><div className="font-semibold">Deep learning training</div>
            <p className="mt-1 text-[12.5px] text-ink-700">Train a PyTorch / Keras model on a dataset; epoch curves, checkpoints and the model go to an experiment.</p></button>
          <button onClick={() => setSubmit("batch")} className="rounded-xl border border-line p-4 text-left hover:border-brand-500 hover:bg-brand-50/40">
            <Layers className="mb-2 h-6 w-6 text-brand-600" /><div className="font-semibold">Batch scoring</div>
            <p className="mt-1 text-[12.5px] text-ink-700">Score a dataset with a registered model and save the predictions as a dataset.</p></button>
        </div>
      </Modal>
      <NewJob mode={submit === "batch" ? "now" : null} onClose={() => setSubmit(null)} onDone={(id, name) => { setSubmit(null); setToast(`Batch job ${name} started`); select(id); }} />
      {submit === "training" && <TrainingJob onClose={() => setSubmit(null)} onDone={(id, name, where) => { setSubmit(null); setToast(`${name}: ${where === "hub" ? "training on the Hub" : `queued for ${where}`}`); select(id); }} />}
      <Toast message={toast} onClose={() => setToast(null)} />
    </>
  );
}

function CostTab({ d, days }: { d: any; days: number }) {
  return (
    <Card title={`Compute cost · last ${days} days`}>
      <div className="grid gap-6 md:grid-cols-2">
        <div><div className="text-[13px] text-ink-700">Total</div><div className="text-[28px] font-bold">{usd(d.kpis.cost, 2)}</div>
          <p className="mt-1 text-[12.5px] text-ink-500">The recorded cost of every job (cluster hourly rate × run time).</p></div>
        <div className={cx("space-y-2")}>{d.by_type.map((t: any) => <div key={t.kind} className="flex items-center justify-between text-[13px]">
          <span className="flex items-center gap-2"><span className="h-2.5 w-2.5 rounded-full" style={{ background: KIND_COLOR[t.kind] || C.slate }} />{KIND_LABEL[t.kind] || tt(t.kind)}</span>
          <span>{num(t.count)} jobs · <b>{usd(t.cost, 2)}</b></span></div>)}</div>
      </div>
    </Card>
  );
}

function EpochCurves({ runId, live, onOpen }: { runId: string; live: boolean; onOpen: () => void }) {
  const h = useHub<any>(`/api/runs/${runId}/metrics`, undefined, { refetchInterval: live ? 3000 : false });
  const data = h.data || {};
  const loss = (data.train_loss || []).map((p: any, i: number) => ({ epoch: p.step + 1, train: p.value, val: data.val_loss?.[i]?.value ?? null }));
  const qual = ["val_auc", "val_accuracy", "val_r2", "val_f1"].find((k) => data[k]);
  return (
    <div className="mb-4">
      <div className="mb-1 flex items-center justify-between text-[13px]"><b>Training curves</b><button className="text-brand-700 hover:underline" onClick={onOpen}>Open the experiment →</button></div>
      {loss.length === 0 ? <Empty>{live ? "Waiting for the first epoch…" : "No epoch metrics were reported."}</Empty> : (
        <div className="h-[170px]"><ResponsiveContainer><LineChart data={loss.map((r: any, i: number) => ({ ...r, q: qual ? data[qual][i]?.value : null }))} margin={{ top: 4, right: 4, left: -18, bottom: 0 }}>
          <CartesianGrid stroke="#eef2f7" /><XAxis dataKey="epoch" stroke="#94a3b8" fontSize={11} tickLine={false} /><YAxis yAxisId="l" stroke="#94a3b8" fontSize={11} tickLine={false} axisLine={false} />
          {qual && <YAxis yAxisId="q" orientation="right" stroke="#94a3b8" fontSize={11} tickLine={false} axisLine={false} domain={["auto", "auto"]} />}
          <Tooltip contentStyle={{ borderRadius: 8, fontSize: 12 }} /><RLegend wrapperStyle={{ fontSize: 11.5 }} />
          <Line yAxisId="l" dataKey="train" name="train loss" stroke={C.blue} dot={false} strokeWidth={2} isAnimationActive={false} />
          <Line yAxisId="l" dataKey="val" name="val loss" stroke={C.purple} dot={false} strokeWidth={2} isAnimationActive={false} />
          {qual && <Line yAxisId="q" dataKey="q" name={qual.replace("val_", "val ")} stroke={C.green} dot={false} strokeWidth={2} isAnimationActive={false} />}
        </LineChart></ResponsiveContainer></div>)}
    </div>
  );
}

const ARCHS: Record<string, string> = { auto: "Auto (by data)", mlp: "MLP", ft_transformer: "FT-Transformer" };

function TrainingJob({ onClose, onDone }: { onClose: () => void; onDone: (id: string, name: string, where: string) => void }) {
  const { workspace } = useWorkspace();
  const ds = useHub<any[]>("/api/workspaces/{ws}/datasets");
  const clusters = useHub<any>("/api/workspaces/{ws}/console/clusters");
  const latest = Object.values((ds.data || []).reduce((acc: any, x: any) => { if (!acc[x.name] || acc[x.name].version < x.version) acc[x.name] = x; return acc; }, {})) as any[];
  const [f, setF] = useState({ name: "", dataset_id: "", target: "", architecture: "auto", epochs: 20, batch_size: 64, lr: 0.001, patience: 5,
    device: "auto", gpus: 0, cluster_id: "", experiment: "training", register_as: "" });
  const set = (k: string, v: any) => setF((o) => ({ ...o, [k]: v }));
  const detail = useHub<any>(f.dataset_id ? `/api/datasets/${f.dataset_id}` : null);
  const dsel = detail.data;
  const cols = dsel ? Object.keys(dsel.schema || {}) : [];
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [est, setEst] = useState<any>(null);
  const [estBusy, setEstBusy] = useState(false);
  const spec = { architecture: f.architecture, config: { epochs: f.epochs, batch_size: f.batch_size, lr: f.lr, patience: f.patience }, resources: { device: f.device, gpus: f.gpus } };
  const estimate = async () => {
    setEstBusy(true); setEst(null);
    try { setEst(await api("POST", wsPath(workspace, "/training-jobs/estimate"), { dataset_id: f.dataset_id, target: f.target, cluster_id: f.cluster_id || null, spec })); }
    catch (e: any) { setEst({ ok: false, error: e.message }); } finally { setEstBusy(false); }
  };
  const submit = async () => {
    setBusy(true); setErr(null);
    try {
      const r = await api("POST", wsPath(workspace, "/training-jobs"), { name: f.name, dataset_id: f.dataset_id, target: f.target, cluster_id: f.cluster_id || null,
        experiment: f.experiment, register_as: f.register_as || null, spec });
      onDone(r.id, f.name, r.runs_in);
    } catch (e: any) { setErr(e.message); } finally { setBusy(false); }
  };
  return (
    <Modal open title="Deep learning training" onClose={onClose} width={680}
      footer={<><Button onClick={onClose}>Cancel</Button>
        <Button loading={estBusy} disabled={!f.dataset_id || !f.target} onClick={estimate} title="Measure a few real training steps and predict time, memory and cost">Estimate</Button>
        <Button variant="primary" loading={busy} disabled={!f.name || !f.dataset_id || !f.target} onClick={submit}>Start training</Button></>}>
      <div className="grid grid-cols-2 gap-3">
        <Field label="Job name" required><input className={inputCls} value={f.name} onChange={(e) => set("name", e.target.value)} placeholder="churn-ft-transformer" /></Field>
        <Field label="Experiment"><input className={inputCls} value={f.experiment} onChange={(e) => set("experiment", e.target.value)} /></Field>
        <Field label="Dataset" required><select className={inputCls} value={f.dataset_id} onChange={(e) => { set("dataset_id", e.target.value); set("target", ""); }}>
          <option value="">Select…</option>{latest.map((x) => <option key={x.id} value={x.id}>{x.name} (v{x.version}, {num(x.rows)} rows)</option>)}</select></Field>
        <Field label="Target column" required><select className={inputCls} value={f.target} disabled={!dsel} onChange={(e) => set("target", e.target.value)}>
          <option value="">Select…</option>{cols.map((c) => <option key={c}>{c}</option>)}</select></Field>
        <Field label="Architecture"><select className={inputCls} value={f.architecture} onChange={(e) => set("architecture", e.target.value)}>
          {Object.entries(ARCHS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></Field>
        <Field label="Epochs (max)"><input type="number" min={1} className={inputCls} value={f.epochs} onChange={(e) => set("epochs", +e.target.value)} /></Field>
        <Field label="Batch size"><input type="number" min={1} className={inputCls} value={f.batch_size} onChange={(e) => set("batch_size", +e.target.value)} /></Field>
        <Field label="Learning rate"><input type="number" step="0.0001" min={0} className={inputCls} value={f.lr} onChange={(e) => set("lr", +e.target.value)} /></Field>
        <Field label="Early stopping (epochs)" hint="0 turns it off"><input type="number" min={0} className={inputCls} value={f.patience} onChange={(e) => set("patience", +e.target.value)} /></Field>
        <Field label="Device"><select className={inputCls} value={f.device} onChange={(e) => set("device", e.target.value)}>
          <option value="auto">Auto (the freest GPU, else CPU)</option><option value="cpu">CPU</option><option value="cuda">GPU (required)</option></select></Field>
        <Field label="Run on"><select className={inputCls} value={f.cluster_id} onChange={(e) => set("cluster_id", e.target.value)}>
          <option value="">The Hub (now)</option>{(clusters.data?.clusters || []).filter((c: any) => c.backend !== "local").map((c: any) => <option key={c.id} value={c.id}>{c.name} (its worker)</option>)}</select></Field>
        <Field label="GPUs" hint="Used for the cost share on a GPU cluster"><input type="number" min={0} className={inputCls} value={f.gpus} onChange={(e) => set("gpus", +e.target.value)} /></Field>
        <Field label="Register the model as" hint="Optional: a new registry version when it finishes"><input className={inputCls} value={f.register_as} onChange={(e) => set("register_as", e.target.value)} placeholder="churn-dl" /></Field>
      </div>
      {est && (est.ok ? (
        <div className={`mt-3 rounded-lg border px-3 py-2.5 text-[13px] ${est.oom_risk === "high" ? "border-red-200 bg-red-50" : est.oom_risk === "medium" ? "border-amber-200 bg-amber-50" : "border-green-200 bg-green-50"}`}>
          <div className="mb-1 font-semibold">Before you run it</div>
          <div className="grid grid-cols-2 gap-x-6 gap-y-0.5 sm:grid-cols-3">
            <span>Time: <b>{duration(est.seconds_range[0])} – {duration(est.seconds_range[1])}</b></span>
            <span>Per epoch: <b>{duration(est.seconds_per_epoch)}</b></span>
            <span>Cost: <b>{usd(est.cost_range_usd[0], 2)} – {usd(est.cost_range_usd[1], 2)}</b></span>
            <span>Peak memory: <b>{est.peak_gb.toFixed(2)} GB</b> on {est.device}</span>
            <span>Out-of-memory risk: <b className={est.oom_risk === "high" ? "text-red-600" : est.oom_risk === "medium" ? "text-amber-600" : "text-green-700"}>{est.oom_risk}</b></span>
            <span>Largest batch that fits: <b>{est.max_batch_size ? num(est.max_batch_size) : "–"}</b></span>
            <span>Parameters: <b>{compact(est.parameters)}</b></span>
            {est.data_wait_share != null && <span>Waiting on data: <b>{Math.round(est.data_wait_share * 100)}%</b> of a step</span>}
          </div>
          {est.assumptions?.length > 0 && <ul className="mt-1.5 list-disc pl-5 text-[12px] text-ink-600">{est.assumptions.map((a: string) => <li key={a}>{a}</li>)}</ul>}
        </div>
      ) : <p className="mt-3 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-[13px] text-red-700">This spec can't run: {est.error}</p>)}
      <p className="mt-3 text-[12px] text-ink-500">Tables train an MLP or FT-Transformer; sequence and image architectures (LSTM, GRU, Transformer, CNN) are available from Python with <code>mlpilot.dl.train</code>.</p>
      {err && <p className="mt-2 text-[13px] text-red-600">{err}</p>}
    </Modal>
  );
}
