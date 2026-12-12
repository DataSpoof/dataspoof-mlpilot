import { useState } from "react";
import { CostInsights } from "./Costs";
import { useNavigate } from "react-router-dom";
import { Boxes, CalendarClock, CheckCircle2, CircleDollarSign, Cpu, Database, Gauge, HardDrive, Layers, ListChecks, Microchip,
  Plus, Server, Settings2, ShieldCheck, Timer, Wallet } from "lucide-react";
import { useConsole, useAction, api, wsPath } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { compact, dayLabel, duration, gb, num, title as tt, usd, dateTime } from "../lib/format";
import { AreaLines, StackedBars } from "../components/charts";
import { Avatar, Badge, Button, C, Card, DataTable, Donut, ErrorBox, KpiCard, KpiRow, Legend, Loading, PageHeader, Progress, Ring,
  StatusBadge, Tabs, Empty, InlineLegend } from "../components/ui";
import { Field, inputCls, Modal, PeriodSelect, RefreshButton, Toast } from "../components/controls";

export const KIND_COLOR: Record<string, string> = { training: C.blue, batch: C.purple, inference: C.green, automl: C.amber, dev: C.sky, etl: C.orange, other: C.slate };
export const KIND_TONE: Record<string, any> = { training: "purple", batch: "blue", inference: "green", automl: "amber", dev: "sky", etl: "amber" };
export const KIND_LABEL: Record<string, string> = { training: "Training", batch: "Batch", inference: "Inference", automl: "AutoML", dev: "Dev/Test", etl: "ETL", other: "Other" };

const ROUTES: Record<string, string> = { clusters: "/compute/clusters", jobs: "/compute/jobs", scheduling: "/compute/scheduling",
  environments: "/compute/environments" };

export default function Compute({ initialTab = "overview" }: { initialTab?: string }) {
  const { days } = useWorkspace();
  const nav = useNavigate();
  const [tab, setTab] = useState(initialTab);
  const [create, setCreate] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const q = useConsole<any>("compute", { days });
  if (q.isLoading) return <Loading />;
  if (q.error) return <ErrorBox error={q.error} />;
  const d = q.data;
  const k = d.kpis;
  const labels = d.utilization.days.map(dayLabel);
  const spendTotal = Object.values(d.spend.totals as Record<string, number>).reduce((a, b) => a + b, 0) || 1;
  const spendSeries = [{ key: "inference", label: "Inference", color: C.amber }, { key: "batch", label: "Batch", color: C.purple },
    { key: "training", label: "Training", color: C.blue }, { key: "other", label: "Other", color: "#dbe3f0" }];
  const typeTotal = d.cluster_types.reduce((a: number, t: any) => a + t.count, 0) || 1;

  const clusterCols = [
    { key: "name", header: "Cluster Name", render: (r: any) => <span className="flex items-center gap-2 font-medium"><Layers className="h-4 w-4 text-brand-600" />{r.name}</span> },
    { key: "kind", header: "Type", render: (r: any) => <Badge tone={KIND_TONE[r.kind]}>{KIND_LABEL[r.kind] || r.kind}</Badge> },
    { key: "instance_type", header: "Instance", render: (r: any) => r.instance_type || tt(r.backend) },
    { key: "vcpus", header: "vCPUs", align: "right" as const, render: (r: any) => num(r.vcpus) },
    { key: "gpus", header: "GPUs", align: "right" as const, render: (r: any) => (r.gpus ? num(r.gpus) : "–") },
    { key: "memory_gb", header: "Memory", align: "right" as const, render: (r: any) => gb(r.memory_gb) },
    { key: "util", header: "Utilization", render: (r: any) => r.utilization == null ? <span className="text-ink-500">no data</span> : (
      <div className="flex w-28 items-center gap-2"><Progress value={r.utilization} tone="green" /><span className="w-9 text-right font-medium">{Math.round(r.utilization)}%</span></div>) },
    { key: "status", header: "Status", render: (r: any) => <StatusBadge status={r.status} /> },
  ];

  const overview = (
    <>
      <div className="mb-4 grid gap-4 xl:grid-cols-[1.25fr_1fr_1fr]">
        <Card title="Compute Utilization" action={<InlineLegend items={[{ label: "CPU", color: C.blue }, { label: "GPU", color: C.purple }, { label: "Memory", color: C.green }]} />}>
          <AreaLines labels={labels} yFormat={(v) => `${v}%`} yDomain={[0, 100]}
            series={[{ key: "gpu", label: "GPU", color: C.purple }, { key: "cpu", label: "CPU", color: C.blue }, { key: "memory", label: "Memory", color: C.green }]}
            data={{ cpu: d.utilization.cpu, gpu: d.utilization.gpu, memory: d.utilization.memory }} />
        </Card>
        <Card title="Resource Usage" subtitle="(Current)">
          <div className="grid grid-cols-3 gap-2 pt-2 text-center">
            {([["CPU", d.usage.vcpus, "vCPUs", C.blue, (x: number) => num(x)], ["GPU", d.usage.gpus, "GPUs", C.purple, (x: number) => num(x)],
               ["Memory", d.usage.memory_gb, "", C.green, (x: number) => gb(x)]] as const).map(([label, u, unit, color, f]) => {
              const p = u.total ? (u.used / u.total) * 100 : 0;
              return (
                <div key={label} className="flex flex-col items-center">
                  <Ring value={p} color={color} size={100} thickness={12}><span className="text-[20px] font-bold">{Math.round(p)}%</span></Ring>
                  <div className="mt-2 text-[13.5px] font-semibold">{label}</div>
                  <div className="text-[12.5px] text-ink-700">{f(u.used)} / {f(u.total)}</div>{unit && <div className="text-[12px] text-ink-500">{unit}</div>}
                </div>
              );
            })}
          </div>
        </Card>
        <Card title="Compute Spend">
          <div className="mb-1 flex items-center gap-2"><span className="text-[24px] font-bold">{usd(d.spend.total)}</span>{d.spend.change != null && <Badge tone={d.spend.change > 0 ? "red" : "green"}>{d.spend.change > 0 ? "↑" : "↓"} {Math.abs(d.spend.change)}%</Badge>}</div>
          <div className="grid grid-cols-[1fr_auto] items-start gap-3">
            <StackedBars labels={labels} height={170} barSize={18} yFormat={(v) => `$${compact(v, 0)}`} series={spendSeries} data={d.spend.series} />
            <Legend className="pt-2" items={[...spendSeries].reverse().map((s) => ({ label: `${s.label} (${Math.round(((d.spend.totals[s.key] || 0) / spendTotal) * 100)}%)`, color: s.color }))} />
          </div>
        </Card>
      </div>
      <div className="mb-4 grid grid-cols-1 gap-4 xl:grid-cols-2 [&>*]:min-w-0">
        <Card title={`Active Clusters (${d.clusters.filter((c: any) => c.status === "running").length})`} action={<button onClick={() => nav("/compute/clusters")} className="text-[13.5px] font-semibold text-brand-600 hover:underline">View All</button>}>
          <DataTable checkbox dense rows={d.clusters.filter((c: any) => c.status === "running").slice(0, 5)} rowKey={(r) => r.id} columns={clusterCols} empty="No running clusters." />
        </Card>
        <Card title={`Running Jobs (${d.running_jobs.length})`} action={<button onClick={() => nav("/compute/jobs")} className="text-[13.5px] font-semibold text-brand-600 hover:underline">View All</button>}>
          <JobsTable rows={d.running_jobs.slice(0, 5)} />
        </Card>
      </div>
      <div className="grid gap-4 lg:grid-cols-2 xl:grid-cols-[1fr_1fr_1fr_1fr]">
        <Card title="Cluster Types">
          <div className="flex items-center gap-4">
            <Donut size={140} thickness={22} data={d.cluster_types.map((t: any) => ({ name: t.kind, value: t.count, color: KIND_COLOR[t.kind] || C.slate }))}
              center={<div><div className="text-[28px] font-bold leading-none">{k.clusters}</div><div className="text-[13px] text-ink-700">Clusters</div></div>} />
            <Legend className="flex-1" items={d.cluster_types.map((t: any) => ({ label: KIND_LABEL[t.kind] || t.kind, color: KIND_COLOR[t.kind] || C.slate, value: `${Math.round((t.count / typeTotal) * 100)}% (${t.count})` }))} />
          </div>
        </Card>
        <Card title="Instance Usage" subtitle="(vCPUs)">
          <div className="space-y-2.5">
            {d.instance_usage.map((r: any) => (
              <div key={r.instance} className="grid grid-cols-[110px_1fr_76px] items-center gap-2 text-[13px]">
                <span className="truncate">{r.instance}</span><Progress value={r.pct} tone={r.instance === "Others" ? "purple" : "blue"} />
                <span className="text-right text-ink-700">{num(r.vcpus)} ({r.pct}%)</span>
              </div>
            ))}
            {d.instance_usage.length === 0 && <Empty>No clusters yet.</Empty>}
          </div>
        </Card>
        <Card title="Queue & Scheduling">
          <div className="grid grid-cols-3 gap-2 text-center">
            {[["Running", d.queue.running, ListChecks], ["Queued", d.queue.queued, Timer], ["Scheduled", d.queue.scheduled, CalendarClock]].map(([l, v, I]: any) => (
              <div key={l} className="rounded-xl border border-line py-3"><I className="mx-auto mb-1 h-5 w-5 text-brand-600" /><div className="text-[20px] font-bold">{v}</div><div className="text-[12.5px] text-ink-700">{l}</div></div>
            ))}
          </div>
          <div className="mt-3 flex items-center gap-3 rounded-xl bg-brand-50 px-3 py-2.5">
            <CalendarClock className="h-6 w-6 text-brand-600" />
            <div className="min-w-0 flex-1"><div className="text-[12px] text-ink-700">Next Scheduled Job</div><div className="truncate text-[14px] font-semibold">{d.queue.next?.name || "None"}</div></div>
            {d.queue.next && <Badge tone="blue">{dateTime(d.queue.next.at)}</Badge>}
          </div>
        </Card>
        <Card title="Compute Health">
          <div className="flex items-center gap-2.5"><CheckCircle2 className={d.health.status === "healthy" ? "h-8 w-8 text-green-500" : "h-8 w-8 text-amber-500"} />
            <span className="text-[20px] font-bold">{d.health.status === "healthy" ? "Healthy" : "Degraded"}</span></div>
          <p className="mt-2 text-[13px] text-ink-700">{d.health.message}</p>
          <div className="mt-4 flex flex-wrap gap-x-4 gap-y-2 text-[13px]">
            {[["cluster_health", "Cluster Health"], ["autoscaling", "Autoscaling"], ["quota", "Quota"]].map(([key, l]) => (
              <span key={key} className="flex items-center gap-1.5"><CheckCircle2 className={d.health.checks[key] ? "h-4 w-4 text-green-500" : "h-4 w-4 text-red-500"} />{l}</span>
            ))}
          </div>
        </Card>
      </div>
    </>
  );

  const spendTab = (
    <div className="grid gap-4 xl:grid-cols-[2fr_1fr]">
      <Card title={`Compute spend · last ${days} days`}><StackedBars labels={labels} height={300} yFormat={(v) => `$${compact(v, 0)}`} series={spendSeries} data={d.spend.series} /></Card>
      <Card title="By workload">
        <Legend items={[...spendSeries].reverse().map((s) => ({ label: s.label, color: s.color, value: usd(d.spend.totals[s.key], 2) }))} />
        <div className="mt-4 border-t border-line pt-3 text-[14px] font-semibold">Total {usd(d.spend.total, 2)}</div>
        <p className="mt-2 text-[12.5px] text-ink-500">Spend is the recorded cost of every job (cluster hourly rate × run time).</p>
      </Card>
    </div>
  );
  const costTab = <>{spendTab}<CostInsights /></>;

  return (
    <>
      <PageHeader crumbs={[{ label: "Compute", to: "/compute" }, { label: tab === "overview" ? "Compute Overview" : tt(tab) }]} title="Compute"
        subtitle="On-demand, elastic, and cost-efficient compute for training, batch processing, and large-scale data workloads."
        actions={<><PeriodSelect /><RefreshButton /><Button variant="primary" icon={Plus} onClick={() => setCreate(true)}>Create Cluster</Button></>} />
      <KpiRow cols={7}>
        <KpiCard icon={Server} label="Total Clusters" value={num(k.clusters)} extra={k.clusters_new ? <Badge tone="green">↑ +{k.clusters_new}</Badge> : null} />
        <KpiCard icon={Cpu} label="Total vCPUs" value={num(k.vcpus)} delta={k.vcpus_change} />
        <KpiCard icon={Microchip} label="Total GPUs" value={num(k.gpus)} delta={k.gpus_change} tone="purple" />
        <KpiCard icon={HardDrive} label="Total Memory" value={gb(k.memory_gb)} delta={k.memory_change} />
        <KpiCard icon={Database} label="Running Jobs" value={num(k.running_jobs)} />
        <KpiCard icon={CheckCircle2} label={`Completed Jobs (${days}d)`} value={num(k.completed_jobs)} delta={k.completed_change} />
        <KpiCard icon={CircleDollarSign} label={`Compute Cost (${days}d)`} value={usd(k.cost)} delta={k.cost_change} invert tone="purple" />
      </KpiRow>
      <Tabs active={tab} onChange={(k) => (ROUTES[k] ? nav(ROUTES[k]) : setTab(k))} tabs={[
        { key: "overview", label: "Overview", icon: Gauge }, { key: "clusters", label: "Clusters", icon: Boxes }, { key: "jobs", label: "Jobs", icon: ListChecks },
        { key: "scheduling", label: "Scheduling", icon: CalendarClock }, { key: "environments", label: "Environments & Images", icon: Layers },
        { key: "quotas", label: "Resource Quotas", icon: Database }, { key: "cost", label: "Cost & Usage", icon: Wallet },
        { key: "policies", label: "Policies", icon: ShieldCheck }, { key: "settings", label: "Settings", icon: Settings2 }]} />
      {tab === "overview" && overview}
      {tab === "cost" && costTab}
      {["quotas", "policies", "settings"].includes(tab) && <InfoTab tab={tab} />}
      <CreateCluster open={create} onClose={() => setCreate(false)} onDone={(n) => { setCreate(false); setToast(`Cluster ${n} created`); }} />
      <Toast message={toast} onClose={() => setToast(null)} />
    </>
  );
}

export function JobsTable({ rows }: { rows: any[] }) {
  return (
    <DataTable checkbox dense rows={rows} rowKey={(r) => r.id} empty="No running jobs." columns={[
      { key: "name", header: "Job Name", render: (r: any) => <span className="font-medium">{r.name}</span> },
      { key: "kind", header: "Type", render: (r: any) => <Badge tone={KIND_TONE[r.kind]}>{KIND_LABEL[r.kind] || r.kind}</Badge> },
      { key: "p", header: "Progress", render: (r: any) => <div className="flex w-40 items-center gap-2"><Progress value={(r.progress || 0) * 100} tone={r.progress > 0.9 ? "blue" : r.progress < 0.4 ? "sky" : "blue"} /><span className="w-9 text-right font-medium">{Math.round((r.progress || 0) * 100)}%</span></div> },
      { key: "duration", header: "Duration", render: (r: any) => duration(r.duration_s) },
      { key: "user", header: "User", render: (r: any) => r.user ? <span className="flex items-center gap-2"><Avatar name={r.user.name} initials={r.user.initials} size={24} />{r.user.name}</span> : "–" },
    ]} />
  );
}

function InfoTab({ tab }: { tab: string }) {
  const text: Record<string, [string, string]> = {
    quotas: ["Resource quotas", "Organisation quotas (workspaces, model versions, storage, runs per day, and `max_vcpus`) are set by platform admins with PUT /api/orgs/{org}/quotas; the Quota check on the overview reads them."],
    policies: ["Compute policies", "Workspace policies (metric floors, signing, risk) gate promotions and production deployments; Kubernetes ResourceQuota and NetworkPolicy come from `mlpilot.bigdata.render_kubernetes`."],
    settings: ["Cluster agents", "Clusters report utilization to POST /api/compute/clusters/{id}/metrics (cpu_pct, gpu_pct, mem_pct). The `local` backend is sampled automatically from this machine."],
  };
  const [h, p] = text[tab];
  return <Card title={h}><p className="max-w-3xl text-[14px] leading-relaxed text-ink-700">{p}</p></Card>;
}

export function CreateCluster({ open, onClose, onDone }: { open: boolean; onClose: () => void; onDone: (name: string) => void }) {
  const { workspace } = useWorkspace();
  const [f, setF] = useState({ name: "", kind: "training", backend: "kubernetes", instance_type: "", nodes: 2, vcpus: 32, gpus: 0, memory_gb: 128, hourly_cost: 0, address: "" });
  const m = useAction(() => api("POST", wsPath(workspace, "/compute/clusters"), { ...f, instance_type: f.instance_type || null, address: f.address || null }));
  const set = (k: string, v: any) => setF((o) => ({ ...o, [k]: v }));
  return (
    <Modal open={open} onClose={onClose} title="Create cluster"
      footer={<><Button onClick={onClose}>Cancel</Button><Button variant="primary" loading={m.isPending} disabled={!f.name} onClick={() => m.mutate(undefined, { onSuccess: () => onDone(f.name) })}>Create</Button></>}>
      <div className="grid grid-cols-2 gap-3">
        <Field label="Name" required><input className={inputCls} value={f.name} onChange={(e) => set("name", e.target.value)} placeholder="train-gpu-cluster" /></Field>
        <Field label="Type"><select className={inputCls} value={f.kind} onChange={(e) => set("kind", e.target.value)}>{Object.entries(KIND_LABEL).filter(([k]) => k !== "other").map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></Field>
        <Field label="Backend"><select className={inputCls} value={f.backend} onChange={(e) => set("backend", e.target.value)}>{["local", "dask", "ray", "spark", "kubernetes"].map((b) => <option key={b}>{b}</option>)}</select></Field>
        <Field label="Instance type"><input className={inputCls} value={f.instance_type} onChange={(e) => set("instance_type", e.target.value)} placeholder="g5.12xlarge" /></Field>
        {f.backend !== "local" && <>
          <Field label="Nodes"><input type="number" min={1} className={inputCls} value={f.nodes} onChange={(e) => set("nodes", +e.target.value)} /></Field>
          <Field label="vCPUs (total)"><input type="number" min={0} className={inputCls} value={f.vcpus} onChange={(e) => set("vcpus", +e.target.value)} /></Field>
          <Field label="GPUs (total)"><input type="number" min={0} className={inputCls} value={f.gpus} onChange={(e) => set("gpus", +e.target.value)} /></Field>
          <Field label="Memory (GB)"><input type="number" min={0} className={inputCls} value={f.memory_gb} onChange={(e) => set("memory_gb", +e.target.value)} /></Field>
          <Field label="Cost per hour (USD)"><input type="number" min={0} step="0.01" className={inputCls} value={f.hourly_cost} onChange={(e) => set("hourly_cost", +e.target.value)} /></Field>
          <Field label="Scheduler address"><input className={inputCls} value={f.address} onChange={(e) => set("address", e.target.value)} placeholder="tcp://scheduler:8786" /></Field>
        </>}
      </div>
      {f.backend === "local" && <p className="mt-3 text-[13px] text-ink-500">The local backend is this Hub machine: its CPUs and memory are detected and sampled automatically.</p>}
      {m.error && <p className="mt-3 text-[13px] text-red-600">{m.error.message}</p>}
    </Modal>
  );
}
