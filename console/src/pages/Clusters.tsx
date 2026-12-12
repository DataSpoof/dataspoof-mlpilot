import { useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Activity, Boxes, Cpu, Gauge, HardDrive, Info, Layers, Microchip, PauseCircle, PlayCircle, Plus, RotateCcw, Server,
  Settings2, Square, StopCircle, Timer, TrendingUp, Wallet } from "lucide-react";
import { useConsole, useAction, api } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { dateTime, gb, hourLabel, num, title as tt, usd } from "../lib/format";
import { AreaLines } from "../components/charts";
import { Badge, Button, C, Card, DataTable, Delta, Empty, ErrorBox, KV, KpiCard, KpiRow, Loading, PageHeader, Progress, StatusBadge,
  Tabs, cx } from "../components/ui";
import { Field, inputCls, Modal, PeriodSelect, RefreshButton, RowMenu, SearchInput, Toast, Toggle } from "../components/controls";
import { CreateCluster, KIND_LABEL, KIND_TONE } from "./Compute";
import { JobRows } from "./Jobs";

export default function Clusters() {
  const { days } = useWorkspace();
  const nav = useNavigate();
  const [selected, setSelected] = useState<string | null>(null);
  const [q, setQ] = useState("");
  const [status, setStatus] = useState("");
  const [kind, setKind] = useState("");
  const [tab, setTab] = useState("clusters");
  const [sub, setSub] = useState("monitoring");
  const [create, setCreate] = useState(false);
  const [scale, setScale] = useState<any>(null);
  const [toast, setToast] = useState<string | null>(null);
  const query = useConsole<any>("clusters", { days, selected });
  const act = useAction((v: { id: string; action: string; nodes?: number }) => api("POST", `/api/compute/clusters/${v.id}/action`, v));
  const patch = useAction((v: { id: string; body: any }) => api("PATCH", `/api/compute/clusters/${v.id}`, v.body));
  const d = query.data;
  const rows = useMemo(() => (d?.clusters || []).filter((c: any) => (!q || c.name.toLowerCase().includes(q.toLowerCase()))
    && (!status || c.status === status) && (!kind || c.kind === kind)), [d, q, status, kind]);
  if (query.isLoading) return <Loading />;
  if (query.error) return <ErrorBox error={query.error} />;
  const k = d.kpis;
  const s = d.selected;
  const run = (id: string, action: string, name: string) => act.mutate({ id, action }, {
    onSuccess: () => setToast(`${name}: ${action === "stop" ? "stopped" : action === "restart" ? "restart requested" : "started"}`),
    onError: (e) => setToast(e.message) });

  const table = (
    <Card title={`Clusters (${d.clusters.length})`} action={
      <div className="flex flex-wrap items-center gap-2">
        <SearchInput value={q} onChange={setQ} placeholder="Search clusters…" />
        <select aria-label="Status" value={status} onChange={(e) => setStatus(e.target.value)} className="h-9 rounded-lg border border-line bg-white px-2 text-[13px]">
          <option value="">Status: All</option>{["running", "provisioning", "stopped", "error"].map((x) => <option key={x} value={x}>{tt(x)}</option>)}</select>
        <select aria-label="Type" value={kind} onChange={(e) => setKind(e.target.value)} className="h-9 rounded-lg border border-line bg-white px-2 text-[13px]">
          <option value="">Type: All</option>{Object.entries(KIND_LABEL).filter(([x]) => x !== "other").map(([x, l]) => <option key={x} value={x}>{l}</option>)}</select>
      </div>}>
      <DataTable checkbox rows={rows} rowKey={(r: any) => r.id} selected={s?.id} onRowClick={(r: any) => setSelected(r.id)} columns={[
        { key: "name", header: "Cluster Name", render: (r: any) => <span className="flex items-center gap-2 font-medium text-brand-700"><Layers className="h-4 w-4 text-brand-600" />{r.name}</span> },
        { key: "kind", header: "Type", render: (r: any) => <Badge tone={KIND_TONE[r.kind]}>{KIND_LABEL[r.kind] || r.kind}</Badge> },
        { key: "inst", header: "Instance / Nodes", render: (r: any) => `${r.instance_type || tt(r.backend)} (${r.nodes})` },
        { key: "vcpus", header: "vCPUs", align: "right", render: (r: any) => num(r.vcpus) },
        { key: "gpus", header: "GPUs", align: "right", render: (r: any) => (r.gpus ? num(r.gpus) : "–") },
        { key: "mem", header: "Memory", align: "right", render: (r: any) => gb(r.memory_gb) },
        { key: "util", header: "Utilization", render: (r: any) => r.utilization == null ? <span className="text-ink-500">–</span> : (
          <div className="flex w-28 items-center gap-2"><Progress value={r.utilization} tone="green" /><span className="w-9 text-right font-medium">{Math.round(r.utilization)}%</span></div>) },
        { key: "status", header: "Status", render: (r: any) => <StatusBadge status={r.status} /> },
        { key: "cost", header: `Cost (${days}d)`, align: "right", render: (r: any) => usd(r.cost_period) },
        { key: "act", header: "Actions", align: "center", render: (r: any) => <RowMenu items={[
          r.status === "running" ? { label: "Stop", onClick: () => run(r.id, "stop", r.name) } : { label: "Start", onClick: () => run(r.id, "start", r.name) },
          { label: "Restart", onClick: () => run(r.id, "restart", r.name), disabled: r.status !== "running" },
          { label: "Scale…", onClick: () => setScale(r) }]} /> },
      ]} />
      {act.error && <p className="mt-2 text-[13px] text-red-600">{act.error.message}</p>}
    </Card>
  );

  const util = s?.utilization;
  const monitoring = util && (
    <div className="grid gap-4 lg:grid-cols-3">
      {([["cpu", "CPU Utilization", C.blue], ["gpu", "GPU Utilization", C.purple], ["memory", "Memory Utilization", C.green]] as const).map(([key, label, color]) => (
        <Card key={key} title={label}>
          <div className="mb-1 flex items-center gap-2"><span className="text-[22px] font-bold">{util[key].current == null ? "–" : `${Math.round(util[key].current)}%`}</span>
            <Delta value={util[key].change_pp} suffix=" pp" invert={false} /></div>
          {util[key].series.some((v: any) => v != null) ? <AreaLines height={150} labels={util.hours.map(hourLabel)} yDomain={[0, 100]} yFormat={(v) => `${v}%`}
            series={[{ key: "v", label, color }]} data={{ v: util[key].series }} /> : <Empty>No {key.toUpperCase()} metrics reported.</Empty>}
        </Card>
      ))}
    </div>
  );

  const lower = s && (
    <Card className="mt-4" bodyClass="pt-0">
      <Tabs active={sub} onChange={setSub} tabs={[{ key: "monitoring", label: "Monitoring", icon: TrendingUp }, { key: "jobs", label: `Jobs (${s.jobs.length})`, icon: Server },
        { key: "events", label: "Events", icon: Activity }, { key: "config", label: "Configuration", icon: Settings2 }]} />
      {sub === "monitoring" && monitoring}
      {sub === "jobs" && <JobRows rows={s.jobs} onOpen={(id) => nav(`/compute/jobs?job=${id}`)} />}
      {sub === "events" && (s.events.length ? <ul className="divide-y divide-line text-[13px]">{s.events.map((e: any, i: number) => (
        <li key={i} className="flex flex-wrap items-center justify-between gap-2 py-2"><span><b>{tt(e.action.replace("compute.cluster_", ""))}</b> by {e.actor}
          {e.details?.nodes && <span className="text-ink-500"> · {e.details.nodes} nodes</span>}</span><span className="text-ink-500">{dateTime(e.at)}</span></li>))}</ul>
        : <Empty>No events recorded for this cluster yet.</Empty>)}
      {sub === "config" && <pre className="overflow-auto rounded-lg bg-slate-50 p-3 text-[12.5px]">{JSON.stringify({ name: s.name, backend: s.backend, instance_type: s.instance_type,
        nodes: s.nodes, vcpus: s.vcpus, gpus: s.gpus, memory_gb: s.memory_gb, hourly_cost_usd: s.hourly_cost, address: s.address, autoscaling: s.autoscaling,
        environment: s.environment, region: s.region }, null, 2)}</pre>}
    </Card>
  );

  const a = s?.autoscaling || {};
  const panel = s ? (
    <div className="space-y-4">
      <Card>
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0"><div className="flex items-center gap-2"><span className={cx("h-2.5 w-2.5 rounded-full", s.status === "running" ? "bg-green-500" : "bg-slate-400")} />
            <h2 className="truncate text-[18px] font-bold">{s.name}</h2></div>
            {s.description && <p className="mt-1 text-[13px] text-ink-700">{s.description}</p>}</div>
          <StatusBadge status={s.status} />
        </div>
        <div className="mt-3 flex flex-wrap gap-2">
          <Button className="!py-1.5" icon={Boxes} onClick={() => setScale(s)}>Scale</Button>
          {s.status === "running" ? <Button className="!py-1.5" icon={StopCircle} onClick={() => run(s.id, "stop", s.name)}>Stop</Button>
            : <Button className="!py-1.5" icon={PlayCircle} onClick={() => run(s.id, "start", s.name)}>Start</Button>}
          <Button className="!py-1.5" icon={RotateCcw} disabled={s.status !== "running"} onClick={() => run(s.id, "restart", s.name)}>Restart</Button>
        </div>
        <div className="mt-4"><KV rows={[
          ["Cluster Type", KIND_LABEL[s.kind] || s.kind, Layers], ["Backend", tt(s.backend), Server], ["Instance Type", s.instance_type || "–", Cpu],
          ["Node Count", a.enabled ? `${s.nodes} (Auto-scaled: ${a.min_nodes ?? "?"} – ${a.max_nodes ?? "?"})` : num(s.nodes), Boxes],
          ["vCPUs / GPUs", `${num(s.vcpus)} vCPUs / ${num(s.gpus)} GPUs`, Microchip], ["Memory", gb(s.memory_gb), HardDrive],
          ["Environment", s.environment || "–", Settings2], ["Cost", `${usd(s.hourly_cost, 2)}/hr · ${usd(s.cost_period)} in ${days}d`, Wallet],
          ["Created By", s.created_by?.name || "–", Info], ["Created On", dateTime(s.created_at), Timer]]} /></div>
      </Card>
      <Card title="Current Utilization">
        <div className="space-y-2.5">
          {([["CPU", util?.cpu.current, "blue", Cpu], ["GPU", util?.gpu.current, "purple", Microchip], ["Memory", util?.memory.current, "green", HardDrive],
            ["Disk", util?.disk.current, "sky", Gauge]] as const).map(([l, v, tone, I]) => (
            <div key={l} className="grid grid-cols-[90px_1fr_42px] items-center gap-2 text-[13px]">
              <span className="flex items-center gap-2 text-ink-700"><I className="h-4 w-4" />{l}</span><Progress value={v ?? 0} tone={tone} />
              <span className="text-right font-medium">{v == null ? "–" : `${Math.round(v)}%`}</span></div>))}
        </div>
      </Card>
      <Card title="Workers">
        {Object.values(s.workers || {}).length ? <ul className="space-y-2 text-[13px]">{Object.values(s.workers as Record<string, any>).map((w: any) => (
          <li key={w.name} className="flex items-start gap-2"><span className={cx("mt-1.5 h-2 w-2 shrink-0 rounded-full", w.online ? "bg-green-500" : "bg-slate-300")} />
            <div className="min-w-0"><div className="font-medium">{w.name} <span className="font-normal text-ink-500">· {w.backend}{w.version ? ` · ${w.version}` : ""}</span></div>
              <div className="truncate text-[12px] text-ink-500">{w.online ? "online" : `last seen ${w.age_s != null ? `${Math.round(w.age_s / 60)} min ago` : "–"}`}
                {(w.devices || []).length ? ` · ${(w.devices || []).map((d: any) => d.name).join(", ")}` : ""}</div></div></li>))}</ul>
          : <p className="text-[12.5px] text-ink-700">No worker has connected. Start one on the cluster's machines:<br />
            <code className="mt-1 block break-all rounded bg-slate-50 p-1.5 text-[11.5px]">mlpilot hub worker --workspace {"<ws>"} --cluster {s.name}</code></p>}
      </Card>
      <Card title="Autoscaling" action={<Toggle label="Autoscaling" on={!!a.enabled} disabled={patch.isPending}
        onChange={(on) => patch.mutate({ id: s.id, body: { autoscaling: { enabled: on, min_nodes: a.min_nodes ?? 1, max_nodes: a.max_nodes ?? Math.max(s.nodes, 1) } } },
          { onSuccess: () => setToast(`Autoscaling ${on ? "on" : "off"} for ${s.name}`), onError: (e) => setToast(e.message) })} />}>
        <div className="grid grid-cols-2 gap-2 text-[13px]"><span className="text-ink-700">Min Nodes <b className="ml-2 text-ink-900">{a.min_nodes ?? "–"}</b></span>
          <span className="text-ink-700">Max Nodes <b className="ml-2 text-ink-900">{a.max_nodes ?? "–"}</b></span></div>
        <ul className="mt-2 space-y-1.5 text-[13px] text-ink-700">
          <li className="flex items-center gap-2"><TrendingUp className="h-4 w-4" />Scale Up: CPU &gt; {a.scale_up_cpu ?? 80}% for 5 min</li>
          <li className="flex items-center gap-2"><Square className="h-4 w-4" />Scale Down: CPU &lt; {a.scale_down_cpu ?? 30}% for 10 min</li></ul>
        <p className="mt-2 text-[12px] text-ink-500">The cluster's agent applies these rules; the Hub stores them and records every change in the audit log.</p>
      </Card>
    </div>
  ) : <Card><Empty>No clusters yet. Create one to see its details.</Empty></Card>;

  return (
    <>
      <PageHeader crumbs={[{ label: "Compute", to: "/compute" }, { label: "Clusters" }]} title="Clusters"
        subtitle="Create, manage, and monitor scalable compute clusters for training, batch processing, and inference workloads."
        actions={<><PeriodSelect /><RefreshButton /><Button variant="primary" icon={Plus} onClick={() => setCreate(true)}>Create Cluster</Button></>} />
      <KpiRow cols={7}>
        <KpiCard icon={Server} label="Total Clusters" value={num(k.clusters)} extra={k.clusters_new ? <Badge tone="green">↑ +{k.clusters_new}</Badge> : null} />
        <KpiCard icon={PlayCircle} label="Running" value={num(k.running)} tone="green" />
        <KpiCard icon={Timer} label="Pending" value={num(k.pending)} tone="amber" />
        <KpiCard icon={PauseCircle} label="Stopped" value={num(k.stopped)} tone="red" />
        <KpiCard icon={Cpu} label="Total vCPUs" value={num(k.vcpus)} delta={k.vcpus_change} />
        <KpiCard icon={Microchip} label="Total GPUs" value={num(k.gpus)} delta={k.gpus_change} tone="purple" />
        <KpiCard icon={HardDrive} label="Total Memory" value={gb(k.memory_gb)} delta={k.memory_change} />
      </KpiRow>
      <Tabs active={tab} onChange={(t) => (t === "overview" ? nav("/compute") : setTab(t))} tabs={[{ key: "overview", label: "Overview", icon: Gauge },
        { key: "clusters", label: "Clusters", icon: Boxes }, { key: "autoscaling", label: "Autoscaling", icon: TrendingUp }, { key: "cost", label: "Cost & Usage", icon: Wallet }]} />
      {tab === "clusters" && (
        <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_400px]">
          <div className="min-w-0">{table}{lower}</div>
          <div className="min-w-0">{panel}</div>
        </div>
      )}
      {tab === "autoscaling" && (
        <Card title="Autoscaling by cluster">
          <DataTable rows={d.clusters} rowKey={(r: any) => r.id} columns={[{ key: "n", header: "Cluster", render: (r: any) => <b>{r.name}</b> },
            { key: "nodes", header: "Nodes", align: "right", render: (r: any) => num(r.nodes) }, { key: "st", header: "Status", render: (r: any) => <StatusBadge status={r.status} /> },
            { key: "u", header: "CPU now", align: "right", render: (r: any) => (r.utilization == null ? "–" : `${Math.round(r.utilization)}%`) },
            { key: "open", header: "", render: (r: any) => <Button className="!py-1" onClick={() => { setSelected(r.id); setTab("clusters"); }}>Open</Button> }]} />
        </Card>
      )}
      {tab === "cost" && (
        <Card title={`Cost by cluster · last ${days} days`} subtitle="(recorded job cost)">
          <div className="space-y-2.5">{[...d.clusters].sort((x: any, y: any) => y.cost_period - x.cost_period).map((r: any) => {
            const max = Math.max(...d.clusters.map((c: any) => c.cost_period), 1);
            return <div key={r.id} className="grid grid-cols-[160px_1fr_90px] items-center gap-3 text-[13px]"><span className="truncate font-medium">{r.name}</span>
              <Progress value={(r.cost_period / max) * 100} tone="purple" /><span className="text-right">{usd(r.cost_period)}</span></div>;
          })}</div>
        </Card>
      )}
      <CreateCluster open={create} onClose={() => setCreate(false)} onDone={(n) => { setCreate(false); setToast(`Cluster ${n} created`); }} />
      <ScaleModal cluster={scale} onClose={() => setScale(null)} onDone={(msg) => { setScale(null); setToast(msg); }} />
      <Toast message={toast} onClose={() => setToast(null)} />
    </>
  );
}

function ScaleModal({ cluster, onClose, onDone }: { cluster: any; onClose: () => void; onDone: (msg: string) => void }) {
  const [nodes, setNodes] = useState<number | "">("");
  const m = useAction((v: { id: string; nodes: number }) => api("POST", `/api/compute/clusters/${v.id}/action`, { action: "scale", nodes: v.nodes }));
  if (!cluster) return null;
  const n = nodes === "" ? cluster.nodes : nodes;
  const per = cluster.nodes ? { v: cluster.vcpus / cluster.nodes, g: cluster.gpus / cluster.nodes, m: cluster.memory_gb / cluster.nodes } : { v: 0, g: 0, m: 0 };
  return (
    <Modal open title={`Scale ${cluster.name}`} onClose={onClose} width={440}
      footer={<><Button onClick={onClose}>Cancel</Button><Button variant="primary" loading={m.isPending} disabled={!n || n < 1}
        onClick={() => m.mutate({ id: cluster.id, nodes: Number(n) }, { onSuccess: () => onDone(`${cluster.name} scaled to ${n} nodes`) })}>Scale</Button></>}>
      <Field label="Nodes" hint={`Now ${cluster.nodes}. Resources scale per node.`}>
        <input type="number" min={1} className={inputCls} value={n} onChange={(e) => setNodes(e.target.value === "" ? "" : Number(e.target.value))} /></Field>
      <p className="mt-3 text-[13px] text-ink-700">After scaling: {num(per.v * Number(n))} vCPUs · {num(per.g * Number(n))} GPUs · {gb(per.m * Number(n))}</p>
      {m.error && <p className="mt-2 text-[13px] text-red-600">{m.error.message}</p>}
    </Modal>
  );
}
