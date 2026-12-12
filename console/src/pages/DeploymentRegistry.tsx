import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { BarChart3, CheckCircle2, Clock, Copy, Cpu, Download, ExternalLink, Gauge, GitBranch, Globe, LayoutGrid, Layers, List,
  MoreHorizontal, Network, Play, Power, RotateCcw, Rocket, Server, Settings2, ShieldCheck, Target, Upload, Activity, FileText, Code2,
  CalendarDays } from "lucide-react";
import { useConsole, api } from "../lib/api";
import { algo, compact, date, hourLabel, metric, num, title as tt } from "../lib/format";
import { AreaLines } from "../components/charts";
import { Button, C, Card, DataTable, ErrorBox, KV, Loading, PageHeader, Select, StatusBadge, Tabs, cx, Empty } from "../components/ui";
import { Toast } from "../components/controls";
import { ModelIcon, envBadge, useDeploymentAction } from "../components/deploy";
import { DeploymentKpis } from "./Deployments";

export default function DeploymentRegistry() {
  const nav = useNavigate();
  const [selected, setSelected] = useState<string | undefined>();
  const [f, setF] = useState({ environment: "", status: "", q: "", page: 1 });
  const [view, setView] = useState<"list" | "grid">("list");
  const [tab, setTab] = useState("overview");
  const [toast, setToast] = useState<string | null>(null);
  const q = useConsole<any>("deployments", { selected, environment: f.environment, status: f.status, q: f.q, page: f.page, page_size: 8 });
  const act = useDeploymentAction();
  if (q.isLoading) return <Loading />;
  if (q.error) return <ErrorBox error={q.error} />;
  const d = q.data;
  const s = d.selected;
  const pages = Math.max(1, Math.ceil(d.total / d.page_size));
  const set = (k: string, v: any) => setF((o) => ({ ...o, [k]: v, page: k === "page" ? v : 1 }));
  const exportCsv = () => {
    const rows = [["name", "model", "version", "environment", "status", "requests_24h", "latency_p95_ms", "uptime_pct"], ...d.deployments.map((r: any) => [r.name, r.model_name, r.version, r.environment, r.status, r.requests_24h, r.latency_p95_ms, r.uptime_pct])];
    const blob = new Blob([rows.map((r) => r.join(",")).join("\n")], { type: "text/csv" });
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "deployments.csv"; a.click();
  };
  const doAct = (action: string, extra: any = {}) => s && act.mutate({ id: s.id, action, ...extra }, { onSuccess: () => setToast(`${s.name}: ${action}`), onError: (e: any) => setToast(e.message) });

  return (
    <>
      <PageHeader crumbs={[{ label: "Deployments", to: "/deployments" }, { label: "Deployment Registry" }]} title="Deployment Registry"
        subtitle="A centralized registry to manage all model deployments across environments, versions and endpoints."
        actions={<><Button icon={Download} onClick={() => nav("/deployments/new")}>Import Deployment</Button><Button icon={Upload} onClick={exportCsv}>Export</Button>
          <Button variant="primary" icon={Rocket} onClick={() => nav("/deployments/new")}>Deploy Model</Button></>} />
      <DeploymentKpis k={d.kpis} costLabel="Total Cost (Month)" />
      <div className="grid gap-4 xl:grid-cols-[1fr_540px]">
        <Card bodyClass="pt-3">
          <div className="mb-3 flex flex-wrap items-center gap-2">
            <input value={f.q} onChange={(e) => set("q", e.target.value)} placeholder="Search deployments..." className="h-9 w-52 rounded-lg border border-line px-3 text-[13px] outline-none" />
            <Select label="Environment:" value={f.environment} onChange={(v) => set("environment", v)} options={[{ value: "", label: "All" }, { value: "production", label: "Production" }, { value: "staging", label: "Staging" }, { value: "dev", label: "Development" }]} />
            <Select label="Status:" value={f.status} onChange={(v) => set("status", v)} options={[{ value: "", label: "All" }, ...["running", "paused", "failed", "archived"].map((x) => ({ value: x, label: tt(x) }))]} />
            <span className="inline-flex items-center gap-1.5 rounded-lg border border-line px-2.5 py-1.5 text-[13px]"><CalendarDays className="h-4 w-4" />Last 24h traffic</span>
            <div className="ml-auto flex rounded-lg border border-line">
              <button aria-label="List" onClick={() => setView("list")} className={cx("p-2", view === "list" && "bg-brand-600 text-white rounded-l-lg")}><List className="h-4 w-4" /></button>
              <button aria-label="Grid" onClick={() => setView("grid")} className={cx("p-2", view === "grid" && "bg-brand-600 text-white rounded-r-lg")}><LayoutGrid className="h-4 w-4" /></button>
            </div>
          </div>
          {view === "list" ? (
            <DataTable checkbox rows={d.deployments} rowKey={(r: any) => r.id} selected={s?.id} onRowClick={(r: any) => setSelected(r.id)} columns={[
              { key: "name", header: "Deployment Name", render: (r: any) => <span className="flex items-center gap-2.5"><ModelIcon modality={r.modality} /><span><span className="block font-semibold">{r.name}</span><span className="text-[12px] text-ink-500">{r.use_case || r.model_name}</span></span></span> },
              { key: "model", header: "Model/Version", render: (r: any) => <span>{algo(r.algorithm)}<span className="block text-[12px] text-ink-500">v{r.version}</span></span> },
              { key: "env", header: "Environment", render: (r: any) => envBadge(r.environment) },
              { key: "status", header: "Status", render: (r: any) => <StatusBadge status={r.status} dot /> },
              { key: "traffic", header: "Traffic (24h)", align: "right" as const, render: (r: any) => num(r.requests_24h) },
              { key: "lat", header: "Latency (p95)", align: "right" as const, render: (r: any) => r.latency_p95_ms == null ? "–" : `${r.latency_p95_ms} ms` },
              { key: "up", header: "Uptime", align: "right" as const, render: (r: any) => r.uptime_pct == null ? "–" : `${r.uptime_pct}%` },
              { key: "upd", header: "Updated", render: (r: any) => date(r.updated_at) },
              { key: "a", header: "Actions", render: (r: any) => <span className="flex gap-2"><ExternalLink className="h-4 w-4 text-ink-500" onClick={() => nav(`/deployments?selected=${r.id}`)} /><MoreHorizontal className="h-4 w-4 text-ink-500" /></span> }]} />
          ) : (
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
              {d.deployments.map((r: any) => (
                <button key={r.id} onClick={() => setSelected(r.id)} className={cx("rounded-xl border p-3 text-left", s?.id === r.id ? "border-brand-500 bg-brand-50" : "border-line")}>
                  <div className="flex items-center gap-2"><ModelIcon modality={r.modality} /><span className="font-semibold">{r.name}</span></div>
                  <div className="mt-1 text-[12.5px] text-ink-700">{algo(r.algorithm)} v{r.version}</div>
                  <div className="mt-2 flex gap-2">{envBadge(r.environment)}<StatusBadge status={r.status} dot /></div>
                  <div className="mt-2 text-[12.5px]">{num(r.requests_24h)} req · {r.latency_p95_ms ?? "–"} ms</div>
                </button>
              ))}
            </div>
          )}
          <div className="mt-3 flex items-center justify-between text-[13px] text-ink-700">
            <span>Showing {d.total ? (d.page - 1) * d.page_size + 1 : 0} – {Math.min(d.total, d.page * d.page_size)} of {d.total} deployments</span>
            <div className="flex gap-1">{Array.from({ length: pages }, (_, i) => i + 1).map((p) => <button key={p} onClick={() => set("page", p)} className={cx("h-8 min-w-8 rounded-lg px-2", p === d.page ? "bg-brand-600 text-white" : "hover:bg-slate-100")}>{p}</button>)}</div>
          </div>
        </Card>
        {s ? (
          <Card className="self-start" title={<span className="flex items-center gap-2.5"><ModelIcon modality={s.modality} className="h-8 w-8" /><span><span className="flex items-center gap-2 text-[17px]">{s.name}<StatusBadge status={s.status} dot /></span>
            <span className="block text-[12.5px] font-normal text-ink-700">{algo(s.algorithm)} (v{s.version}) | {tt(s.environment)} | Deployed: {date(s.created_at)}</span></span></span>}>
            <Tabs active={tab} onChange={setTab} tabs={[{ key: "overview", label: "Overview", icon: Gauge }, { key: "monitoring", label: "Monitoring", icon: BarChart3 }, { key: "versions", label: "Versions", icon: GitBranch },
              { key: "traffic", label: "Traffic", icon: Network }, { key: "config", label: "Configuration", icon: Settings2 }]} />
            {tab === "versions" ? (
              <DataTable dense rows={s.versions} rowKey={(r: any) => r.id} columns={[{ key: "v", header: "Version", render: (r: any) => `v${r.version}` }, { key: "s", header: "Status", render: (r: any) => <StatusBadge status={r.status} /> }, { key: "auc", header: "AUC", render: (r: any) => metric(r.metrics?.auc) }, { key: "d", header: "Deployed", render: (r: any) => date(r.deployed_at) }]} />
            ) : tab === "config" ? <pre className="overflow-auto rounded-lg bg-slate-50 p-3 text-[12px]">{JSON.stringify(s.config, null, 2)}</pre> : (
              <>
                <div className="mb-3 grid grid-cols-2 gap-2">
                  {[[CheckCircle2, "Uptime", s.uptime_pct == null ? "–" : `${s.uptime_pct}%`, "text-green-500"], [Activity, "Requests (24h)", num(s.requests_24h), "text-brand-600"],
                    [Clock, "Latency (p95)", s.latency_p95_ms == null ? "–" : `${s.latency_p95_ms} ms`, "text-violet-500"], [Gauge, "Throughput", s.throughput_per_min == null ? "–" : `~${num(s.throughput_per_min)} req/min`, "text-brand-600"]].map(([I, l, v, c]: any) => (
                    <div key={l} className="flex items-center gap-2.5 rounded-xl border border-line px-3 py-2"><I className={`h-7 w-7 ${c}`} /><div><div className="text-[12px] text-ink-700">{l}</div><div className="text-[18px] font-bold">{v}</div></div></div>
                  ))}
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <div><div className="mb-1 text-[13.5px] font-semibold">Traffic (Last 24 Hours)</div><AreaLines labels={s.traffic.hours.map(hourLabel)} height={130} dots={false} yFormat={(v) => compact(v, 0)} series={[{ key: "r", label: "Requests", color: C.blue }]} data={{ r: s.traffic.requests }} /></div>
                  <div><div className="mb-1 text-[13.5px] font-semibold">Latency (p95)</div><AreaLines labels={s.traffic.hours.map(hourLabel)} height={130} area={false} dots={false} yFormat={(v) => `${Math.round(v)}ms`} yDomain={["auto", "auto"]} series={[{ key: "l", label: "Latency", color: C.violet }]} data={{ l: s.traffic.latency }} /></div>
                </div>
                <div className="mt-3 grid gap-4 2xl:grid-cols-[1.1fr_1fr]">
                  <div><div className="mb-2 text-[13.5px] font-semibold">Deployment Details</div>
                    <KV rows={[["Endpoint", <span className="flex items-center gap-1 text-[12px] text-brand-600">{s.endpoint}<Copy className="h-3.5 w-3.5" /></span>, Globe], ["Serving Type", "Real-time (REST)", Code2],
                      ["Platform", tt(s.config?.platform || "kubernetes"), Server], ["Instances", `${num(s.instances_current)} (Auto-scale: ${num(s.config?.min_instances)} – ${num(s.config?.max_instances)})`, Layers],
                      ["Compute", `${num(s.config?.cpu)} vCPU, ${num(s.config?.memory_gb)} GB RAM`, Cpu], ["Region", s.config?.region || "–", Globe], ["SLA Uptime", s.uptime_pct == null ? "–" : `${s.uptime_pct}%`, ShieldCheck]]} /></div>
                  <div><div className="mb-2 text-[13.5px] font-semibold">Model Performance (Prod)</div>
                    <div className="grid grid-cols-2 gap-2">{[["AUC", s.metrics.auc, Target], ["Accuracy", s.metrics.accuracy, BarChart3], ["Precision", s.metrics.precision, Gauge], ["Recall", s.metrics.recall, FileText], ["F1 Score", s.metrics.f1, Activity]].map(([l, v, I]: any) => (
                      <div key={l} className="rounded-lg border border-line px-2 py-1.5"><div className="flex items-center gap-1 text-[11.5px] text-ink-700"><I className="h-3.5 w-3.5 text-brand-600" />{l}</div><div className="text-[16px] font-bold">{metric(v)}</div></div>))}</div></div>
                </div>
                <div className="mt-4 text-[13.5px] font-semibold">Quick Actions</div>
                <div className="mt-2 grid grid-cols-5 gap-2">
                  <Button className="!px-1.5 text-[12.5px]" icon={Play} onClick={() => window.open("/docs", "_blank")}>Test Endpoint</Button>
                  <Button className="!px-1.5 text-[12.5px]" icon={RotateCcw} onClick={() => nav(`/deployments/releases?deployment=${encodeURIComponent(s.name)}`)}>Update</Button>
                  <Button className="!px-1.5 text-[12.5px]" icon={Network} onClick={() => { const n = prompt("Instances", String(s.instances_current || 2)); if (n) doAct("scale", { instances: Number(n) }); }}>Scale</Button>
                  <Button className="!px-1.5 text-[12.5px]" icon={RotateCcw} onClick={() => nav(`/deployments/releases?deployment=${encodeURIComponent(s.name)}`)}>Rollback</Button>
                  <Button className="!px-1.5 text-[12.5px]" variant="danger" icon={Power} onClick={() => confirm(`Stop ${s.name}?`) && doAct("stop")}>Stop</Button>
                </div>
              </>
            )}
          </Card>
        ) : <Empty>No deployments match.</Empty>}
      </div>
      <Toast message={toast} onClose={() => setToast(null)} />
    </>
  );
}

export { api };
