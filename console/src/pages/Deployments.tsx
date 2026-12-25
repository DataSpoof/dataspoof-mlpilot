import { useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { Activity, AlertCircle, BarChart3, CheckCircle2, Clock, Code2, Copy, Cpu, FileText, FlaskConical, Gauge, GitBranch, Globe, Layers,
  LineChart, MemoryStick, Network, Pause, Play, Power, RotateCcw, Rocket, Server, Settings2, Target, Trash2, TrendingDown,
  TrendingUp, Upload, Wallet, Zap, Filter } from "lucide-react";
import { useConsole } from "../lib/api";
import { algo, compact, date, dateTime, hourLabel, metric, num, title as tt, usd } from "../lib/format";
import { DualLines } from "../components/charts";
import { Badge, Button, C, Card, DataTable, ErrorBox, KpiCard, KpiRow, KV, Loading, PageHeader, Progress, Ring, StatusBadge, Tabs,
  InlineLegend, Empty } from "../components/ui";
import { RowMenu, Toast } from "../components/controls";
import { DeploymentList, EndpointBox, ModelIcon, useDeploymentAction } from "../components/deploy";
import { DeploymentKeys } from "../components/security";

/** KPI row shared by Deployments, Registry and Serving. */
export function DeploymentKpis({ k, costLabel = "Est. Monthly Cost" }: { k: any; costLabel?: string }) {
  return (
    <KpiRow cols={8}>
      <KpiCard icon={Rocket} label="Total Deployments" value={num(k.total)} delta={k.total_change} />
      <KpiCard icon={Play} label="Running" value={num(k.running)} />
      <KpiCard icon={Layers} label="Staging" value={num(k.staging)} />
      <KpiCard icon={Pause} label="Paused" value={num(k.paused)} tone="purple" />
      <KpiCard icon={AlertCircle} label="Failed" value={num(k.failed)} tone="red" />
      <KpiCard icon={Network} label="Total Requests (24h)" value={compact(k.requests_24h, 2)} delta={k.requests_change} />
      <KpiCard icon={Clock} label="Avg. Latency" value={k.latency_ms == null ? "–" : `${k.latency_ms} ms`} delta={k.latency_change} invert />
      <KpiCard icon={Wallet} label={costLabel} value={usd(k.monthly_cost, 2)} />
    </KpiRow>
  );
}

/** The deployment detail used by Deployments overview and Model Serving. */
export function DeploymentDetail({ s, variant = "deployments", onToast }: { s: any; variant?: "deployments" | "serving"; onToast: (m: string) => void }) {
  const nav = useNavigate();
  const act = useDeploymentAction();
  const [tab, setTab] = useState("overview");
  if (!s) return <Empty>No deployments yet. Use Deploy Model to create one.</Empty>;
  const cfg = s.config || {};
  const m = s.metrics || {};
  const doAct = (action: string, extra: any = {}) => act.mutate({ id: s.id, action, ...extra }, { onSuccess: () => onToast(`${s.name}: ${action}`), onError: (e: any) => onToast(e.message) });
  const hk = s.traffic.hours.map(hourLabel);
  return (
    <div className="min-w-0 space-y-4">
      <div className="flex flex-wrap items-center gap-3">
        <ModelIcon modality={s.modality} className="h-10 w-10" />
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2 text-[21px] font-bold">{s.name}<StatusBadge status={s.status} /></div>
          <div className="text-[13px] text-ink-700">{s.project && <>Project: {s.project} | </>}Model: {algo(s.algorithm)} (v{s.version}) | Environment: {tt(s.environment)} | Deployed: {dateTime(s.created_at)}</div>
        </div>
        <RowMenu button label={`More actions for ${s.name}`} items={[
          { label: "Copy endpoint URL", onClick: () => { navigator.clipboard?.writeText(s.endpoint || ""); onToast("Endpoint copied"); }, disabled: !s.endpoint },
          { label: "View logs", onClick: () => setTab("logs") }, { label: "Scaling", onClick: () => setTab("scaling") },
          { label: "Version history", onClick: () => setTab("versions") }]} />
        <Button icon={Play} onClick={() => window.open("/docs#/default", "_blank")}>{variant === "serving" ? "Test Endpoint" : "Test"}</Button>
        <Button icon={RotateCcw} onClick={() => nav(`/deployments/releases?deployment=${encodeURIComponent(s.name)}`)}>Update</Button>
        {variant === "serving" ? <Button icon={Network} onClick={() => { const n = prompt("Instances", String(s.instances_current || 2)); if (n) doAct("scale", { instances: Number(n) }); }}>Scale</Button>
          : <Button icon={RotateCcw} onClick={() => nav(`/deployments/releases?deployment=${encodeURIComponent(s.name)}`)}>Rollback</Button>}
        {s.status === "paused" ? <Button icon={Play} onClick={() => doAct("resume")}>Resume</Button> : <Button variant="danger" icon={Power} onClick={() => confirm(`Stop ${s.name}?`) && doAct("stop")}>Stop</Button>}
      </div>
      <Tabs active={tab} onChange={setTab} tabs={[{ key: "overview", label: "Overview", icon: Gauge }, { key: "api", label: "API & Endpoints", icon: Code2 },
        { key: "traffic", label: "Traffic", icon: BarChart3 }, { key: "scaling", label: "Scaling", icon: Layers }, { key: "monitoring", label: "Monitoring", icon: LineChart },
        { key: "logs", label: "Logs", icon: FileText }, { key: "versions", label: "Versions", icon: GitBranch }, ...(variant === "deployments" ? [{ key: "ab", label: "A/B Testing", icon: FlaskConical }] : []),
        { key: "config", label: "Configuration", icon: Settings2 }]} />
      {tab === "overview" || tab === "traffic" || tab === "monitoring" ? (
        <>
          <div className="grid gap-4 lg:grid-cols-2 2xl:grid-cols-[0.95fr_1.5fr_1.15fr]">
            {variant === "deployments" ? (
              <Card title="Deployment Health">
                <div className="flex items-center gap-4">
                  <Ring value={s.uptime_pct ?? 0} color={C.green} size={120} thickness={12}><div><div className="text-[19px] font-bold leading-none">{s.uptime_pct == null ? "–" : `${s.uptime_pct}%`}</div><div className="text-[12px] text-ink-700">Uptime</div></div></Ring>
                  <ul className="min-w-0 space-y-2 whitespace-nowrap text-[13px]">{[["model_serving", "Model Serving"], ["api_endpoint", "API Endpoint"], ["auto_scaling", "Auto Scaling"], ["health_checks", "Health Checks"], ["monitoring_alerts", "Monitoring & Alerts"]].map(([k, l]) => (
                    <li key={k} className="flex items-center gap-2"><CheckCircle2 className={s.health_checks[k] ? "h-4 w-4 text-green-500" : "h-4 w-4 text-slate-300"} />{l}</li>))}</ul>
                </div>
              </Card>
            ) : (
              <Card title="Endpoint" action={<Badge tone="green">{s.status === "running" ? "Active" : tt(s.status)}</Badge>}><div className="mb-1 text-[12.5px] text-ink-700">Endpoint (REST API)</div><EndpointBox endpoint={s.endpoint} name={s.name} /></Card>
            )}
            <Card className="lg:col-span-2 lg:row-start-2 2xl:col-span-1 2xl:row-start-auto" title="Live Traffic" subtitle="(last 24 hours)" action={<InlineLegend items={[{ label: "Requests", color: C.blue }, { label: "Latency (ms)", color: C.violet }]} />}>
              <DualLines labels={hk} a={s.traffic.requests} b={s.traffic.latency} aLabel="Requests" bLabel="Latency (ms)" height={170} aFormat={(v) => compact(v, 0)} />
            </Card>
            <Card title={variant === "serving" ? "Performance" : "Model Performance (Prod)"}>
              <div className="grid grid-cols-3 gap-2">
                {[["AUC", m.auc, Target], ["Accuracy", m.accuracy, BarChart3], [variant === "serving" ? "F1 Score" : "Precision", variant === "serving" ? m.f1 : m.precision, Activity],
                  [variant === "serving" ? "Precision" : "Recall", variant === "serving" ? m.precision : m.recall, Gauge], [variant === "serving" ? "Recall" : "F1", variant === "serving" ? m.recall : m.f1, FileText],
                  ...(variant === "serving" ? [["Latency (p95)", s.latency_p95_ms, Zap]] : [])].map(([l, v, I]: any) => (
                  <div key={l} className="rounded-xl border border-line px-2.5 py-2"><div className="flex items-center gap-1.5 text-[12px] text-ink-700"><I className="h-4 w-4 text-brand-600" />{l}</div>
                    <div className="text-[18px] font-bold">{v == null ? "–" : l.startsWith("Latency") ? `${v} ms` : metric(v)}</div></div>
                ))}
              </div>
            </Card>
          </div>
          <div className="grid gap-4 lg:grid-cols-[1.05fr_1fr_1fr]">
            {variant === "deployments" ? (
              <Card title="Endpoint & Access"><div className="mb-1 text-[12.5px] text-ink-700">REST API Endpoint</div><EndpointBox endpoint={s.endpoint} name={s.name} /></Card>
            ) : (
              <Card title="Deployment Details"><DeploymentDetailsKV s={s} /></Card>
            )}
            {variant === "deployments" ? <Card title="Infrastructure & Resources"><DeploymentDetailsKV s={s} /></Card> : (
              <Card title="Traffic & Usage">
                <div className="grid grid-cols-2 gap-3 text-[13px]">
                  {[[Network, "Total Requests (24h)", num(s.requests_24h)], [CheckCircle2, "Success Rate", s.success_rate == null ? "–" : `${s.success_rate}%`],
                    [AlertCircle, "Error Rate", s.error_rate == null ? "–" : `${(s.error_rate * 100).toFixed(2)}%`], [Gauge, "Throughput", s.throughput_per_min == null ? "–" : `${num(s.throughput_per_min)} req/min`]].map(([I, l, v]: any) => (
                    <div key={l} className="flex gap-2"><I className="mt-0.5 h-5 w-5 text-brand-600" /><div><div className="text-ink-700">{l}</div><div className="text-[17px] font-bold">{v}</div></div></div>
                  ))}
                </div>
              </Card>
            )}
            <Card title="Auto Scaling" action={<Badge tone="green">{cfg.autoscaling === false ? "Disabled" : variant === "serving" ? "Configured" : "Enabled"}</Badge>}>
              <KV rows={[["Min Instances", num(cfg.min_instances), Layers], ["Max Instances", num(cfg.max_instances), Layers], ["Current Instances", num(s.instances_current), Server],
                ["Scale Up", `${tt(cfg.scaling_metric || "cpu")} > ${cfg.target_threshold ?? 70}% for 2 min`, TrendingUp], ["Scale Down", `${tt(cfg.scaling_metric || "cpu")} < ${Math.round((cfg.target_threshold ?? 70) * 0.43)}% for 5 min`, TrendingDown]]} />
            </Card>
          </div>
          <div className="grid gap-4 lg:grid-cols-[1.4fr_1.05fr_1fr]">
            <Card title={variant === "serving" ? "Recent Inference Requests" : "Recent Requests"}>
              <DataTable dense rows={s.recent_requests} rowKey={(r: any) => r.ts} empty="No requests reported yet." columns={[
                { key: "ts", header: "Timestamp", render: (r: any) => dateTime(r.ts) }, { key: "status", header: "Status", render: (r: any) => <Badge tone={r.status < 400 ? "green" : "red"}>✓ {r.status}</Badge> },
                { key: "lat", header: "Latency", render: (r: any) => `${r.latency_ms} ms` },
                { key: "pred", header: "Prediction", render: (r: any) => <Badge tone={r.prediction === "1" ? "red" : "green"}>{r.prediction === "1" ? "1 (Yes)" : r.prediction === "0" ? "0 (No)" : r.prediction}</Badge> },
                { key: "conf", header: "Confidence", render: (r: any) => metric(r.confidence, 2) }]} />
            </Card>
            {variant === "serving" ? (
              <Card title="Resource Utilization">
                <div className="space-y-3">
                  {[["CPU", s.resources.cpu, Cpu, "purple"], ["Memory", s.resources.mem, MemoryStick, "green"], ["GPU", s.resources.gpu, Zap, "blue"], ["Network", s.resources.net, Globe, "sky"]].map(([l, v, I, t]: any) => (
                    <div key={l} className="grid grid-cols-[90px_1fr_44px] items-center gap-2 text-[13px]"><span className="flex items-center gap-2"><I className="h-4 w-4 text-ink-500" />{l}</span><Progress value={v ?? 0} tone={t} /><span className="text-right font-medium">{v == null ? "0%" : `${Math.round(v)}%`}</span></div>
                  ))}
                </div>
              </Card>
            ) : <VersionHistory s={s} />}
            {variant === "serving" ? <VersionHistory s={s} /> : (
              <Card title="Deployment Actions">
                <div className="grid grid-cols-2 gap-2">
                  <Button icon={Upload} onClick={() => nav(`/deployments/releases?deployment=${encodeURIComponent(s.name)}`)}>Update Model</Button>
                  <Button icon={RotateCcw} onClick={() => nav(`/deployments/releases?deployment=${encodeURIComponent(s.name)}`)}>Rollback</Button>
                  <Button icon={Copy} onClick={() => nav("/deployments/new")}>Clone Deployment</Button>
                  <Button icon={FlaskConical} onClick={() => nav("/deployments/ab-testing")}>A/B Test</Button>
                  <Button icon={FileText} onClick={() => setTab("logs")}>View Logs</Button>
                  <Button variant="danger" icon={Trash2} onClick={() => confirm(`Retire ${s.name}? It stops serving.`) && doAct("stop")}>Delete</Button>
                </div>
              </Card>
            )}
          </div>
        </>
      ) : tab === "api" ? <div className="space-y-4"><Card title="API & Endpoints"><EndpointBox endpoint={s.endpoint} name={s.name} /><p className="mt-3 text-[13px] text-ink-700">On the Hub: GET shows the model and an example request, POST scores records. Authenticate with a deployment key below (X-API-Key), or a Hub token. A standalone model server (mlpilot serve) answers POST /predict with its own AC_API_KEY.</p></Card><DeploymentKeys name={s.name} /></div>
        : tab === "versions" ? <VersionHistory s={s} />
        : tab === "logs" ? <Card title="Request log"><DataTable dense rows={s.recent_requests} rowKey={(r: any) => r.ts} empty="No requests reported." columns={[{ key: "ts", header: "Time", render: (r: any) => dateTime(r.ts) }, { key: "status", header: "Status" }, { key: "latency_ms", header: "Latency (ms)" }, { key: "prediction", header: "Prediction" }, { key: "confidence", header: "Confidence", render: (r: any) => metric(r.confidence, 3) }]} /></Card>
        : tab === "scaling" ? <Card title="Scaling"><DeploymentDetailsKV s={s} /></Card>
        : <Card title="Configuration"><pre className="overflow-auto rounded-lg bg-slate-50 p-3 text-[12px]">{JSON.stringify(cfg, null, 2)}</pre></Card>}
    </div>
  );
}

function DeploymentDetailsKV({ s }: { s: any }) {
  const cfg = s.config || {};
  return (
    <KV rows={[["Serving Type", ({ realtime: "Real-time (REST)", batch: "Batch", serverless: "Serverless" } as any)[cfg.serving_type || "realtime"], Code2],
      ["Platform", ({ kubernetes: "Kubernetes (EKS)", sagemaker: "AWS SageMaker", azureml: "Azure ML", docker: "Self-hosted (Docker)" } as any)[cfg.platform || "kubernetes"], Server],
      ["Instances", `${num(s.instances_current || cfg.min_instances)} (Auto-scale: ${num(cfg.min_instances)} – ${num(cfg.max_instances)})`, Layers],
      ["Compute", `${num(cfg.cpu)} vCPU, ${num(cfg.memory_gb)} GB RAM per instance`, Cpu], ["GPU", cfg.gpu ? `${cfg.gpu}` : "–", Zap],
      ["Region", cfg.region || "–", Globe], ["SLA Uptime", <Badge tone="green">{s.uptime_pct == null ? "–" : `${s.uptime_pct}%`}</Badge>, CheckCircle2]]} />
  );
}

function VersionHistory({ s }: { s: any }) {
  const nav = useNavigate();
  return (
    <Card title="Version History" action={<button onClick={() => nav(`/deployments/releases?deployment=${encodeURIComponent(s.name)}`)} className="text-[13px] font-semibold text-brand-600">View All Versions →</button>}>
      <DataTable dense rows={s.versions} rowKey={(r: any) => r.id} columns={[
        { key: "version", header: "Version", render: (r: any) => `v${r.version}` }, { key: "status", header: "Status", render: (r: any) => <StatusBadge status={r.status === "running" ? r.environment : r.status} dot /> },
        { key: "deployed", header: "Deployed", render: (r: any) => date(r.deployed_at) }, { key: "auc", header: "AUC", render: (r: any) => metric(r.metrics?.auc) },
        { key: "notes", header: "Notes", render: (r: any) => <span className="text-ink-700">{r.notes || (r.status === "running" ? "Current" : "–")}</span> }]} />
    </Card>
  );
}

export default function Deployments() {
  const nav = useNavigate();
  const [params] = useSearchParams();
  const [selected, setSelected] = useState<string | undefined>(params.get("selected") || undefined);
  const [page, setPage] = useState(1);
  const [toast, setToast] = useState<string | null>(null);
  const q = useConsole<any>("deployments", { selected, page_size: 100 });
  if (q.isLoading) return <Loading />;
  if (q.error) return <ErrorBox error={q.error} />;
  const d = q.data;
  return (
    <>
      <PageHeader title="Deployments" subtitle="Deploy and manage models in production, staging and testing environments."
        actions={<><Button icon={Layers} onClick={() => nav("/deployments/new")}>Deployment Templates</Button><Button icon={Server} onClick={() => nav("/compute")}>Infrastructure</Button>
          <Button variant="primary" icon={Rocket} onClick={() => nav("/deployments/new")}>Deploy Model</Button></>} />
      <DeploymentKpis k={d.kpis} />
      <div className="grid gap-4 xl:grid-cols-[290px_1fr]">
        <Card title={`Deployments (${d.all.length})`} action={<Filter className="h-4 w-4 text-ink-500" />} className="self-start">
          <DeploymentList items={d.all} selected={d.selected?.id} onSelect={setSelected} page={page} setPage={setPage} />
        </Card>
        <DeploymentDetail s={d.selected} onToast={setToast} />
      </div>
      <Toast message={toast} onClose={() => setToast(null)} />
    </>
  );
}
