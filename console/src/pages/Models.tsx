import { useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { Activity, Archive, BarChart3, Box, CalendarDays, CheckCircle2, Copy, Cpu, Database, FileText, Gauge, GitBranch, Grid2x2, Layers,
  ListChecks, MemoryStick, MoreHorizontal, Rocket, Scale, Server, Settings2, Star, Target, Upload, Wallet, Workflow, Filter, Clock } from "lucide-react";
import { useConsole } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { algo, bytes, dateTime, metric, num, title as tt, usd } from "../lib/format";
import { RocChart } from "../components/charts";
import { Badge, Button, C, Card, DataTable, ErrorBox, KpiCard, KpiRow, KV, Loading, PageHeader, Progress, StatusBadge, Tabs, cx, Empty } from "../components/ui";
import { ModelIcon } from "../components/deploy";
import { RowMenu } from "../components/controls";

export default function Models() {
  const nav = useNavigate();
  const { workspace } = useWorkspace();
  const [params] = useSearchParams();
  const [selected, setSelected] = useState<string | undefined>(params.get("model") || undefined);
  const [page, setPage] = useState(1);
  const [q, setQ] = useState("");
  const [tab, setTab] = useState("overview");
  const r = useConsole<any>("models", { selected, page, q, page_size: 6 });
  if (r.isLoading) return <Loading />;
  if (r.error) return <ErrorBox error={r.error} />;
  const d = r.data;
  const k = d.kpis;
  const s = d.selected;
  const pages = Math.max(1, Math.ceil(d.total / d.page_size));
  return (
    <>
      <PageHeader title="Models" subtitle="Manage, compare, version and deploy your trained models."
        actions={<><Button icon={Scale} onClick={() => nav("/models/compare")}>Model Compare</Button><Button icon={Upload} onClick={() => nav("/settings")}>Import Model</Button>
          <Button variant="primary" icon={Rocket} onClick={() => nav("/automl")}>Register Model</Button></>} />
      <KpiRow cols={6}>
        <KpiCard icon={Target} label="Total Models" value={num(k.total)} delta={k.total_change} />
        <KpiCard icon={Rocket} label="Production" value={num(k.production)} />
        <KpiCard icon={Layers} label="Staging" value={num(k.staging)} />
        <KpiCard icon={Archive} label="Archived" value={num(k.archived)} tone="purple" />
        <KpiCard icon={Grid2x2} label="Model Types" value={num(k.model_types)} />
        <KpiCard icon={Database} label="Total Size" value={bytes(k.total_bytes)} />
      </KpiRow>
      <div className="grid gap-4 xl:grid-cols-[290px_1fr]">
        <Card title={`Model Registry (${d.total})`} action={<Filter className="h-4 w-4 text-ink-500" />} className="self-start">
          <input value={q} onChange={(e) => { setQ(e.target.value); setPage(1); }} placeholder="Search models..." className="mb-3 h-9 w-full rounded-lg border border-line px-3 text-[13px] outline-none" />
          <ul className="space-y-1">
            {d.models.map((m: any) => (
              <li key={m.name}><button onClick={() => setSelected(m.name)} className={cx("flex w-full items-center gap-3 rounded-xl border px-3 py-2.5 text-left", s?.name === m.name ? "border-brand-200 bg-brand-50" : "border-transparent hover:bg-slate-50")}>
                <ModelIcon modality={m.modality} className="h-7 w-7 shrink-0" />
                <span className="min-w-0 flex-1"><span className="block truncate text-[14px] font-semibold">{m.name}</span><span className="block text-[12.5px] text-ink-700">{algo(m.algorithm)} · v{m.version}</span>
                  <span className="mt-1 inline-block"><StatusBadge status={m.stage} dot /></span></span><MoreHorizontal className="h-4 w-4 text-ink-500" /></button></li>
            ))}
            {d.models.length === 0 && <Empty>No models registered yet.</Empty>}
          </ul>
          <div className="mt-3 flex justify-center gap-1 text-[13px]">{Array.from({ length: pages }, (_, i) => i + 1).map((p) => <button key={p} onClick={() => setPage(p)} className={cx("h-8 min-w-8 rounded-lg px-2", p === page ? "bg-brand-600 text-white" : "hover:bg-slate-100")}>{p}</button>)}</div>
        </Card>
        {s ? (
          <div className="min-w-0 space-y-4">
            <div className="flex flex-wrap items-center gap-3">
              <ModelIcon modality={s.modality} className="h-10 w-10" />
              <div className="min-w-0 flex-1"><div className="flex items-center gap-2 text-[22px] font-bold">{s.name}<Star className="h-5 w-5 text-ink-400" /></div>
                <div className="text-[13px] text-ink-700">{algo(s.algorithm)} | Version: v{s.version}{s.project && <> | Project: {s.project}</>}</div></div>
              <StatusBadge status={s.stage} dot /><RowMenu button label={`More actions for ${s.name}`} items={[
                { label: "Compare models", onClick: () => nav("/models/compare") }, { label: "Deploy a version", onClick: () => nav("/deployments/new") },
                { label: "Open risk dossier", onClick: () => window.open(dossierUrl(workspace, s.name, s.version, "html"), "_blank", "noopener") },
                { label: "Copy model name", onClick: () => navigator.clipboard?.writeText(s.name) }]} />
            </div>
            <Tabs active={tab} onChange={setTab} tabs={[{ key: "overview", label: "Overview", icon: Gauge }, { key: "metrics", label: "Metrics", icon: BarChart3 }, { key: "artifacts", label: "Artifacts", icon: Box },
              { key: "versions", label: "Versions", icon: GitBranch }, { key: "deployment", label: "Deployment", icon: Rocket }, { key: "monitoring", label: "Monitoring", icon: Activity },
              { key: "explain", label: "Explainability", icon: Workflow }, { key: "usage", label: "Usage", icon: BarChart3 }, { key: "logs", label: "Logs", icon: FileText }]} />
            {tab === "metrics" ? (
              <div className="grid gap-4 lg:grid-cols-2">
                <Card title="Metrics">{Object.entries(s.metrics).map(([k2, v]: any) => <div key={k2} className="flex justify-between border-b border-line py-1.5 text-[14px] last:border-0"><span>{k2 === "auc" ? "AUC" : tt(k2)}</span><b>{metric(v, 4)}</b></div>)}</Card>
                <Card title="Confusion Matrix">{(s as any).confusion_matrix ? <ConfusionMatrix m={(s as any).confusion_matrix} /> : <Empty>Not recorded.</Empty>}</Card>
              </div>
            ) : tab === "versions" ? (
              <Card title="Version History"><VersionTable s={s} /></Card>
            ) : tab === "artifacts" ? (
              <div className="grid gap-4 lg:grid-cols-2">
                <Card title="Artifacts"><KV rows={[["Model artifact", bytes(s.size_bytes), Box], ["Signed", s.signed ? "Yes (Ed25519)" : "No", CheckCircle2], ["Risk", s.risk || "not reviewed", Scale]]} /></Card>
                <Card title="Model-risk dossier" subtitle="For a credit committee, model-risk team or auditor">
                  <p className="text-[13px] text-ink-700">Purpose, data, methodology, held-out performance, outcome rates by group, explainability, approvals, monitoring, limitations and a sign-off block, from what the Hub recorded. Missing facts are listed as gaps.</p>
                  <div className="mt-3 flex flex-wrap gap-2">
                    {[["Open", "html"], ["PDF", "pdf"], ["JSON", "json"]].map(([l, f]) => (
                      <a key={f} target={f === "html" ? "_blank" : undefined} rel="noreferrer" href={dossierUrl(workspace, s.name, s.version, f)}
                        className={cx("inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-[13px] font-medium", f === "html" ? "bg-brand-600 text-white hover:bg-brand-700" : "border border-line hover:bg-slate-50")}><FileText className="h-4 w-4" />{l}</a>))}
                  </div>
                  <p className="mt-2 text-[12px] text-ink-500">Supports your model-risk policy; it is not a certification of regulatory compliance.</p>
                </Card>
              </div>
            ) : ["monitoring", "deployment", "explain", "usage", "logs"].includes(tab) ? (
              <Card title={tt(tab)}>
                <p className="mb-3 text-[13.5px] text-ink-700">{({ monitoring: "Live quality, drift and alerts for this model.", deployment: s.deployment ? `Serving as ${s.deployment.name} (${s.deployment.environment}).` : "This model isn't deployed.",
                  explain: "SHAP explanations, error analysis and the model card are produced with mlpilot.evaluation (model.explain(df), model.card(df)).", usage: "Requests and latency of the deployment serving this model.",
                  logs: "Every registration, stage change, approval and deployment of this model is in the audit log." } as any)[tab]}</p>
                <Button variant="primary" onClick={() => nav(tab === "monitoring" ? `/monitoring/models` : tab === "logs" ? "/governance/audit" : s.deployment ? `/deployments?selected=${s.deployment.id}` : "/deployments/new")}>
                  {tab === "monitoring" ? "Open Model Monitoring" : tab === "logs" ? "Open Audit Log" : s.deployment ? "Open Deployment" : "Deploy Model"}</Button>
              </Card>
            ) : (
              <>
                <div className="grid gap-4 lg:grid-cols-[1fr_1.3fr_1fr]">
                  <Card title="Model Summary">
                    <KV rows={[["Algorithm", algo(s.algorithm), Cpu], ["Task", s.task ? tt(s.task) : "–", Target], ["Input Features", num(s.input_features), ListChecks], ["Model Size", bytes(s.size_bytes), Database],
                      ["Created", dateTime(s.first_created_at), CalendarDays], ["Updated", dateTime(s.updated_at), Clock]]} />
                  </Card>
                  <Card title="Performance" subtitle="(Validation)">
                    <div className="grid grid-cols-[1fr_120px] gap-3">
                      {s.roc_curve ? <RocChart height={190} curves={[{ label: `AUC = ${metric(s.metrics.auc)}`, color: C.blue, fpr: s.roc_curve.fpr, tpr: s.roc_curve.tpr }]} /> : <Empty>No ROC curve recorded.</Empty>}
                      <div className="space-y-1.5 text-[13px]">{["auc", "accuracy", "precision", "recall", "f1"].map((m) => (
                        <div key={m} className="flex justify-between"><span>{m === "auc" ? "AUC" : m === "f1" ? "F1 Score" : tt(m)}</span><Badge tone="green">{metric(s.metrics[m])}</Badge></div>))}</div>
                    </div>
                  </Card>
                  <Card title="Feature Importance" subtitle="(Top 5)">
                    <div className="space-y-3">{s.feature_importance.map((f: any) => (
                      <div key={f.feature} className="grid grid-cols-[120px_1fr_46px] items-center gap-2 text-[13px]"><span className="truncate">{f.feature}</span><Progress value={(f.importance / (s.feature_importance[0]?.importance || 1)) * 100} /><span className="text-right">{f.importance.toFixed(3)}</span></div>))}
                      {s.feature_importance.length === 0 && <Empty>Not recorded.</Empty>}</div>
                  </Card>
                </div>
                <div className="grid gap-4 lg:grid-cols-[1fr_1.3fr_1fr]">
                  <Card title="Deployment Status">
                    {s.deployment ? <>
                      <div className="mb-3 flex items-center gap-2"><CheckCircle2 className="h-5 w-5 text-green-500" /><Badge tone="green">Deployed to {tt(s.deployment.environment)}</Badge></div>
                      <KV rows={[["Endpoint", <span className="flex items-center gap-1 text-[12px] text-brand-600">{s.deployment.endpoint}<Copy className="h-3.5 w-3.5" /></span>, Server],
                        ["Latency (p95)", s.deployment.latency_p95_ms ? `${s.deployment.latency_p95_ms} ms` : "–", Gauge], ["Throughput", s.deployment.throughput_per_min ? `${num(s.deployment.throughput_per_min)} req/min` : "–", Activity],
                        ["Uptime", s.deployment.uptime_pct ? `${s.deployment.uptime_pct}%` : "–", CheckCircle2], ["Instances", `${s.deployment.instances ?? "–"}${s.deployment.autoscale ? " (Auto-scale)" : ""}`, Settings2]]} />
                    </> : <div className="text-[13.5px] text-ink-700">Not deployed. <button onClick={() => nav("/deployments/new")} className="font-semibold text-brand-600">Deploy it →</button></div>}
                  </Card>
                  <Card title="Model Lineage">
                    {/* the lineage is one line of stages: it scrolls inside the card on narrow screens */}
                    <div className="-mx-4 flex items-center justify-between gap-1 overflow-x-auto px-4 pb-1">
                      {s.lineage.map((n: any, i: number) => {
                        const I = ({ dataset: Database, pipeline: Settings2, model: Box, deployment: Rocket } as any)[n.kind];
                        return (
                          <div key={i} className="flex flex-1 items-center gap-1">
                            <div className={cx("flex-1 rounded-xl border px-1.5 py-3 text-center", n.kind === "model" ? "border-brand-500 bg-brand-50" : "border-line")}>
                              <I className="mx-auto mb-1 h-6 w-6 text-brand-600" /><div className="text-[12.5px] font-semibold">{tt(n.kind)}</div><div className="truncate text-[11.5px] text-ink-700">{n.label}</div></div>
                            {i < s.lineage.length - 1 && <span className="text-ink-500">→</span>}
                          </div>
                        );
                      })}
                    </div>
                  </Card>
                  <Card title="Resource & Cost">
                    <KV rows={[["Compute", s.resources.compute || "–", Cpu], ["Memory", s.resources.memory || "–", MemoryStick], ["Storage", bytes(s.resources.storage_bytes), Database],
                      ["Monthly Cost", s.resources.monthly_cost ? `~${usd(s.resources.monthly_cost, 2)}` : "–", Wallet]]} />
                  </Card>
                </div>
                <div className="grid gap-4 lg:grid-cols-[1fr_1.3fr]">
                  <Card title="Recent Predictions">
                    <DataTable dense rows={s.recent_predictions} rowKey={(r: any) => r.ts} empty="No predictions reported by a deployment yet." columns={[
                      { key: "i", header: "#", render: (r: any) => s.recent_predictions.indexOf(r) + 1 },
                      { key: "p", header: "Prediction", render: (r: any) => <Badge tone={r.prediction === "1" ? "red" : "green"}>{r.prediction === "1" ? "1 (Yes)" : r.prediction === "0" ? "0 (No)" : r.prediction}</Badge> },
                      { key: "c", header: "Probability", render: (r: any) => metric(r.confidence) }, { key: "t", header: "Timestamp", render: (r: any) => dateTime(r.ts) }]} />
                  </Card>
                  <Card title="Version History" action={<button onClick={() => setTab("versions")} className="text-[13px] font-semibold text-brand-600">View All Versions →</button>}><VersionTable s={s} /></Card>
                </div>
              </>
            )}
          </div>
        ) : <Empty>Register a model to see it here.</Empty>}
      </div>
    </>
  );
}

function VersionTable({ s }: { s: any }) {
  return <DataTable dense rows={s.versions} rowKey={(r: any) => String(r.version)} columns={[
    { key: "v", header: "Version", render: (r: any) => `v${r.version}` }, { key: "st", header: "Status", render: (r: any) => <StatusBadge status={r.stage} dot /> },
    { key: "auc", header: "AUC", render: (r: any) => metric(r.metrics?.auc) }, { key: "c", header: "Created", render: (r: any) => dateTime(r.created_at) },
    { key: "n", header: "Notes", render: (r: any) => <span className="text-ink-700">{r.description || "–"}</span> }]} />;
}

function ConfusionMatrix({ m }: { m: number[][] }) {
  const max = Math.max(...m.flat());
  return (
    <div className="inline-grid gap-1" style={{ gridTemplateColumns: `80px repeat(${m.length}, 80px)` }}>
      <span />{m.map((_, j) => <span key={j} className="text-center text-[12px] text-ink-700">pred {j}</span>)}
      {m.map((row, i) => [<span key={`l${i}`} className="self-center text-[12px] text-ink-700">actual {i}</span>, ...row.map((v, j) => (
        <span key={`${i}${j}`} className="grid h-14 place-items-center rounded-md text-[14px] font-semibold" style={{ background: `rgba(37,99,235,${0.12 + (v / max) * 0.75})`, color: v / max > 0.5 ? "white" : "#0f172a" }}>{v}</span>))])}
    </div>
  );
}

function dossierUrl(ws: string, name: string, version: number, format: string) {
  return `/api/workspaces/${encodeURIComponent(ws)}/models/${encodeURIComponent(name)}/versions/${version}/risk-dossier?format=${format}`;
}
