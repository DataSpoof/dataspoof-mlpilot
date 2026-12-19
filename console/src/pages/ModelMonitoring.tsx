import { useState } from "react";
import { AlertTriangle, Box, CheckCircle2, Cpu, Database, FileText, Gauge, Info, Layers, ListChecks, Monitor, Settings2, Smartphone,
  Target, TrendingUp, UserPlus, Users, Zap, Activity, Server, BarChart3 } from "lucide-react";
import { api, useAction, useHub, useConsole, wsPath } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { ago, algo, bytes, compact, date, dayLabel, metric, num, title as tt } from "../lib/format";
import { AreaLines, Density, DualLines, StackedBars } from "../components/charts";
import { Badge, Button, C, Card, DataTable, ErrorBox, KpiCard, KpiRow, KV, Level, Loading, PageHeader, Select, Sparkline, StatusBadge, Tabs,
  Empty, InlineLegend } from "../components/ui";
import { Field, inputCls, Modal, PeriodSelect, RefreshButton, Toast } from "../components/controls";
import { sparkOf } from "./Drift";

function PsiScale({ value }: { value: number | null }) {
  const pos = value == null ? 0 : Math.min(100, (value / 0.5) * 100);
  return (
    <div className="mt-3">
      <div className="relative h-2.5 rounded-full" style={{ background: "linear-gradient(90deg,#22c55e 0%,#22c55e 20%,#facc15 20%,#facc15 50%,#ef4444 50%)" }}>
        {value != null && <span className="absolute -top-1 h-4.5 w-1 rounded bg-ink-900" style={{ left: `calc(${pos}% - 2px)`, height: 18 }} />}
      </div>
      <div className="mt-1 flex justify-between text-[11.5px] text-ink-500"><span>0</span><span>0.1</span><span>0.25</span><span>0.5+</span></div>
    </div>
  );
}

const SEG_ICON: Record<string, any> = { "New Users": UserPlus, "Returning Users": Users, Mobile: Smartphone, Web: Monitor };

const CASE_FIELDS: [string, string, string][] = [
  ["value_true_positive", "Value of a correct positive", "e.g. a churner kept by an offer"],
  ["cost_false_positive", "Cost of a false positive", "e.g. an offer to someone who'd have stayed"],
  ["cost_false_negative", "Cost of a false negative", "e.g. a churner missed"],
  ["value_true_negative", "Value of a correct negative", "usually 0"],
];

/** What the model is worth per day, what a drop is costing, and whether retraining pays back. */
function BusinessValue({ model }: { model: string }) {
  const q = useHub<any>(`/api/workspaces/{ws}/models/${encodeURIComponent(model)}/value`);
  const [edit, setEdit] = useState(false);
  const [f, setF] = useState<Record<string, any>>({});
  const [toast, setToast] = useState<string | null>(null);
  const save = useAction((body: any, ws: string) => api("PUT", wsPath(ws, `/models/${encodeURIComponent(model)}/business`), body));
  const retrain = useAction((_: void, ws: string) => api("POST", wsPath(ws, `/models/${encodeURIComponent(model)}/retrain`)));
  const v = q.data;
  const cur = v?.currency || "USD";
  const money = (x: number | null | undefined) => (x == null ? "–" : `${x < 0 ? "−" : ""}${Math.abs(x).toLocaleString(undefined, { maximumFractionDigits: 2 })} ${cur}`);
  const open = () => { setF({ currency: "USD", horizon_days: 30, predictions_per_day: "", value_true_positive: 0, cost_false_positive: 0, cost_false_negative: 0, value_true_negative: 0, ...(v?.case || {}) }); setEdit(true); };
  const submit = () => save.mutate({ ...f, predictions_per_day: f.predictions_per_day === "" || f.predictions_per_day == null ? null : +f.predictions_per_day,
    ...Object.fromEntries(CASE_FIELDS.map(([k]) => [k, +f[k] || 0])), horizon_days: +f.horizon_days || 30 }, { onSuccess: () => { setEdit(false); q.refetch(); } });
  return (
    <Card title="Business Value & Retraining" subtitle="The model's decisions in money: value per day, what a drop costs, and whether retraining pays back."
      action={<Button onClick={open}>{v?.configured ? "Edit values" : "Set values"}</Button>}>
      {q.isLoading ? <Loading /> : !v?.configured || v.message ? <p className="text-[13px] text-ink-600">{v?.message}</p> : (
        <div className="grid gap-4 lg:grid-cols-[1fr_1fr_1.3fr]">
          <div>
            <div className="text-[12px] text-ink-500">Value per day (validated model)</div>
            <div className="text-[22px] font-bold">{money(v.value_per_day)}</div>
            <div className="text-[12px] text-ink-500">{num(v.volume_per_day)} predictions/day from {v.volume_source}</div>
          </div>
          <div>
            <div className="text-[12px] text-ink-500">Value per day now</div>
            <div className={`text-[22px] font-bold ${v.loss_per_day > 0 ? "text-red-600" : "text-green-700"}`}>{money(v.current_value_per_day)}</div>
            <div className="text-[12px] text-ink-500">{v.loss_per_day > 0 ? <>losing <b className="text-red-600">{money(v.loss_per_day)}</b> a day to degradation</> : "no measurable loss"}</div>
          </div>
          <div className={`rounded-lg border px-3 py-2.5 text-[13px] ${v.action === "retrain" ? "border-amber-200 bg-amber-50" : "border-green-200 bg-green-50"}`}>
            <div className="mb-1 flex items-center justify-between gap-2"><b>{v.action === "retrain" ? "Retrain" : "Keep monitoring"}</b>
              {v.action === "retrain" && <Button variant="primary" loading={retrain.isPending} onClick={() => retrain.mutate(undefined as any, {
                onSuccess: (r: any) => setToast(`Retraining (${r.how}) as job ${String(r.id).slice(0, 8)}`), onError: (e: any) => setToast(e.message) })}>Retrain now</Button>}</div>
            <div className="text-ink-700">{v.advice}</div>
          </div>
          {v.series?.length > 1 && <div className="lg:col-span-3"><AreaLines labels={v.series.map((x: any) => dayLabel(x.day))} height={150} yFormat={(x) => compact(x, 0)}
            series={[{ key: "value_per_day", label: `Value per day (${cur})`, color: C.green }]} data={{ value_per_day: v.series.map((x: any) => x.value_per_day) }} /></div>}
        </div>
      )}
      <Modal open={edit} title={`What ${model}'s decisions are worth`} onClose={() => setEdit(false)} width={620}
        footer={<><Button onClick={() => setEdit(false)}>Cancel</Button><Button variant="primary" loading={save.isPending} onClick={submit}>Save</Button></>}>
        <div className="grid grid-cols-2 gap-3">
          {CASE_FIELDS.map(([k, label, hint]) => <Field key={k} label={label} hint={hint}><input type="number" className={inputCls} value={f[k] ?? 0} onChange={(e) => setF({ ...f, [k]: e.target.value })} /></Field>)}
          <Field label="Predictions per day" hint="Blank: the production deployment's request rate"><input type="number" min={0} className={inputCls} value={f.predictions_per_day ?? ""} onChange={(e) => setF({ ...f, predictions_per_day: e.target.value })} /></Field>
          <Field label="Retraining must pay back within (days)"><input type="number" min={1} max={365} className={inputCls} value={f.horizon_days ?? 30} onChange={(e) => setF({ ...f, horizon_days: e.target.value })} /></Field>
          <Field label="Currency"><input className={inputCls} maxLength={8} value={f.currency ?? "USD"} onChange={(e) => setF({ ...f, currency: e.target.value })} /></Field>
        </div>
        {save.error && <p className="mt-2 text-[13px] text-red-600">{save.error.message}</p>}
      </Modal>
      <Toast message={toast} onClose={() => setToast(null)} />
    </Card>
  );
}

export default function ModelMonitoring() {
  const { days } = useWorkspace();
  const [model, setModel] = useState<string | undefined>();
  const [m, setM] = useState("auc");
  const [tab, setTab] = useState("overview");
  const q = useConsole<any>("model-monitoring", { days, model, metric: m });
  if (q.isLoading) return <Loading />;
  if (q.error) return <ErrorBox error={q.error} />;
  const d = q.data;
  if (!d.selected) return <><PageHeader title="Model Monitoring" crumbs={[{ label: "Monitoring" }, { label: "Model Monitoring" }]} /><Empty>No production models yet: promote a model to production to monitor it.</Empty></>;
  const k = d.kpis;
  const h = d.header;
  const pd = d.prediction_distribution;
  const kv = (x: any, digits = 3) => (x.value == null ? "–" : metric(x.value, digits));

  return (
    <>
      <PageHeader crumbs={[{ label: "Monitoring", to: "/monitoring/models" }, { label: "Model Monitoring" }]} title="Model Monitoring"
        subtitle="Track the health, performance, and drift of a deployed model in production."
        actions={<><PeriodSelect /><RefreshButton /><Button variant="primary" icon={Settings2} onClick={() => setTab("config")}>Configure Monitor</Button></>} />
      <div className="mb-4 grid gap-3 rounded-2xl border border-line bg-white p-3.5 shadow-card sm:grid-cols-3 xl:grid-cols-[1.4fr_repeat(5,1fr)]">
        <div className="flex min-w-0 items-center gap-3 sm:col-span-3 xl:col-span-1"><Box className="h-8 w-8 shrink-0 text-brand-600" />
          <select aria-label="Model" value={d.selected} onChange={(e) => setModel(e.target.value)} className="min-w-0 flex-1 bg-transparent text-[17px] font-bold outline-none">{d.models.map((x: string) => <option key={x}>{x}</option>)}</select>
          <Badge tone="green">Production</Badge></div>
        {[["Model Version", `v${h.version}`], ["Deployment", h.deployment || "–"], ["Model Type", algo(h.algorithm)], ["Environment", <Badge tone="green">{tt(h.environment)}</Badge>],
          ["Live Since", h.live_since ? `${date(h.live_since)} (${h.live_days}d)` : "–"]].map(([l, v]: any) => (
          <div key={l} className="min-w-0 border-l border-line pl-3"><div className="text-[12.5px] text-ink-500">{l}</div><div className="truncate text-[15px] font-semibold">{v}</div></div>
        ))}
      </div>
      <Tabs active={tab} onChange={setTab} tabs={[{ key: "overview", label: "Overview", icon: Gauge }, { key: "performance", label: "Performance", icon: TrendingUp },
        { key: "data", label: "Data Monitoring", icon: Database }, { key: "drift", label: "Drift Detection", icon: Layers }, { key: "predictions", label: "Predictions", icon: Target },
        { key: "alerts", label: "Alerts & Incidents", icon: AlertTriangle }, { key: "logs", label: "Logs", icon: FileText }, { key: "config", label: "Configuration", icon: Settings2 }]} />
      <KpiRow cols={8}>
        <KpiCard icon={Target} label="AUC" value={kv(k.auc)} delta={k.auc.change} tone="pink" />
        <KpiCard icon={CheckCircle2} label="Accuracy" value={kv(k.accuracy)} delta={k.accuracy.change} />
        <KpiCard icon={CheckCircle2} label="Precision" value={kv(k.precision)} delta={k.precision.change} />
        <KpiCard icon={Activity} label="Recall" value={kv(k.recall)} delta={k.recall.change} />
        <KpiCard icon={CheckCircle2} label="F1 Score" value={kv(k.f1)} delta={k.f1.change} />
        <KpiCard icon={Zap} label="Latency (p95)" value={k.latency_p95_ms.value == null ? "–" : `${k.latency_p95_ms.value} ms`} delta={k.latency_p95_ms.change} invert />
        <KpiCard icon={AlertTriangle} label="Error Rate" value={k.error_rate.value == null ? "–" : `${k.error_rate.value}%`} delta={k.error_rate.change} invert tone="red" />
        <KpiCard icon={Server} label="Requests" value={compact(k.requests.value, 2)} delta={k.requests.change} />
      </KpiRow>
      <div className="mb-4 grid gap-4 xl:grid-cols-[1.3fr_0.9fr_0.9fr_1fr]">
        <Card title="Model Performance Trend" action={<Select label="Metric:" value={m} onChange={setM} options={["auc", "accuracy", "precision", "recall", "f1"].map((x) => ({ value: x, label: x.toUpperCase() === "F1" ? "F1" : tt(x).replace("Auc", "AUC") }))} />}>
          <AreaLines labels={d.trend.days.map(dayLabel)} height={170} series={[{ key: "v", label: m.toUpperCase(), color: C.blue }]} data={{ v: d.trend.values }} yFormat={(v) => v.toFixed(2)} yDomain={["auto", "auto"]} />
        </Card>
        {[["Data Drift (PSI)", d.data_drift.psi, "data drift"], ["Model Drift", d.model_drift.psi, "model drift"]].map(([t, v, l]: any) => (
          <Card key={t} title={t}>
            <div className="flex items-center gap-3"><span className="text-[28px] font-bold">{v == null ? "–" : v.toFixed(2)}</span>{v != null && <Level level={v >= 0.25 ? "high" : v >= 0.1 ? "moderate" : "low"} />}</div>
            <PsiScale value={v} />
            <div className="mt-3 flex items-center justify-center gap-1.5 rounded-lg bg-slate-50 py-1.5 text-[12.5px]">
              {v == null ? "No report yet" : v < 0.25 ? <><CheckCircle2 className="h-4 w-4 text-green-500" />No significant {l}</> : <><AlertTriangle className="h-4 w-4 text-red-500" />Significant {l}</>}</div>
          </Card>
        ))}
        <Card title="Model Health" className={d.health.healthy ? "bg-green-50/50" : "bg-amber-50/50"}>
          <div className="flex items-center gap-2"><CheckCircle2 className={d.health.healthy ? "h-8 w-8 text-green-500" : "h-8 w-8 text-amber-500"} /><span className="text-[22px] font-bold">{d.health.healthy ? "Healthy" : "Attention"}</span></div>
          <p className="mt-2 text-[13px] text-ink-700">{d.health.text}</p>
        </Card>
      </div>
      <div className="mb-4 grid gap-4 xl:grid-cols-[1.3fr_1.4fr_1fr]">
        <Card title="Prediction Distribution" action={<InlineLegend items={[{ label: `Current (v${h.version})`, color: C.blue }, { label: "Baseline", color: C.purple }]} />}>
          {pd?.hist ? <Density x={pd.hist.x} a={pd.hist.current} b={pd.hist.reference} aLabel="Current" bLabel="Baseline" height={180} xLabel="Predicted probability" xFormat={(v) => v.toFixed(1)} />
            : pd ? <StackedBars stacked={false} labels={pd.labels} height={180} series={[{ key: "current", label: "Current", color: C.blue }, { key: "reference", label: "Baseline", color: C.purple }]} data={pd} />
              : <Empty>No prediction drift report yet.</Empty>}
        </Card>
        <Card title="Latency & Throughput" action={<InlineLegend items={[{ label: "Latency (p95)", color: C.blue }, { label: "Throughput (req/min)", color: C.violet }]} />}>
          <DualLines labels={d.latency_throughput.days.map(dayLabel)} a={d.latency_throughput.latency} b={d.latency_throughput.throughput} aLabel="Latency (ms)" bLabel="Throughput (req/min)" height={180} bFormat={(v) => compact(v, 0)} />
        </Card>
        <Card title="Model Details">
          <KV rows={[["Algorithm", algo(d.details.algorithm), Cpu], ["Use Case", d.details.use_case || "–", Target], ["Input Features", num(d.details.input_features), ListChecks],
            ["Model Size", bytes(d.details.size_bytes), Database], ["Artifact", <span className="break-all text-[12px] text-brand-600">{d.details.artifact}</span>, FileText]]} />
        </Card>
      </div>
      <div className="grid gap-4 xl:grid-cols-[1.3fr_1.4fr_1fr]">
        <Card title="Feature Drift" subtitle="(Top 5)">
          <DataTable dense rows={d.feature_drift} rowKey={(r: any) => r.feature} empty="No feature drift report for this model." columns={[
            { key: "feature", header: "Feature" }, { key: "psi", header: "PSI Score", render: (r: any) => r.psi.toFixed(2) },
            { key: "level", header: "Status", render: (r: any) => <Level level={r.level} /> },
            { key: "d", header: "Distribution (Current vs Baseline)", render: (r: any) => { const s = sparkOf(r); return <Sparkline a={s.b} b={s.a} />; } }]} />
        </Card>
        <Card title="Performance by Segment">
          <DataTable dense rows={d.segments} rowKey={(r: any) => r.segment} empty="No segment metrics reported." columns={[
            { key: "segment", header: "Segment", render: (r: any) => { const I = SEG_ICON[r.segment] || BarChart3; return <span className="flex items-center gap-2"><I className="h-4 w-4 text-brand-600" />{r.segment}</span>; } },
            { key: "auc", header: "AUC", render: (r: any) => metric(r.auc) }, { key: "f1", header: "F1 Score", render: (r: any) => metric(r.f1) },
            { key: "psi", header: "Drift (PSI)", render: (r: any) => metric(r.psi, 2) },
            { key: "status", header: "Status", render: (r: any) => <StatusBadge status={r.status === "healthy" ? "healthy" : r.status === "low" ? "low" : "high"} label={tt(r.status)} /> }]} />
        </Card>
        <Card title={`Recent Alerts (${d.alerts.length})`}>
          <ul className="space-y-3 text-[13px]">
            {d.alerts.map((a: any) => (
              <li key={a.id} className="flex items-start gap-2.5">
                {a.severity === "critical" || a.severity === "high" ? <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-red-500" /> : a.severity === "medium" ? <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-500" /> : <Info className="mt-0.5 h-4 w-4 shrink-0 text-blue-500" />}
                <span className="min-w-0 flex-1">{a.title}</span><span className="shrink-0 text-ink-500">{ago(a.at)}</span>
              </li>
            ))}
            {d.alerts.length === 0 && <li className="text-ink-500">No alerts for this model.</li>}
          </ul>
        </Card>
      </div>
      <div className="mt-4"><BusinessValue model={d.selected} /></div>
    </>
  );
}
