import { useMemo, useState } from "react";
import { AlertTriangle, BarChart3, CheckCircle2, Clock, Database, FileText, Gauge, Layers, Lightbulb, Monitor, Play, Plus, Settings2,
  Smartphone, Sparkles, Target, UserPlus, Users, XCircle, Zap } from "lucide-react";
import { useNavigate } from "react-router-dom";
import { useConsole, useAction, api, wsPath, useHub } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { compact, dayLabel, num, title as tt } from "../lib/format";
import { Density, StackedBars } from "../components/charts";
import { Badge, Button, C, Card, DataTable, Delta, Donut, ErrorBox, KpiCard, KpiRow, Legend, Level, Loading, PageHeader, Select,
  Sparkline, Tabs, Empty } from "../components/ui";
import { Field, inputCls, Modal, PeriodSelect, RefreshButton, Toast } from "../components/controls";

const SEG_ICON: Record<string, any> = { "New Users": UserPlus, "Returning Users": Users, Mobile: Smartphone, Web: Monitor };

/** Train-vs-production density of one feature (equal-width histogram when numeric, categories otherwise). */
export function FeatureDistribution({ dist, height = 200 }: { dist: any; height?: number }) {
  if (!dist) return <Empty>No drift report yet.</Empty>;
  if (dist.hist) return <Density x={dist.hist.x} a={dist.hist.reference} b={dist.hist.current} height={height} xLabel={dist.feature} xFormat={(v) => compact(v, 0)} />;
  const labels = (dist.labels || []).map((l: string) => (l.length > 12 ? l.slice(0, 11) + "…" : l));
  return <StackedBars stacked={false} labels={labels} height={height} barSize={14} yFormat={(v) => `${Math.round(v * 100)}%`}
    series={[{ key: "reference", label: "Training (Baseline)", color: C.blue }, { key: "current", label: "Production (Current)", color: C.purple }]}
    data={{ reference: dist.reference, current: dist.current }} />;
}

export const sparkOf = (f: any) => (f?.hist ? { a: f.hist.reference, b: f.hist.current } : { a: f?.reference, b: f?.current });

export default function Drift() {
  const { days } = useWorkspace();
  const nav = useNavigate();
  const [tab, setTab] = useState("overview");
  const [dataset, setDataset] = useState<string | undefined>();
  const [feature, setFeature] = useState<string | undefined>();
  const [create, setCreate] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const q = useConsole<any>("drift", { days, dataset, feature });
  if (q.isLoading) return <Loading />;
  if (q.error) return <ErrorBox error={q.error} />;
  const d = q.data;
  const k = d.kpis;
  const typeTotal = Object.values(d.by_type as Record<string, number>).reduce((a, b) => a + b, 0);
  const TYPE_COLOR: Record<string, string> = { data: C.blue, feature: C.purple, prediction: C.sky };

  return (
    <>
      <PageHeader crumbs={[{ label: "Monitoring", to: "/monitoring/models" }, { label: "Drift Detection" }]} title="Drift Detection"
        subtitle="Identify and analyze data drift, feature drift, and prediction drift for your datasets and models."
        actions={<><PeriodSelect /><RefreshButton /><Button variant="primary" icon={Plus} onClick={() => setCreate(true)}>Create Drift Monitor</Button></>} />
      <KpiRow cols={7}>
        <KpiCard icon={Database} label="Monitored Entities" value={num(k.monitored)} delta={k.monitored_change} />
        <KpiCard icon={CheckCircle2} label="No Drift" value={num(k.no_drift)} />
        <KpiCard icon={AlertTriangle} label="Moderate Drift" value={num(k.moderate)} tone="amber" />
        <KpiCard icon={XCircle} label="High Drift" value={num(k.high)} tone="red" />
        <KpiCard icon={BarChart3} label="Drifted Datasets" value={num(k.drifted_datasets)} delta={k.drifted_datasets_change} invert />
        <KpiCard icon={Zap} label="Drifted Models" value={num(k.drifted_models)} delta={k.drifted_models_change} invert />
        <KpiCard icon={Clock} label="Avg. PSI (Features)" value={k.avg_psi == null ? "–" : k.avg_psi.toFixed(2)} delta={k.avg_psi_change} invert />
      </KpiRow>
      <Tabs active={tab} onChange={setTab} tabs={[{ key: "overview", label: "Overview", icon: Gauge }, { key: "data", label: "Data Drift", icon: Database },
        { key: "feature", label: "Feature Drift", icon: Target }, { key: "prediction", label: "Prediction Drift", icon: Layers },
        { key: "analysis", label: "Drift Analysis", icon: Sparkles }, { key: "thresholds", label: "Thresholds", icon: BarChart3 },
        { key: "reports", label: "Reports", icon: FileText }, { key: "config", label: "Configuration", icon: Settings2 }]} />
      {tab === "thresholds" || tab === "config" || tab === "reports" ? (
        <Card title={tt(tab)}><p className="max-w-3xl text-[14px] leading-relaxed text-ink-700">{tab === "thresholds"
          ? "Population Stability Index levels: below 0.10 low, 0.10–0.25 moderate, 0.25 and above high. A chi-square test, unseen categories (≥5%) and missing-rate jumps (≥10 points) also raise the level. High drift creates an alert."
          : tab === "reports" ? `${d.entities.length} entities have reports. Every report stores per-feature PSI, JS distance, p-value and both histograms (GET /api/drift/reports/{id}).`
          : "Drift monitors compare a reference dataset version (usually the training data) with a newer one. Schedule them from a pipeline with POST /api/workspaces/{ws}/drift/reports."}</p></Card>
      ) : (
        <>
          <div className="mb-4 grid gap-4 xl:grid-cols-[1fr_1.2fr_1fr_0.95fr]">
            <Card title="Drift Summary">
              <div className="flex items-center gap-3">
                <Donut size={130} thickness={18} data={[{ name: "n", value: d.summary.none, color: C.green }, { name: "m", value: d.summary.moderate, color: C.amber }, { name: "h", value: d.summary.high, color: C.red }]}
                  center={<div><div className="text-[24px] font-bold leading-none">{k.monitored}</div><div className="text-[12px] text-ink-700">Monitored</div></div>} />
                <Legend className="flex-1" items={[["No Drift", d.summary.none, C.green], ["Moderate Drift", d.summary.moderate, C.amber], ["High Drift", d.summary.high, C.red]].map(([l, v, c]: any) => ({ label: `${l} – ${v} (${k.monitored ? ((v / k.monitored) * 100).toFixed(1) : 0}%)`, color: c }))} />
              </div>
            </Card>
            <Card title="Drift Trend" subtitle={`(Last ${days} Days)`}>
              <StackedBars labels={d.trend.days.map(dayLabel)} height={160} barSize={20}
                series={[{ key: "none", label: "No Drift", color: C.green }, { key: "moderate", label: "Moderate Drift", color: "#facc15" }, { key: "high", label: "High Drift", color: C.red }]} data={d.trend} />
            </Card>
            <Card title="Drift by Type">
              <div className="flex items-center gap-3">
                <Donut size={130} thickness={18} data={Object.entries(d.by_type).map(([t, v]) => ({ name: t, value: v as number, color: TYPE_COLOR[t] || C.slate }))}
                  center={<div><div className="text-[24px] font-bold leading-none">{typeTotal}</div><div className="text-[12px] text-ink-700">Drifted</div></div>} />
                <Legend className="flex-1" items={Object.entries(d.by_type).map(([t, v]: any) => ({ label: `${tt(t)} Drift – ${v} (${((v / (typeTotal || 1)) * 100).toFixed(1)}%)`, color: TYPE_COLOR[t] || C.slate }))} />
              </div>
            </Card>
            {d.alert ? (
              <section className="rounded-xl border border-red-200 bg-red-50/70 p-4">
                <h3 className="mb-3 flex items-center gap-2 text-[16px] font-semibold text-red-600"><AlertTriangle className="h-5 w-5" />High Drift Detected</h3>
                <dl className="grid grid-cols-[80px_1fr] gap-y-1.5 text-[13.5px]">
                  <dt className="text-ink-700">Dataset:</dt><dd className="font-medium">{d.alert.dataset}</dd>
                  <dt className="text-ink-700">Feature:</dt><dd className="font-medium">{d.alert.feature}</dd>
                  <dt className="text-ink-700">PSI:</dt><dd className="font-semibold text-red-600">{d.alert.psi.toFixed(2)} (High)</dd>
                  <dt className="text-ink-700">Change:</dt><dd>{d.alert.change == null ? "first report" : <Delta value={d.alert.change} invert />}</dd>
                </dl>
                <Button className="mt-3 w-full" onClick={() => { setDataset(d.alert.dataset); setFeature(d.alert.feature); }}>Investigate</Button>
              </section>
            ) : <Card title="Drift status"><div className="flex items-center gap-2 text-[14px]"><CheckCircle2 className="h-6 w-6 text-green-500" />No high drift right now.</div></Card>}
          </div>
          <div className="mb-4 grid gap-4 xl:grid-cols-[1fr_1.15fr_0.8fr]">
            <Card title="Top Drifting Datasets" action={<span className="text-[13px] text-ink-500">{d.entities.length} entities</span>}>
              <DataTable dense rows={d.entities.filter((e: any) => tab === "overview" || tab === "analysis" || e.drift_type === tab).slice(0, 8)} rowKey={(r: any) => r.name}
                selected={d.selected} onRowClick={(r: any) => { setDataset(r.name); setFeature(undefined); }} columns={[
                  { key: "name", header: "Dataset", render: (r: any) => <span className="flex items-center gap-2"><Database className="h-4 w-4 text-brand-600" />{r.name}</span> },
                  { key: "type", header: "Drift Type", render: (r: any) => `${tt(r.drift_type)} Drift` },
                  { key: "psi", header: "PSI Score", render: (r: any) => <Badge tone={r.level === "high" ? "red" : r.level === "moderate" ? "amber" : "gray"}>{r.psi.toFixed(2)}</Badge> },
                  { key: "change", header: "Change", render: (r: any) => r.change == null ? <span className="text-ink-500">new</span> : <span className={r.change > 0 ? "text-red-600" : "text-green-600"}>{r.change > 0 ? "↑" : "↓"} {Math.abs(r.change)}%</span> },
                  { key: "level", header: "Status", render: (r: any) => <Level level={r.level} /> }]} />
            </Card>
            <Card title="Top Drifting Features" subtitle={d.selected ? `(${d.selected})` : ""}>
              <DataTable dense rows={d.features.slice(0, 6)} rowKey={(r: any) => r.feature} onRowClick={(r: any) => setFeature(r.feature)}
                selected={d.distribution?.feature} columns={[
                  { key: "feature", header: "Feature" }, { key: "psi", header: "PSI Score", render: (r: any) => r.psi.toFixed(2) },
                  { key: "level", header: "Drift Level", render: (r: any) => <Level level={r.level} /> },
                  { key: "dist", header: "Distribution (Train vs Prod)", render: (r: any) => { const s = sparkOf(r); return <Sparkline a={s.a} b={s.b} />; } }]} />
            </Card>
            <Card title="Key Insights" className="bg-gradient-to-b from-white to-blue-50/40">
              <ul className="space-y-2.5 text-[13.5px]">{d.insights.map((t: string, i: number) => <li key={i} className="flex gap-2"><Lightbulb className="mt-0.5 h-4 w-4 shrink-0 text-brand-600" />{t}</li>)}</ul>
            </Card>
          </div>
          <div className="grid gap-4 xl:grid-cols-[1.1fr_1fr_0.8fr]">
            <Card title="Feature Distribution Comparison" action={d.distribution && <Select label="Feature:" value={d.distribution.feature} onChange={setFeature}
              options={(d.distribution.features || d.features.map((f: any) => f.feature)).map((f: string) => ({ value: f, label: f }))} />}>
              <FeatureDistribution dist={d.distribution} />
              {d.distribution && <div className="mt-2 flex justify-center"><Badge tone={d.distribution.level === "high" ? "red" : d.distribution.level === "moderate" ? "amber" : "green"}>PSI: {d.distribution.psi.toFixed(2)} ({tt(d.distribution.level === "none" ? "low" : d.distribution.level)} Drift)</Badge></div>}
            </Card>
            <Card title="Drift Analysis by Segment">
              <DataTable dense rows={d.segments} rowKey={(r: any) => r.segment} empty="No segment column on this report." columns={[
                { key: "segment", header: "Segment", render: (r: any) => { const I = SEG_ICON[r.segment] || Users; return <span className="flex items-center gap-2"><I className="h-4 w-4 text-brand-600" />{r.segment}</span>; } },
                { key: "psi", header: "PSI Score", render: (r: any) => r.psi.toFixed(2) }, { key: "level", header: "Drift Level", render: (r: any) => <Level level={r.level} /> },
                { key: "change", header: "Change", render: (r: any) => r.change == null ? "–" : <span className={r.change > 0 ? "text-red-600" : "text-green-600"}>{r.change > 0 ? "↑" : "↓"} {Math.abs(r.change)}%</span> }]} />
            </Card>
            <Card title="Recommended Actions">
              <ul className="space-y-2.5 text-[13.5px]">{d.actions.map((t: string, i: number) => <li key={i} className="flex gap-2"><CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-green-500" />{t}</li>)}
                {d.actions.length === 0 && <li className="text-ink-500">Nothing to do.</li>}</ul>
              <Button className="mt-4 w-full text-brand-600" icon={Play} onClick={() => nav("/pipelines")}>Create Retraining Pipeline</Button>
            </Card>
          </div>
        </>
      )}
      <CreateMonitor open={create} onClose={() => setCreate(false)} onDone={(m) => { setCreate(false); setToast(m); }} />
      <Toast message={toast} onClose={() => setToast(null)} />
    </>
  );
}

function CreateMonitor({ open, onClose, onDone }: { open: boolean; onClose: () => void; onDone: (m: string) => void }) {
  const { workspace } = useWorkspace();
  const ds = useHub<any[]>(open ? "/api/workspaces/{ws}/datasets" : null);
  const [refName, setRefName] = useState("");
  const [curName, setCurName] = useState("");
  const refDetail = useHub<any>(refName ? `/api/datasets/${ds.data?.find((x) => x.name === refName)?.id}` : null);
  const curDetail = useHub<any>(curName ? `/api/datasets/${ds.data?.find((x) => x.name === curName)?.id}` : null);
  const [f, setF] = useState({ ref: "", cur: "", entity_name: "", entity_kind: "dataset", drift_type: "data", segment_column: "" });
  const set = (k: string, v: string) => setF((o) => ({ ...o, [k]: v }));
  const m = useAction(() => api("POST", wsPath(workspace, "/drift/reports"), { reference_dataset_id: f.ref, current_dataset_id: f.cur,
    entity_name: f.entity_name || null, entity_kind: f.entity_kind, drift_type: f.drift_type, segment_column: f.segment_column || null }));
  const versions = (det: any) => (det?.versions || []).map((v: any) => ({ value: v.id, label: `v${v.version} · ${num(v.rows)} rows` }));
  const cols = useMemo(() => Object.keys(curDetail.data?.schema || {}), [curDetail.data]);
  return (
    <Modal open={open} onClose={onClose} title="Create drift monitor" width={620} footer={<><Button onClick={onClose}>Cancel</Button>
      <Button variant="primary" disabled={!f.ref || !f.cur} loading={m.isPending} onClick={() => m.mutate(undefined, { onSuccess: (r: any) => onDone(`Drift ${r.level} (PSI ${r.psi.toFixed(2)}) for ${r.entity}`) })}>Compute drift</Button></>}>
      <div className="grid grid-cols-2 gap-3">
        <Field label="Reference dataset" hint="Usually the training data"><select className={inputCls} value={refName} onChange={(e) => { setRefName(e.target.value); set("ref", ""); }}><option value="">Select…</option>{(ds.data || []).map((x) => <option key={x.id}>{x.name}</option>)}</select></Field>
        <Field label="Version"><select className={inputCls} value={f.ref} onChange={(e) => set("ref", e.target.value)}><option value="">Select…</option>{versions(refDetail.data).map((o: any) => <option key={o.value} value={o.value}>{o.label}</option>)}</select></Field>
        <Field label="Current dataset" hint="The newer data to compare"><select className={inputCls} value={curName} onChange={(e) => { setCurName(e.target.value); set("cur", ""); }}><option value="">Select…</option>{(ds.data || []).map((x) => <option key={x.id}>{x.name}</option>)}</select></Field>
        <Field label="Version"><select className={inputCls} value={f.cur} onChange={(e) => set("cur", e.target.value)}><option value="">Select…</option>{versions(curDetail.data).map((o: any) => <option key={o.value} value={o.value}>{o.label}</option>)}</select></Field>
        <Field label="Monitored entity" hint="Defaults to the current dataset's name"><input className={inputCls} value={f.entity_name} onChange={(e) => set("entity_name", e.target.value)} /></Field>
        <Field label="Entity kind"><select className={inputCls} value={f.entity_kind} onChange={(e) => set("entity_kind", e.target.value)}><option value="dataset">Dataset</option><option value="model">Model inputs / outputs</option></select></Field>
        <Field label="Drift type"><select className={inputCls} value={f.drift_type} onChange={(e) => set("drift_type", e.target.value)}><option value="data">Data drift</option><option value="feature">Feature drift</option><option value="prediction">Prediction drift</option></select></Field>
        <Field label="Segment column (optional)"><select className={inputCls} value={f.segment_column} onChange={(e) => set("segment_column", e.target.value)}><option value="">None</option>{cols.map((c) => <option key={c}>{c}</option>)}</select></Field>
      </div>
      {m.error && <p className="mt-3 text-[13px] text-red-600">{m.error.message}</p>}
    </Modal>
  );
}
