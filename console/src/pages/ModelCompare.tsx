import { useState } from "react";
import { BarChart3, Cpu, Database, FileText, Gauge, Grid3x3, Layers, LineChart, ListChecks, MemoryStick, Plus, Target, Timer, Trophy, Upload, Wallet,
  X, Zap } from "lucide-react";
import { useConsole } from "../lib/api";
import { algo, bytes, duration, metric, usd, title as tt } from "../lib/format";
import { RocChart, StackedBars } from "../components/charts";
import { Badge, Button, C, Card, DataTable, ErrorBox, Loading, PageHeader, Progress, Tabs, cx, Empty, InlineLegend, Select } from "../components/ui";
import { Modal } from "../components/controls";

const COLORS = [C.blue, C.green, C.amber, C.purple, C.pink];

export default function ModelCompare() {
  const [versions, setVersions] = useState<string | undefined>();
  const [task, setTask] = useState<string | undefined>();
  const [tab, setTab] = useState("overview");
  const [fiModel, setFiModel] = useState(0);
  const [adding, setAdding] = useState(false);
  const q = useConsole<any>("models/compare", { versions, task });
  if (q.isLoading) return <Loading />;
  if (q.error) return <ErrorBox error={q.error} />;
  const d = q.data;
  const rows: any[] = d.models;
  const cur = rows.map((r) => `${r.name}:${r.version}`);
  const k = d.kpis;
  const metrics = ["auc", "accuracy", "precision", "recall", "f1"].filter((m) => rows.some((r) => r.metrics[m] != null));
  const fi = rows[fiModel]?.feature_importance || [];
  const exportReport = () => {
    const lines = [["model", "version", "algorithm", ...metrics, "train_seconds", "size_bytes", "monthly_cost"], ...rows.map((r) => [r.name, r.version, r.algorithm, ...metrics.map((m) => r.metrics[m] ?? ""), r.train_seconds ?? "", r.size_bytes ?? "", r.monthly_cost ?? ""])];
    const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([lines.map((l) => l.join(",")).join("\n")], { type: "text/csv" })); a.download = "model-comparison.csv"; a.click();
  };

  return (
    <>
      <PageHeader crumbs={[{ label: "Models", to: "/models" }, { label: "Model Compare" }]} title="Model Compare" subtitle="Compare multiple models across metrics, performance, cost and resources."
        actions={<><Button icon={Plus} onClick={() => setAdding(true)}>Add Model</Button>
          <Select value={task || ""} onChange={(v) => { setTask(v || undefined); setVersions(undefined); }} options={[{ value: "", label: "All tasks" }, ...d.tasks.map((t: string) => ({ value: t, label: tt(t) }))]} />
          <Button variant="primary" icon={Upload} onClick={exportReport}>Export Report</Button></>} />
      <div className="mb-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
        {rows.map((r, i) => (
          <div key={`${r.name}${r.version}`} className="flex items-center gap-3 rounded-xl border border-line bg-white px-3 py-2.5 shadow-card">
            <input type="checkbox" readOnly checked className="h-4 w-4 accent-brand-600" /><span className="h-8 w-1.5 rounded" style={{ background: COLORS[i] }} />
            <span className="min-w-0 flex-1"><span className="flex items-center gap-2 font-semibold">{algo(r.algorithm)}{k.best?.name === r.name && <Badge tone="green">Best</Badge>}</span><span className="block truncate text-[12.5px] text-ink-700">{r.name} v{r.version}</span></span>
            {rows.length > 1 && <button aria-label="Remove" onClick={() => setVersions(cur.filter((c) => c !== `${r.name}:${r.version}`).join(","))}><X className="h-4 w-4 text-ink-500" /></button>}
          </div>
        ))}
        {rows.length < 5 && <button onClick={() => setAdding(true)} className="rounded-xl border border-dashed border-line py-2.5 text-center text-[13.5px] font-semibold text-ink-700 hover:border-brand-500"><Plus className="mx-auto h-4 w-4" />Add Model<span className="block text-[12px] font-normal text-ink-500">(up to 5 models)</span></button>}
      </div>
      <Tabs active={tab} onChange={setTab} tabs={[{ key: "overview", label: "Overview", icon: Gauge }, { key: "metrics", label: "Metric Comparison", icon: BarChart3 }, { key: "roc", label: "ROC / PR Curve", icon: LineChart },
        { key: "cm", label: "Confusion Matrix", icon: Grid3x3 }, { key: "fi", label: "Feature Importance", icon: ListChecks }, { key: "cost", label: "Resource & Cost", icon: Wallet },
        { key: "pred", label: "Predictions", icon: FileText }, { key: "details", label: "Model Details", icon: FileText }]} />
      {rows.length === 0 ? <Empty>Register models to compare them.</Empty> : (
        <>
          <div className="mb-4 grid gap-3 sm:grid-cols-3 xl:grid-cols-6">
            <div className="rounded-xl border border-line bg-white px-4 py-3 shadow-card"><div className="flex items-center gap-2 text-[13px] text-ink-700"><Trophy className="h-5 w-5 text-brand-600" />Best Model</div>
              <div className="text-[17px] font-bold">{k.best ? `${algo(k.best.algorithm)} (v${k.best.version})` : "–"}</div>{k.best && <Badge tone="green">{k.best.metric.toUpperCase()}: {metric(k.best.value)}</Badge>}</div>
            {[[Target, "Accuracy (Best)", k.accuracy, (v: number) => metric(v)], [BarChart3, "F1 Score (Best)", k.f1, (v: number) => metric(v)], [Zap, "Training Time (Fastest)", k.fastest, (v: number) => duration(v)],
              [Database, "Model Size (Smallest)", k.smallest, (v: number) => bytes(v)], [Wallet, "Est. Monthly Cost (Lowest)", k.cheapest, (v: number) => usd(v, 2)]].map(([I, l, x, fmt]: any) => (
              <div key={l} className="rounded-xl border border-line bg-white px-4 py-3 shadow-card"><div className="flex items-center gap-2 text-[13px] text-ink-700"><I className="h-5 w-5 text-brand-600" />{l}</div>
                <div className="text-[22px] font-bold">{x ? fmt(x.value) : "–"}</div>{x && <span className="text-[12px] text-ink-500">({algo(x.algorithm)})</span>}</div>
            ))}
          </div>
          {(tab === "overview" || tab === "metrics" || tab === "roc" || tab === "details") && (
            <div className="mb-4 grid gap-4 xl:grid-cols-[1.5fr_1fr]">
              <Card title="Model Comparison" subtitle="(Validation Set)">
                <DataTable rows={rows} rowKey={(r: any) => `${r.name}${r.version}`} columns={[
                  { key: "i", header: "#", render: (r: any) => rows.indexOf(r) + 1 },
                  { key: "model", header: "Model", render: (r: any) => <span className="font-medium">{algo(r.algorithm)} <span className="text-ink-500">(v{r.version})</span></span> },
                  ...metrics.map((m) => ({ key: m, header: `${m === "auc" ? "AUC" : m === "f1" ? "F1" : tt(m)} ↑`, render: (r: any) => <span className={cx(r.metrics[m] === Math.max(...rows.map((x) => x.metrics[m] ?? -1)) && "font-bold text-green-700")}>{metric(r.metrics[m])}</span> })),
                  { key: "t", header: "Train Time", render: (r: any) => duration(r.train_seconds) }, { key: "s", header: "Model Size", render: (r: any) => bytes(r.size_bytes) }]} />
              </Card>
              <Card title="ROC Curve" subtitle="(Comparison)">
                {rows.some((r) => r.roc_curve) ? <RocChart curves={rows.filter((r) => r.roc_curve).map((r) => ({ label: `${algo(r.algorithm)} (AUC = ${metric(r.metrics.auc)})`, color: COLORS[rows.indexOf(r)], fpr: r.roc_curve.fpr, tpr: r.roc_curve.tpr }))} />
                  : <Empty>No ROC curves recorded for these models.</Empty>}
                <InlineLegend items={rows.filter((r) => r.roc_curve).map((r) => ({ label: `${algo(r.algorithm)} (AUC = ${metric(r.metrics.auc)})`, color: COLORS[rows.indexOf(r)] }))} />
              </Card>
            </div>
          )}
          <div className="grid gap-4 xl:grid-cols-3">
            {(tab === "overview" || tab === "metrics") && (
              <Card title="Metric Comparison" subtitle="(Higher is Better)" action={<InlineLegend items={rows.map((r, i) => ({ label: algo(r.algorithm), color: COLORS[i] }))} />}>
                <StackedBars stacked={false} barSize={14} height={220} labels={metrics.map((m) => (m === "auc" ? "AUC" : m === "f1" ? "F1" : tt(m)))} yFormat={(v) => v.toFixed(2)}
                  series={rows.map((r, i) => ({ key: `m${i}`, label: algo(r.algorithm), color: COLORS[i] }))}
                  data={Object.fromEntries(rows.map((r, i) => [`m${i}`, metrics.map((m) => r.metrics[m] ?? 0)]))} />
              </Card>
            )}
            {(tab === "overview" || tab === "cost") && (
              <Card title="Resource Usage" subtitle="(Training)">
                {[["RAM Usage (GB)", "ram_gb", MemoryStick], ["CPU Usage (%)", "cpu_pct", Cpu], ["GPU Memory (GB)", "gpu_memory_gb", Layers]].map(([l, key, I]: any) => {
                  const max = Math.max(1, ...rows.map((r) => r.resources[key] ?? 0));
                  return (
                    <div key={key} className="mb-3 grid grid-cols-[120px_1fr] gap-3 text-[13px]"><span className="flex items-center gap-2 text-ink-700"><I className="h-4 w-4" />{l}</span>
                      <div className="space-y-1">{rows.map((r, i) => <div key={i} className="flex items-center gap-2"><div className="h-2.5 rounded" style={{ width: `${((r.resources[key] ?? 0) / max) * 80}%`, background: COLORS[i], minWidth: 2 }} /><span className="text-[11.5px]">{r.resources[key] ?? "–"}</span></div>)}</div></div>
                  );
                })}
                <p className="text-[11.5px] text-ink-500">Measured on the training process (CPU time / wall time, resident memory).</p>
              </Card>
            )}
            {(tab === "overview" || tab === "fi") && (
              <Card title="Feature Importance Comparison" subtitle="(Top 5)" action={<select value={fiModel} onChange={(e) => setFiModel(+e.target.value)} className="rounded-lg border border-line px-2 py-1 text-[13px]">{rows.map((r, i) => <option key={i} value={i}>{algo(r.algorithm)}</option>)}</select>}>
                <div className="space-y-3">{fi.map((f: any) => (<div key={f.feature} className="grid grid-cols-[140px_1fr_50px] items-center gap-2 text-[13px]"><span className="truncate">{f.feature}</span><Progress value={(f.importance / (fi[0]?.importance || 1)) * 100} /><span className="text-right">{f.importance.toFixed(3)}</span></div>))}
                  {fi.length === 0 && <Empty>No importance recorded.</Empty>}</div>
              </Card>
            )}
            {tab === "cm" && rows.map((r, i) => (
              <Card key={i} title={`${algo(r.algorithm)} v${r.version}`}>
                {r.confusion_matrix || (r as any).details?.confusion_matrix ? null : null}
                <p className="text-[13px] text-ink-700">Confusion matrices are on each model's page (Models → Metrics).</p>
              </Card>
            ))}
            {(tab === "cost") && <Card title="Estimated monthly serving cost">{rows.map((r, i) => <div key={i} className="flex justify-between border-b border-line py-1.5 text-[13.5px] last:border-0"><span>{algo(r.algorithm)}</span><b>{usd(r.monthly_cost, 2)}</b></div>)}</Card>}
            {tab === "pred" && <Card title="Predictions"><p className="text-[13.5px] text-ink-700">Score a dataset with any of these models from Batch Jobs; the A/B test page compares two versions on live traffic.</p></Card>}
          </div>
        </>
      )}
      <Modal open={adding} onClose={() => setAdding(false)} title="Add a model to the comparison">
        <ul className="max-h-80 space-y-1 overflow-auto">
          {d.available.filter((a: any) => !cur.includes(`${a.name}:${a.version}`)).map((a: any) => (
            <li key={`${a.name}${a.version}`}><button onClick={() => { setVersions([...cur, `${a.name}:${a.version}`].slice(0, 5).join(",")); setAdding(false); }} className="flex w-full justify-between rounded-lg px-3 py-2 text-left text-[13.5px] hover:bg-slate-50">
              <span>{a.name} v{a.version}</span><span className="text-ink-500">{algo(a.algorithm)}</span></button></li>
          ))}
        </ul>
      </Modal>
    </>
  );
}

export { Timer };
