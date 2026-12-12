import { useState } from "react";
import { BarChart3, CheckCircle2, Circle, Clock, FileText, FlaskConical, Gauge, Layers, LineChart, Monitor, MoreHorizontal, Pause, Play,
  Plus, RotateCcw, Rocket, Search, Settings2, ShieldCheck, Smartphone, Square, Target, Trophy, UserPlus, Users, Filter } from "lucide-react";
import { useConsole, useAction, api, wsPath } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { compact, date, dateTime, dayLabel, duration, metric, num, title as tt } from "../lib/format";
import { AreaLines } from "../components/charts";
import { Badge, Button, C, Card, DataTable, Donut, ErrorBox, KpiCard, KpiRow, Loading, PageHeader, StatusBadge, Tabs, cx, InlineLegend, Empty } from "../components/ui";
import { Field, inputCls, Modal, Toast } from "../components/controls";

const SEG_ICON: Record<string, any> = { "New Users": UserPlus, "Returning Users": RotateCcw, Mobile: Smartphone, Web: Monitor };
const confText = (c: number | null) => (c == null ? "–" : c > 99.99 ? ">99.99%" : `${c.toFixed(2)}%`);

export default function ABTesting() {
  const [selected, setSelected] = useState<string | undefined>();
  const [tab, setTab] = useState("overview");
  const [search, setSearch] = useState("");
  const [create, setCreate] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const q = useConsole<any>("ab-tests", { selected });
  const act = useAction((v: { id: string; action: string }) => api("POST", `/api/ab-tests/${v.id}/action`, { action: v.action }));
  if (q.isLoading) return <Loading />;
  if (q.error) return <ErrorBox error={q.error} />;
  const d = q.data;
  const k = d.kpis;
  const s = d.selected;
  const doAct = (action: string) => s && act.mutate({ id: s.id, action }, { onSuccess: () => setToast(action === "rollout" ? "Winner rolled out to production" : `Test ${action}d`), onError: (e) => setToast(e.message) });
  const metricLabel = (m: string) => ({ auc: "AUC", f1: "F1 Score", latency_p95_ms: "Latency (p95)" } as any)[m] || tt(m);

  return (
    <>
      <PageHeader crumbs={[{ label: "Deployments", to: "/deployments" }, { label: "A/B Testing" }]} title="A/B Testing"
        subtitle="Compare two or more model versions in production with real user traffic and statistical confidence."
        actions={<><Button icon={Layers}>Experiment Templates</Button><Button variant="primary" icon={Plus} onClick={() => setCreate(true)}>New A/B Test</Button></>} />
      <KpiRow cols={7}>
        <KpiCard icon={FlaskConical} label="Active Experiments" value={num(k.active)} tone="purple" />
        <KpiCard icon={Play} label="Running" value={num(k.running)} />
        <KpiCard icon={Trophy} label="Completed" value={num(k.completed)} tone="amber" />
        <KpiCard icon={BarChart3} label="Win Rate" value={k.win_rate == null ? "–" : `${k.win_rate}%`} />
        <KpiCard icon={Clock} label="Avg. Experiment Time" value={duration(k.avg_duration_s)} />
        <KpiCard icon={Layers} label="Total Traffic (24h)" value={compact(k.traffic_24h, 2)} />
        <KpiCard icon={ShieldCheck} label="Confidence (Avg)" value={k.confidence == null ? "–" : `${k.confidence}%`} />
      </KpiRow>
      <div className="grid gap-4 xl:grid-cols-[300px_1fr]">
        <Card title={`A/B Experiments (${d.tests.length})`} action={<Filter className="h-4 w-4 text-ink-500" />} className="self-start">
          <label className="relative mb-3 block"><Search className="absolute left-2.5 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-500" />
            <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search experiments..." className="h-9 w-full rounded-lg border border-line pl-8 pr-2 text-[13px] outline-none" /></label>
          <ul className="space-y-1.5">
            {d.tests.filter((t: any) => t.name.includes(search)).map((t: any) => (
              <li key={t.id}><button onClick={() => setSelected(t.id)} className={cx("flex w-full items-center gap-3 rounded-xl border px-3 py-2.5 text-left", s?.id === t.id ? "border-brand-200 bg-brand-50" : "border-transparent hover:bg-slate-50")}>
                <FlaskConical className="h-7 w-7 shrink-0 text-violet-500" />
                <span className="min-w-0 flex-1"><span className="block truncate text-[14px] font-semibold">{t.name}</span><span className="flex items-center gap-2 text-[12.5px] text-ink-700">{t.use_case || "–"}<StatusBadge status={t.status} dot /></span></span>
                <MoreHorizontal className="h-4 w-4 text-ink-500" /></button></li>
            ))}
            {d.tests.length === 0 && <Empty>No A/B tests yet.</Empty>}
          </ul>
        </Card>
        {s ? (
          <div className="min-w-0 space-y-4">
            <div className="flex flex-wrap items-center gap-3">
              <FlaskConical className="h-9 w-9 text-violet-500" />
              <div className="min-w-0 flex-1"><div className="flex items-center gap-2 text-[20px] font-bold">{s.name}<StatusBadge status={s.status} dot /></div>
                <div className="text-[13px] text-ink-700">{s.use_case} | A/B Test | Started: {dateTime(s.started_at)} | Expires: {date(s.expires_at)}</div></div>
              {s.status === "running" ? <Button icon={Pause} onClick={() => doAct("pause")}>Pause</Button> : s.status === "paused" ? <Button icon={Play} onClick={() => doAct("resume")}>Resume</Button> : null}
              {["running", "paused"].includes(s.status) && <Button variant="danger" icon={Square} onClick={() => doAct("stop")}>Stop</Button>}
            </div>
            <Tabs active={tab} onChange={setTab} tabs={[{ key: "overview", label: "Overview", icon: Gauge }, { key: "setup", label: "Experiment Setup", icon: Settings2 },
              { key: "live", label: "Live Results", icon: LineChart }, { key: "stats", label: "Statistical Analysis", icon: BarChart3 }, { key: "segments", label: "Segment Analysis", icon: Target },
              { key: "logs", label: "Logs", icon: FileText }, { key: "settings", label: "Settings", icon: Settings2 }]} />
            <div className="grid gap-4 lg:grid-cols-[1.1fr_1fr_1fr]">
              <Card title="Experiment Details">
                <dl className="space-y-2 text-[13px]">
                  {[[Target, "Objective", s.objective], [BarChart3, "Primary Metric", metricLabel(s.primary_metric)], [Layers, "Secondary Metrics", s.secondary_metrics.map(metricLabel).join(", ")],
                    [Users, "Hypothesis", s.hypothesis], [Clock, "Duration", `${s.duration_days} days (${s.days_left} days remaining)`], [Users, "Audience", s.audience]].map(([I, l, v]: any) => (
                    <div key={l} className="grid grid-cols-[150px_1fr] gap-2"><dt className="flex items-center gap-2 text-ink-700"><I className="h-4 w-4" />{l}</dt><dd className="text-right font-medium">{v || "–"}</dd></div>
                  ))}
                </dl>
              </Card>
              <Card title="Traffic Split & Variants">
                <div className="flex items-center gap-4">
                  <Donut size={140} thickness={20} data={s.variants.map((v: any) => ({ name: v.key, value: v.requests || v.traffic_pct, color: v.key === "A" ? C.blue : C.violet }))}
                    center={<div><div className="text-[20px] font-bold leading-none">{compact(s.traffic_24h, 2)}</div><div className="text-[11.5px] text-ink-700">Requests<br />(24h)</div></div>} />
                  <ul className="flex-1 space-y-3 text-[13px]">
                    {s.variants.map((v: any) => (
                      <li key={v.key} className="flex gap-2"><span className="mt-1 h-3 w-3 rounded-full" style={{ background: v.key === "A" ? C.blue : C.violet }} />
                        <span><b>{v.key} ({tt(v.role)})</b> – v{v.version}<br />{v.traffic_pct}% ({compact(v.requests, 2)})</span></li>
                    ))}
                  </ul>
                </div>
              </Card>
              <Card title="Experiment Status">
                <ol className="space-y-3 text-[13px]">
                  {s.steps.map((st: any) => (
                    <li key={st.label} className="flex items-center gap-2.5">
                      {st.state === "done" ? <CheckCircle2 className="h-5 w-5 text-green-500" /> : st.state === "active" ? <span className="grid h-5 w-5 place-items-center rounded-full border-2 border-brand-600"><span className="h-2 w-2 rounded-full bg-brand-600" /></span> : <Circle className="h-5 w-5 text-slate-300" />}
                      <span className="flex-1 font-medium">{st.label}</span>
                      {st.state === "active" ? <Badge tone="green">In Progress</Badge> : <span className="text-ink-500">{st.at ? dateTime(st.at) : st.eta ? `ETA: ${date(st.eta)}` : ""}</span>}
                    </li>
                  ))}
                </ol>
              </Card>
            </div>
            <div className="grid gap-4 lg:grid-cols-[2fr_1fr]">
              <Card title="Live Performance Comparison" subtitle="(Last 24 Hours)">
                <DataTable rows={s.variants} rowKey={(r: any) => r.key} columns={[
                  { key: "key", header: "Variant", render: (r: any) => <span className="flex items-center gap-2"><span className={cx("grid h-6 w-6 place-items-center rounded text-[12px] font-bold text-white", r.key === "A" ? "bg-brand-600" : "bg-violet-500")}>{r.key}</span>v{r.version} ({tt(r.role)})</span> },
                  { key: "traffic", header: "Traffic", render: (r: any) => compact(r.requests, 2) },
                  ...[s.primary_metric, ...s.secondary_metrics.filter((m: string) => m !== s.primary_metric)].map((m: string) => ({
                    key: m, header: metricLabel(m), render: (r: any) => {
                      const other = s.variants.find((v: any) => v.key !== r.key)?.metrics?.[m];
                      const lower = m.includes("latency");
                      const win = r.metrics[m] != null && other != null && (lower ? r.metrics[m] < other : r.metrics[m] > other);
                      return <span className={cx("rounded px-1.5 py-0.5", win && "bg-green-50 font-semibold text-green-700")}>{r.metrics[m] == null ? "–" : lower ? `${Math.round(r.metrics[m])} ms` : metric(r.metrics[m])}</span>;
                    } }))]} />
              </Card>
              <Card title="Statistical Analysis">
                <div className={cx("mb-3 flex items-center justify-between rounded-lg px-3 py-2 text-[13px]", s.stats.significant ? "bg-green-50" : "bg-amber-50")}>
                  <span className={cx("flex items-center gap-1.5 font-semibold", s.stats.significant ? "text-green-700" : "text-amber-700")}><CheckCircle2 className="h-4 w-4" />{s.stats.significant ? "Statistically Significant" : "Not Significant Yet"}</span>
                  <span>p-value: {s.stats.p_value == null ? "–" : s.stats.p_value < 0.0001 ? s.stats.p_value.toExponential(1) : s.stats.p_value.toFixed(4)} (&lt; 0.05)</span>
                </div>
                <div className="grid grid-cols-2 text-center">
                  <div><div className="text-[12.5px] text-ink-700">Relative Improvement (B vs A)</div><div className={cx("text-[24px] font-bold", (s.stats.improvement_pct ?? 0) >= 0 ? "text-green-600" : "text-red-600")}>{s.stats.improvement_pct == null ? "–" : `${s.stats.improvement_pct > 0 ? "+" : ""}${s.stats.improvement_pct.toFixed(2)}%`}</div><div className="text-[12px] text-ink-500">in {metricLabel(s.primary_metric)}</div></div>
                  <div className="border-l border-line"><div className="text-[12.5px] text-ink-700">Confidence Level</div><div className="text-[24px] font-bold">{confText(s.stats.confidence)}</div><div className="text-[12px] text-ink-500">Welch t-test, {s.stats.n_a}+{s.stats.n_b} windows</div></div>
                </div>
              </Card>
            </div>
            <div className="grid gap-4 lg:grid-cols-[1.25fr_1fr_1fr]">
              <Card title="Metric Trends" action={<InlineLegend items={s.variants.map((v: any) => ({ label: `${v.key} – v${v.version}`, color: v.key === "A" ? C.blue : C.violet }))} />}>
                <AreaLines labels={s.trend.days.map(dayLabel)} height={190} yFormat={(v) => v.toFixed(3)} yDomain={["auto", "auto"]}
                  series={[{ key: "A", label: "A", color: C.blue }, { key: "B", label: "B", color: C.violet }]} data={s.trend} />
              </Card>
              <Card title={`Segment Analysis (${metricLabel(s.primary_metric)})`}>
                <DataTable dense rows={s.segments} rowKey={(r: any) => r.segment} empty="No segment results reported." columns={[
                  { key: "segment", header: "Segment", render: (r: any) => { const I = SEG_ICON[r.segment] || Users; return <span className="flex items-center gap-2"><I className="h-4 w-4 text-brand-600" />{r.segment}</span>; } },
                  { key: "A", header: `A (v${s.variants[0]?.version})`, render: (r: any) => metric(r.A) }, { key: "B", header: `B (v${s.variants[1]?.version})`, render: (r: any) => metric(r.B) },
                  { key: "delta", header: "Δ (B – A)", render: (r: any) => r.delta == null ? "–" : <Badge tone={r.delta >= 0 ? "green" : "red"}>{r.delta >= 0 ? "↑" : "↓"}{Math.abs(r.delta * 100).toFixed(2)}%</Badge> }]} />
              </Card>
              <Card title="Recommendation" className={s.recommendation.action === "rollout" ? "bg-green-50/60" : ""}>
                <div className="flex gap-3"><Trophy className="h-9 w-9 shrink-0 text-amber-500" /><div><div className="text-[16px] font-bold">{s.recommendation.title}</div><p className="mt-1 text-[13px] text-ink-700">{s.recommendation.text}</p></div></div>
                <div className="mt-4 flex gap-2">
                  <Button variant="primary" icon={Rocket} disabled={s.recommendation.action !== "rollout"} loading={act.isPending} onClick={() => doAct("rollout")}>Rollout v{s.variants[1]?.version} (Winner)</Button>
                  <Button icon={RotateCcw} onClick={() => setToast("The test keeps running")}>Keep Running</Button>
                </div>
              </Card>
            </div>
          </div>
        ) : <Empty>Create an A/B test to compare two versions of a model in production.</Empty>}
      </div>
      <NewTest open={create} onClose={() => setCreate(false)} onDone={(id) => { setCreate(false); setSelected(id); setToast("A/B test created"); }} />
      <Toast message={toast} onClose={() => setToast(null)} />
    </>
  );
}

function NewTest({ open, onClose, onDone }: { open: boolean; onClose: () => void; onDone: (id: string) => void }) {
  const { workspace } = useWorkspace();
  const models = useConsole<any[]>("deploy/models", undefined, { enabled: open });
  const [f, setF] = useState({ name: "", model_name: "", use_case: "", objective: "", primary_metric: "auc", hypothesis: "", control_version: 1, treatment_version: 2, treatment_pct: 50, duration_days: 7 });
  const set = (k: string, v: any) => setF((o) => ({ ...o, [k]: v }));
  const m = useAction(() => api("POST", wsPath(workspace, "/ab-tests"), f));
  return (
    <Modal open={open} onClose={onClose} title="New A/B test" width={620} footer={<><Button onClick={onClose}>Cancel</Button>
      <Button variant="primary" loading={m.isPending} disabled={!f.name || !f.model_name} onClick={() => m.mutate(undefined, { onSuccess: (r: any) => onDone(r.id) })}>Create</Button></>}>
      <div className="grid grid-cols-2 gap-3">
        <Field label="Name" required><input className={inputCls} value={f.name} onChange={(e) => set("name", e.target.value)} placeholder="churn-v4-vs-v3" /></Field>
        <Field label="Model" required><select className={inputCls} value={f.model_name} onChange={(e) => set("model_name", e.target.value)}><option value="">Select…</option>{(models.data || []).map((x: any) => <option key={x.model_name}>{x.model_name}</option>)}</select></Field>
        <Field label="Control version (A)"><input type="number" min={1} className={inputCls} value={f.control_version} onChange={(e) => set("control_version", +e.target.value)} /></Field>
        <Field label="Treatment version (B)"><input type="number" min={1} className={inputCls} value={f.treatment_version} onChange={(e) => set("treatment_version", +e.target.value)} /></Field>
        <Field label="Traffic to B (%)"><input type="number" min={1} max={99} className={inputCls} value={f.treatment_pct} onChange={(e) => set("treatment_pct", +e.target.value)} /></Field>
        <Field label="Duration (days)"><input type="number" min={1} className={inputCls} value={f.duration_days} onChange={(e) => set("duration_days", +e.target.value)} /></Field>
        <Field label="Primary metric"><select className={inputCls} value={f.primary_metric} onChange={(e) => set("primary_metric", e.target.value)}>{["auc", "accuracy", "f1", "precision", "recall", "rmse"].map((x) => <option key={x}>{x}</option>)}</select></Field>
        <Field label="Use case"><input className={inputCls} value={f.use_case} onChange={(e) => set("use_case", e.target.value)} /></Field>
        <div className="col-span-2"><Field label="Objective"><input className={inputCls} value={f.objective} onChange={(e) => set("objective", e.target.value)} /></Field></div>
      </div>
      <p className="mt-3 text-[12.5px] text-ink-500">The router reports per-window results to POST /api/ab-tests/{"{id}"}/observations; the console runs the significance test.</p>
      {m.error && <p className="mt-2 text-[13px] text-red-600">{m.error.message}</p>}
    </Modal>
  );
}
