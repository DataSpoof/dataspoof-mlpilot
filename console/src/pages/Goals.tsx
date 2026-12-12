import { useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { CheckCircle2, CircleDashed, Clock, Coins, Cpu, DollarSign, Gauge, MemoryStick, PlayCircle, Target, XCircle } from "lucide-react";
import { api, useConsole, useHub, wsPath } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { ago, bytes, duration, metric, num, usd } from "../lib/format";
import { Badge, Button, Card, Empty, ErrorBox, Loading, PageHeader, StatusBadge, Tabs, cx } from "../components/ui";
import { Field, inputCls, Toast } from "../components/controls";
import AllocationsTab from "./Allocations";

const LOWER = ["rmse", "mae"];

function Check({ ok, label }: { ok: boolean | null | undefined; label: string }) {
  if (ok === undefined) return null;
  const Icon = ok === true ? CheckCircle2 : ok === false ? XCircle : CircleDashed;
  return <span className={cx("inline-flex items-center gap-1 text-[12px]", ok === true ? "text-green-700" : ok === false ? "text-red-600" : "text-amber-600")}>
    <Icon className="h-3.5 w-3.5" />{label}{ok === null ? " (maybe)" : ""}</span>;
}

function GoalForm({ onPlanned }: { onPlanned: (id: string) => void }) {
  const { workspace } = useWorkspace();
  const ds = useHub<any[]>("/api/workspaces/{ws}/datasets");
  const latest = Object.values((ds.data || []).reduce((acc: any, x: any) => { if (!acc[x.name] || acc[x.name].version < x.version) acc[x.name] = x; return acc; }, {})) as any[];
  const [f, setF] = useState({ name: "", dataset_id: "", target: "", metric: "auto", threshold: "", budget_usd: "", time_limit_min: "", pilot_seconds: 60 });
  const set = (k: string, v: any) => setF((o) => ({ ...o, [k]: v }));
  const detail = useHub<any>(f.dataset_id ? `/api/datasets/${f.dataset_id}` : null);
  const cols = detail.data ? Object.keys(detail.data.schema || {}) : [];
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const submit = async () => {
    setBusy(true); setErr(null);
    try {
      const r = await api("POST", wsPath(workspace, "/goals"), {
        name: f.name || `${f.target} goal`, dataset_id: f.dataset_id, target: f.target, metric: f.metric,
        threshold: f.threshold === "" ? null : +f.threshold, budget_usd: f.budget_usd === "" ? null : +f.budget_usd,
        time_limit_s: f.time_limit_min === "" ? null : +f.time_limit_min * 60, pilot_seconds: f.pilot_seconds });
      onPlanned(r.id);
    } catch (e: any) { setErr(e.message); } finally { setBusy(false); }
  };
  return (
    <Card title="What do you want to accomplish?" subtitle="Say the outcome and the limits; MLPilot pilots candidate plans on samples of your data and predicts each one's quality, time, cost and memory before anything big runs.">
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Field label="Dataset" required><select className={inputCls} value={f.dataset_id} onChange={(e) => { set("dataset_id", e.target.value); set("target", ""); }}>
          <option value="">Select…</option>{latest.map((x) => <option key={x.id} value={x.id}>{x.name} (v{x.version}, {num(x.rows)} rows)</option>)}</select></Field>
        <Field label="Predict (target column)" required><select className={inputCls} value={f.target} disabled={!detail.data} onChange={(e) => set("target", e.target.value)}>
          <option value="">Select…</option>{cols.map((c) => <option key={c}>{c}</option>)}</select></Field>
        <Field label="Metric"><select className={inputCls} value={f.metric} onChange={(e) => set("metric", e.target.value)}>
          {["auto", "auc", "accuracy", "f1", "r2", "rmse", "mae"].map((m) => <option key={m} value={m}>{m === "auto" ? "Auto (AUC or R²)" : m.toUpperCase()}</option>)}</select></Field>
        <Field label={LOWER.includes(f.metric) ? "At most" : "At least"} hint="The quality the model must reach"><input type="number" step="0.01" className={inputCls} value={f.threshold} onChange={(e) => set("threshold", e.target.value)} placeholder="0.85" /></Field>
        <Field label="Budget (USD)"><input type="number" min={0} step="0.5" className={inputCls} value={f.budget_usd} onChange={(e) => set("budget_usd", e.target.value)} placeholder="20" /></Field>
        <Field label="Time limit (minutes)"><input type="number" min={1} className={inputCls} value={f.time_limit_min} onChange={(e) => set("time_limit_min", e.target.value)} placeholder="120" /></Field>
        <Field label="Time for pilots (seconds)" hint="More pilot time, tighter predictions"><input type="number" min={5} max={1800} className={inputCls} value={f.pilot_seconds} onChange={(e) => set("pilot_seconds", +e.target.value)} /></Field>
        <Field label="Name"><input className={inputCls} value={f.name} onChange={(e) => set("name", e.target.value)} placeholder="churn model under $20" /></Field>
      </div>
      <div className="mt-3 flex items-center gap-3">
        <Button variant="primary" icon={Target} loading={busy} disabled={!f.dataset_id || !f.target} onClick={submit}>Plan it</Button>
        {err && <span className="text-[13px] text-red-600">{err}</span>}
      </div>
    </Card>
  );
}

function PlanCard({ p, rec, metricName, onApprove, busy }: { p: any; rec: boolean; metricName: string; onApprove: () => void; busy: boolean }) {
  const [lo, hi] = p.expected_metric || [];
  const runnable = lo != null;
  return (
    <div className={cx("flex flex-col rounded-xl border bg-white p-4 shadow-card", rec ? "border-brand-500 ring-1 ring-brand-500" : "border-line")}>
      <div className="mb-2 flex items-start justify-between gap-2">
        <div><div className="font-semibold">{p.title}</div><div className="text-[12px] text-ink-500">{p.name} · {p.engine === "dl" ? "deep learning" : "AutoML"} · {p.hardware.toUpperCase()}</div></div>
        {rec ? <Badge tone="blue">Recommended</Badge> : p.feasible ? <Badge tone="green">Feasible</Badge> : <Badge tone="gray">Doesn't fit</Badge>}
      </div>
      {runnable ? (
        <div className="grid grid-cols-2 gap-2 text-[13px]">
          <span className="flex items-center gap-1.5"><Gauge className="h-4 w-4 text-brand-600" />{metricName.toUpperCase()} <b>{metric(lo)}–{metric(hi)}</b></span>
          <span className="flex items-center gap-1.5"><Clock className="h-4 w-4 text-brand-600" /><b>{duration(p.expected_seconds)}</b></span>
          <span className="flex items-center gap-1.5"><DollarSign className="h-4 w-4 text-brand-600" /><b>{usd(p.expected_cost_usd, 2)}</b></span>
          <span className="flex items-center gap-1.5"><MemoryStick className="h-4 w-4 text-brand-600" /><b>{bytes(p.memory_gb * 1024 ** 3)}</b></span>
        </div>
      ) : <p className="text-[13px] text-red-600">Couldn't run here.</p>}
      <div className="mt-2 flex flex-wrap gap-x-3 gap-y-1">
        <Check ok={p.checks?.quality} label="quality" /><Check ok={p.checks?.budget} label="budget" />
        <Check ok={p.checks?.time} label="time" /><Check ok={p.checks?.memory} label="memory" />
      </div>
      <ul className="mt-2 flex-1 list-disc pl-5 text-[12px] text-ink-600">{(p.reasons || []).map((r: string) => <li key={r}>{r}</li>)}</ul>
      <Button className="mt-3" variant={rec ? "primary" : "secondary"} icon={PlayCircle} disabled={!runnable} loading={busy} onClick={onApprove}>Run this plan</Button>
    </div>
  );
}

export default function Goals() {
  const [params, setParams] = useSearchParams();
  const mode = params.get("mode") === "allocate" ? "allocate" : "plan";
  return (
    <div>
      <PageHeader crumbs={[{ label: "Intelligent Execution" }]} title="Intelligent Execution"
        subtitle="Start from the outcome, not the infrastructure: predicted quality, time and cost for each way to get there, then the result next to the prediction." />
      <Tabs active={mode} onChange={(k) => setParams(k === "allocate" ? { mode: "allocate" } : {}, { replace: true })}
        tabs={[{ key: "plan", label: "Plan a goal", icon: Target }, { key: "allocate", label: "Allocate compute", icon: Coins }]} />
      {mode === "allocate" ? <AllocationsTab /> : <GoalsTab />}
    </div>
  );
}

function GoalsTab() {
  const nav = useNavigate();
  const [selected, setSelected] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const query = useConsole<any>("goals", { selected }, {
    placeholderData: (p: any) => p,
    refetchInterval: (q: any) => {
      const s = q.state.data?.selected;
      return s && (s.status === "running" || (s.executions || []).some((e: any) => ["queued", "running"].includes(e.status))) ? 2000 : false;
    },
  } as any);
  if (query.isLoading) return <Loading />;
  if (query.error) return <ErrorBox error={query.error} />;
  const d = query.data;
  const s = d.selected;
  const ps = s?.plans;
  const approve = async (plan: string) => {
    setBusy(plan);
    try {
      const r = await api("POST", `/api/compute/jobs/${s.id}/approve`, { plan });
      setToast(`Running ${plan} as job ${r.id.slice(0, 8)}; it registers ${r.model}`);
      query.refetch();
    } catch (e: any) { setToast(e.message); } finally { setBusy(null); }
  };
  return (
    <div>
      <div className="grid gap-4 xl:grid-cols-[1fr_300px]">
        <div className="min-w-0 space-y-4">
          <GoalForm onPlanned={(id) => { setSelected(id); setToast("Planning: running pilots on samples"); }} />
          {s ? (
            <>
              <Card title={s.name} subtitle={s.goal ? `${s.goal.metric === "auto" ? "Quality" : s.goal.metric.toUpperCase()} on ${s.goal.target}`
                + (s.goal.threshold != null ? ` ${LOWER.includes(s.goal.metric) ? "≤" : "≥"} ${s.goal.threshold}` : "")
                + (s.goal.budget_usd != null ? ` · budget ${usd(s.goal.budget_usd, 2)}` : "") + (s.goal.time_limit_s != null ? ` · within ${duration(s.goal.time_limit_s)}` : "") : undefined}
                action={<StatusBadge status={s.status} dot />}>
                {s.status === "running" && <div className="space-y-1 font-mono text-[12px] text-ink-600">{(s.logs || []).slice(-6).map((l: string, i: number) => <div key={i}>{l.replace(/^\d{4}-\d\d-\d\dT(\d\d:\d\d:\d\d)\S*/, "$1")}</div>)}
                  <div className="flex items-center gap-2 text-ink-500"><Cpu className="h-3.5 w-3.5 animate-pulse" />piloting candidates…</div></div>}
                {s.status === "failed" && <p className="text-[13px] text-red-600">{s.error}</p>}
                {ps && (
                  <>
                    <p className="mb-3 text-[13px] text-ink-600">{ps.task} on {num(ps.rows)} rows · metric {ps.metric.toUpperCase()} · planned in {duration(ps.seconds)}.
                      {!ps.recommended && <b className="text-amber-700"> No plan is expected to meet every constraint: relax the threshold, budget or time limit, or add data.</b>}</p>
                    <div className="grid gap-3 lg:grid-cols-3">
                      {ps.plans.map((p: any) => <PlanCard key={p.name} p={p} rec={p.name === ps.recommended} metricName={ps.metric} busy={busy === p.name} onApprove={() => approve(p.name)} />)}
                    </div>
                  </>
                )}
              </Card>
              {(s.executions || []).length > 0 && (
                <Card title="Predicted vs actual" subtitle="Every approved plan, with what was predicted next to what happened.">
                  <div className="overflow-x-auto">
                    <table className="w-full text-[13px]">
                      <thead><tr className="border-b border-line text-left text-ink-500">
                        <th className="py-2 pr-3">Plan</th><th className="pr-3">Status</th><th className="pr-3">Predicted {ps?.metric?.toUpperCase()}</th><th className="pr-3">Actual</th>
                        <th className="pr-3">Predicted time</th><th className="pr-3">Actual</th><th className="pr-3">Goal met</th><th /></tr></thead>
                      <tbody>{s.executions.map((e: any) => (
                        <tr key={e.job_id} className="border-b border-line last:border-0">
                          <td className="py-2 pr-3 font-medium">{e.plan}</td>
                          <td className="pr-3"><StatusBadge status={e.status} dot /></td>
                          <td className="pr-3">{e.expected?.range?.[0] != null ? `${metric(e.expected.range[0])}–${metric(e.expected.range[1])}` : "–"}</td>
                          <td className="pr-3"><b>{metric(e.actual_metric)}</b>{e.within_range === true && <Badge tone="green" className="ml-1.5">in range</Badge>}
                            {e.within_range === false && <Badge tone={e.off_by <= 0.01 ? "sky" : "amber"} className="ml-1.5">
                              {e.actual_metric > e.expected.range[1] ? "above" : "below"} range by {metric(e.off_by)}</Badge>}</td>
                          <td className="pr-3">{duration(e.expected?.seconds)}</td>
                          <td className="pr-3">{duration(e.actual_seconds)}</td>
                          <td className="pr-3">{e.met_goal === true ? <Badge tone="green">yes</Badge> : e.met_goal === false ? <Badge tone="red">no</Badge> : "–"}</td>
                          <td className="text-right"><Button onClick={() => nav(`/compute/jobs?job=${e.job_id}`)}>Job</Button></td>
                        </tr>))}</tbody>
                    </table>
                  </div>
                  {s.executions.some((e: any) => e.error) && <p className="mt-2 text-[12px] text-red-600">{s.executions.find((e: any) => e.error)?.error}</p>}
                </Card>
              )}
            </>
          ) : <Card><Empty>No goals yet. Describe one above.</Empty></Card>}
        </div>
        <Card title="Goals" className="h-fit">
          {d.goals.length === 0 ? <Empty>None yet.</Empty> : (
            <ul className="space-y-1">{d.goals.map((g: any) => (
              <li key={g.id}><button onClick={() => setSelected(g.id)} className={cx("w-full rounded-lg px-2.5 py-2 text-left hover:bg-ink-50", s?.id === g.id && "bg-brand-50")}>
                <div className="flex items-center justify-between gap-2"><span className="truncate text-[13px] font-medium">{g.name.replace(/^plan: /, "")}</span><StatusBadge status={g.status} /></div>
                <div className="text-[11.5px] text-ink-500">{ago(g.created_at)}{g.recommended ? ` · recommends ${g.recommended}` : ""}</div>
              </button></li>))}</ul>)}
        </Card>
      </div>
      <Toast message={toast} onClose={() => setToast(null)} />
    </div>
  );
}
