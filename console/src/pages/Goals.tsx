import { useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { AlertTriangle, BarChart3, BrainCircuit, CheckCircle2, CircleDashed, Clock, Coins, Cpu, DollarSign, FlaskConical, MemoryStick, PlayCircle, Sparkles, Target, XCircle } from "lucide-react";
import { api, useConsole, useHub, wsPath } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { ago, bytes, duration, metric, num, usd } from "../lib/format";
import { Badge, Button, Card, Empty, ErrorBox, Loading, StatusBadge, Tabs, cx } from "../components/ui";
import { Field, inputCls, Toast } from "../components/controls";
import AllocationsTab from "./Allocations";

const LOWER = ["rmse", "mae"];
const ENGINE: Record<string, { label: string; icon: typeof Cpu; tile: string }> = {
  automl: { label: "AutoML", icon: Sparkles, tile: "from-indigo-500 to-violet-500 shadow-indigo-500/30" },
  dl: { label: "Deep learning", icon: BrainCircuit, tile: "from-fuchsia-500 to-pink-500 shadow-fuchsia-500/30" },
};

function Check({ ok, label }: { ok: boolean | null | undefined; label: string }) {
  if (ok === undefined) return null;
  const Icon = ok === true ? CheckCircle2 : ok === false ? XCircle : CircleDashed;
  return <span className={cx("inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11.5px] font-semibold ring-1 ring-inset",
    ok === true ? "bg-emerald-50 text-emerald-700 ring-emerald-200" : ok === false ? "bg-red-50 text-red-700 ring-red-200" : "bg-amber-50 text-amber-700 ring-amber-200")}>
    <Icon className="h-3 w-3" />{label}{ok === null ? "?" : ""}</span>;
}

/** Where the predicted range sits on a 0-1 scale, with the goal's threshold marked. */
function RangeBar({ lo, hi, threshold }: { lo: number; hi: number; threshold?: number | null }) {
  const c = (v: number) => Math.max(0, Math.min(1, v)) * 100;
  return (
    <div className="relative mt-2.5 h-2 rounded-full bg-slate-200/80" aria-hidden>
      <div className="absolute inset-y-0 rounded-full bg-gradient-to-r from-brand-500 to-violet-500" style={{ left: `${c(lo)}%`, width: `${Math.max(c(hi) - c(lo), 1.5)}%` }} />
      {threshold != null && <div className="absolute -top-1 h-4 w-0.5 rounded bg-ink-900" style={{ left: `${c(threshold)}%` }} title={`Goal ${threshold}`} />}
    </div>
  );
}

function Stat({ icon: Icon, label, value }: { icon: typeof Clock; label: string; value: string }) {
  return (
    <div className="min-w-0 rounded-xl border border-line px-2.5 py-2">
      <div className="flex items-center gap-1 text-[11px] font-medium text-ink-500"><Icon className="h-3 w-3" />{label}</div>
      <div className="tabular truncate text-[14px] font-bold text-ink-900">{value}</div>
    </div>
  );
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
  const group = "rounded-2xl border border-line bg-slate-50/60 p-4";
  const gtitle = (n: number, t: string, sub: string) => (
    <div className="mb-3 flex items-center gap-2.5"><span className="grid h-6 w-6 place-items-center rounded-full bg-brand-600 text-[12px] font-bold text-white">{n}</span>
      <div><div className="text-[14px] font-bold text-ink-900">{t}</div><div className="text-[12px] text-ink-500">{sub}</div></div></div>
  );
  return (
    <section aria-label="Describe your goal" className="rounded-2xl border border-line bg-white p-5 shadow-card">
      <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
        <div><h2 className="text-[17px] font-bold tracking-[-0.01em] text-ink-900">Describe your goal</h2>
          <p className="mt-0.5 max-w-2xl text-[13px] text-ink-500">Say the outcome and the limits. MLPilot pilots candidate plans on samples of your data and predicts each one's quality, time, cost and memory before anything big runs.</p></div>
      </div>
      <div className="grid gap-4 lg:grid-cols-2">
        <div className={group}>
          {gtitle(1, "What to predict", "The data, the column and how good it must be")}
          <div className="grid gap-3 sm:grid-cols-2">
            <Field label="Dataset" required><select className={inputCls} value={f.dataset_id} onChange={(e) => { set("dataset_id", e.target.value); set("target", ""); }}>
              <option value="">Select…</option>{latest.map((x) => <option key={x.id} value={x.id}>{x.name} (v{x.version}, {num(x.rows)} rows)</option>)}</select></Field>
            <Field label="Predict (target column)" required><select className={inputCls} value={f.target} disabled={!detail.data} onChange={(e) => set("target", e.target.value)}>
              <option value="">{f.dataset_id ? "Select…" : "Pick a dataset first"}</option>{cols.map((c) => <option key={c}>{c}</option>)}</select></Field>
            <Field label="Metric"><select className={inputCls} value={f.metric} onChange={(e) => set("metric", e.target.value)}>
              {["auto", "auc", "accuracy", "f1", "r2", "rmse", "mae"].map((m) => <option key={m} value={m}>{m === "auto" ? "Auto (AUC or R²)" : m.toUpperCase()}</option>)}</select></Field>
            <Field label={LOWER.includes(f.metric) ? "At most" : "At least"} hint="The quality the model must reach"><input type="number" step="0.01" className={inputCls} value={f.threshold} onChange={(e) => set("threshold", e.target.value)} placeholder="0.85" /></Field>
          </div>
        </div>
        <div className={group}>
          {gtitle(2, "Limits", "What you'll spend and how long you'll wait")}
          <div className="grid gap-3 sm:grid-cols-2">
            <Field label="Budget (USD)"><input type="number" min={0} step="0.5" className={inputCls} value={f.budget_usd} onChange={(e) => set("budget_usd", e.target.value)} placeholder="20" /></Field>
            <Field label="Time limit (minutes)"><input type="number" min={1} className={inputCls} value={f.time_limit_min} onChange={(e) => set("time_limit_min", e.target.value)} placeholder="120" /></Field>
            <Field label="Time for pilots (seconds)" hint="More pilot time, tighter predictions"><input type="number" min={5} max={1800} className={inputCls} value={f.pilot_seconds} onChange={(e) => set("pilot_seconds", +e.target.value)} /></Field>
            <Field label="Name"><input className={inputCls} value={f.name} onChange={(e) => set("name", e.target.value)} placeholder="churn model under $20" /></Field>
          </div>
        </div>
      </div>
      <div className="mt-4 flex flex-wrap items-center justify-end gap-3 border-t border-line pt-4">
        {err && <span role="alert" className="mr-auto text-[13px] text-red-600">{err}</span>}
        {!err && <span className="mr-auto text-[12.5px] text-ink-500">Planning only runs small pilots. Nothing big runs until you pick a plan.</span>}
        <Button variant="primary" icon={Target} loading={busy} disabled={!f.dataset_id || !f.target} onClick={submit}>Plan it</Button>
      </div>
    </section>
  );
}

function PlanCard({ p, rec, metricName, threshold, onApprove, busy }: { p: any; rec: boolean; metricName: string; threshold?: number | null; onApprove: () => void; busy: boolean }) {
  const [lo, hi] = p.expected_metric || [];
  const runnable = lo != null;
  const eng = ENGINE[p.engine] || ENGINE.automl;
  const Icon = eng.icon;
  const unit = !LOWER.includes(metricName);
  const reasons: string[] = p.reasons || [];
  return (
    <div className={cx("relative flex flex-col rounded-2xl border bg-white p-4 shadow-card transition-shadow hover:shadow-lift", rec ? "border-brand-400 ring-2 ring-brand-500/25" : "border-line")}>
      {rec && <span className="absolute -top-2.5 left-4 rounded-full bg-brand-gradient px-2.5 py-0.5 text-[11px] font-bold text-white shadow-glow">Recommended</span>}
      <div className="flex items-start justify-between gap-2">
        <span className={cx("grid h-10 w-10 shrink-0 place-items-center rounded-xl bg-gradient-to-br text-white shadow-lg", eng.tile)}><Icon className="h-5 w-5" /></span>
        {p.feasible || rec ? <Badge tone="green">Fits your limits</Badge> : <Badge tone="gray">Doesn't fit</Badge>}
      </div>
      <div className="mt-3 text-[15px] font-bold leading-snug text-ink-900">{p.title}</div>
      <div className="text-[12px] text-ink-500">{eng.label} · {String(p.hardware || "").toUpperCase()} · <span className="font-mono">{p.name}</span></div>
      {runnable ? (
        <>
          <div className="mt-3 rounded-xl bg-slate-50 p-3 ring-1 ring-inset ring-line">
            <div className="flex items-baseline justify-between gap-2">
              <span className="text-[11.5px] font-semibold uppercase tracking-wide text-ink-500">Predicted {metricName.toUpperCase()}</span>
              {threshold != null && <span className="text-[11.5px] text-ink-500">goal {LOWER.includes(metricName) ? "≤" : "≥"} {threshold}</span>}
            </div>
            <div className="tabular mt-0.5 text-[24px] font-bold tracking-[-0.02em] text-ink-900">{metric(lo)}<span className="text-ink-400">–</span>{metric(hi)}</div>
            {unit && <RangeBar lo={lo} hi={hi} threshold={threshold} />}
          </div>
          <div className="mt-2 grid grid-cols-3 gap-2">
            <Stat icon={Clock} label="Time" value={duration(p.expected_seconds)} />
            <Stat icon={DollarSign} label="Cost" value={usd(p.expected_cost_usd, 2)} />
            <Stat icon={MemoryStick} label="Memory" value={p.memory_gb * 1024 < 1 ? "<1 MB" : bytes(p.memory_gb * 1024 ** 3)} />
          </div>
        </>
      ) : <p className="mt-3 rounded-xl bg-red-50 px-3 py-2 text-[13px] text-red-700">Couldn't pilot this plan here.</p>}
      <div className="mt-3 flex flex-wrap gap-1.5">
        <Check ok={p.checks?.quality} label="quality" /><Check ok={p.checks?.budget} label="budget" />
        <Check ok={p.checks?.time} label="time" /><Check ok={p.checks?.memory} label="memory" />
      </div>
      {reasons.length > 0 && <p className="mt-2.5 text-[12.5px] leading-snug text-ink-700">{reasons[0]}</p>}
      {reasons.length > 1 && (
        <details className="group mt-1.5 flex-1 text-[12px] text-ink-600">
          <summary className="cursor-pointer list-none font-semibold text-brand-600 hover:underline">How this was predicted ({reasons.length - 1})</summary>
          <ul className="mt-1.5 list-disc space-y-0.5 pl-4">{reasons.slice(1).map((r) => <li key={r}>{r}</li>)}</ul>
        </details>
      )}
      <div className="flex-1" />
      <Button className="mt-4 w-full justify-center" variant={rec ? "primary" : "secondary"} icon={PlayCircle} disabled={!runnable} loading={busy} onClick={onApprove}>Run this plan</Button>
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
              <section aria-label="Plans" className="rounded-2xl border border-line bg-white p-5 shadow-card">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="min-w-0">
                    <div className="text-[11.5px] font-semibold uppercase tracking-wide text-ink-500">Goal</div>
                    <h2 className="text-[19px] font-bold tracking-[-0.015em] text-ink-900">{s.name.replace(/^plan: /, "")}</h2>
                  </div>
                  <StatusBadge status={s.status} dot />
                </div>
                {s.goal && (
                  <div className="mt-2.5 flex flex-wrap gap-1.5 text-[12.5px]">
                    {[["Predict", s.goal.target], [s.goal.metric === "auto" ? "Quality" : s.goal.metric.toUpperCase(), s.goal.threshold != null ? `${LOWER.includes(s.goal.metric) ? "≤" : "≥"} ${s.goal.threshold}` : "as good as possible"],
                      ["Budget", s.goal.budget_usd != null ? usd(s.goal.budget_usd, 2) : "no limit"], ["Time", s.goal.time_limit_s != null ? `within ${duration(s.goal.time_limit_s)}` : "no limit"],
                      ...(ps ? [["Data", `${ps.task} · ${num(ps.rows)} rows`], ["Planned in", duration(ps.seconds)]] : [])].map(([k, v]) => (
                      <span key={k} className="inline-flex items-center gap-1 rounded-full bg-slate-50 px-2.5 py-1 ring-1 ring-inset ring-line"><span className="text-ink-500">{k}</span><b className="font-semibold text-ink-900">{v}</b></span>))}
                  </div>
                )}
                {s.status === "running" && (
                  <div className="mt-4 rounded-xl bg-navy-950 p-3.5 font-mono text-[12px] text-slate-300">
                    {(s.logs || []).slice(-6).map((l: string, i: number) => <div key={i}>{l.replace(/^\d{4}-\d\d-\d\dT(\d\d:\d\d:\d\d)\S*/, "$1")}</div>)}
                    <div className="mt-1 flex items-center gap-2 text-brand-300"><Cpu className="h-3.5 w-3.5 animate-pulse" />piloting candidates…</div>
                  </div>
                )}
                {s.status === "failed" && <p role="alert" className="mt-3 rounded-xl bg-red-50 px-3 py-2 text-[13px] text-red-700">{s.error}</p>}
                {ps && (
                  <>
                    {!ps.recommended && (
                      <div className="mt-4 flex items-start gap-2.5 rounded-xl border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-[13px] text-amber-900">
                        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                        <span><b>No plan is expected to meet every limit.</b> Lower the quality goal, raise the budget or time limit, or add data. You can still run any plan below.</span>
                      </div>
                    )}
                    <div className="mt-5 grid gap-4 lg:grid-cols-3">
                      {ps.plans.map((p: any) => <PlanCard key={p.name} p={p} rec={p.name === ps.recommended} metricName={ps.metric} threshold={s.goal?.threshold}
                        busy={busy === p.name} onApprove={() => approve(p.name)} />)}
                    </div>
                  </>
                )}
              </section>
              {(s.executions || []).length > 0 && (
                <Card title="Predicted vs actual" subtitle="Every approved plan, with what was predicted next to what happened.">
                  <div className="-mx-1 overflow-x-auto rounded-xl border border-line">
                    <table className="w-full text-[13px]">
                      <thead><tr className="border-b border-line bg-slate-50 text-left text-[11.5px] font-semibold uppercase tracking-wide text-ink-500 [&>th]:px-3 [&>th]:py-2.5">
                        <th>Plan</th><th>Status</th><th>Predicted {ps?.metric?.toUpperCase()}</th><th>Actual</th>
                        <th>Predicted time</th><th>Actual time</th><th>Goal met</th><th /></tr></thead>
                      <tbody>{s.executions.map((e: any) => (
                        <tr key={e.job_id} className="border-b border-line last:border-0 hover:bg-brand-50/40 [&>td]:px-3 [&>td]:py-2.5">
                          <td className="font-mono font-medium">{e.plan}</td>
                          <td><StatusBadge status={e.status} dot /></td>
                          <td>{e.expected?.range?.[0] != null ? `${metric(e.expected.range[0])}–${metric(e.expected.range[1])}` : "–"}</td>
                          <td><b>{metric(e.actual_metric)}</b>{e.within_range === true && <Badge tone="green" className="ml-1.5">in range</Badge>}
                            {e.within_range === false && <Badge tone={e.off_by <= 0.01 ? "sky" : "amber"} className="ml-1.5">
                              {e.actual_metric > e.expected.range[1] ? "above" : "below"} range by {metric(e.off_by)}</Badge>}</td>
                          <td>{duration(e.expected?.seconds)}</td>
                          <td>{duration(e.actual_seconds)}</td>
                          <td>{e.met_goal === true ? <Badge tone="green">yes</Badge> : e.met_goal === false ? <Badge tone="red">no</Badge> : "–"}</td>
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
        <section aria-label="Goals" className="h-fit rounded-2xl border border-line bg-white p-3 shadow-card xl:sticky xl:top-[76px]">
          <div className="mb-2 flex items-center justify-between px-1.5"><h2 className="text-[14px] font-bold text-ink-900">Your goals</h2><span className="text-[12px] text-ink-500">{d.goals.length}</span></div>
          {d.goals.length === 0 ? <Empty>None yet.</Empty> : (
            <ul className="space-y-1">{d.goals.map((g: any) => (
              <li key={g.id}><button onClick={() => setSelected(g.id)} className={cx("press w-full rounded-xl px-2.5 py-2 text-left transition-colors", s?.id === g.id ? "bg-brand-50 ring-1 ring-inset ring-brand-200" : "hover:bg-slate-50")}>
                <div className="flex items-center justify-between gap-2"><span className={cx("truncate text-[13px] font-semibold", s?.id === g.id ? "text-brand-700" : "text-ink-900")}>{g.name.replace(/^plan: /, "")}</span><StatusBadge status={g.status} /></div>
                <div className="mt-0.5 text-[11.5px] text-ink-500">{ago(g.created_at)}{g.recommended ? ` · recommends ${g.recommended}` : ""}</div>
              </button></li>))}</ul>)}
        </section>
      </div>
      <Toast message={toast} onClose={() => setToast(null)} />
    </div>
  );
}

const STEPS: [string, string, typeof Target][] = [["Describe the goal", "Dataset, target and limits", Target],
  ["Pilot candidate plans", "Small samples predict quality, time and cost", FlaskConical], ["Run and compare", "The result next to the prediction", BarChart3]];

export default function Goals() {
  const [params, setParams] = useSearchParams();
  const mode = params.get("mode") === "allocate" ? "allocate" : "plan";
  return (
    <div>
      <header className="relative mb-5 overflow-hidden rounded-3xl bg-hero-gradient px-5 py-5 text-white shadow-lift sm:px-7 sm:py-6">
        <div aria-hidden className="pointer-events-none absolute -right-20 -top-24 h-64 w-64 rounded-full bg-violet-500/25 blur-3xl" />
        <div className="relative">
          <div className="mb-2 inline-flex items-center gap-1.5 rounded-full bg-white/10 px-2.5 py-0.5 text-[11.5px] font-semibold text-white/90 ring-1 ring-inset ring-white/20"><Target className="h-3 w-3" />Intelligent Execution</div>
          <h1 className="text-[26px] font-bold leading-tight tracking-[-0.025em] sm:text-[30px]">Start from the outcome, not the infrastructure</h1>
          <p className="mt-1.5 max-w-3xl text-[14px] text-white/75">Say what the model must achieve and what you can spend. MLPilot predicts the quality, time and cost of each way to get there, runs the one you pick, and shows the result next to the prediction.</p>
          <ol className="mt-4 grid gap-2.5 sm:grid-cols-3">
            {STEPS.map(([t, sub, Icon], i) => (
              <li key={t} className="flex items-center gap-3 rounded-2xl bg-white/[0.07] px-3.5 py-3 ring-1 ring-inset ring-white/10">
                <span className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-white/10 ring-1 ring-inset ring-white/15"><Icon className="h-4 w-4" /></span>
                <div className="min-w-0"><div className="text-[13.5px] font-semibold">{i + 1}. {t}</div><div className="truncate text-[12px] text-white/65">{sub}</div></div>
              </li>
            ))}
          </ol>
        </div>
      </header>
      <Tabs active={mode} onChange={(k) => setParams(k === "allocate" ? { mode: "allocate" } : {}, { replace: true })}
        tabs={[{ key: "plan", label: "Plan a goal", icon: Target }, { key: "allocate", label: "Allocate compute", icon: Coins }]} />
      {mode === "allocate" ? <AllocationsTab /> : <GoalsTab />}
    </div>
  );
}
