// Allocate compute: spend a budget one computation at a time where it is expected to pay most
// (mlpilot.mci.allocate), with every decision's prediction next to what happened.
import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { Coins, Cpu, PlayCircle, Scale, Sparkles } from "lucide-react";
import { api, useConsole, useHub, wsPath } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { ago, duration, metric, num } from "../lib/format";
import { Badge, Button, Card, Empty, ErrorBox, Loading, StatusBadge, cx } from "../components/ui";
import { Field, inputCls, Toast } from "../components/controls";

const FAMILIES: [string, string][] = [["linear", "Linear"], ["hist_gradient_boosting", "Gradient boosting"], ["random_forest", "Random forest"],
  ["extra_trees", "Extra trees"], ["lightgbm", "LightGBM"], ["xgboost", "XGBoost"]];
const LOWER = ["rmse", "mae"];

/** Small amounts need more decimals than usd() gives: $0.0042, $0.18, $3.40. */
function money(v: number | null | undefined, signed = false): string {
  if (v == null || !Number.isFinite(v)) return "–";
  const a = Math.abs(v);
  const s = a === 0 ? "0.00" : a < 0.01 ? a.toFixed(4) : a < 1 ? a.toFixed(3) : a.toFixed(2);
  return `${signed ? (v < 0 ? "−" : "+") : v < 0 ? "−" : ""}$${s}`;
}

function AllocateForm({ onStarted }: { onStarted: (id: string) => void }) {
  const { workspace } = useWorkspace();
  const ds = useHub<any[]>("/api/workspaces/{ws}/datasets");
  const latest = Object.values((ds.data || []).reduce((acc: any, x: any) => { if (!acc[x.name] || acc[x.name].version < x.version) acc[x.name] = x; return acc; }, {})) as any[];
  const [f, setF] = useState({ name: "", dataset_id: "", target: "", metric: "auto", budget_usd: "1", time_limit_min: "", worth_001: "", usd_per_hour: "" });
  const [fams, setFams] = useState<string[]>([]);
  const set = (k: string, v: any) => setF((o) => ({ ...o, [k]: v }));
  const detail = useHub<any>(f.dataset_id ? `/api/datasets/${f.dataset_id}` : null);
  const cols = detail.data ? Object.keys(detail.data.schema || {}) : [];
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const unit = f.metric === "auto" ? "of the metric" : LOWER.includes(f.metric) ? `less ${f.metric.toUpperCase()}` : f.metric.toUpperCase();
  const submit = async () => {
    setBusy(true); setErr(null);
    try {
      const r = await api("POST", wsPath(workspace, "/allocations"), {
        name: f.name || `${f.target} allocation`, dataset_id: f.dataset_id, target: f.target, metric: f.metric,
        budget_usd: f.budget_usd === "" ? null : +f.budget_usd, time_limit_s: f.time_limit_min === "" ? null : +f.time_limit_min * 60,
        usd_per_point: f.worth_001 === "" ? null : +f.worth_001 * 100, usd_per_hour: f.usd_per_hour === "" ? null : +f.usd_per_hour,
        families: fams.length ? fams : null });
      onStarted(r.id);
    } catch (e: any) { setErr(e.message); } finally { setBusy(false); }
  };
  return (
    <Card title="Where should the compute go?" subtitle="Set a budget and what better quality is worth. MLPilot runs, one at a time, whichever computation is expected to be worth more than it costs: cheap looks first when they're informative, then full runs, tuning or a blend. It stops when nothing left pays.">
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Field label="Dataset" required><select className={inputCls} value={f.dataset_id} onChange={(e) => { set("dataset_id", e.target.value); set("target", ""); }}>
          <option value="">Select…</option>{latest.map((x) => <option key={x.id} value={x.id}>{x.name} (v{x.version}, {num(x.rows)} rows)</option>)}</select></Field>
        <Field label="Predict (target column)" required><select className={inputCls} value={f.target} disabled={!detail.data} onChange={(e) => set("target", e.target.value)}>
          <option value="">Select…</option>{cols.map((c) => <option key={c}>{c}</option>)}</select></Field>
        <Field label="Metric"><select className={inputCls} value={f.metric} onChange={(e) => set("metric", e.target.value)}>
          {["auto", "auc", "accuracy", "f1", "r2", "rmse", "mae"].map((m) => <option key={m} value={m}>{m === "auto" ? "Auto (AUC, accuracy or R²)" : m.toUpperCase()}</option>)}</select></Field>
        <Field label="Budget (USD)" hint="The most it will spend"><input type="number" min={0} step="0.1" className={inputCls} value={f.budget_usd} onChange={(e) => set("budget_usd", e.target.value)} placeholder="1" /></Field>
        <Field label={`What +0.01 ${unit} is worth (USD)`} hint="Empty: the whole budget is worth +0.02"><input type="number" min={0} step="0.5" className={inputCls} value={f.worth_001} onChange={(e) => set("worth_001", e.target.value)} placeholder="3" /></Field>
        <Field label="Time limit (minutes)"><input type="number" min={1} className={inputCls} value={f.time_limit_min} onChange={(e) => set("time_limit_min", e.target.value)} placeholder="none" /></Field>
        <Field label="Machine price (USD/hour)" hint="Empty: list price of the Hub's CPUs"><input type="number" min={0} step="0.1" className={inputCls} value={f.usd_per_hour} onChange={(e) => set("usd_per_hour", e.target.value)} placeholder="list price" /></Field>
        <Field label="Name"><input className={inputCls} value={f.name} onChange={(e) => set("name", e.target.value)} placeholder="churn, $1" /></Field>
      </div>
      <div className="mt-3">
        <div className="mb-1 text-[12.5px] font-medium text-ink-700">Model families <span className="font-normal text-ink-500">(none ticked: every installed one)</span></div>
        <div className="flex flex-wrap gap-2">{FAMILIES.map(([k, label]) => {
          const on = fams.includes(k);
          return <button key={k} type="button" aria-pressed={on} onClick={() => setFams((x) => on ? x.filter((y) => y !== k) : [...x, k])}
            className={cx("rounded-full border px-3 py-1 text-[12.5px] transition-colors", on ? "border-brand-500 bg-brand-50 text-brand-700" : "border-line text-ink-600 hover:bg-ink-50")}>{label}</button>;
        })}</div>
      </div>
      <div className="mt-3 flex items-center gap-3">
        <Button variant="primary" icon={Coins} loading={busy} disabled={!f.dataset_id || !f.target || (f.budget_usd === "" && f.time_limit_min === "")} onClick={submit}>Allocate</Button>
        {err && <span className="text-[13px] text-red-600">{err}</span>}
      </div>
    </Card>
  );
}

/** Seconds with a decimal while they're short, so 0.5s vs 1.2s stays visible. */
function secs(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return "–";
  return v < 10 ? `${v.toFixed(1)}s` : duration(v);
}

function within(d: any) {
  const a = d.actual?.metric;
  if (a == null || d.actual?.failed) return null;
  return a >= d.predicted.low - 1e-9 && a <= d.predicted.high + 1e-9;
}

function DecisionTable({ decisions, metricName }: { decisions: any[]; metricName: string }) {
  if (!decisions.length) return <Empty>No computations yet.</Empty>;
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-[13px]">
        <thead><tr className="border-b border-line text-left text-ink-500">
          <th className="py-2 pr-2">#</th><th className="pr-3">Computation, and why</th><th className="pr-3">{metricName}</th>
          <th className="pr-3">Time</th><th className="text-right whitespace-nowrap">Net value</th></tr></thead>
        <tbody>{decisions.map((d: any) => {
          const w = within(d);
          return (
            <tr key={d.step} className="border-b border-line align-top last:border-0">
              <td className="py-2 pr-2 text-ink-500">{d.step}</td>
              <td className="min-w-[220px] py-2 pr-3"><div className="font-medium">{d.action}
                {d.actual?.kept === true && <Badge tone="green" className="ml-1.5">kept</Badge>}
                {d.actual?.kept === false && <Badge tone="gray" className="ml-1.5">not kept</Badge>}</div>
                <div className="text-[12px] text-ink-500">{d.reason}</div>
                {d.actual?.failed && <div className="text-[12px] text-red-600">Failed: {d.actual.error}</div>}</td>
              <td className="py-2 pr-3 whitespace-nowrap"><div className="text-ink-500">{metric(d.predicted.low)}–{metric(d.predicted.high)}</div>
                <div>{d.actual?.failed ? <Badge tone="red">failed</Badge> : <b>{metric(d.actual?.metric)}</b>}
                  {w === true && <Badge tone="green" className="ml-1.5">in range</Badge>}{w === false && <Badge tone="amber" className="ml-1.5">outside</Badge>}</div></td>
              <td className="py-2 pr-3 whitespace-nowrap"><div className="text-ink-500">{secs(d.predicted.seconds)}</div><div><b>{secs(d.actual?.seconds)}</b></div></td>
              <td className="py-2 text-right whitespace-nowrap tabular-nums">
                <div className={cx("font-semibold", d.net_usd >= 0 ? "text-green-700" : "text-red-600")}>{money(d.net_usd, true)}</div>
                <div className="text-[11.5px] text-ink-500" title="value + information − cost">{money(d.value_usd)}{d.information_usd > 0 ? ` + ${money(d.information_usd)}` : ""} − {money(d.cost_usd)}</div></td>
            </tr>);
        })}</tbody>
      </table>
      <p className="mt-2 text-[12px] text-ink-500">Each cell: the prediction in grey, what happened in bold. Ranges are 80%: about 4 in 5 results should land inside.</p>
    </div>
  );
}

export default function AllocationsTab() {
  const nav = useNavigate();
  const [selected, setSelected] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const query = useConsole<any>("allocations", { selected }, {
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
  const r = s?.result;
  const req = s?.request || {};
  const metricName = (r?.metric || (req.metric !== "auto" ? req.metric : "") || "metric").toUpperCase();
  const decisions = r?.decisions || s?.decisions || [];
  const cal = r?.calibration || {};
  const approve = async (plan: "best" | "automl") => {
    setBusy(plan);
    try {
      const out = await api("POST", `/api/compute/jobs/${s.id}/approve`, { plan });
      setToast(plan === "best" ? `Registered ${out.model} v${out.version}` : `Retraining with AutoML as job ${out.id.slice(0, 8)}; it registers ${out.model}`);
      query.refetch();
    } catch (e: any) { setToast(e.message); } finally { setBusy(null); }
  };
  const led = d.ledger || {};
  return (
    <div className="grid gap-4 xl:grid-cols-[1fr_300px]">
      <div className="min-w-0 space-y-4">
        <AllocateForm onStarted={(id) => { setSelected(id); setToast("Allocating: the first decisions appear in a few seconds"); }} />
        {s ? (
          <>
            <Card title={s.name.replace(/^allocate: /, "")} action={<StatusBadge status={s.status} dot />}
              subtitle={`${req.target}${req.budget_usd != null ? ` · budget ${money(req.budget_usd)}` : ""}${req.time_limit_s != null ? ` · within ${duration(req.time_limit_s)}` : ""}`
                + (req.usd_per_point != null ? ` · +0.01 is worth ${money(req.usd_per_point / 100)}` : "")}>
              {s.status === "running" && (
                <div className="mb-3">
                  <div className="mb-1 flex items-center justify-between text-[12.5px] text-ink-600">
                    <span className="flex items-center gap-1.5"><Cpu className="h-3.5 w-3.5 animate-pulse" />deciding, {decisions.length} computation{decisions.length === 1 ? "" : "s"} so far</span>
                    <span>{money(s.cost_usd || 0)} spent</span></div>
                  <div className="h-1.5 overflow-hidden rounded-full bg-ink-100"><div className="h-full rounded-full bg-brand-500 transition-[width] duration-500" style={{ width: `${Math.round((s.progress || 0) * 100)}%` }} /></div>
                </div>
              )}
              {s.status === "failed" && <p className="mb-3 text-[13px] text-red-600">{s.error}</p>}
              {r && (
                <div className="mb-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                  <div className="rounded-lg bg-ink-50 px-3 py-2"><div className="text-[11.5px] text-ink-500">Best model</div>
                    <div className="text-[13.5px] font-semibold">{r.best}</div></div>
                  <div className="rounded-lg bg-ink-50 px-3 py-2"><div className="text-[11.5px] text-ink-500">Test {metricName} (validation)</div>
                    <div className="text-[13.5px] font-semibold">{metric(r.test, 4)} <span className="font-normal text-ink-500">({metric(r.validation, 4)}; baseline {metric(r.baseline, 3)})</span></div></div>
                  <div className="rounded-lg bg-ink-50 px-3 py-2"><div className="text-[11.5px] text-ink-500">Spent</div>
                    <div className="text-[13.5px] font-semibold">{money(r.spent_usd)} <span className="font-normal text-ink-500">of {money(r.budget_usd)} · {duration(r.spent_seconds)}</span></div></div>
                  <div className="rounded-lg bg-ink-50 px-3 py-2"><div className="text-[11.5px] text-ink-500">Predictions held up</div>
                    <div className="text-[13.5px] font-semibold">{cal.score_within_80 != null ? `${Math.round(cal.score_within_80 * 100)}%` : "–"} <span className="font-normal text-ink-500">quality, {cal.seconds_within_80 != null ? `${Math.round(cal.seconds_within_80 * 100)}%` : "–"} time (80% ranges)</span></div></div>
                </div>
              )}
              {r && <p className="mb-3 text-[13px] text-ink-600"><b>Stopped:</b> {r.stop_reason}. Value of results: {cal.value}.</p>}
              <DecisionTable decisions={decisions} metricName={metricName} />
            </Card>
            {s.recommend && (
              <Card title="Use the winner" subtitle={s.recommend.artifact
                  ? `Register the model the allocation chose (${s.recommend.best}) as it is: tuned settings and kept steps included, test ${metricName} ${metric(s.recommend.test, 4)}. Or retrain the winning families with AutoML on all the data.`
                  : `This model can't be registered as it is (${s.recommend.artifact_problem}). Retrain the winning families with AutoML on all the data instead.`}
                action={<div className="flex flex-wrap gap-2">
                  {s.recommend.artifact && <Button variant="primary" icon={PlayCircle} loading={busy === "best"} onClick={() => approve("best")}>Register this model</Button>}
                  <Button variant={s.recommend.artifact ? "secondary" : "primary"} loading={busy === "automl"} onClick={() => approve("automl")}>Retrain with AutoML</Button></div>}>
                {(s.registered || []).length > 0 && (
                  <ul className="mb-2 space-y-1 text-[13px]">{s.registered.map((x: any) => (
                    <li key={`${x.model}-${x.version}`} className="flex items-center gap-2"><Badge tone="green">registered</Badge>
                      <button className="font-medium text-brand-700 hover:underline" onClick={() => nav(`/models?model=${encodeURIComponent(x.model)}`)}>{x.model} v{x.version}</button>
                      <span className="text-ink-500">test {metricName} {metric(x.test, 4)} · {ago(x.at)}</span></li>))}</ul>)}
                <p className="text-[13px] text-ink-600">AutoML retraining: {s.recommend.include.join(", ")}, about {duration(s.recommend.time_budget)} of search, expected {metricName} {metric(s.recommend.expected.range[0])}–{metric(s.recommend.expected.range[1])}.
                  {(s.recommend.kept_steps || []).length > 0 && <> It applies its own preprocessing, not the kept {s.recommend.kept_steps.join(", ")}.</>}</p>
                {(s.executions || []).length > 0 && (
                  <table className="mt-3 w-full text-[13px]">
                    <thead><tr className="border-b border-line text-left text-ink-500"><th className="py-2 pr-3">Model</th><th className="pr-3">Status</th>
                      <th className="pr-3">Expected</th><th className="pr-3">Actual</th><th className="pr-3">Time</th><th /></tr></thead>
                    <tbody>{s.executions.map((e: any) => (
                      <tr key={e.job_id} className="border-b border-line last:border-0">
                        <td className="py-2 pr-3 font-medium">{e.model || e.plan}</td><td className="pr-3"><StatusBadge status={e.status} dot /></td>
                        <td className="pr-3">{metric(e.expected?.range?.[0])}–{metric(e.expected?.range?.[1])}</td>
                        <td className="pr-3"><b>{metric(e.actual_metric)}</b>{e.within_range === true && <Badge tone="green" className="ml-1.5">in range</Badge>}
                          {e.within_range === false && <Badge tone={e.off_by <= 0.01 ? "sky" : "amber"} className="ml-1.5">
                            {e.actual_metric > e.expected.range[1] ? "above" : "below"} range by {metric(e.off_by)}</Badge>}</td>
                        <td className="pr-3">{duration(e.actual_seconds)}</td>
                        <td className="text-right"><Button onClick={() => nav(`/compute/jobs?job=${e.job_id}`)}>Job</Button></td>
                      </tr>))}</tbody>
                  </table>
                )}
              </Card>
            )}
          </>
        ) : <Card><Empty>No allocations yet. Start one above.</Empty></Card>}
      </div>
      <div className="h-fit space-y-4">
        <Card title="What the ledger has learned" subtitle="Every past decision in this workspace, predicted next to actual. New allocations correct their predictions from it.">
          <div className="space-y-1.5 text-[13px]">
            <div className="flex justify-between"><span className="text-ink-500">Decisions recorded</span><b>{num(led.decisions || 0)}</b></div>
            <div className="flex justify-between"><span className="text-ink-500"><Scale className="mr-1 inline h-3.5 w-3.5" />Quality inside its 80% range</span><b>{led.score_within_80 != null ? `${Math.round(led.score_within_80 * 100)}%` : "–"}</b></div>
            <div className="flex justify-between"><span className="text-ink-500">Time inside its 80% range</span><b>{led.seconds_within_80 != null ? `${Math.round(led.seconds_within_80 * 100)}%` : "–"}</b></div>
            <div className="flex justify-between"><span className="text-ink-500">Actual ÷ predicted time (median)</span><b>{led.median_time_ratio != null ? `×${led.median_time_ratio}` : "–"}</b></div>
            <div className="flex justify-between"><span className="text-ink-500">Failures</span><b>{num(led.failures || 0)}</b></div>
          </div>
        </Card>
        <Card title="Allocations">
          {d.allocations.length === 0 ? <Empty>None yet.</Empty> : (
            <ul className="space-y-1">{d.allocations.map((g: any) => (
              <li key={g.id}><button onClick={() => setSelected(g.id)} className={cx("w-full rounded-lg px-2.5 py-2 text-left hover:bg-ink-50", s?.id === g.id && "bg-brand-50")}>
                <div className="flex items-center justify-between gap-2"><span className="truncate text-[13px] font-medium">{g.name.replace(/^allocate: /, "")}</span><StatusBadge status={g.status} /></div>
                <div className="text-[11.5px] text-ink-500">{ago(g.created_at)}{g.test != null ? ` · ${(g.metric || "").toUpperCase()} ${metric(g.test)}` : ""}{g.cost_usd != null ? ` · ${money(g.cost_usd)}` : ""}</div>
              </button></li>))}</ul>)}
        </Card>
        <p className="flex gap-1.5 px-1 text-[12px] text-ink-500"><Sparkles className="mt-0.5 h-3.5 w-3.5 shrink-0" />Net value = value + information − cost. Value is the expected improvement over the best so far, times what it's worth; information is what a cheap look tells about the full run.</p>
      </div>
      <Toast message={toast} onClose={() => setToast(null)} />
    </div>
  );
}
