import { useMemo, useState } from "react";
import { CheckCircle2, Cpu, HardDrive, MemoryStick, PlayCircle, RotateCcw, ShieldAlert, SlidersHorizontal, XCircle } from "lucide-react";
import { api, useConsole, useHub, wsPath } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { ago, bytes, duration, metric, num, usd } from "../lib/format";
import { Badge, Button, Card, Empty, ErrorBox, Loading, PageHeader, StatusBadge, cx } from "../components/ui";
import { Field, inputCls, Toast } from "../components/controls";

const ALGORITHMS = ["auto", "sgd_logistic", "sgd_linear", "naive_bayes", "mlp", "xgboost_external", "xgboost", "hist_gbm", "random_forest",
  "kmeans", "pca", "anomaly"];

function PlanForm({ onPlanned }: { onPlanned: (id: string) => void }) {
  const { workspace } = useWorkspace();
  const ds = useHub<any[]>("/api/workspaces/{ws}/datasets");
  const latest = Object.values((ds.data || []).reduce((acc: any, x: any) => { if (!acc[x.name] || acc[x.name].version < x.version) acc[x.name] = x; return acc; }, {})) as any[];
  const [f, setF] = useState({ dataset_id: "", target: "", algorithm: "auto", max_memory: "4GB", max_disk: "100GB", workers: "", objective: "balanced", execution: "adaptive" });
  const set = (k: string, v: any) => setF((o) => ({ ...o, [k]: v }));
  const detail = useHub<any>(f.dataset_id ? `/api/datasets/${f.dataset_id}` : null);
  const cols = detail.data ? Object.keys(detail.data.schema || {}) : [];
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const submit = async () => {
    setBusy(true); setErr(null);
    try {
      const r = await api("POST", wsPath(workspace, "/zerogpu/plans"), {
        dataset_id: f.dataset_id, target: f.target || null, algorithm: f.algorithm, max_memory: f.max_memory || null,
        max_disk: f.max_disk || null, workers: f.workers === "" ? null : +f.workers, objective: f.objective, execution: f.execution });
      onPlanned(r.id);
    } catch (e: any) { setErr(e.message); } finally { setBusy(false); }
  };
  return (
    <Card title="Train within a memory budget" subtitle="ZeroGPU streams the data instead of loading it: it measures this machine, profiles the data in bounded memory, pilots each algorithm and compares every execution plan before anything big runs.">
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Field label="Dataset" required><select className={inputCls} value={f.dataset_id} onChange={(e) => { set("dataset_id", e.target.value); set("target", ""); }}>
          <option value="">Select…</option>{latest.map((x) => <option key={x.id} value={x.id}>{x.name} (v{x.version}, {num(x.rows)} rows)</option>)}</select></Field>
        <Field label="Target" hint="Empty: anomaly detection"><select className={inputCls} value={f.target} disabled={!detail.data} onChange={(e) => set("target", e.target.value)}>
          <option value="">None</option>{cols.map((c) => <option key={c}>{c}</option>)}</select></Field>
        <Field label="Algorithm" hint="If it doesn't fit you'll be asked to approve an alternative"><select className={inputCls} value={f.algorithm} onChange={(e) => set("algorithm", e.target.value)}>
          {ALGORITHMS.map((a) => <option key={a}>{a}</option>)}</select></Field>
        <Field label="Objective"><select className={inputCls} value={f.objective} onChange={(e) => set("objective", e.target.value)}>
          {["balanced", "accuracy", "cost", "speed"].map((a) => <option key={a}>{a}</option>)}</select></Field>
        <Field label="Max memory"><input className={inputCls} value={f.max_memory} onChange={(e) => set("max_memory", e.target.value)} placeholder="4GB" /></Field>
        <Field label="Max temporary SSD"><input className={inputCls} value={f.max_disk} onChange={(e) => set("max_disk", e.target.value)} placeholder="100GB" /></Field>
        <Field label="Workers" hint="Empty: CPU cores"><input type="number" min={1} className={inputCls} value={f.workers} onChange={(e) => set("workers", e.target.value)} placeholder="auto" /></Field>
        <Field label="Execution"><select className={inputCls} value={f.execution} onChange={(e) => set("execution", e.target.value)}>
          {["adaptive", "zerogpu", "hybrid", "distributed", "streaming", "out_of_core", "in_memory"].map((a) => <option key={a}>{a}</option>)}</select></Field>
      </div>
      <div className="mt-3 flex items-center gap-3">
        <Button variant="primary" icon={Cpu} loading={busy} disabled={!f.dataset_id} onClick={submit}>Plan</Button>
        {err && <span className="text-[13px] text-red-600">{err}</span>}
      </div>
    </Card>
  );
}

/** What if the budget were different? Drag the budget and see which plans' estimated peak RAM fits under it.
 *  It reads the estimates of this planning run (sample plans keep the size they were planned at): re-plan to have the
 *  engine re-size samples and re-check disk and workers. The line follows the pointer with no easing (direct
 *  manipulation); only the fit / no-fit colour eases. */
function BudgetExplorer({ ps, onReplan, replanning }: { ps: any; onReplan: (bytes: number) => void; replanning: boolean }) {
  const plans: any[] = (ps.plans || []).filter((p: any) => p.est_peak_memory > 0);
  const limit: number = plans[0]?.memory_limit || ps.budget?.memory_bytes || 0;
  const [lo, hi] = useMemo(() => {
    const peaks = plans.map((p) => p.est_peak_memory);
    return [Math.min(...peaks, limit) * 0.6, Math.max(...peaks, limit) * 1.4];
  }, [ps]);
  const toPos = (b: number) => Math.max(0, Math.min(100, (100 * Math.log(b / lo)) / Math.log(hi / lo)));
  const fromPos = (pos: number) => lo * Math.pow(hi / lo, pos / 100);
  const [pos, setPos] = useState(() => toPos(limit));
  if (!plans.length || !limit) return null;
  const budget = fromPos(pos);
  const other = (p: any) => (p.reasons || []).filter((r: string) => !r.includes("working memory"));
  const fitsAt = (p: any) => p.est_peak_memory <= budget && other(p).length === 0;
  const fitting = plans.filter(fitsAt);
  const hib = ps.higher_is_better !== false;
  const best = fitting.filter((p) => p.est_quality != null).sort((a, b) => (hib ? b.est_quality - a.est_quality : a.est_quality - b.est_quality))[0];
  const changed = Math.abs(budget - limit) / limit > 0.02;
  return (
    <div className="rounded-xl border border-line p-3.5">
      {/* fixed structure (title + buttons, then one summary line) so nothing above the slider moves while it is dragged */}
      <div className="mb-1 flex flex-wrap items-center gap-x-3 gap-y-2">
        <div className="flex items-center gap-2 whitespace-nowrap text-[14px] font-semibold"><SlidersHorizontal className="h-4 w-4 text-brand-600" />Budget explorer</div>
        <div className={cx("ml-auto flex flex-wrap items-center justify-end gap-2 transition-opacity duration-150", !changed && "invisible opacity-0")} aria-hidden={!changed}>
          <Button icon={RotateCcw} variant="ghost" className="whitespace-nowrap" disabled={!changed} onClick={() => setPos(toPos(limit))}>Planned budget</Button>
          <Button icon={Cpu} className="whitespace-nowrap" loading={replanning} disabled={!changed} onClick={() => onReplan(budget)}>Re-plan at <span className="inline-block min-w-[4.6em] text-left tabular-nums">{bytes(budget)}</span></Button>
        </div>
      </div>
      <div className="mb-2 truncate text-[13px] text-ink-700" aria-live="polite"><b className="tabular-nums text-ink-900">{fitting.length}</b> of {plans.length} plans fit in{" "}
        <b className="tabular-nums text-ink-900">{bytes(budget)}</b>{best ? <> · best expected {ps.metric} <b className="tabular-nums text-ink-900">{metric(best.est_quality, 4)}</b> ({best.label})</> : " · none: raise the budget"}</div>
      <input type="range" min={0} max={100} step={0.1} value={pos} onChange={(e) => setPos(+e.target.value)} aria-label="Memory budget"
        aria-valuetext={bytes(budget)} className="mb-3 w-full cursor-pointer accent-brand-600" />
      <div className="space-y-1.5">
        {plans.map((p) => {
          const ok = fitsAt(p);
          const why = other(p);
          return (
            <div key={p.name} className="grid grid-cols-[1fr_auto] items-center gap-x-3 gap-y-1 text-[12.5px] sm:grid-cols-[minmax(140px,280px)_1fr_76px]">
              <div className="truncate" title={p.name}>{p.label}<span className="text-ink-500"> · {p.train_rows ? "sample" : p.mode === "distributed" ? `${p.workers} workers` : p.mode.replace(/_/g, "-")}{p.accelerator === "gpu" ? " · GPU" : ""}</span></div>
              <div className="relative order-last col-span-2 h-2.5 overflow-hidden rounded-full bg-slate-100 sm:order-none sm:col-span-1" title={why.length ? why.join("; ") : undefined}>
                <div className={cx("h-full rounded-full transition-colors duration-150", ok ? "bg-green-500" : why.length ? "bg-slate-300" : "bg-red-400")}
                  style={{ transform: `translateX(${toPos(p.est_peak_memory) - 100}%)` }} />
                <div className="pointer-events-none absolute inset-0" style={{ transform: `translateX(${pos}%)` }}>
                  <div className="h-full w-0.5 -translate-x-1/2 bg-ink-900" />
                </div>
              </div>
              <div className={cx("text-right tabular-nums transition-colors duration-150", ok ? "text-green-700" : "text-ink-500")}>{bytes(p.est_peak_memory)}</div>
            </div>
          );
        })}
      </div>
      <p className="mt-2.5 text-[11.5px] text-ink-500">Estimated peak RAM of each plan from this run (log scale). Grey: blocked by something other than memory
        (disk, GPU). Sample plans keep their planned size: re-plan to re-size them and re-run the pilots.</p>
    </div>
  );
}

function PlanTable({ ps, onRun, busy, blocked }: { ps: any; onRun: (name: string) => void; busy: string | null; blocked: boolean }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-[13px]">
        <thead><tr className="border-b border-line text-left text-ink-500">
          <th className="py-2 pr-3">Plan</th><th className="pr-3">Execution</th><th className="pr-3">Peak RAM</th><th className="pr-3">Temp SSD</th>
          <th className="pr-3">Workers</th><th className="pr-3">Runtime</th><th className="pr-3">Pilot {ps.metric}</th><th className="pr-3">Expected</th>
          <th className="pr-3">Cost</th><th /></tr></thead>
        <tbody>{ps.plans.map((p: any) => {
          const rec = p.name === ps.recommended;
          return (
            <tr key={p.name} className={cx("border-b border-line align-top last:border-0", rec && "bg-brand-50/60")}>
              <td className="py-2 pr-3"><div className="font-medium">{p.label}{p.train_rows ? ` (sample of ${num(p.train_rows)})` : ""}</div>
                <div className="text-[11.5px] text-ink-500">{p.name}</div>
                {!p.fits && <div className="mt-0.5 text-[11.5px] text-red-600">{(p.reasons || []).join("; ")}</div>}
                {(p.notes || []).map((n: string) => <div key={n} className="mt-0.5 text-[11.5px] text-ink-500">{n}</div>)}</td>
              <td className="pr-3">{p.execution}{p.accelerator === "gpu" && <Badge tone="sky" className="ml-1">GPU</Badge>}</td>
              <td className="pr-3">{bytes(p.est_peak_memory)} <span className="text-ink-400">/ {bytes(p.memory_limit)}</span></td>
              <td className="pr-3">{p.est_temp_disk ? bytes(p.est_temp_disk) : "–"}</td>
              <td className="pr-3">{p.workers}</td>
              <td className="pr-3">{duration(p.est_runtime_s)}</td>
              <td className="pr-3">{metric(p.pilot_quality, 4)}</td>
              <td className="pr-3"><b>{metric(p.est_quality, 4)}</b></td>
              <td className="pr-3">{p.est_cost != null ? usd(p.est_cost, 4) : "–"}</td>
              <td className="text-right">{rec && <Badge tone="blue" className="mb-1">Recommended</Badge>}
                {p.fits && !blocked && <Button variant={rec ? "primary" : "secondary"} icon={PlayCircle} loading={busy === p.name} onClick={() => onRun(p.name)}>Train</Button>}</td>
            </tr>);
        })}</tbody>
      </table>
    </div>
  );
}

function Substitution({ sub, onApprove, busy }: { sub: any; onApprove: (algo: string) => void; busy: string | null }) {
  return (
    <div className="rounded-xl border border-amber-300 bg-amber-50 p-4">
      <div className="mb-1 flex items-center gap-2 font-semibold text-amber-800"><ShieldAlert className="h-4 w-4" />{sub.requested} does not fit this budget</div>
      <p className="mb-3 text-[13px] text-amber-900">{sub.reason}</p>
      <div className="grid gap-2 md:grid-cols-2">{(sub.alternatives || []).map((a: any) => (
        <div key={a.plan} className="rounded-lg border border-amber-200 bg-white p-3 text-[13px]">
          <div className="font-medium">{a.label || a.algorithm}</div>
          <div className="text-ink-600">{a.tradeoff || a.why}</div>
          <div className="mt-1 text-[12px] text-ink-500">expected {metric(a.est_quality, 4)} · peak {bytes(a.est_peak_memory)} · {duration(a.est_runtime_s)}</div>
          <Button className="mt-2" variant="primary" loading={busy === a.algorithm} onClick={() => onApprove(a.algorithm)}>Approve {a.algorithm}</Button>
        </div>))}</div>
      <p className="mt-2 text-[12px] text-amber-800">Nothing is substituted without your approval; the approver is recorded on the run.</p>
    </div>
  );
}

function fmtPva(k: string, v: number | null | undefined): string {
  if (k === "peak_ram" || k === "temp_disk") return bytes(v);
  if (k === "runtime_s") return duration(v);
  if (k === "cost_usd") return usd(v, 4);
  return metric(v, 4);
}

function FitResult({ f }: { f: any }) {
  const r = f.result;
  return (
    <div className="rounded-xl border border-line p-4">
      <div className="mb-2 flex items-center justify-between gap-2">
        <div><div className="font-medium">{r?.plan?.name || f.plan || "recommended plan"}</div>
          <div className="text-[11.5px] text-ink-500">{ago(f.created_at)}{f.approved_substitution ? ` · approved substitute ${f.approved_substitution}` : ""}</div></div>
        <StatusBadge status={f.status} dot />
      </div>
      {f.status === "failed" && <p className="text-[13px] text-red-600">{f.error}</p>}
      {f.status === "running" && <div className="font-mono text-[12px] text-ink-600">{(f.logs || []).slice(-3).map((l: string, i: number) => <div key={i}>{l}</div>)}</div>}
      {r && (
        <div className="grid gap-3 md:grid-cols-2">
          <table className="text-[13px]"><tbody>
            {Object.entries(r.predicted_vs_actual || {}).map(([k, v]: any) => (
              <tr key={k} className="border-b border-line last:border-0"><td className="py-1 pr-3 text-ink-500">{k}</td>
                <td className="pr-3">predicted {fmtPva(k, v.predicted)}</td><td><b>actual {fmtPva(k, v.actual)}</b></td></tr>))}
          </tbody></table>
          <div className="space-y-1 text-[13px]">
            <div className="flex items-center gap-1.5"><MemoryStick className="h-4 w-4 text-brand-600" />peak RAM <b>{bytes(r.peak_rss)}</b> of {bytes(r.memory_limit)}
              {r.within_budget ? <CheckCircle2 className="h-4 w-4 text-green-600" /> : <XCircle className="h-4 w-4 text-red-600" />}</div>
            <div className="flex items-center gap-1.5"><HardDrive className="h-4 w-4 text-brand-600" />read {bytes(r.disk_read_bytes)}, wrote {bytes(r.disk_write_bytes)}, spill peak {bytes(r.spill_peak_bytes)}</div>
            <div>{num(r.rows_read)} rows read at {num(r.throughput_rows_s)} rows/s · {r.passes} pass(es) · {usd(r.cost_usd, 4)}</div>
            <div className="text-ink-500">{Object.entries(r.metrics || {}).filter(([, v]) => typeof v === "number").map(([k, v]: any) => `${k} ${metric(v, 4)}`).join(" · ")}</div>
          </div>
        </div>
      )}
    </div>
  );
}

export default function ZeroGPU() {
  const { workspace } = useWorkspace();
  const [selected, setSelected] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const query = useConsole<any>("zerogpu", { selected }, {
    placeholderData: (p: any) => p,
    refetchInterval: (q: any) => {
      const s = q.state.data?.selected;
      return s && (s.status === "running" || (s.fits || []).some((e: any) => ["queued", "running"].includes(e.status))) ? 2000 : false;
    },
  } as any);
  if (query.isLoading) return <Loading />;
  if (query.error) return <ErrorBox error={query.error} />;
  const d = query.data;
  const s = d.selected;
  const ps = s?.planset;
  const sub = ps?.substitution;
  const fit = async (body: any, key: string) => {
    setBusy(key);
    try {
      const r = await api("POST", `/api/compute/jobs/${s.id}/zerogpu-fit`, body);
      setToast(`Training started as job ${r.id.slice(0, 8)}`);
      query.refetch();
    } catch (e: any) { setToast(e.message); } finally { setBusy(null); }
  };
  const replan = async (b: number) => {
    setBusy("replan");
    try {
      const r = await api("POST", wsPath(workspace, "/zerogpu/plans"), { ...s.request, max_memory: `${Math.max(1, Math.round(b / 1e6))}MB` });
      setSelected(r.id); setToast(`Re-planning at ${bytes(b)}`);
    } catch (e: any) { setToast(e.message); } finally { setBusy(null); }
  };
  return (
    <div>
      <PageHeader crumbs={[{ label: "Compute" }, { label: "ZeroGPU" }]} title="ZeroGPU: data larger than RAM"
        subtitle="Profile, plan and train on a CPU with limited memory: streaming, out-of-core and distributed plans compared on measured numbers, with the prediction next to the result." />
      <div className="grid gap-4 xl:grid-cols-[1fr_300px]">
        <div className="min-w-0 space-y-4">
          <PlanForm onPlanned={(id) => { setSelected(id); setToast("Profiling and running pilots"); }} />
          {s ? (
            <>
              <Card title={s.name} subtitle={s.request ? `${s.request.target || "anomaly detection"} · ${s.request.max_memory || "free"} RAM · ${s.request.objective}` : undefined}
                action={<StatusBadge status={s.status} dot />}>
                {s.status === "running" && <div className="space-y-1 font-mono text-[12px] text-ink-600">{(s.logs || []).slice(-6).map((l: string, i: number) => <div key={i}>{l}</div>)}</div>}
                {s.status === "failed" && <p className="text-[13px] text-red-600">{s.error}</p>}
                {ps && (
                  <div className="space-y-4">
                    <ol className="grid gap-2 md:grid-cols-2">{(ps.answers || []).map((a: any, i: number) => (
                      <li key={i} className="rounded-lg bg-ink-50 p-2.5 text-[13px]"><div className="font-medium">{i + 1}. {a.question}</div><div className="text-ink-600">{a.answer}</div></li>))}</ol>
                    {sub && !sub.approved && <Substitution sub={sub} busy={busy} onApprove={(algo) => fit({ approve_substitution: algo }, algo)} />}
                    <PlanTable ps={ps} busy={busy} blocked={!!sub && !sub.approved} onRun={(name) => fit({ plan: name }, name)} />
                    {s.request?.dataset_id && <BudgetExplorer ps={ps} replanning={busy === "replan"} onReplan={replan} />}
                    {ps.recommended && <p className="text-[13px] text-ink-600">Recommended <b>{ps.recommended}</b>: {ps.why}</p>}
                    {(ps.warnings || []).map((w: string) => <p key={w} className="text-[12px] text-amber-700">{w}</p>)}
                  </div>
                )}
              </Card>
              {(s.fits || []).length > 0 && <Card title="Runs" subtitle="Predicted vs actual for every plan you trained.">
                <div className="space-y-3">{s.fits.map((f: any) => <FitResult key={f.id} f={f} />)}</div></Card>}
              {ps?.gpu_guidance && <Card title="When is a GPU needed?" subtitle="Honest guidance: most tabular work at this scale runs on CPU.">
                <table className="w-full text-[13px]"><tbody>{ps.gpu_guidance.map((g: any) => (
                  <tr key={g.workload} className="border-b border-line last:border-0"><td className="py-1.5 pr-3">{g.workload}</td><td className="text-ink-600">{g.gpu}</td></tr>))}</tbody></table></Card>}
            </>
          ) : <Card><Empty>No plans yet. Pick a dataset above.</Empty></Card>}
        </div>
        <Card title="Plans" className="h-fit">
          {d.plans.length === 0 ? <Empty>None yet.</Empty> : (
            <ul className="space-y-1">{d.plans.map((g: any) => (
              <li key={g.id}><button onClick={() => setSelected(g.id)} className={cx("w-full rounded-lg px-2.5 py-2 text-left hover:bg-ink-50", s?.id === g.id && "bg-brand-50")}>
                <div className="flex items-center justify-between gap-2"><span className="truncate text-[13px] font-medium">{g.name.replace(/^zerogpu plan: /, "")}</span><StatusBadge status={g.status} /></div>
                <div className="text-[11.5px] text-ink-500">{ago(g.created_at)}{g.recommended ? ` · ${g.recommended}` : ""}</div>
              </button></li>))}</ul>)}
        </Card>
      </div>
      <Toast message={toast} onClose={() => setToast(null)} />
    </div>
  );
}
