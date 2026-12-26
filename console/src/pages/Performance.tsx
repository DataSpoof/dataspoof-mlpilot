// Performance & Reliability: the Performance Doctor (measure where time goes, recommend, apply after approval,
// measure again), SLOs with error budgets, capacity and cost per endpoint, GPUs and the workspace GPU quota, and
// the private LLM server's status and benchmark.
import { useState } from "react";
import { Activity, Bot, Cpu, Gauge, HeartPulse, Play, Server, Stethoscope, Timer, Wand2, Zap } from "lucide-react";
import { api, useAction, useHub, wsPath } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { bytes, isNum, num } from "../lib/format";
import { Badge, Button, Card, DataTable, Empty, ErrorBox, KpiCard, KpiRow, Loading, PageHeader, Progress, Tabs, cx } from "../components/ui";
import { Field, inputCls } from "../components/controls";

const SEV: Record<string, any> = { high: "red", medium: "amber", low: "sky" };
const STATE: Record<string, any> = { ok: "green", "at risk": "amber", breached: "red", "no traffic": "gray" };
const ms = (v: any, d = 1) => (isNum(v) ? `${v.toFixed(d)} ms` : "–");
const pctOf = (v: any, d = 2) => (isNum(v) ? `${(v * 100).toFixed(d)}%` : "–");

export default function Performance() {
  const [tab, setTab] = useState("doctor");
  return (
    <div>
      <PageHeader crumbs={[{ label: "Monitoring" }, { label: "Performance" }]} title="Performance & Reliability"
        subtitle="Find out where a prediction spends its time and fix it with one approval, keep each endpoint inside its targets, and see GPUs and the private LLM server." />
      <div className="mb-4">
        <Tabs active={tab} onChange={setTab} tabs={[
          { key: "doctor", label: "Performance Doctor", icon: Stethoscope }, { key: "reliability", label: "Reliability", icon: HeartPulse },
          { key: "gpus", label: "GPUs", icon: Cpu }, { key: "llm", label: "Private LLM", icon: Bot }]} />
      </div>
      {tab === "doctor" && <Doctor />}
      {tab === "reliability" && <Reliability />}
      {tab === "gpus" && <Gpus />}
      {tab === "llm" && <Llm />}
    </div>
  );
}

// ── Performance Doctor ──────────────────────────────────────────────────────────────────────────────
function Doctor() {
  const deps = useHub<any>("/api/workspaces/{ws}/reliability");
  const datasets = useHub<any[]>("/api/workspaces/{ws}/datasets");
  const [kind, setKind] = useState<"deployment" | "dataset">("deployment");
  const [id, setId] = useState("");
  const [diag, setDiag] = useState<any>(null);
  const [result, setResult] = useState<any>(null);
  const run = useAction(() => api("POST", kind === "deployment" ? `/api/deployments/${id}/doctor` : `/api/datasets/${id}/doctor`));
  const apply = useAction((action: string) => api("POST", "/api/doctor/apply", { target: kind, id, action }));
  const off = useAction(() => api("DELETE", `/api/deployments/${id}/fast-scoring`));
  const options = kind === "deployment" ? (deps.data?.deployments || []).map((d: any) => ({ id: d.deployment_id, label: `${d.name} · ${d.model} v${d.version}` }))
    : (datasets.data || []).map((d: any) => ({ id: d.id, label: `${d.name} v${d.version}` }));
  const diagnose = async () => { setResult(null); setDiag(null); setDiag(await run.mutateAsync(undefined as any)); };
  const doApply = async (action: string) => {
    const r = await apply.mutateAsync(action);
    setResult(r);
    if (r.applied && kind === "dataset") setId(r.dataset.id);
  };
  return (
    <div className="grid gap-4">
      <Card title="Diagnose" subtitle="measures on your own data, nothing changes until you approve">
        <div className="grid items-end gap-3 md:grid-cols-[180px_1fr_auto]">
          <Field label="What to check">
            <select className={inputCls} value={kind} onChange={(e) => { setKind(e.target.value as any); setId(""); setDiag(null); setResult(null); }}>
              <option value="deployment">A deployed model</option><option value="dataset">A dataset</option>
            </select>
          </Field>
          <Field label={kind === "deployment" ? "Deployment" : "Dataset"}>
            <select className={inputCls} value={id} onChange={(e) => { setId(e.target.value); setDiag(null); setResult(null); }}>
              <option value="">Choose…</option>
              {options.map((o: any) => <option key={o.id} value={o.id}>{o.label}</option>)}
            </select>
          </Field>
          <Button variant="primary" icon={Stethoscope} disabled={!id} loading={run.isPending} onClick={diagnose}>Run the Doctor</Button>
        </div>
        {options.length === 0 && !deps.isLoading && <p className="mt-3 text-[13px] text-ink-500">{kind === "deployment" ? "No live deployments in this workspace yet." : "No datasets yet."}</p>}
        {run.error && <div className="mt-3"><ErrorBox error={run.error} /></div>}
      </Card>
      {run.isPending && <Loading text="Measuring: timing each stage at several batch sizes" />}
      {diag && <Diagnosis diag={diag} onApply={doApply} applying={apply.isPending ? (apply.variables as any) : null}
        onFastOff={async () => { await off.mutateAsync(undefined as any); await diagnose(); }} />}
      {apply.error && <ErrorBox error={apply.error} />}
      {result && <ApplyResult r={result} />}
    </div>
  );
}

function Diagnosis({ diag, onApply, applying, onFastOff }: { diag: any; onApply: (a: string) => void; applying: string | null; onFastOff: () => void }) {
  const isModel = diag.kind === "model";
  return (
    <>
      <Card title="What the Doctor found" subtitle={diag.explanation?.source === "private-llm" ? "explained by your private LLM" : undefined}>
        <p className="text-[14px] leading-relaxed text-ink-700">{diag.explanation?.summary}</p>
        {diag.regression?.measured && (
          <p className="mt-2 text-[13px] text-ink-500">Compared with v{diag.regression.previous_version}: {ms(diag.regression.previous_ms)} → {ms(diag.regression.current_ms)} for one record
            ({diag.regression.change > 0 ? "+" : ""}{(diag.regression.change * 100).toFixed(0)}%).</p>)}
      </Card>
      {isModel ? (
        <>
          <KpiRow cols={4}>
            <KpiCard icon={Timer} label="One record" value={ms(diag.batches?.[0]?.total_ms)} tone="blue" />
            <KpiCard icon={Zap} label="Best records a second" value={num(diag.max_rows_per_s)} tone="green" />
            <KpiCard icon={Activity} label="Fixed cost per request" value={ms(diag.fixed_ms, 2)} tone="amber" />
            <KpiCard icon={Gauge} label="Bottleneck" value={<span className="text-[17px]">{diag.bottleneck}</span>} tone="purple" />
          </KpiRow>
          <Card title="Where the time goes" subtitle={`${diag.subject?.sample_rows ?? ""} records from the training data`}>
            <DataTable rowKey={(r: any) => String(r.batch)} rows={diag.batches || []} dense columns={[
              { key: "batch", header: "Records per request", render: (r: any) => num(r.batch) },
              { key: "total_ms", header: "Total", align: "right", render: (r: any) => ms(r.total_ms) },
              { key: "parse_ms", header: "JSON to table", align: "right", render: (r: any) => ms(r.parse_ms, 2) },
              { key: "preprocess_ms", header: "Preprocessing", align: "right", render: (r: any) => ms(r.preprocess_ms, 2) },
              { key: "estimator_ms", header: "Model", align: "right", render: (r: any) => ms(r.estimator_ms, 2) },
              { key: "rows_per_s", header: "Records a second", align: "right", render: (r: any) => num(r.rows_per_s) },
              { key: "split", header: "Split", render: (r: any) => <StageBar r={r} /> }]} />
          </Card>
          {diag.fast_scoring?.enabled && (
            <Card title="Fast scoring is on" action={<Button onClick={onFastOff}>Turn off</Button>}>
              <p className="text-[13px] text-ink-600">This endpoint scores with ONNX Runtime since {diag.fast_scoring.at}. Predictions were checked to match the original model before it was switched on.</p>
            </Card>)}
        </>
      ) : (
        <KpiRow cols={4}>
          <KpiCard icon={Server} label="Rows" value={num(diag.rows)} tone="blue" />
          <KpiCard icon={Server} label="Columns" value={num(diag.columns)} tone="sky" />
          <KpiCard icon={Gauge} label="Memory now" value={bytes(diag.memory_bytes)} tone="amber" />
          <KpiCard icon={Zap} label="With smaller types" value={bytes(diag.memory_after_bytes)} tone="green" />
        </KpiRow>
      )}
      <Card title="Recommendations" subtitle={`${diag.recommendations?.length || 0}`}>
        {(diag.recommendations || []).length === 0 ? <Empty>Nothing to improve: this is already in good shape.</Empty> : (
          <div className="grid gap-3">
            {diag.recommendations.map((r: any) => (
              <div key={r.id} className="rounded-xl border border-line/90 p-3.5">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="min-w-0">
                    <div className="flex items-center gap-2"><Badge tone={SEV[r.severity]}>{r.severity}</Badge><span className="font-semibold text-ink-900">{r.title}</span></div>
                    <p className="mt-1.5 text-[13.5px] text-ink-600">{r.why}</p>
                    <p className="mt-1 text-[13px] text-emerald-700">Expected: {r.expected_gain}</p>
                  </div>
                  {r.action && <Button variant="primary" icon={Wand2} loading={applying === r.action} disabled={!!applying} onClick={() => onApply(r.action)}
                    title="Applies the change, records who approved it, and measures again">Approve & apply</Button>}
                </div>
              </div>))}
          </div>)}
      </Card>
    </>
  );
}

function StageBar({ r }: { r: any }) {
  const t = r.total_ms || 1;
  const parts = [["bg-sky-400", r.parse_ms], ["bg-amber-400", r.preprocess_ms], ["bg-indigo-500", r.estimator_ms]] as const;
  return (
    <div className="flex h-2 w-40 overflow-hidden rounded-full bg-slate-100" title="JSON to table · preprocessing · model">
      {parts.map(([c, v], i) => <div key={i} className={c} style={{ width: `${Math.max(0, Math.min(100, ((v || 0) / t) * 100))}%` }} />)}
    </div>
  );
}

function ApplyResult({ r }: { r: any }) {
  const before = r.before?.latency_ms, after = r.after?.latency_ms;
  return (
    <Card title={r.applied ? "Applied" : "Not applied"} subtitle={r.applied ? "measured again after the change" : undefined}>
      <p className="text-[14px] text-ink-700">{r.reason}</p>
      {r.applied && r.action === "fast_scoring" && before && after && (
        <div className="mt-3"><DataTable rowKey={(x: any) => x.k} dense rows={Object.keys(before).map((k) => ({ k, b: before[k], a: after[k] }))} columns={[
          { key: "k", header: "Records per request", render: (x: any) => num(Number(x.k)) },
          { key: "b", header: "Before", align: "right", render: (x: any) => ms(x.b, 2) },
          { key: "a", header: "After", align: "right", render: (x: any) => ms(x.a, 2) },
          { key: "s", header: "Faster", align: "right", render: (x: any) => (x.a ? `${(x.b / x.a).toFixed(1)}×` : "–") }]} />
          <p className="mt-2 text-[12.5px] text-ink-500">Agreement with the original model: {pctOf(r.report?.agreement)} of {num(r.report?.rows_checked)} records.</p></div>)}
      {r.applied && r.action === "optimize_dtypes" && (
        <p className="mt-2 text-[13px] text-ink-600">{bytes(r.before.memory_bytes)} → <b>{bytes(r.after.memory_bytes)}</b> ({Object.keys(r.columns || {}).length} columns changed).</p>)}
    </Card>
  );
}

// ── Reliability ─────────────────────────────────────────────────────────────────────────────────────
function Reliability() {
  const q = useHub<any>("/api/workspaces/{ws}/reliability");
  const [sel, setSel] = useState<string | null>(null);
  if (q.isLoading) return <Loading />;
  if (q.error) return <ErrorBox error={q.error} />;
  const s = q.data.summary, rows = q.data.deployments || [];
  return (
    <div className="grid gap-4">
      <KpiRow cols={5}>
        <KpiCard icon={Server} label="Live endpoints" value={num(s.total)} tone="blue" />
        <KpiCard icon={HeartPulse} label="Within targets" value={num(s.ok)} tone="green" />
        <KpiCard icon={Activity} label="At risk" value={num(s.at_risk)} tone="amber" highlight={s.at_risk ? "amber" : undefined} />
        <KpiCard icon={Gauge} label="Targets missed" value={num(s.breached)} tone="red" highlight={s.breached ? "red" : undefined} />
        <KpiCard icon={Cpu} label="Need more servers" value={num(s.needs_capacity)} tone="purple" />
      </KpiRow>
      <Card title="Service level objectives" subtitle="over each endpoint's window (30 days unless set)">
        <DataTable rowKey={(r: any) => r.deployment_id} rows={rows} onRowClick={(r: any) => setSel(r.deployment_id)} selected={sel}
          empty="No live deployments yet." columns={[
          { key: "name", header: "Endpoint", render: (r: any) => <div><div className="font-semibold text-ink-900">{r.name}</div><div className="text-[12px] text-ink-500">{r.model} v{r.version} · {r.environment}</div></div> },
          { key: "status", header: "Status", render: (r: any) => <Badge tone={STATE[r.status]} dot>{r.status}</Badge> },
          { key: "avail", header: "Availability", align: "right", render: (r: any) => <span>{pctOf(r.sli.availability)}<span className="text-ink-400"> / {pctOf(r.slo.availability_target, 1)}</span></span> },
          { key: "lat", header: `Fast enough`, align: "right", render: (r: any) => <span>{pctOf(r.sli.latency)}<span className="text-ink-400"> / {pctOf(r.slo.latency_target, 1)} under {r.slo.latency_ms} ms</span></span> },
          { key: "budget", header: "Error budget left", render: (r: any) => <Budget b={r.budget.availability} /> },
          { key: "p95", header: "p95", align: "right", render: (r: any) => ms(r.latency_ms.p95) },
          { key: "cap", header: "Servers", align: "right", render: (r: any) => r.capacity.servers_needed ? `${r.capacity.servers_needed} needed / ${r.capacity.servers_now}` : "–" },
          { key: "cost", header: "Per 1,000", align: "right", render: (r: any) => r.cost.configured && isNum(r.cost.cost_per_1000) ? `${r.cost.currency} ${r.cost.cost_per_1000.toFixed(2)}` : "–" }]} />
      </Card>
      {sel && <EndpointDetail id={sel} />}
    </div>
  );
}

function Budget({ b }: { b: any }) {
  if (!b || !isNum(b.remaining_pct)) return <span className="text-ink-400">–</span>;
  const v = Math.max(0, Math.min(100, b.remaining_pct));
  return <div className="w-32"><div className="mb-0.5 text-[12px] font-semibold">{b.remaining_pct.toFixed(0)}%</div><Progress value={v} tone={v < 10 ? "red" : v < 50 ? "amber" : "green"} /></div>;
}

function EndpointDetail({ id }: { id: string }) {
  const q = useHub<any>(`/api/deployments/${id}/reliability`);
  const [edit, setEdit] = useState<any>(null);
  const save = useAction((slo: any) => api("PUT", `/api/deployments/${id}/slo`, slo));
  if (q.isLoading) return <Loading />;
  if (q.error) return <ErrorBox error={q.error} />;
  const r = q.data;
  const slo = edit || r.slo;
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Card title={`${r.name}: burn rate`} subtitle="how fast the error budget is being spent (1× lasts the whole window)">
        <DataTable rowKey={(x: any) => x.w} dense rows={Object.entries(r.burn).map(([w, v]: any) => ({ w, ...v }))} columns={[
          { key: "w", header: "Last" }, { key: "requests", header: "Requests", align: "right", render: (x: any) => num(x.requests) },
          { key: "availability", header: "Errors burn", align: "right", render: (x: any) => burnCell(x.availability) },
          { key: "latency", header: "Slowness burn", align: "right", render: (x: any) => burnCell(x.latency) }]} />
        {(r.burning.availability || r.burning.latency) && <p className="mt-2 text-[13px] text-rose-700">Burning {r.burning.availability || r.burning.latency}: at this pace the budget runs out well before the window ends.</p>}
        <p className="mt-2 text-[13px] text-ink-600">{r.capacity.message}</p>
        <p className="mt-1 text-[13px] text-ink-600">{r.cost.message}</p>
        {(r.anomalies || []).length > 0 && <div className="mt-3"><div className="mb-1 text-[13px] font-semibold text-ink-800">Unusual hours</div>
          {r.anomalies.map((a: any) => <div key={a.hour} className="text-[13px] text-ink-600">{a.hour.replace("T", " ")}: p95 {ms(a.p95_ms)} against a usual {ms(a.usual_p95_ms)} ({num(a.requests)} requests)</div>)}</div>}
      </Card>
      <Card title="Targets" subtitle="alerts are raised when an endpoint with targets burns its budget">
        <div className="grid gap-3 sm:grid-cols-2">
          <Field label="Fast enough means under (ms)"><input className={inputCls} type="number" value={slo.latency_ms} onChange={(e) => setEdit({ ...slo, latency_ms: Number(e.target.value) })} /></Field>
          <Field label="Share of requests that must be fast"><input className={inputCls} type="number" step="0.001" value={slo.latency_target} onChange={(e) => setEdit({ ...slo, latency_target: Number(e.target.value) })} /></Field>
          <Field label="Availability target"><input className={inputCls} type="number" step="0.001" value={slo.availability_target} onChange={(e) => setEdit({ ...slo, availability_target: Number(e.target.value) })} /></Field>
          <Field label="Window (days)"><input className={inputCls} type="number" value={slo.window_days} onChange={(e) => setEdit({ ...slo, window_days: Number(e.target.value) })} /></Field>
        </div>
        <div className="mt-3 flex items-center gap-3">
          <Button variant="primary" disabled={!edit} loading={save.isPending} onClick={async () => { await save.mutateAsync(edit); setEdit(null); }}>Save targets</Button>
          {save.error && <span className="text-[13px] text-rose-700">{save.error.message}</span>}
        </div>
        <p className="mt-3 text-[12.5px] text-ink-500">0.995 availability allows {num((1 - slo.availability_target) * 100, 2)}% failed requests: {num(r.budget.availability.allowed)} of the {num(r.window_requests)} requests in the window.</p>
      </Card>
    </div>
  );
}

const burnCell = (v: any) => (isNum(v) ? <span className={cx("font-semibold", v > 14.4 ? "text-rose-700" : v > 6 ? "text-amber-700" : "text-ink-700")}>{v.toFixed(1)}×</span> : "–");

// ── GPUs ────────────────────────────────────────────────────────────────────────────────────────────
function Gpus() {
  const { workspace } = useWorkspace();
  const q = useHub<any>("/api/workspaces/{ws}/gpus", undefined, { refetchInterval: 15000 });
  const [quota, setQuota] = useState<string>("");
  const save = useAction(() => api("PUT", wsPath(workspace, "/gpu-quota"), { gpus: quota === "" ? null : Number(quota) }));
  if (q.isLoading) return <Loading />;
  if (q.error) return <ErrorBox error={q.error} />;
  const d = q.data, s = d.summary;
  return (
    <div className="grid gap-4">
      <KpiRow cols={4}>
        <KpiCard icon={Cpu} label="GPUs on the Hub" value={num(s.count)} tone="blue" />
        <KpiCard icon={Activity} label="Average busy" value={isNum(s.utilization_pct) ? `${s.utilization_pct}%` : "–"} tone="green" />
        <KpiCard icon={Server} label="GPU memory used" value={s.memory_total_mb ? `${num(s.memory_used_mb / 1024, 1)} / ${num(s.memory_total_mb / 1024, 1)} GB` : "–"} tone="amber" />
        <KpiCard icon={Gauge} label="Workspace GPUs in use" value={`${num(d.quota.in_use)}${d.quota.gpus != null ? ` / ${d.quota.gpus}` : ""}`} tone="purple" />
      </KpiRow>
      {d.note && <Card><p className="text-[13.5px] text-ink-600">{d.note}</p></Card>}
      {d.hub.length > 0 && (
        <Card title="GPUs on this server" subtitle="refreshes every 15 s">
          <DataTable rowKey={(g: any) => String(g.index)} rows={d.hub} columns={[
            { key: "name", header: "GPU", render: (g: any) => <div><div className="font-semibold">{g.index}: {g.name}</div><div className="text-[12px] text-ink-500">{g.temperature_c != null ? `${g.temperature_c} °C` : ""}{g.power_w != null ? ` · ${g.power_w} W` : ""}</div></div> },
            { key: "u", header: "Busy", render: (g: any) => <div className="w-36"><div className="mb-0.5 text-[12px] font-semibold">{g.utilization_pct ?? "–"}%</div><Progress value={g.utilization_pct} tone={g.utilization_pct > 90 ? "red" : "blue"} /></div> },
            { key: "m", header: "Memory", render: (g: any) => <div className="w-36"><div className="mb-0.5 text-[12px] font-semibold">{num((g.memory_used_mb || 0) / 1024, 1)} / {num((g.memory_total_mb || 0) / 1024, 1)} GB</div><Progress value={g.memory_pct} tone={g.memory_pct > 90 ? "amber" : "sky"} /></div> },
            { key: "p", header: "Processes", render: (g: any) => (g.processes || []).map((p: any) => `${p.name} (${num(p.memory_mb)} MB)`).join(", ") || "–" }]} />
        </Card>)}
      {(d.findings || []).length > 0 && (
        <Card title="Findings">{d.findings.map((f: any, i: number) => <div key={i} className="flex items-center gap-2 py-1 text-[13.5px]"><Badge tone={f.kind === "idle" ? "amber" : "red"}>{f.kind}</Badge>{f.message}</div>)}</Card>)}
      <Card title="GPU workers">
        {d.workers.length === 0 ? <Empty>No workers have reported GPUs. A worker started with <code>mlpilot hub worker</code> on a GPU machine reports its GPUs with each heartbeat.</Empty> :
          <DataTable rowKey={(w: any) => `${w.cluster}/${w.worker}`} rows={d.workers} columns={[
            { key: "cluster", header: "Cluster" }, { key: "worker", header: "Worker" },
            { key: "online", header: "Status", render: (w: any) => <Badge tone={w.online ? "green" : "gray"} dot>{w.online ? "online" : "offline"}</Badge> },
            { key: "gpus", header: "GPUs", render: (w: any) => (w.gpus || []).map((g: any) => g.name).join(", ") || "none" }]} />}
      </Card>
      {(
        <Card title="Workspace GPU quota" subtitle="training jobs that would go over it are refused (CPU jobs never count)">
          <div className="flex flex-wrap items-end gap-3">
            <Field label="Most GPUs at once (empty: no limit)"><input className={inputCls} type="number" min={0} placeholder={d.quota.gpus != null ? String(d.quota.gpus) : "no limit"} value={quota} onChange={(e) => setQuota(e.target.value)} /></Field>
            <Button variant="primary" loading={save.isPending} onClick={() => save.mutate(undefined as any)}>Save quota</Button>
            {save.error && <span className="text-[13px] text-rose-700">{save.error.message}</span>}
            {save.isSuccess && <span className="text-[13px] text-emerald-700">Saved.</span>}
          </div>
        </Card>)}
    </div>
  );
}

// ── Private LLM ─────────────────────────────────────────────────────────────────────────────────────
function Llm() {
  const { me } = useWorkspace();
  const q = useHub<any>("/api/llm/status");
  const bench = useAction(() => api("POST", "/api/llm/benchmark", { requests: 6, concurrency: 2 }));
  const test = useAction((prompt: string) => api("POST", "/api/llm/test", { prompt }));
  const [prompt, setPrompt] = useState("In two sentences, what should a sales manager look at first in a monthly report?");
  if (q.isLoading) return <Loading />;
  if (q.error) return <ErrorBox error={q.error} />;
  const s = q.data;
  if (!s.configured) return (
    <Card title="No private LLM server set up">
      <p className="text-[14px] text-ink-700">AutoBI questions and the Doctor's explanations can use a language model running on your own GPU server, so no data leaves your network.</p>
      <ol className="mt-3 list-decimal space-y-1 pl-5 text-[13.5px] text-ink-600">
        <li>On a GPU server: <code>docker compose -f deploy/llm/docker-compose.yml --profile gpu up -d</code> (vLLM; or <code>--profile cpu</code> for Ollama).</li>
        <li>On the Hub: set <code>AC_LLM_URL=http://&lt;that server&gt;:8000/v1</code> and restart.</li>
      </ol>
    </Card>);
  const b: any = bench.data, t: any = test.data;
  return (
    <div className="grid gap-4">
      <KpiRow cols={4}>
        <KpiCard icon={Bot} label="Server" value={<span className="text-[17px]">{s.reachable ? "reachable" : "not reachable"}</span>} tone={s.reachable ? "green" : "red"} highlight={s.reachable ? undefined : "red"} />
        <KpiCard icon={Server} label="Model" value={<span className="text-[15px]">{s.model || "–"}</span>} tone="blue" />
        <KpiCard icon={HeartPulse} label="Network" value={<span className="text-[17px]">{s.private ? "private" : s.private === false ? "public" : "–"}</span>} tone={s.private ? "green" : "amber"} />
        <KpiCard icon={Timer} label="Round trip" value={ms(s.round_trip_ms)} tone="sky" />
      </KpiRow>
      {s.error && <Card><p className="text-[13.5px] text-rose-700">{s.error}</p></Card>}
      {me?.is_admin && (
        <div className="grid gap-4 lg:grid-cols-2">
          <Card title="Benchmark" subtitle="time to first token, speed and prefix caching" action={<Button icon={Play} loading={bench.isPending} onClick={() => bench.mutate(undefined as any)}>Run</Button>}>
            {bench.error && <ErrorBox error={bench.error} />}
            {!b ? <p className="text-[13px] text-ink-500">Sends 6 short requests, 2 at a time.</p> : (
              <div className="grid gap-1 text-[13.5px]">
                <div>Time to first token: <b>{ms(b.ttft_ms.p50, 0)}</b> typical, {ms(b.ttft_ms.p95, 0)} at p95</div>
                <div>Between tokens: <b>{ms(b.itl_ms.p50)}</b> · one request {num(b.tokens_per_s_single, 1)} tokens/s · all together {num(b.tokens_per_s_total, 1)} tokens/s</div>
                <div>Repeated prompt start: {b.prefix_cache.speedup ? `${b.prefix_cache.speedup}× faster first token` : "–"}</div>
                {b.findings.map((f: string, i: number) => <div key={i} className="mt-1 text-amber-800">{f}</div>)}
                {b.errors?.length > 0 && <div className="text-rose-700">{b.errors.join("; ")}</div>}
              </div>)}
          </Card>
          <Card title="Try a prompt">
            <textarea className={cx(inputCls, "h-24")} value={prompt} onChange={(e) => setPrompt(e.target.value)} />
            <div className="mt-2"><Button variant="primary" icon={Play} disabled={!prompt.trim()} loading={test.isPending} onClick={() => test.mutate(prompt)}>Send</Button></div>
            {test.error && <div className="mt-2"><ErrorBox error={test.error} /></div>}
            {t && <div className="mt-3"><p className="whitespace-pre-wrap text-[13.5px] text-ink-800">{t.text}</p>
              <p className="mt-1 text-[12px] text-ink-500">First token {ms(t.ttft_ms, 0)} · {num(t.tokens_per_s, 1)} tokens/s · {num(t.completion_tokens)} tokens</p></div>}
          </Card>
        </div>)}
    </div>
  );
}
