import { useMemo, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { CartesianGrid, Legend as RLegend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { BookOpen, CircleDollarSign, Download, FileJson, FlaskConical, GitCommit, GitCompare, ListChecks, Play, Trophy, XCircle } from "lucide-react";
import { useConsole, useHub } from "../lib/api";
import { dateTime, duration, num, usd } from "../lib/format";
import { Badge, Button, C, Card, DataTable, Empty, ErrorBox, KpiCard, KpiRow, Loading, PageHeader, StatusBadge, cx } from "../components/ui";
import { Modal, SearchInput } from "../components/controls";

const COLORS = [C.blue, C.purple, C.green, C.amber, C.pink, C.teal, C.orange, C.sky, C.red, C.slate];
const fmt = (v: any) => (typeof v === "number" ? (Math.abs(v) >= 1000 ? num(v) : +v.toFixed(4)) : v == null ? "–" : String(v));

export default function Experiments() {
  const nav = useNavigate();
  const [params, setParams] = useSearchParams();
  const [q, setQ] = useState("");
  const [picked, setPicked] = useState<string[]>([]);
  const [compare, setCompare] = useState(false);
  const [manifest, setManifest] = useState<string | null>(null);
  const exp = params.get("experiment") || undefined;
  const v = useConsole<any>("experiments", { experiment: exp, q: q || undefined }, { placeholderData: (p: any) => p } as any);
  if (v.isLoading) return <Loading />;
  if (v.error) return <ErrorBox error={v.error} />;
  const d = v.data;
  const metricCols = [d.primary_metric, ...d.metric_keys.filter((k: string) => k !== d.primary_metric)].filter(Boolean).slice(0, 5);
  const differing = d.param_keys.filter((k: string) => new Set(d.runs.map((r: any) => JSON.stringify(r.params[k]))).size > 1).slice(0, 4);
  const toggle = (id: string) => setPicked((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p, id].slice(-10)));

  return (
    <>
      <PageHeader crumbs={[{ label: "Workspace" }, { label: "Experiments" }]} title="Experiments" subtitle="Every run's parameters, metrics, curves, artifacts, code version, data and cost, side by side."
        actions={<Button variant="primary" icon={GitCompare} disabled={picked.length < 2} onClick={() => setCompare(true)}>Compare {picked.length >= 2 ? `(${picked.length})` : ""}</Button>} />
      <div className="grid gap-4 xl:grid-cols-[260px_minmax(0,1fr)]">
        <Card title={`Experiments (${d.experiments.length})`} className="min-w-0">
          {d.experiments.length === 0 ? <Empty>No runs yet. Log one from a notebook with <code>hub.run(...)</code>, or with the Python client.</Empty> : (
            <ul className="space-y-1">{d.experiments.map((e: any) => (
              <li key={e.name}><button onClick={() => { setParams({ experiment: e.name }); setPicked([]); }}
                className={cx("w-full rounded-lg px-2.5 py-2 text-left", d.selected === e.name ? "bg-brand-50 ring-1 ring-brand-200" : "hover:bg-slate-50")}>
                <div className="flex items-center gap-1.5 text-[13.5px] font-semibold"><FlaskConical className="h-3.5 w-3.5 shrink-0 text-violet-600" /><span className="truncate">{e.name}</span></div>
                <div className="mt-0.5 text-[11.5px] text-ink-500">{e.runs} runs{e.running ? ` · ${e.running} running` : ""}{e.failed ? ` · ${e.failed} failed` : ""} · {e.users} {e.users === 1 ? "person" : "people"}</div>
              </button></li>))}</ul>)}
        </Card>
        <div className="min-w-0">
          {d.selected && <>
            <KpiRow cols={5}>
              <KpiCard icon={ListChecks} label="Runs" value={num(d.summary.runs)} extra={d.summary.running ? <Badge tone="blue">{d.summary.running} running</Badge> : null} />
              <KpiCard icon={Trophy} label={d.best ? `Best ${d.best.metric}` : "Best run"} value={d.best ? fmt(d.best.value) : "–"} tone="green" extra={d.best ? <span className="truncate text-[12px] text-ink-500">{d.best.name}</span> : null} />
              <KpiCard icon={XCircle} label="Failed" value={num(d.summary.failed)} tone="red" />
              <KpiCard icon={GitCommit} label="With code version" value={`${d.summary.with_code_version}/${d.summary.runs}`} tone="purple" />
              <KpiCard icon={CircleDollarSign} label="Compute cost" value={d.summary.cost_usd == null ? "–" : usd(d.summary.cost_usd, 2)} tone="amber" />
            </KpiRow>
            <Card title={`Runs · ${d.selected}`} action={<SearchInput value={q} onChange={setQ} placeholder="Filter by name, param or tag…" />}>
              <p className="mb-2 text-[12.5px] text-ink-500">Tick runs to compare them. {d.primary_metric && <>Sorted best first by <b>{d.primary_metric}</b> ({d.lower_is_better ? "lower" : "higher"} is better).</>}</p>
              <DataTable dense rows={[...d.runs].sort((a: any, b: any) => {
                const k = d.primary_metric; if (!k) return 0;
                const x = a.metrics[k], y = b.metrics[k];
                if (x == null) return 1; if (y == null) return -1;
                return d.lower_is_better ? x - y : y - x;
              })} rowKey={(r: any) => r.id} onRowClick={(r: any) => toggle(r.id)} columns={[
                { key: "pick", header: "", render: (r: any) => <input type="checkbox" readOnly checked={picked.includes(r.id)} aria-label={`Compare ${r.name}`} className="h-3.5 w-3.5" /> },
                { key: "n", header: "Run", render: (r: any) => <span className="font-medium">{r.name}{d.best?.run_id === r.id && <Trophy className="ml-1 inline h-3.5 w-3.5 text-amber-500" />}</span> },
                { key: "s", header: "Status", render: (r: any) => <StatusBadge status={r.status === "finished" ? "completed" : r.status} label={r.status === "finished" ? "Finished" : undefined} /> },
                ...metricCols.map((k: string) => ({ key: `m-${k}`, header: k, align: "right" as const, render: (r: any) => <span className={cx("font-mono", k === d.primary_metric && "font-semibold")}>{fmt(r.metrics[k])}</span> })),
                ...differing.map((k: string) => ({ key: `p-${k}`, header: <span className="text-ink-500">{k}</span>, render: (r: any) => <span className="font-mono text-[12px]">{fmt(r.params[k])}</span> })),
                { key: "src", header: "Source", render: (r: any) => (
                  <span className="flex items-center gap-2 text-[12px]">
                    {r.notebook_id && <button title={`Notebook: ${r.notebook}`} className="text-brand-700 hover:underline" onClick={(e) => { e.stopPropagation(); nav(`/notebooks/${r.notebook_id}`); }}><BookOpen className="inline h-3.5 w-3.5" /> {r.notebook}</button>}
                    {r.git_commit && <span title={r.git_commit} className="font-mono text-ink-700"><GitCommit className="inline h-3.5 w-3.5" /> {r.git_commit.slice(0, 7)}</span>}
                    {r.job_id && <button title="Compute job" className="text-brand-700 hover:underline" onClick={(e) => { e.stopPropagation(); nav(`/compute/jobs?job=${r.job_id}`); }}><Play className="inline h-3.5 w-3.5" /> job</button>}
                    {!r.notebook_id && !r.git_commit && !r.job_id && <span className="text-ink-400">–</span>}</span>) },
                { key: "c", header: "Cost", align: "right", render: (r: any) => (r.cost_usd == null ? "–" : usd(r.cost_usd, 2)) },
                { key: "t", header: "Started", render: (r: any) => <span className="whitespace-nowrap">{dateTime(r.started_at)}</span> },
                { key: "u", header: "By", render: (r: any) => r.user?.name || "–" },
                { key: "m", header: "", render: (r: any) => <button title="Reproducibility manifest" className="rounded p-1 hover:bg-slate-100" onClick={(e) => { e.stopPropagation(); setManifest(r.id); }}><FileJson className="h-4 w-4 text-ink-700" /></button> }]} />
            </Card>
            {d.insights && <Insights ins={d.insights} />}
          </>}
        </div>
      </div>
      {compare && <CompareModal ids={picked} onClose={() => setCompare(false)} />}
      {manifest && <ManifestModal id={manifest} onClose={() => setManifest(null)} />}
    </>
  );
}

/** Repeated runs (nothing new learned), money spent on failures, and which parameters moved the metric. */
function Insights({ ins }: { ins: any }) {
  const pi = ins.parameter_importance;
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Card title="Wasted runs" subtitle="Runs that repeated an earlier one exactly (same parameters, data and code) and compute spent on failed runs.">
        <div className="mb-2 flex flex-wrap gap-x-6 gap-y-1 text-[13px]">
          <span><b>{ins.duplicate_runs}</b> repeated run{ins.duplicate_runs === 1 ? "" : "s"} · <b>{usd(ins.duplicate_cost_usd, 2)}</b></span>
          <span>Failed runs: <b>{usd(ins.failed_cost_usd, 2)}</b></span>
        </div>
        {ins.duplicates.length === 0 ? <Empty>No run repeated another exactly.</Empty> : (
          <ul className="space-y-1.5 text-[12.5px]">{ins.duplicates.map((g: any) => (
            <li key={g.first.id} className="rounded-lg border border-amber-200 bg-amber-50 px-2.5 py-1.5">
              <b>{g.first.name}</b> was repeated by {g.repeats.map((r: any) => r.name).join(", ")}{g.wasted_usd ? <> ({usd(g.wasted_usd, 2)})</> : null}
            </li>))}</ul>)}
      </Card>
      <Card title="What moved the metric" subtitle={pi ? `Share of ${pi.metric}'s variation each parameter explains, across ${pi.runs} runs` : undefined}>
        {!pi || pi.items.length === 0 ? <Empty>{pi?.note || "Log a primary metric to see this."}</Empty> : (
          <ul className="space-y-1.5">{pi.items.map((x: any) => (
            <li key={x.param} className="grid grid-cols-[minmax(0,10rem)_1fr_3rem] items-center gap-2 text-[12.5px]">
              <span className="truncate font-mono">{x.param}</span>
              <span className="h-2 rounded-full bg-ink-100"><span className="block h-2 rounded-full bg-brand-500" style={{ width: `${Math.round(x.importance * 100)}%` }} /></span>
              <span className="text-right">{Math.round(x.importance * 100)}%</span>
            </li>))}</ul>)}
        {pi?.items.length > 0 && <p className="mt-2 text-[11.5px] text-ink-500">{pi.note}. Parameters near 0% can be fixed to save search time.</p>}
      </Card>
    </div>
  );
}

function CompareModal({ ids, onClose }: { ids: string[]; onClose: () => void }) {
  const v = useConsole<any>("experiments/compare", { ids: ids.join(",") });
  const [key, setKey] = useState<string | null>(null);
  const [onlyDiff, setOnlyDiff] = useState(true);
  const d = v.data;
  const hk = key || d?.history_keys?.[0] || null;
  const curve = useMemo(() => {
    if (!d || !hk) return [];
    const steps = Array.from(new Set(d.runs.flatMap((r: any) => (d.history[r.id]?.[hk] || []).map((p: number[]) => p[0])))).sort((a: any, b: any) => a - b);
    return steps.map((s) => Object.fromEntries([["step", s], ...d.runs.map((r: any) => [r.id, (d.history[r.id]?.[hk] || []).find((p: number[]) => p[0] === s)?.[1] ?? null])]));
  }, [d, hk]);
  return (
    <Modal open title={`Compare ${ids.length} runs`} onClose={onClose} width={1100}>
      {v.isLoading ? <Loading /> : v.error ? <ErrorBox error={v.error} /> : (
        <div className="space-y-5">
          <div className="overflow-x-auto"><table className="w-full min-w-max text-[12.5px]">
            <thead><tr className="border-b border-line text-left"><th className="py-1.5 pr-4">Metric</th>{d.runs.map((r: any, i: number) => <th key={r.id} className="px-3 py-1.5"><span className="mr-1.5 inline-block h-2.5 w-2.5 rounded-full" style={{ background: COLORS[i] }} />{r.name}</th>)}</tr></thead>
            <tbody>{d.metrics.map((m: any) => <tr key={m.key} className="border-b border-line/60"><td className="py-1 pr-4 font-medium">{m.key} <span className="text-[11px] text-ink-500">{m.lower_is_better ? "↓" : "↑"}</span></td>
              {m.values.map((x: any, i: number) => <td key={i} className={cx("px-3 py-1 font-mono", d.runs[i].id === m.best && "bg-green-50 font-semibold text-green-700")}>{fmt(x)}</td>)}</tr>)}
              <tr className="border-b border-line/60"><td className="py-1 pr-4 font-medium">cost</td>{d.runs.map((r: any) => <td key={r.id} className="px-3 py-1 font-mono">{r.cost_usd == null ? "–" : usd(r.cost_usd, 2)}</td>)}</tr>
              <tr className="border-b border-line/60"><td className="py-1 pr-4 font-medium">duration</td>{d.runs.map((r: any) => <td key={r.id} className="px-3 py-1 font-mono">{duration(r.duration_s)}</td>)}</tr>
              <tr><td className="py-1 pr-4 font-medium">code</td>{d.runs.map((r: any) => <td key={r.id} className="px-3 py-1 font-mono">{r.git_commit ? r.git_commit.slice(0, 7) : r.notebook || "–"}</td>)}</tr></tbody>
          </table></div>
          <div>
            <div className="mb-1.5 flex items-center justify-between"><b className="text-[14px]">Parameters</b>
              <label className="flex items-center gap-1.5 text-[12.5px]"><input type="checkbox" checked={onlyDiff} onChange={(e) => setOnlyDiff(e.target.checked)} />Only the ones that differ</label></div>
            {d.params.length === 0 ? <Empty>No parameters were logged.</Empty> : <div className="overflow-x-auto"><table className="w-full min-w-max text-[12.5px]"><tbody>
              {d.params.filter((p: any) => !onlyDiff || p.differs).map((p: any) => <tr key={p.key} className={cx("border-b border-line/60", p.differs && "bg-amber-50/50")}>
                <td className="py-1 pr-4 font-medium">{p.key}</td>{p.values.map((x: any, i: number) => <td key={i} className="px-3 py-1 font-mono">{fmt(typeof x === "object" && x !== null ? JSON.stringify(x) : x)}</td>)}</tr>)}</tbody></table></div>}
          </div>
          {(d.environment || []).length > 0 && <div>
            <b className="text-[14px]">Environment</b>
            <div className="mt-1.5 overflow-x-auto"><table className="w-full min-w-max text-[12.5px]"><tbody>
              {d.environment.map((e: any) => <tr key={e.key} className={cx("border-b border-line/60", e.differs && "bg-amber-50/50")}>
                <td className="py-1 pr-4 font-medium">{e.key.replace(/^env\./, "")}</td>{e.values.map((x: any, i: number) => <td key={i} className="px-3 py-1 font-mono">{x == null ? "–" : String(x).slice(0, 14)}</td>)}</tr>)}</tbody></table></div>
            {d.environment.some((e: any) => e.differs) && <p className="mt-1 text-[12px] text-amber-700">Highlighted rows differ: a result that changed may be the environment, not the code.</p>}
          </div>}
          <div>
            <div className="mb-1.5 flex items-center justify-between"><b className="text-[14px]">Curves</b>
              {d.history_keys.length > 0 && <select aria-label="Metric" className="rounded-md border border-line px-2 py-1 text-[13px]" value={hk || ""} onChange={(e) => setKey(e.target.value)}>
                {d.history_keys.map((k: string) => <option key={k}>{k}</option>)}</select>}</div>
            {curve.length ? <div className="h-[240px]"><ResponsiveContainer><LineChart data={curve} margin={{ top: 6, right: 12, left: -4, bottom: 0 }}>
              <CartesianGrid stroke="#eef2f7" /><XAxis dataKey="step" stroke="#94a3b8" fontSize={11.5} tickLine={false} /><YAxis stroke="#94a3b8" fontSize={11.5} tickLine={false} axisLine={false} />
              <Tooltip contentStyle={{ borderRadius: 8, fontSize: 12 }} /><RLegend wrapperStyle={{ fontSize: 12 }} />
              {d.runs.map((r: any, i: number) => <Line key={r.id} dataKey={r.id} name={r.name} stroke={COLORS[i]} strokeWidth={2} dot={false} connectNulls isAnimationActive={false} />)}
            </LineChart></ResponsiveContainer></div> : <Empty>No metric history. Log with <code>run.log(metrics=…, step=n)</code> to get curves.</Empty>}
          </div>
          <div><b className="text-[14px]">Artifacts</b>
            <div className="mt-1.5 grid gap-2 md:grid-cols-3">{d.runs.map((r: any, i: number) => <div key={r.id} className="rounded-lg border border-line p-2 text-[12.5px]">
              <div className="mb-1 font-semibold" style={{ color: COLORS[i] }}>{r.name}</div>
              {(d.artifacts[r.id] || []).length ? d.artifacts[r.id].map((a: string) => <div key={a} className="truncate font-mono">{a}</div>) : <span className="text-ink-500">none</span>}</div>)}</div></div>
        </div>
      )}
    </Modal>
  );
}

function ManifestModal({ id, onClose }: { id: string; onClose: () => void }) {
  const m = useHub<any>(`/api/runs/${id}/manifest`);
  const arts = useHub<any[]>(`/api/runs/${id}/artifacts`);
  const download = async (aid: string, name: string) => {
    const r = await fetch(`/api/runs/${id}/artifacts/${aid}`, { headers: { Authorization: `Bearer ${sessionStorage.getItem("ach_token")}` } });
    const a = document.createElement("a"); a.href = URL.createObjectURL(await r.blob()); a.download = name.split("/").pop() || name; a.click();
  };
  return (
    <Modal open title="Reproduce this run" onClose={onClose} width={760}>
      {m.isLoading ? <Loading /> : m.error ? <ErrorBox error={m.error} /> : <>
        {m.data.reproduce.length > 0 && <ol className="mb-3 list-decimal space-y-1 pl-5 text-[13px]">{m.data.reproduce.map((s: string, i: number) => <li key={i}><code>{s}</code></li>)}</ol>}
        {(arts.data || []).length > 0 && <div className="mb-3"><b className="text-[13.5px]">Artifacts</b><ul className="mt-1 space-y-1 text-[12.5px]">{arts.data!.map((a: any) => (
          <li key={a.id} className="flex items-center justify-between gap-2"><span className="truncate font-mono">{a.name}</span><span className="text-ink-500">{num(a.size_bytes)} B</span>
            <button className="text-brand-700 hover:underline" onClick={() => download(a.id, a.name)}><Download className="inline h-3.5 w-3.5" /> Download</button></li>))}</ul></div>}
        <pre className="max-h-[420px] overflow-auto rounded-lg bg-slate-50 p-3 text-[12px]">{JSON.stringify(m.data, null, 2)}</pre>
      </>}
    </Modal>
  );
}
