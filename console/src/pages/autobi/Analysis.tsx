import { useEffect, useMemo, useState } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { BarChart3, Calendar, Check, Code2, Grid3X3, Hash, Loader2, Map as MapIcon, Send, Sparkles, Table2, Type, X } from "lucide-react";
import { Card, cx, Empty, ErrorBox, Loading } from "../../components/ui";
import { AddToDashboard, BiChart, BiTable, FilterBar, TypePicker } from "../../components/bi";
import { api } from "../../lib/api";
import { useWorkspace } from "../../lib/workspace";
import { type Answer, ask, biPath, type Chart, type Field, type Filters, fmtValue, type KpiCard, type Tile, useBiDataset } from "../../lib/bi";
import { BiPage, DatasetPicker, NoData } from "./common";

type Measure = { kpi: string } | { column: string; agg: string };
type Dim = { column: string; grain?: string };
const VIEWS = [
  { key: "chart", label: "Chart", icon: BarChart3 }, { key: "table", label: "Table", icon: Table2 }, { key: "pivot", label: "Pivot", icon: Grid3X3 },
  { key: "correlation", label: "Correlation", icon: Hash }, { key: "distribution", label: "Distribution", icon: BarChart3 },
  { key: "geo", label: "Geo Map", icon: MapIcon }, { key: "advanced", label: "Advanced", icon: Code2 },
] as const;
const AGGS = ["sum", "mean", "median", "min", "max", "count", "count_distinct"];
const GRAINS = ["auto", "day", "week", "month", "quarter", "year"];

export default function BiAnalysis() {
  const { workspace } = useWorkspace();
  const ds = useBiDataset();
  const model = useQuery<{ columns: Field[]; kpis: KpiCard[] & { id: string; label: string }[]; currency?: string }>({
    queryKey: ["bi-model", workspace, ds.id], queryFn: () => api("GET", biPath(workspace, `/datasets/${ds.id}/model`)), enabled: !!ds.id,
  });
  const fields = model.data?.columns || [];
  const kpis = (model.data?.kpis || []) as { id: string; label: string; format?: string }[];
  const [dims, setDims] = useState<Dim[]>([]);
  const [measures, setMeasures] = useState<Measure[]>([]);
  const [filters, setFilters] = useState<Filters>({ time_range: { period: "all" } });
  const [view, setView] = useState<string>("chart");
  const [type, setType] = useState<string | null>(null);
  const [special, setSpecial] = useState<Chart | null>(null);   // a forecast / anomalies / scatter from the co-pilot
  const [derive, setDerive] = useState<string[]>([]);
  const [limit, setLimit] = useState<number>(50);
  const [q, setQ] = useState("");

  // start from something useful: the main KPI over time
  useEffect(() => {
    if (!fields.length || dims.length || measures.length || special) return;
    const t = fields.find((f) => f.role === "time");
    if (t) setDims([{ column: t.name, grain: "auto" }]);
    if (kpis[0]) setMeasures([{ kpi: kpis[0].id }]);
  }, [fields.length, kpis.length]);
  useEffect(() => { setDims([]); setMeasures([]); setSpecial(null); }, [ds.id]);

  const label = (m: Measure) => "kpi" in m ? kpis.find((k) => k.id === m.kpi)?.label || m.kpi
    : `${m.agg === "sum" ? "Total" : m.agg === "mean" ? "Avg" : m.agg} ${fields.find((f) => f.name === m.column)?.label || m.column}`;
  const dimLabel = (d: Dim) => fields.find((f) => f.name === d.column)?.label || d.column;
  const isTime = (c: string) => fields.find((f) => f.name === c)?.role === "time";

  const chart: Chart | null = useMemo(() => {
    if (special) return special;
    if (view === "correlation") {
      const cols = fields.filter((f) => f.role === "measure").map((f) => f.name).slice(0, 10);
      return cols.length >= 2 ? { type: "heatmap", kind: "correlation", title: "Correlation between measures", columns: cols } : null;
    }
    if (view === "distribution") {
      const m = measures.find((x) => "column" in x) as any;
      const col = m?.column || fields.find((f) => f.role === "measure")?.name;
      return col ? { type: "histogram", kind: "histogram", title: `Distribution of ${fields.find((f) => f.name === col)?.label || col}`, column: col, bins: 24 } : null;
    }
    if (view === "geo") {
      const g = dims.find((d) => fields.find((f) => f.name === d.column)?.role === "geo")?.column || fields.find((f) => f.role === "geo")?.name;
      const m = measures[0] || (kpis[0] && { kpi: kpis[0].id });
      return g && m ? { type: "geo", title: `${label(m)} by ${fields.find((f) => f.name === g)?.label}`, kind: "query", query: { measures: [m], dimensions: [{ column: g }] } } : null;
    }
    if (!measures.length) return null;
    const ds2 = dims.slice(0, view === "pivot" ? 2 : 2);
    const auto = !ds2.length ? "kpi" : isTime(ds2[0].column) ? (ds2.length > 1 ? "line" : "area") : ds2.length > 1 ? "stacked_bar" : "bar";
    const query: any = { measures, dimensions: ds2, limit };
    if (derive.length) query.derive = derive;
    return { type: view === "table" || view === "pivot" ? "table" : type || auto, kind: "query",
      title: `${measures.map(label).join(", ")}${ds2.length ? " by " + ds2.map(dimLabel).join(" and ") : ""}`, query };
  }, [special, view, dims, measures, type, derive, limit, fields, kpis]);

  const render = useQuery<{ tiles: Tile[] }>({
    queryKey: ["bi-analysis", workspace, ds.id, chart, filters],
    queryFn: () => api("POST", biPath(workspace, "/render"), { dataset_id: ds.id, dashboard: { name: "analysis", tiles: [chart], kpis: kpis.slice(0, 1).map((k) => k.id) }, filters, insights: false }),
    enabled: !!ds.id && !!chart, placeholderData: keepPreviousData,
  });
  const tile = render.data?.tiles?.[0];

  const addDim = (f: Field) => {
    setSpecial(null);
    if (dims.some((d) => d.column === f.name)) return;
    const d: Dim = f.role === "time" ? { column: f.name, grain: "auto" } : { column: f.name };
    setDims((x) => (f.role === "time" ? [d, ...x.filter((y) => !isTime(y.column))] : [...x, d]).slice(0, 2));
    setType(null);
  };
  const addMeasure = (m: Measure) => {
    setSpecial(null);
    setMeasures((x) => (x.some((y) => JSON.stringify(y) === JSON.stringify(m)) ? x : [...x, m].slice(-3)));
    setType(null);
  };
  const load = (a: Answer) => {
    const c = a.chart;
    setType(null);
    if (c.kind && c.kind !== "query") { setSpecial(c); setView("chart"); return; }
    setSpecial(null);
    setDims((c.query?.dimensions || []).map((d: any) => (typeof d === "string" ? { column: d } : d)));
    setMeasures(c.query?.measures || []);
    setDerive(c.query?.derive || []);
    setType(c.type);
    setView(c.type === "table" ? "table" : "chart");
  };

  if (!ds.loading && !ds.datasets.length) return <BiPage><NoData /></BiPage>;
  const filt = fields.filter((f) => !q || f.label.toLowerCase().includes(q.toLowerCase()));
  const groups: [string, Field[], any][] = [
    ["Time", filt.filter((f) => f.role === "time"), Calendar], ["Dimensions", filt.filter((f) => ["dimension", "geo", "target"].includes(f.role)), Type],
    ["Measures", filt.filter((f) => f.role === "measure"), Hash],
  ];
  const step = !measures.length && !special ? 2 : tile && !tile.data?.error ? 4 : 3;

  return (
    <BiPage actions={<DatasetPicker ds={ds} />}>
      <Stepper step={step} />
      <FilterBar fields={fields} filters={filters} onChange={setFilters} />
      <div className="grid gap-4 xl:grid-cols-[250px_minmax(0,1fr)_320px]">
        {/* fields */}
        <Card title="Fields" bodyClass="pt-2">
          <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search fields" aria-label="Search fields"
            className="mb-2 w-full rounded-lg border border-line px-2.5 py-1.5 text-[13px] outline-none focus:border-brand-500" />
          {model.isLoading && <Loading />}
          <div className="max-h-[560px] space-y-3 overflow-y-auto pr-1">
            <div>
              <div className="mb-1 text-[11.5px] font-semibold uppercase tracking-wide text-ink-500">KPIs</div>
              {kpis.map((k) => (
                <button key={k.id} onClick={() => addMeasure({ kpi: k.id })} title="Add as a value"
                  className={cx("press flex w-full items-center gap-2 rounded-md px-2 py-1 text-left text-[13px] hover:bg-brand-50",
                    measures.some((m) => "kpi" in m && m.kpi === k.id) && "bg-brand-50 font-semibold text-brand-700")}>
                  <Sparkles className="h-3.5 w-3.5 shrink-0 text-violet-500" /><span className="truncate">{k.label}</span>
                </button>
              ))}
            </div>
            {groups.map(([name, list, Icon]) => list.length > 0 && (
              <div key={name}>
                <div className="mb-1 text-[11.5px] font-semibold uppercase tracking-wide text-ink-500">{name}</div>
                {list.map((f) => {
                  const on = dims.some((d) => d.column === f.name) || measures.some((m) => "column" in m && m.column === f.name);
                  return (
                    <button key={f.name} onClick={() => (f.role === "measure" ? addMeasure({ column: f.name, agg: f.agg }) : addDim(f))}
                      title={`${f.dtype} · ${f.distinct.toLocaleString()} distinct${f.null_pct ? ` · ${f.null_pct}% missing` : ""}`}
                      className={cx("press flex w-full items-center gap-2 rounded-md px-2 py-1 text-left text-[13px] hover:bg-brand-50", on && "bg-brand-50 font-semibold text-brand-700")}>
                      <Icon className="h-3.5 w-3.5 shrink-0 text-ink-400" /><span className="min-w-0 flex-1 truncate">{f.label}</span>
                      {on && <Check className="h-3.5 w-3.5" />}
                    </button>
                  );
                })}
              </div>
            ))}
          </div>
        </Card>

        {/* builder */}
        <div className="min-w-0 space-y-4">
          <Card bodyClass="pt-3.5">
            <div className="grid gap-2 md:grid-cols-2">
              <Shelf label="Rows (group by)" empty="Click a dimension or a date">
                {dims.map((d, i) => (
                  <Chip key={d.column} onRemove={() => { setDims((x) => x.filter((_, j) => j !== i)); setType(null); }}>
                    {dimLabel(d)}
                    {d.grain && <select aria-label="Time grain" value={d.grain} onChange={(e) => setDims((x) => x.map((y, j) => (j === i ? { ...y, grain: e.target.value } : y)))}
                      className="ml-1 cursor-pointer rounded bg-transparent text-[12px] font-normal outline-none">{GRAINS.map((g) => <option key={g}>{g}</option>)}</select>}
                  </Chip>
                ))}
              </Shelf>
              <Shelf label="Values" empty="Click a KPI or a measure">
                {measures.map((m, i) => (
                  <Chip key={i} onRemove={() => { setMeasures((x) => x.filter((_, j) => j !== i)); setType(null); }}>
                    {"kpi" in m ? label(m) : <>
                      <select aria-label="Aggregation" value={m.agg} onChange={(e) => setMeasures((x) => x.map((y, j) => (j === i ? { ...(y as any), agg: e.target.value } : y)))}
                        className="mr-1 cursor-pointer rounded bg-transparent text-[12px] font-normal outline-none">{AGGS.map((a) => <option key={a}>{a}</option>)}</select>
                      {fields.find((f) => f.name === m.column)?.label}</>}
                  </Chip>
                ))}
              </Shelf>
            </div>
            {special && <div className="mt-2 flex items-center gap-2 rounded-lg bg-violet-50 px-3 py-1.5 text-[12.5px] text-violet-800"><Sparkles className="h-3.5 w-3.5" />Showing the co-pilot's {special.kind} chart.<button onClick={() => setSpecial(null)} className="font-semibold underline">Back to the builder</button></div>}
          </Card>

          <Card bodyClass="pt-0">
            <div role="tablist" className="no-scrollbar -mx-4 mb-3 flex overflow-x-auto border-b border-line px-2">
              {VIEWS.map((t) => (
                <button key={t.key} role="tab" aria-selected={view === t.key} onClick={() => { setView(t.key); setSpecial(null); }}
                  className={cx("flex shrink-0 items-center gap-1.5 border-b-2 px-2.5 py-2.5 text-[13px] font-medium", view === t.key ? "border-brand-600 text-brand-600" : "border-transparent text-ink-700 hover:text-ink-900")}>
                  <t.icon className="hidden h-4 w-4 2xl:block" />{t.label}
                </button>
              ))}
            </div>
            {chart && tile && (
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <div className="min-w-0"><div className="truncate text-[15px] font-semibold text-ink-900">{chart.title}</div>
                  {render.isFetching && <span className="inline-flex items-center gap-1 text-[12px] text-ink-500"><Loader2 className="h-3 w-3 animate-spin" />Updating</span>}</div>
                <div className="flex flex-wrap items-center gap-1.5">
                  {view === "chart" && tile.types.length > 1 && <TypePicker types={tile.types.filter((t) => t !== "table")} value={chart.type} onChange={setType} />}
                  {view === "chart" && !special && chart.kind === "query" && dims.length > 0 && (
                    <select aria-label="Add a calculation" value={derive[0] || ""} onChange={(e) => setDerive(e.target.value ? [e.target.value] : [])}
                      className="h-8 cursor-pointer rounded-lg border border-line bg-white px-2 text-[12.5px] shadow-sm outline-none">
                      <option value="">No calculation</option><option value="share">Share of total</option>
                      {isTime(dims[0].column) && <><option value="growth">Growth vs previous</option><option value="cumulative">Running total</option></>}
                    </select>)}
                  <AddToDashboard chart={{ ...chart, ...(view === "table" ? { type: "table" } : {}) }} datasetId={ds.id} />
                </div>
              </div>
            )}
            {!chart ? <Empty>{view === "correlation" ? "Correlation needs at least two numeric columns." : "Pick a value (a KPI or a measure) to start."}</Empty>
              : render.error ? <ErrorBox error={render.error} />
              : !tile ? <Loading />
              : view === "advanced" ? <Advanced chart={chart} tile={tile} limit={limit} setLimit={setLimit} />
              : view === "pivot" ? <Pivot tile={tile} currency={model.data?.currency} />
              : view === "table" ? <BiTable data={tile.data} currency={model.data?.currency} />
              : <div className={cx("transition-opacity", render.isFetching && "opacity-60")}><BiChart chart={chart} data={tile.data} currency={model.data?.currency} height={340} /></div>}
          </Card>
        </div>

        {/* AI co-pilot */}
        <CoPilot datasetId={ds.id} filters={filters} onAnswer={load} currency={model.data?.currency} />
      </div>
    </BiPage>
  );
}

function Stepper({ step }: { step: number }) {
  const steps = ["Choose data", "Pick fields", "Visualize", "Save to a dashboard"];
  return (
    <ol className="mb-4 flex flex-wrap items-center gap-2 text-[13px]">
      {steps.map((s, i) => {
        const n = i + 1, done = n < step, cur = n === step;
        return (
          <li key={s} className="flex items-center gap-2">
            {i > 0 && <span className={cx("h-px w-6", done || cur ? "bg-brand-400" : "bg-line")} />}
            <span className={cx("grid h-6 w-6 place-items-center rounded-full text-[12px] font-semibold", done ? "bg-brand-600 text-white" : cur ? "bg-brand-50 text-brand-700 ring-1 ring-brand-300" : "bg-slate-100 text-ink-500")}>
              {done ? <Check className="h-3.5 w-3.5" /> : n}</span>
            <span className={cx(cur ? "font-semibold text-ink-900" : "text-ink-700")}>{s}</span>
          </li>
        );
      })}
    </ol>
  );
}

function Shelf({ label, empty, children }: { label: string; empty: string; children: React.ReactNode }) {
  const has = Array.isArray(children) ? children.length > 0 : !!children;
  return (
    <div className="rounded-lg border border-dashed border-line px-2.5 py-2">
      <div className="mb-1 text-[11.5px] font-semibold uppercase tracking-wide text-ink-500">{label}</div>
      <div className="flex min-h-[28px] flex-wrap items-center gap-1.5">{has ? children : <span className="text-[12.5px] text-ink-400">{empty}</span>}</div>
    </div>
  );
}

function Chip({ children, onRemove }: { children: React.ReactNode; onRemove: () => void }) {
  return (
    <span className="inline-flex items-center gap-1 rounded-md bg-brand-50 py-0.5 pl-2 pr-1 text-[12.5px] font-semibold text-brand-700">
      {children}<button aria-label="Remove" onClick={onRemove} className="press rounded p-0.5 hover:bg-brand-100"><X className="h-3 w-3" /></button>
    </span>
  );
}

function Pivot({ tile, currency }: { tile: Tile; currency?: string | null }) {
  const cols = tile.data.columns;
  const dims = cols.filter((c) => c.role === "dimension");
  const m = cols.find((c) => c.role === "measure" && !c.derived);
  if (dims.length < 2 || !m) return <Empty>A pivot needs two groupings: add a second dimension to Rows.</Empty>;
  const [r, c] = dims;
  const colKeys = [...new Set(tile.data.rows.map((x) => String(x[c.name])))].slice(0, 15);
  const byRow = new Map<string, Record<string, number>>();
  for (const x of tile.data.rows) {
    const k = String(x[r.name]);
    if (!byRow.has(k)) byRow.set(k, {});
    byRow.get(k)![String(x[c.name])] = x[m.name];
  }
  const additive = ["currency", "integer", "number"].includes(m.format || "") && !/avg|average|mean|rate/i.test(m.name);
  const rowTotal = (o: Record<string, number>) => Object.values(o).reduce((a, b) => a + (Number(b) || 0), 0);
  return (
    <div className="max-h-[460px] overflow-auto rounded-lg border border-line">
      <table className="w-full min-w-max text-[13px]">
        <thead className="sticky top-0 bg-slate-50"><tr><th className="px-3 py-2 text-left font-semibold text-ink-700">{r.name} \ {c.name}</th>
          {colKeys.map((k) => <th key={k} className="px-3 py-2 text-right font-semibold text-ink-700">{k}</th>)}{additive && <th className="px-3 py-2 text-right font-semibold text-ink-900">Total</th>}</tr></thead>
        <tbody>
          {[...byRow.entries()].map(([k, o]) => (
            <tr key={k} className="border-t border-line/70"><td className="px-3 py-1.5 font-medium text-ink-900">{k}</td>
              {colKeys.map((ck) => <td key={ck} className="px-3 py-1.5 text-right tabular-nums">{fmtValue(o[ck], m.format, currency)}</td>)}
              {additive && <td className="px-3 py-1.5 text-right font-semibold tabular-nums">{fmtValue(rowTotal(o), m.format, currency)}</td>}</tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Advanced({ chart, tile, limit, setLimit }: { chart: Chart; tile: Tile; limit: number; setLimit: (n: number) => void }) {
  return (
    <div className="space-y-3 text-[13px]">
      <div className="flex flex-wrap items-center gap-3">
        <label className="flex items-center gap-2">Row limit
          <select value={limit} onChange={(e) => setLimit(Number(e.target.value))} className="rounded-md border border-line bg-white px-2 py-1">{[10, 20, 50, 200, 1000, 5000].map((n) => <option key={n}>{n}</option>)}</select></label>
        <span className="text-ink-500">{tile.data.rows.length.toLocaleString()} rows returned{tile.data.truncated ? " (truncated)" : ""}</span>
      </div>
      <div>
        <div className="mb-1 font-semibold text-ink-900">The query, as SQL (for reading; MLPilot runs a validated spec, never SQL text)</div>
        <pre className="overflow-x-auto rounded-lg bg-slate-900 p-3 text-[12px] leading-relaxed text-slate-100">{tile.data.sql || "–"}</pre>
      </div>
      <div>
        <div className="mb-1 font-semibold text-ink-900">Chart spec</div>
        <pre className="max-h-64 overflow-auto rounded-lg bg-slate-50 p-3 text-[12px] leading-relaxed text-ink-900">{JSON.stringify(chart, null, 2)}</pre>
      </div>
    </div>
  );
}

type Turn = { q: string; a?: Answer; err?: string };
function CoPilot({ datasetId, filters, onAnswer, currency }: { datasetId: string; filters: Filters; onAnswer: (a: Answer) => void; currency?: string | null }) {
  const { workspace } = useWorkspace();
  const [q, setQ] = useState("");
  const [busy, setBusy] = useState(false);
  const [turns, setTurns] = useState<Turn[]>([]);
  const chips = ["Revenue by region and category", "Weekly orders", "Revenue vs quantity", "Unusual days in revenue", "Forecast next 6 months revenue", "Average discount by category"];
  const run = async (text: string) => {
    if (!text.trim() || !datasetId) return;
    setBusy(true); setQ("");
    try {
      const a = await ask(workspace, datasetId, text.trim(), filters);
      setTurns((t) => [...t, { q: text, a }].slice(-8)); onAnswer(a);
    } catch (e: any) { setTurns((t) => [...t, { q: text, err: e.message }].slice(-8)); }
    setBusy(false);
  };
  void currency;
  return (
    <Card title={<span className="inline-flex items-center gap-2"><Sparkles className="h-4 w-4 text-violet-500" />AI Co-Pilot</span>} className="xl:sticky xl:top-[76px] xl:self-start">
      <div className="max-h-[420px] space-y-3 overflow-y-auto" aria-live="polite">
        {!turns.length && <p className="text-[13px] text-ink-500">Ask in plain English; the answer loads into the builder, where you can change it and save it.</p>}
        {turns.map((t, i) => (
          <div key={i} className="space-y-1.5">
            <div className="ml-auto w-fit max-w-[90%] rounded-xl rounded-br-sm bg-brand-600 px-3 py-1.5 text-[13px] text-white">{t.q}</div>
            <div className={cx("max-w-[95%] rounded-xl rounded-bl-sm px-3 py-2 text-[13px]", t.err ? "bg-amber-50 text-amber-800" : "bg-slate-100 text-ink-900")}>
              {t.err || <>{t.a!.answer}<div className="mt-1 text-[11.5px] text-ink-500">{t.a!.chart.title} · {t.a!.source.startsWith("llm") ? "Claude + checks" : "rules"}</div>
                <button onClick={() => onAnswer(t.a!)} className="mt-0.5 text-[12px] font-semibold text-brand-600 hover:underline">Show this chart</button></>}
            </div>
          </div>
        ))}
      </div>
      <form onSubmit={(e) => { e.preventDefault(); run(q); }} className="mt-3 flex items-center gap-2 rounded-lg border border-line px-2.5 py-1.5 focus-within:border-brand-500">
        <input value={q} onChange={(e) => setQ(e.target.value)} maxLength={500} placeholder="Ask about this data…" aria-label="Ask the co-pilot" className="min-w-0 flex-1 bg-transparent text-[13px] outline-none" />
        <button type="submit" aria-label="Ask" disabled={busy || !q.trim()} className="press grid h-7 w-7 place-items-center rounded-md bg-brand-600 text-white disabled:opacity-50">
          {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Send className="h-3.5 w-3.5" />}</button>
      </form>
      <div className="mt-2 flex flex-wrap gap-1.5">
        {chips.map((c) => <button key={c} disabled={busy} onClick={() => run(c)} className="press rounded-full border border-line px-2 py-0.5 text-[12px] text-ink-700 hover:border-brand-300 hover:bg-brand-50 disabled:opacity-50">{c}</button>)}
      </div>
    </Card>
  );
}
