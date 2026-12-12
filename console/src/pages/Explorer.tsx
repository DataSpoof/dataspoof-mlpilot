import { useEffect, useMemo, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from "recharts";
import { BarChart3, BookOpen, Code2, Database, Hash, Type as TypeIcon } from "lucide-react";
import { api, useHub, wsPath } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { compact, num, title as tt } from "../lib/format";
import { Badge, Button, C, Card, Empty, ErrorBox, KV, Loading, PageHeader, cx } from "../components/ui";

const PALETTE = [C.blue, C.purple, C.green, C.amber, C.pink, C.teal, C.orange, C.sky, C.red, C.slate];
const binLabel = (v: number) => (Math.abs(v) >= 1000 ? compact(v, 1) : String(+v.toFixed(Math.abs(v) < 10 ? 2 : 1)));
const axis = { stroke: "#94a3b8", fontSize: 11.5, tickLine: false, axisLine: false } as const;

function MiniHist({ col, height = 36 }: { col: any; height?: number }) {
  const bars = col.kind === "numeric" ? (col.hist || []).map((b: any) => b.count) : (col.top || []).slice(0, 12).map((t: any) => t.count);
  const max = Math.max(1, ...bars);
  return <div className="flex items-end gap-px" style={{ height }}>{bars.map((v: number, i: number) => <div key={i} className="flex-1 rounded-t-sm bg-brand-500/70" style={{ height: `${Math.max(3, (v / max) * 100)}%` }} />)}</div>;
}

export default function Explorer() {
  const nav = useNavigate();
  const { workspace } = useWorkspace();
  const [params, setParams] = useSearchParams();
  const all = useHub<any[]>("/api/workspaces/{ws}/datasets");
  const latest = useMemo(() => Object.values((all.data || []).reduce((acc: any, d: any) => { if (!acc[d.name] || acc[d.name].version < d.version) acc[d.name] = d; return acc; }, {})) as any[], [all.data]);
  const id = params.get("dataset") || latest[0]?.id || null;
  const eda = useHub<any>(id ? `/api/datasets/${id}/eda` : null);
  const [col, setCol] = useState<string | null>(null);
  const [sc, setSc] = useState({ x: "", y: "", color: "" });
  const [gb, setGb] = useState({ by: "", value: "", agg: "count" });
  const d = eda.data;
  useEffect(() => {
    if (!d) return;
    setCol(d.columns[0]?.name || null);
    const nums = d.numeric;
    const cats = d.columns.filter((c: any) => c.kind === "categorical" && c.unique <= 30).map((c: any) => c.name);
    setSc({ x: nums[0] || "", y: nums[1] || nums[0] || "", color: cats[0] || "" });
    setGb({ by: cats[0] || d.columns[0]?.name || "", value: nums[0] || "", agg: nums[0] ? "mean" : "count" });
  }, [d?.id]);
  const scatter = useHub<any>(id && sc.x && sc.y ? `/api/datasets/${id}/eda/scatter` : null, { x: sc.x, y: sc.y, color: sc.color || undefined, n: 1500 });
  const group = useHub<any>(id && gb.by ? `/api/datasets/${id}/eda/groupby` : null, { by: gb.by, value: gb.agg === "count" ? undefined : gb.value, agg: gb.agg });
  const sel = d?.columns.find((c: any) => c.name === col);
  const colorKeys = useMemo(() => Array.from(new Set((scatter.data?.points || []).map((p: any[]) => String(p[2])))).slice(0, PALETTE.length), [scatter.data]);
  const newNotebook = async () => {
    const r = await api("POST", wsPath(workspace, "/notebooks"), { name: `${d.name} exploration ${new Date().toISOString().slice(0, 16).replace("T", " ")}`, dataset_id: d.id });
    nav(`/notebooks/${r.id}`);
  };
  const s = "h-9 rounded-lg border border-line bg-white px-2 text-[13px]";

  return (
    <>
      <PageHeader crumbs={[{ label: "Workspace" }, { label: "Data Explorer" }]} title="Data Explorer" subtitle="Interactive EDA on any dataset: distributions, correlations, relationships and groups."
        actions={<><select aria-label="Dataset" className={s} value={id || ""} onChange={(e) => setParams({ dataset: e.target.value })}>{latest.map((x) => <option key={x.id} value={x.id}>{x.name} (v{x.version})</option>)}</select>
          {d && <Button icon={BookOpen} onClick={newNotebook}>Open in a notebook</Button>}
          {d && <Button icon={Code2} onClick={() => nav("/sql")}>Query with SQL</Button>}</>} />
      {all.isLoading || eda.isLoading ? <Loading /> : eda.error ? <ErrorBox error={eda.error} /> : !d ? <Card><Empty>No datasets yet. Upload one in Datasets.</Empty></Card> : (
        <>
          <div className="mb-4 flex flex-wrap gap-2 text-[13px]">
            <Badge tone="blue"><Database className="h-3.5 w-3.5" />{num(d.rows)} rows</Badge><Badge tone="purple">{d.columns.length} columns</Badge>
            <Badge tone="green">{d.numeric.length} numeric</Badge>{d.sampled && <Badge tone="amber">a 200,000-row sample</Badge>}
          </div>
          <div className="mb-4 grid gap-4 xl:grid-cols-[minmax(0,1fr)_380px]">
            <Card title="Columns" className="min-w-0">
              <div className="grid gap-2 sm:grid-cols-2 2xl:grid-cols-3">
                {d.columns.map((c: any) => (
                  <button key={c.name} onClick={() => setCol(c.name)} className={cx("rounded-xl border p-2.5 text-left transition-colors", col === c.name ? "border-brand-500 bg-brand-50/50" : "border-line hover:bg-slate-50")}>
                    <div className="mb-1 flex items-center gap-1.5 text-[13px]">{c.kind === "numeric" ? <Hash className="h-3.5 w-3.5 text-brand-600" /> : <TypeIcon className="h-3.5 w-3.5 text-violet-600" />}
                      <span className="truncate font-semibold">{c.name}</span><span className="ml-auto shrink-0 font-mono text-[11px] text-ink-500">{c.dtype}</span></div>
                    <MiniHist col={c} />
                    <div className="mt-1 flex justify-between text-[11.5px] text-ink-500"><span>{num(c.unique)} unique</span><span className={c.null_pct > 5 ? "text-amber-600" : ""}>{c.null_pct}% null</span></div>
                  </button>))}
              </div>
            </Card>
            <Card title={sel ? sel.name : "Column"} className="min-w-0">
              {sel && <>
                <div className="h-[180px]"><ResponsiveContainer>
                  <BarChart data={sel.kind === "numeric" ? (sel.hist || []).map((b: any) => ({ x: binLabel(b.lo), v: b.count })) : (sel.top || []).map((t: any) => ({ x: t.value, v: t.count }))} margin={{ top: 4, right: 4, left: -16, bottom: 0 }}>
                    <CartesianGrid stroke="#eef2f7" vertical={false} /><XAxis dataKey="x" {...axis} interval="preserveStartEnd" /><YAxis {...axis} />
                    <Tooltip contentStyle={{ borderRadius: 8, fontSize: 12 }} /><Bar dataKey="v" name="rows" fill={C.blue} radius={[3, 3, 0, 0]} isAnimationActive={false} />
                  </BarChart></ResponsiveContainer></div>
                <div className="mt-3"><KV rows={[["Type", `${tt(sel.kind)} · ${sel.dtype}`], ["Missing", `${num(sel.nulls)} (${sel.null_pct}%)`], ["Unique", num(sel.unique)],
                  ...(sel.kind === "numeric" ? [["Mean", num(sel.mean, 4)], ["Std", num(sel.std, 4)], ["Min", num(sel.min, 4)], ["Median", num(sel.median, 4)], ["Max", num(sel.max, 4)]] as any
                    : sel.kind === "temporal" ? [["From", sel.min], ["To", sel.max]] : [["Most common", sel.top?.[0] ? `${sel.top[0].value} (${num(sel.top[0].count)})` : "–"]])]} /></div>
              </>}
            </Card>
          </div>
          <div className="mb-4 grid gap-4 xl:grid-cols-2">
            <Card title="Correlation" subtitle="(Pearson, numeric columns)" className="min-w-0">
              {d.correlation.length ? (
                <div className="overflow-x-auto"><table className="text-[11px]"><thead><tr><th />{d.numeric.map((n: string) => <th key={n} className="max-w-[70px] truncate px-1 pb-1 font-medium text-ink-700" title={n}>{n.slice(0, 9)}</th>)}</tr></thead>
                  <tbody>{d.correlation.map((row: (number | null)[], i: number) => <tr key={i}><th className="max-w-[110px] truncate pr-2 text-right font-medium text-ink-700" title={d.numeric[i]}>{d.numeric[i]}</th>
                    {row.map((v, j) => { const a = Math.abs(v ?? 0); return <td key={j} title={`${d.numeric[i]} × ${d.numeric[j]}: ${v ?? "–"}`} className="h-8 w-14 text-center font-medium"
                      style={{ background: v == null ? "#f1f5f9" : v >= 0 ? `rgba(37,99,235,${a * 0.85})` : `rgba(239,68,68,${a * 0.85})`, color: a > 0.5 ? "white" : "#0f172a" }}>{v == null ? "" : v.toFixed(2)}</td>; })}</tr>)}</tbody></table></div>
              ) : <Empty>Correlation needs two numeric columns.</Empty>}
            </Card>
            <Card title="Relationship" className="min-w-0" action={<div className="flex flex-wrap gap-1.5">
              <select aria-label="X" className={s} value={sc.x} onChange={(e) => setSc({ ...sc, x: e.target.value })}>{d.numeric.map((n: string) => <option key={n}>{n}</option>)}</select>
              <select aria-label="Y" className={s} value={sc.y} onChange={(e) => setSc({ ...sc, y: e.target.value })}>{d.numeric.map((n: string) => <option key={n}>{n}</option>)}</select>
              <select aria-label="Colour" className={s} value={sc.color} onChange={(e) => setSc({ ...sc, color: e.target.value })}><option value="">No colour</option>
                {d.columns.filter((c: any) => c.unique <= 30).map((c: any) => <option key={c.name}>{c.name}</option>)}</select></div>}>
              {d.numeric.length < 1 ? <Empty>No numeric columns.</Empty> : scatter.isLoading ? <Loading /> : (
                <div className="h-[260px]"><ResponsiveContainer>
                  <ScatterChart margin={{ top: 6, right: 8, left: -8, bottom: 0 }}>
                    <CartesianGrid stroke="#eef2f7" /><XAxis dataKey="x" type="number" name={sc.x} {...axis} domain={["auto", "auto"]} /><YAxis dataKey="y" type="number" name={sc.y} {...axis} domain={["auto", "auto"]} />
                    <ZAxis range={[14, 14]} /><Tooltip cursor={{ strokeDasharray: "3 3" }} contentStyle={{ borderRadius: 8, fontSize: 12 }} />
                    {(sc.color ? colorKeys : ["all"]).map((key, i) => (
                      <Scatter key={key as string} name={sc.color ? `${sc.color}=${key}` : "rows"} isAnimationActive={false} fill={PALETTE[i % PALETTE.length]} fillOpacity={0.55}
                        data={(scatter.data?.points || []).filter((p: any[]) => !sc.color || String(p[2]) === key).map((p: any[]) => ({ x: p[0], y: p[1] }))} />))}
                  </ScatterChart></ResponsiveContainer></div>)}
              {sc.color && colorKeys.length > 0 && <div className="mt-2 flex flex-wrap gap-3 text-[12px]">{colorKeys.map((k2, i) => <span key={k2 as string} className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full" style={{ background: PALETTE[i] }} />{k2 as string}</span>)}</div>}
            </Card>
          </div>
          <Card title="Group by" action={<div className="flex flex-wrap gap-1.5">
            <select aria-label="Group by" className={s} value={gb.by} onChange={(e) => setGb({ ...gb, by: e.target.value })}>{d.columns.map((c: any) => <option key={c.name}>{c.name}</option>)}</select>
            <select aria-label="Aggregate" className={s} value={gb.agg} onChange={(e) => setGb({ ...gb, agg: e.target.value })}>{["count", "mean", "sum", "median", "min", "max"].map((a) => <option key={a}>{a}</option>)}</select>
            {gb.agg !== "count" && <select aria-label="Value" className={s} value={gb.value} onChange={(e) => setGb({ ...gb, value: e.target.value })}>{d.numeric.map((n: string) => <option key={n}>{n}</option>)}</select>}</div>}>
            {group.isLoading ? <Loading /> : group.error ? <ErrorBox error={group.error} /> : (
              <div className="h-[240px]"><ResponsiveContainer>
                <BarChart data={(group.data?.groups || []).map((g: any) => ({ k: g.key, v: g.value }))} margin={{ top: 6, right: 8, left: -4, bottom: 0 }}>
                  <CartesianGrid stroke="#eef2f7" vertical={false} /><XAxis dataKey="k" {...axis} interval={0} tick={{ fontSize: 11 }} /><YAxis {...axis} tickFormatter={(v) => compact(v, 1)} />
                  <Tooltip contentStyle={{ borderRadius: 8, fontSize: 12 }} formatter={(v: any) => (typeof v === "number" ? v.toLocaleString(undefined, { maximumFractionDigits: 4 }) : v)} />
                  <Bar dataKey="v" name={gb.agg === "count" ? "rows" : `${gb.agg}(${gb.value})`} radius={[3, 3, 0, 0]} isAnimationActive={false}>
                    {(group.data?.groups || []).map((_: any, i: number) => <Cell key={i} fill={PALETTE[i % PALETTE.length]} />)}</Bar>
                </BarChart></ResponsiveContainer></div>)}
          </Card>
          <p className="mt-3 flex items-center gap-1.5 text-[12px] text-ink-500"><BarChart3 className="h-3.5 w-3.5" />Charts come from the full dataset, or a 200,000-row sample for larger ones; scatter plots show up to 1,500 points.</p>
        </>
      )}
    </>
  );
}
