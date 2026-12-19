// AutoBI chart types beyond the basics: gauge, funnel, treemap, waterfall, box plot, bubble, map, combo.
// Each takes the rows the server returned, so the type picker can switch between them without a new query.
import { type ReactNode, useEffect, useRef, useState } from "react";
import {
  Bar, BarChart, CartesianGrid, Cell, ComposedChart, LabelList, Line, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip,
  XAxis, YAxis, ZAxis,
} from "recharts";
import { C } from "./ui";
import { type Col, type TileData, fmtValue, periodLabel } from "../lib/bi";

const PAL = [C.blue, C.purple, C.sky, C.green, C.amber, C.pink, C.teal, C.orange, C.violet, C.red, C.slate];
const axis = { stroke: "#94a3b8", fontSize: 11.5, tickLine: false, axisLine: false } as const;
const tip = { contentStyle: { borderRadius: 12, border: "1px solid #e6e8f2", fontSize: 12, padding: "8px 12px", boxShadow: "0 12px 28px -10px rgba(15,17,38,.25)" }, labelStyle: { fontWeight: 600, color: "#0f1126" } };
const UP = "#12b886", DOWN = "#e03131";
const short = (s: string) => s.replace(/^Total /, "");

function useWidth<T extends HTMLElement>(): [React.RefObject<T>, number] {
  const ref = useRef<T>(null);
  const [w, setW] = useState(0);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    setW(el.clientWidth);
    const ro = new ResizeObserver(() => setW(el.clientWidth));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

function Box({ h, children }: { h: number; children: ReactNode }) {
  return <div style={{ height: h }}><ResponsiveContainer>{children as any}</ResponsiveContainer></div>;
}

function Note({ children }: { children: ReactNode }) {
  return <div className="mt-1 text-[11.5px] text-ink-500">{children}</div>;
}

// ── gauge ───────────────────────────────────────────────────────────────────
export function GaugeChart({ data, target, currency, height }: { data: TileData; target?: number | null; currency?: string | null; height: number }) {
  const m = data.columns.find((c) => c.role === "measure" && !c.derived);
  const v = Number(data.rows[0]?.[m?.name ?? ""]);
  if (!m || !Number.isFinite(v)) return <div className="grid h-full min-h-[100px] place-items-center text-[13px] text-ink-500">No value for these filters.</div>;
  const meta = data.meta || {};
  const tgt = target ?? meta.target ?? null;
  const prev = meta.previous ?? null;
  const ref = tgt ?? prev;
  const max = ref ? Math.max(ref, v) * 1.15 : Math.abs(v) * 1.25 || 1;
  const W = 220, R = 84, cx = W / 2, cy = 100;
  const at = (f: number) => {
    const a = Math.PI * (1 - Math.max(0, Math.min(1, f)));
    return [cx + R * Math.cos(a), cy - R * Math.sin(a)];
  };
  const arc = (f: number) => { const [x, y] = at(f); return `M ${cx - R} ${cy} A ${R} ${R} 0 0 1 ${x.toFixed(1)} ${y.toFixed(1)}`; };
  const good = tgt != null ? v >= tgt : prev != null ? v >= prev : true;
  const [tx, ty] = ref != null ? at(ref / max) : [0, 0];
  const [ix, iy] = ref != null ? at(ref / max).map((p, i) => (i === 0 ? cx + (p - cx) * 0.78 : cy + (p - cy) * 0.78)) : [0, 0];
  const pct = ref ? (v / ref - 1) * 100 : null;
  return (
    <div className="flex flex-col items-center" style={{ minHeight: Math.min(height, 200) }}>
      <svg viewBox={`0 0 ${W} 118`} className="w-full max-w-[300px]" role="img" aria-label={`${m.name} ${fmtValue(v, m.format, currency)}`}>
        <path d={arc(1)} fill="none" stroke="#eef2f7" strokeWidth={16} strokeLinecap="round" />
        <path d={arc(v / max)} fill="none" stroke={good ? C.blue : C.amber} strokeWidth={16} strokeLinecap="round" />
        {ref != null && <line x1={ix} y1={iy} x2={tx + (tx - cx) * 0.12} y2={ty + (ty - cy) * 0.12} stroke="#0f172a" strokeWidth={2.5} />}
        <text x={cx} y={cy - 14} textAnchor="middle" className="fill-ink-900" style={{ fontSize: 22, fontWeight: 700 }}>{fmtValue(v, m.format, currency)}</text>
        <text x={cx} y={cy + 2} textAnchor="middle" fill="#64748b" style={{ fontSize: 10.5 }}>{short(m.name)}</text>
      </svg>
      <div className="text-center text-[12.5px] text-ink-700">
        {tgt != null ? <><b className={good ? "text-green-700" : "text-amber-700"}>{((v / tgt) * 100).toFixed(0)}%</b> of the {fmtValue(tgt, m.format, currency)} target</>
          : prev != null ? <><b className={good ? "text-green-700" : "text-red-600"}>{pct! >= 0 ? "+" : ""}{pct!.toFixed(1)}%</b> vs {fmtValue(prev, m.format, currency)} ({String(meta.previous_label || "previous period").toLowerCase()})</>
          : <span className="text-ink-500">No target set: add one to the KPI or the chart.</span>}
      </div>
    </div>
  );
}

// ── funnel ──────────────────────────────────────────────────────────────────
export function funnelSteps(data: TileData): { label: string; value: number; format?: string }[] {
  const dims = data.columns.filter((c) => c.role === "dimension");
  const meas = data.columns.filter((c) => c.role === "measure" && !c.derived);
  if (dims.length && meas.length) return data.rows.map((r) => ({ label: String(r[dims[0].name] ?? "–"), value: Number(r[meas[0].name]) || 0, format: meas[0].format }));
  return meas.map((c) => ({ label: short(c.name), value: Number(data.rows[0]?.[c.name]) || 0, format: c.format }));
}

export function FunnelChart({ data, currency, compact }: { data: TileData; currency?: string | null; compact?: boolean }) {
  const steps = funnelSteps(data).slice(0, compact ? 6 : 12);
  const first = steps[0]?.value || 0;
  const max = Math.max(...steps.map((s) => s.value), 1);
  return (
    <div className="space-y-1">
      {steps.map((s, i) => {
        const prev = i > 0 ? steps[i - 1].value : null;
        const drop = prev ? 1 - s.value / prev : null;
        return (
          <div key={i}>
            {drop != null && drop > 0 && <div className="py-0.5 text-center text-[11px] text-ink-500">↓ {(drop * 100).toFixed(0)}% drop</div>}
            <div className="grid grid-cols-[minmax(70px,24%)_1fr_auto] items-center gap-2.5 text-[13px]">
              <span className="truncate text-ink-700" title={s.label}>{s.label}</span>
              <span className="flex h-7 justify-center rounded bg-slate-50">
                <span className="h-full rounded" style={{ width: `${Math.max(2, (s.value / max) * 100)}%`, background: PAL[0], opacity: 1 - i * (0.5 / Math.max(steps.length, 2)) }} />
              </span>
              <span className="w-[92px] text-right"><b className="text-ink-900">{fmtValue(s.value, s.format, currency)}</b>
                <span className="ml-1 text-[11.5px] text-ink-500">{first ? `${((s.value / first) * 100).toFixed(0)}%` : ""}</span></span>
            </div>
          </div>
        );
      })}
    </div>
  );
}

// ── treemap ─────────────────────────────────────────────────────────────────
type Rect = { key: string; value: number; x: number; y: number; w: number; h: number };

/** Same layout as mlpilot.autobi.report.treemap_layout: halve the sorted values by sum along the longer side. */
export function treemapLayout(items: { key: string; value: number }[], x: number, y: number, w: number, h: number): Rect[] {
  const sorted = items.filter((i) => i.value > 0).sort((a, b) => b.value - a.value);
  const out: Rect[] = [];
  const split = (part: typeof sorted, x: number, y: number, w: number, h: number) => {
    if (!part.length) return;
    if (part.length === 1) { out.push({ ...part[0], x, y, w, h }); return; }
    const total = part.reduce((a, p) => a + p.value, 0);
    let acc = 0, cut = 1;
    for (let i = 1; i < part.length; i++) {
      if (acc + part[i - 1].value > total / 2 && i > 1) break;
      acc += part[i - 1].value;
      cut = i;
    }
    const a = part.slice(0, cut), b = part.slice(cut);
    const fa = a.reduce((s, p) => s + p.value, 0) / total;
    if (w >= h) { split(a, x, y, w * fa, h); split(b, x + w * fa, y, w * (1 - fa), h); }
    else { split(a, x, y, w, h * fa); split(b, x, y + h * fa, w, h * (1 - fa)); }
  };
  split(sorted, x, y, w, h);
  return out;
}

export function TreemapChart({ data, currency, height }: { data: TileData; currency?: string | null; height: number }) {
  const [ref, W] = useWidth<HTMLDivElement>();
  const dims = data.columns.filter((c) => c.role === "dimension");
  const m = data.columns.find((c) => c.role === "measure" && !c.derived);
  if (!m || !dims.length) return null;
  const H = height;
  const groups = new Map<string, { key: string; value: number }[]>();
  for (const r of data.rows) {
    const g = String(r[dims[0].name] ?? "–");
    const leaf = dims[1] ? String(r[dims[1].name] ?? "–") : g;
    if (!groups.has(g)) groups.set(g, []);
    groups.get(g)!.push({ key: leaf, value: Number(r[m.name]) || 0 });
  }
  const total = [...groups.values()].flat().reduce((a, i) => a + Math.max(0, i.value), 0) || 1;
  const outer = treemapLayout([...groups.entries()].map(([k, v]) => ({ key: k, value: v.reduce((a, i) => a + i.value, 0) })), 0, 0, W || 1, H);
  const color = new Map([...groups.keys()].map((k, i) => [k, PAL[i % PAL.length]]));
  return (
    <div ref={ref} className="relative overflow-hidden rounded-md" style={{ height: H }}>
      {W > 0 && outer.map((g) => {
        const nested = dims[1];
        const pad = nested ? 16 : 0;
        const leaves = nested && g.h > 34 ? treemapLayout(groups.get(g.key)!, g.x, g.y + pad, g.w, g.h - pad) : [];
        return (
          <div key={g.key}>
            <div className="absolute border border-white" title={`${g.key}: ${fmtValue(g.value, m.format, currency)} (${((g.value / total) * 100).toFixed(1)}%)`}
              style={{ left: g.x, top: g.y, width: g.w, height: g.h, background: color.get(g.key), opacity: nested ? 0.95 : 1 }}>
              {(g.w > 56 && g.h > 15) && <div className="truncate px-1.5 pt-0.5 text-[11.5px] font-semibold text-white">{g.key}
                {!nested && g.h > 34 && <div className="text-[11px] font-normal opacity-90">{fmtValue(g.value, m.format, currency)}</div>}</div>}
            </div>
            {leaves.map((l) => (
              <div key={l.key} className="absolute border border-white/70" title={`${g.key} › ${l.key}: ${fmtValue(l.value, m.format, currency)} (${((l.value / total) * 100).toFixed(1)}%)`}
                style={{ left: l.x, top: l.y, width: l.w, height: l.h, background: color.get(g.key), filter: "brightness(1.08)" }}>
                {l.w > 60 && l.h > 18 && <div className="truncate px-1.5 pt-0.5 text-[11px] text-white">{l.key}
                  {l.h > 34 && <div className="opacity-90">{fmtValue(l.value, m.format, currency)}</div>}</div>}
              </div>
            ))}
          </div>
        );
      })}
    </div>
  );
}

// ── waterfall ───────────────────────────────────────────────────────────────
/** Same rule as mlpilot.autobi.report.waterfall_range: zoom in when the changes would be slivers on the totals. */
export function waterfallRange(rows: Record<string, any>[]): [number, number, boolean] {
  const pts = [...rows.filter((r) => r.type === "total").map((r) => r.value), ...rows.filter((r) => r.type !== "total").flatMap((r) => [r.start, r.end])];
  const vmin = Math.min(...pts), vmax = Math.max(...pts);
  if (vmin > 0 && vmax - vmin < 0.5 * vmax) {
    const lo = Math.max(0, vmin - (vmax - vmin) * 0.35);
    return [lo, vmax + (vmax - lo) * 0.06, lo > 0];
  }
  return [Math.min(0, vmin), vmax > 0 ? vmax * 1.06 : 1, false];
}

export function WaterfallChart({ data, currency, height }: { data: TileData; currency?: string | null; height: number }) {
  const f = data.columns.find((c) => c.name === "value")?.format;
  const [lo, hi, zoomed] = waterfallRange(data.rows);
  const rows = data.rows.map((r) => ({ ...r, bar: r.type === "total" ? [lo, r.value] : [Math.min(r.start, r.end), Math.max(r.start, r.end)] }));
  const color = (t: string) => (t === "total" ? C.blue : t === "increase" ? UP : DOWN);
  const meta = data.meta || {};
  return (
    <div>
      <Box h={height}>
        <BarChart data={rows} margin={{ top: 14, right: 6, bottom: 0, left: -4 }} maxBarSize={56}>
          <CartesianGrid stroke="#eef2f7" vertical={false} />
          <XAxis dataKey="step" {...axis} interval={0} tick={{ fontSize: 11 }} tickFormatter={(s: string) => (s.length > 13 ? s.slice(0, 12) + "…" : s)} />
          <YAxis {...axis} width={56} domain={[lo, hi]} allowDataOverflow tickFormatter={(v) => fmtValue(v, f, currency)} />
          <Tooltip {...tip} cursor={{ fill: "#f0f1f7" }} formatter={(_v: any, _n: any, p: any) => {
            const r = p?.payload || {};
            return [r.type === "total" ? fmtValue(r.value, f, currency) : `${r.value >= 0 ? "+" : ""}${fmtValue(r.value, f, currency)}`, r.type === "total" ? "Total" : "Change"];
          }} />
          <Bar dataKey="bar" isAnimationActive={false} radius={[2, 2, 2, 2]}>
            {data.rows.map((r, i) => <Cell key={i} fill={color(r.type)} />)}
          </Bar>
        </BarChart>
      </Box>
      <Note>
        {meta.change_pct != null && <span>{meta.measure} {meta.change_pct >= 0 ? "up" : "down"} {Math.abs(meta.change_pct * 100).toFixed(1)}% · </span>}
        <span style={{ color: UP }}>■</span> increase <span style={{ color: DOWN }}>■</span> decrease{zoomed && " · Axis doesn't start at zero"}
      </Note>
    </div>
  );
}

// ── box plot ────────────────────────────────────────────────────────────────
function niceTicks(lo: number, hi: number, n = 4) {
  const span = hi - lo || Math.abs(hi) || 1;
  const raw = span / n, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((s) => s * mag).find((s) => span / s <= n) || raw;
  const out: number[] = [];
  for (let t = Math.floor(lo / step) * step; t <= hi + step * 0.001; t += step) out.push(+t.toFixed(10));
  return out;
}

export function BoxPlot({ data, currency, height }: { data: TileData; currency?: string | null; height: number }) {
  const [ref, W] = useWidth<HTMLDivElement>();
  const f = data.columns.find((c) => c.name === "median")?.format;
  const rows = data.rows;
  const ticks = niceTicks(Math.min(...rows.map((r) => r.lo)), Math.max(...rows.map((r) => r.hi)));
  const y0 = ticks[0], y1 = ticks[ticks.length - 1];
  const L = 58, T = 8, B = 26, H = height;
  const y = (v: number) => T + (H - T - B) * (1 - (v - y0) / (y1 - y0 || 1));
  const band = (W - L - 6) / Math.max(rows.length, 1);
  const bw = Math.min(46, band * 0.55);
  const [hover, setHover] = useState<number | null>(null);
  const h = hover != null ? rows[hover] : null;
  return (
    <div ref={ref} className="relative">
      {W > 0 && (
        <svg width={W} height={H} role="img" aria-label="Box plot">
          {ticks.map((t) => <g key={t}><line x1={L} x2={W - 4} y1={y(t)} y2={y(t)} stroke="#eef2f7" />
            <text x={L - 6} y={y(t) + 4} textAnchor="end" fill="#94a3b8" style={{ fontSize: 11 }}>{fmtValue(t, f, currency)}</text></g>)}
          {rows.map((r, i) => {
            const cx = L + band * i + band / 2;
            return (
              <g key={i} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)} style={{ cursor: "default" }}>
                <rect x={cx - band / 2} y={T} width={band} height={H - T - B} fill={hover === i ? "#f8fafc" : "transparent"} />
                <line x1={cx} x2={cx} y1={y(r.hi)} y2={y(r.q3)} stroke="#64748b" />
                <line x1={cx} x2={cx} y1={y(r.q1)} y2={y(r.lo)} stroke="#64748b" />
                <line x1={cx - bw / 4} x2={cx + bw / 4} y1={y(r.hi)} y2={y(r.hi)} stroke="#64748b" />
                <line x1={cx - bw / 4} x2={cx + bw / 4} y1={y(r.lo)} y2={y(r.lo)} stroke="#64748b" />
                <rect x={cx - bw / 2} y={y(r.q3)} width={bw} height={Math.max(1, y(r.q1) - y(r.q3))} rx={3} fill="#dbe4ff" stroke={C.blue} />
                <line x1={cx - bw / 2} x2={cx + bw / 2} y1={y(r.median)} y2={y(r.median)} stroke={C.blue} strokeWidth={2.5} />
                {r.mean != null && r.mean >= y0 && r.mean <= y1 && <circle cx={cx} cy={y(r.mean)} r={2.5} fill="#fff" stroke={C.blue} />}
                <text x={cx} y={H - 8} textAnchor="middle" fill="#64748b" style={{ fontSize: 11 }}>{String(r.group).length > 12 ? String(r.group).slice(0, 11) + "…" : r.group}</text>
              </g>
            );
          })}
        </svg>
      )}
      {h && (
        <div className="pointer-events-none absolute right-2 top-1 rounded-lg border border-line bg-white px-2.5 py-1.5 text-[12px] shadow-sm">
          <div className="font-semibold text-ink-900">{h.group} <span className="font-normal text-ink-500">({Number(h.n).toLocaleString()} rows)</span></div>
          <div className="text-ink-700">Median {fmtValue(h.median, f, currency)} · mean {fmtValue(h.mean, f, currency)}</div>
          <div className="text-ink-700">Middle half {fmtValue(h.q1, f, currency)} – {fmtValue(h.q3, f, currency)}</div>
          <div className="text-ink-500">Whiskers {fmtValue(h.lo, f, currency)} – {fmtValue(h.hi, f, currency)}{h.outliers ? ` · ${h.outliers} beyond` : ""}</div>
        </div>
      )}
      <Note>{data.meta?.method || "Whiskers at 1.5 × IQR"}; the line is the median, the dot the mean.</Note>
    </div>
  );
}

// ── bubble ──────────────────────────────────────────────────────────────────
export function BubbleChart({ data, currency, height }: { data: TileData; currency?: string | null; height: number }) {
  const meta = data.meta || {};
  const meas = data.columns.filter((c) => c.role === "measure" && !c.derived);
  const d = data.columns.find((c) => c.role === "dimension");
  const by = (n?: string) => meas.find((c) => c.name === n);
  const [xc, yc, zc] = [by(meta.x) || meas[0], by(meta.y) || meas[1], by(meta.size) || meas[2]];
  if (!xc || !yc || !zc || !d) return null;
  const rows = data.rows.filter((r) => [xc, yc, zc].every((c) => typeof r[c.name] === "number"));
  const top = new Set([...rows].sort((a, b) => b[zc.name] - a[zc.name]).slice(0, 5).map((r) => r[d.name]));
  const label = (c: Col) => short(c.label || c.name);
  return (
    <div>
      <Box h={height}>
        <ScatterChart margin={{ top: 22, right: 16, bottom: 14, left: -2 }}>
          <CartesianGrid stroke="#eef2f7" />
          <XAxis dataKey={xc.name} type="number" {...axis} tickFormatter={(v) => fmtValue(v, xc.format, currency)} name={label(xc)} domain={["auto", "auto"]}
            label={{ value: label(xc), position: "insideBottom", offset: -8, fontSize: 12, fill: "#334155" }} />
          <YAxis dataKey={yc.name} type="number" {...axis} width={58} tickFormatter={(v) => fmtValue(v, yc.format, currency)} name={label(yc)} domain={["auto", "auto"]} />
          <ZAxis dataKey={zc.name} type="number" range={[40, 900]} name={label(zc)} />
          <Tooltip {...tip} cursor={{ strokeDasharray: "3 3" }} content={({ payload }: any) => {
            const r = payload?.[0]?.payload;
            if (!r) return null;
            return <div className="rounded-lg border border-line bg-white px-2.5 py-1.5 text-[12px] shadow-sm">
              <div className="font-semibold text-ink-900">{r[d.name]}</div>
              {[xc, yc, zc].map((c) => <div key={c.name} className="text-ink-700">{label(c)}: {fmtValue(r[c.name], c.format, currency)}</div>)}
            </div>;
          }} />
          <Scatter data={rows} fill={C.blue} fillOpacity={0.45} stroke={C.blue} isAnimationActive={false}>
            <LabelList dataKey={d.name} position="top" style={{ fontSize: 10.5, fill: "#334155" }}
              content={(p: any) => (top.has(p.value) ? <text x={p.x + (p.width || 0) / 2} y={p.y - 2} textAnchor="middle" fill="#334155" style={{ fontSize: 10.5 }}>{String(p.value).slice(0, 18)}</text> : null)} />
          </Scatter>
        </ScatterChart>
      </Box>
      <Note>Bubble size: {label(zc).toLowerCase()}.</Note>
    </div>
  );
}

// ── map ─────────────────────────────────────────────────────────────────────
function project(pts: [number, number][], W: number, H: number, pad = 18) {
  const lats = pts.map((p) => p[0]), lons = pts.map((p) => p[1]);
  let [la0, la1, lo0, lo1] = [Math.min(...lats), Math.max(...lats), Math.min(...lons), Math.max(...lons)];
  if (la1 - la0 < 4) [la0, la1] = [(la0 + la1) / 2 - 2, (la0 + la1) / 2 + 2];
  if (lo1 - lo0 < 4) [lo0, lo1] = [(lo0 + lo1) / 2 - 2, (lo0 + lo1) / 2 + 2];
  const k = Math.cos((((la0 + la1) / 2) * Math.PI) / 180);
  const s = Math.min((W - 2 * pad) / ((lo1 - lo0) * k), (H - 2 * pad) / (la1 - la0));
  const ox = pad + (W - 2 * pad - (lo1 - lo0) * k * s) / 2, oy = pad + (H - 2 * pad - (la1 - la0) * s) / 2;
  return (lat: number, lon: number): [number, number] => [ox + (lon - lo0) * k * s, oy + (la1 - lat) * s];
}

export function MapChart({ data, currency, height, compact }: { data: TileData; currency?: string | null; height: number; compact?: boolean }) {
  const [ref, W] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<{ name: string; v: number | null } | null>(null);
  const d = data.columns.find((c) => c.role === "dimension")!;
  const m = data.columns.find((c) => c.role === "measure" && !c.derived)!;
  const val = new Map(data.rows.map((r) => [String(r[d.name]), Number(r[m.name]) || 0]));
  const max = Math.max(...val.values(), 1);
  const shapes = data.shapes?.features as { value: string | null; name: string; rings: [number, number][][] }[] | undefined;
  const points = (data.points || {}) as Record<string, [number, number]>;
  const H = height;
  const shade = (v: number | null | undefined) => (v == null ? "#f1f5f9" : `rgba(37,99,235,${0.12 + 0.78 * Math.sqrt(Math.max(0, v) / max)})`);
  let body: ReactNode = null;
  let legend: ReactNode = null;
  const fv = (v: number) => fmtValue(v, m.format, currency);
  if (W > 0 && shapes?.length) {
    // the colour scale: same square-root mapping as the shading, so the middle of the bar is the middle shade
    const stops = [0, 0.25, 0.5, 0.75, 1].map((f) => `${shade(f * f * max)} ${f * 100}%`).join(", ");
    legend = (
      <div className="pointer-events-none absolute bottom-2 right-2 rounded-md bg-white/90 px-2 py-1.5 text-[11px] text-ink-600 shadow-sm">
        <div className="mb-1 font-medium text-ink-700">{short(m.name)}</div>
        <div className="h-2 w-28 rounded-sm" style={{ background: `linear-gradient(90deg, ${stops})` }} />
        <div className="mt-0.5 flex w-28 justify-between tabular-nums"><span>{fv(0)}</span><span>{fv(max)}</span></div>
        <div className="mt-1 flex items-center gap-1"><span className="inline-block h-2 w-3 rounded-sm border border-line" style={{ background: shade(null) }} />no data</div>
      </div>);
    const all = shapes.flatMap((s) => s.rings.flatMap((ring) => ring.map(([lon, lat]) => [lat, lon] as [number, number])));
    const p = project(all, W, H, 6);
    body = shapes.map((s, i) => {
      const v = s.value != null ? val.get(s.value) : null;
      const dpath = s.rings.map((ring) => "M" + ring.map(([lon, lat]) => p(lat, lon).map((n) => n.toFixed(1)).join(",")).join("L") + "Z").join(" ");
      return <path key={i} d={dpath} fill={shade(v)} stroke="#fff" strokeWidth={0.8} onMouseEnter={() => setHover({ name: s.value ?? s.name, v: v ?? null })} onMouseLeave={() => setHover(null)} />;
    });
  } else if (W > 0) {
    const placed = data.rows.filter((r) => points[String(r[d.name])]?.length === 2);
    if (placed.length) {
      const rMax = Math.max(7, Math.min(22, Math.min(W, H) / 11));
      const p = project(placed.map((r) => points[String(r[d.name])]), W, H, rMax + 16);   // room for a bubble and its label
      const small = max / 4;                                    // a quarter of the value: half the radius
      legend = (
        <div className="pointer-events-none absolute bottom-2 right-2 flex items-end gap-2 rounded-md bg-white/90 px-2 py-1.5 text-[11px] text-ink-600 shadow-sm">
          {[small, max].map((v) => {
            const r = Math.max(3, rMax * Math.sqrt(v / max));
            return <span key={v} className="flex flex-col items-center gap-0.5">
              <svg width={2 * rMax + 2} height={2 * r + 2}><circle cx={rMax + 1} cy={r + 1} r={r} fill={C.blue} fillOpacity={0.35} stroke={C.blue} /></svg>
              <span className="tabular-nums">{fv(v)}</span></span>;
          })}
        </div>);
      const dots = [...placed].sort((a, b) => (Number(b[m.name]) || 0) - (Number(a[m.name]) || 0)).map((r) => {
        const name = String(r[d.name]), v = Number(r[m.name]) || 0;
        const [x, y] = p(...points[name]);
        return { name, v, x, y, rad: Math.max(3, rMax * Math.sqrt(Math.max(0, v) / max)) };
      });
      // Label the biggest places first, each above, below, right or left of its bubble, skipping any that
      // would collide with a label already placed or leave the map (nearby cities like Mumbai and Pune).
      const boxes: [number, number, number, number][] = [];
      const labels = new Map<string, [number, number, "middle" | "start" | "end"]>();
      for (const dt of dots.slice(0, compact ? 6 : 12)) {
        const w = dt.name.length * 5.9, h = 12;
        const spots: [number, number, "middle" | "start" | "end"][] = [
          [dt.x, dt.y - dt.rad - 3, "middle"], [dt.x, dt.y + dt.rad + 11, "middle"],
          [dt.x + dt.rad + 3, dt.y + 4, "start"], [dt.x - dt.rad - 3, dt.y + 4, "end"]];
        for (const [lx, ly, anchor] of spots) {
          const x0 = anchor === "middle" ? lx - w / 2 : anchor === "start" ? lx : lx - w;
          const b: [number, number, number, number] = [x0, ly - h + 2, x0 + w, ly + 2];
          const inside = b[0] >= 2 && b[2] <= W - 2 && b[1] >= 2 && b[3] <= H - 2;
          if (inside && !boxes.some((o) => b[0] < o[2] && b[2] > o[0] && b[1] < o[3] && b[3] > o[1])) {
            boxes.push(b);
            labels.set(dt.name, [lx, ly, anchor]);
            break;
          }
        }
      }
      body = <>
        {dots.map((dt, i) => (
          <circle key={i} cx={dt.x} cy={dt.y} r={dt.rad} fill={C.blue} fillOpacity={0.35} stroke={C.blue} strokeWidth={1}
            onMouseEnter={() => setHover({ name: dt.name, v: dt.v })} onMouseLeave={() => setHover(null)} />
        ))}
        {dots.filter((dt) => labels.has(dt.name)).map((dt) => {
          const [lx, ly, anchor] = labels.get(dt.name)!;
          return <text key={dt.name} x={lx} y={ly} textAnchor={anchor} fill="#334155" pointerEvents="none"
            style={{ fontSize: 10.5, paintOrder: "stroke", stroke: "#fff", strokeWidth: 3 }}>{dt.name}</text>;
        })}
      </>;
    }
  }
  const unplaced: string[] = data.unplaced || [];
  return (
    <div ref={ref} className="relative">
      <svg width={W || 1} height={H} role="img" aria-label={`Map of ${m.name} by ${d.name}`} className="rounded-md bg-slate-50/60">{body}</svg>
      {!compact && legend}
      {hover && <div className="pointer-events-none absolute left-2 top-2 rounded-lg border border-line bg-white px-2.5 py-1.5 text-[12px] shadow-sm">
        <b className="text-ink-900">{hover.name}</b> <span className="text-ink-700">{hover.v == null ? "no data" : fmtValue(hover.v, m.format, currency)}</span></div>}
      <Note>{shapes?.length ? `Shaded by ${short(m.name).toLowerCase()} (${data.shapes?.name}).` : `Circle area shows ${short(m.name).toLowerCase()}; positions are approximate centres.`}
        {data.shapes?.attribution && ` Boundaries: ${data.shapes.attribution}.`}
        {unplaced.length > 0 && ` Not on the map: ${unplaced.slice(0, 4).join(", ")}${unplaced.length > 4 ? ` and ${unplaced.length - 4} more` : ""}.`}</Note>
    </div>
  );
}

// ── combo (bars + line on a second axis) ─────────────────────────────────────
export function ComboChart({ data, currency, height }: { data: TileData; currency?: string | null; height: number }) {
  const dims = data.columns.filter((c) => c.role === "dimension");
  const meas = data.columns.filter((c) => c.role === "measure" && !c.derived);
  const der = data.columns.filter((c) => c.derived);
  const d0 = dims[0], bar = meas[0], line = meas[1] || der[0];
  if (!d0 || !bar) return null;
  const grain = data.grain || data.meta?.grain;
  const xl = (v: any) => (d0.format === "date" ? periodLabel(v, grain) : String(v));
  const fm = new Map(data.columns.map((c) => [c.name, c.format]));
  return (
    <div>
      <Box h={height}>
        <ComposedChart data={data.rows} margin={{ top: 6, right: line ? 0 : 6, bottom: 0, left: -4 }}>
          <CartesianGrid stroke="#eef2f7" vertical={false} />
          <XAxis dataKey={d0.name} {...axis} tickFormatter={xl} interval="preserveStartEnd" minTickGap={10} />
          <YAxis yAxisId="l" {...axis} width={56} tickFormatter={(v) => fmtValue(v, bar.format, currency)} />
          {line && <YAxis yAxisId="r" orientation="right" {...axis} width={50} tickFormatter={(v) => fmtValue(v, line.format, currency)} />}
          {line?.format === "percent" && <ReferenceLine yAxisId="r" y={0} stroke="#cbd5e1" />}
          <Tooltip {...tip} cursor={{ fill: "#f0f1f7" }} labelFormatter={(v: any) => (d0.format === "date" ? periodLabel(v, grain, true) : v)}
            formatter={(v: any, n: any) => [fmtValue(v, fm.get(n), currency), short(String(n))]} />
          <Bar yAxisId="l" dataKey={bar.name} fill={C.blue} radius={[3, 3, 0, 0]} maxBarSize={40} isAnimationActive={false} />
          {line && <Line yAxisId="r" dataKey={line.name} stroke={C.amber} strokeWidth={2} dot={{ r: 2.5, fill: C.amber, strokeWidth: 0 }} connectNulls isAnimationActive={false} />}
        </ComposedChart>
      </Box>
      <div className="mt-2 flex flex-wrap gap-x-3 text-[12px] text-ink-700">
        <span className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm" style={{ background: C.blue }} />{short(bar.name)} (left)</span>
        {line && <span className="flex items-center gap-1.5"><span className="h-0.5 w-3" style={{ background: C.amber }} />{short(line.name)} (right)</span>}
      </div>
    </div>
  );
}
