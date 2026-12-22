// AutoBI building blocks: one chart renderer for every tile type, KPI cards, insights, filters and Ask MLPilot AI.
import { type ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, ComposedChart, LabelList, Line, LineChart, ReferenceLine, ResponsiveContainer, Scatter,
  ScatterChart, Tooltip, XAxis, YAxis,
} from "recharts";
import {
  Activity, AlertTriangle, ArrowDown, ArrowUp, BarChart3, Check, ChevronDown, Code2, Hash, Lightbulb, Loader2, MapPin, Percent, Plus, Send, Sparkles,
  TrendingDown, TrendingUp, Users, Wallet,
} from "lucide-react";
import { useQueryClient } from "@tanstack/react-query";
import { C, cx, Donut, Empty } from "./ui";
import { BoxPlot, BubbleChart, ComboChart, FunnelChart, GaugeChart, MapChart, TreemapChart, WaterfallChart } from "./biExtra";
import { api, useHub } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import {
  type Answer, type Chart, type Col, type DashCard, type Field, type Filters, type Insight, type KpiCard, type TileData,
  ask as askApi, fmtValue, mergeFilters, PERIODS, periodLabel, TYPE_LABEL,
} from "../lib/bi";

export const PALETTE = [C.blue, C.purple, C.sky, C.green, C.amber, C.pink, C.teal, C.orange, C.violet, C.red, C.slate];
const axis = { stroke: "#94a3b8", fontSize: 11.5, tickLine: false, axisLine: false } as const;
const grid = <CartesianGrid stroke="#eef2f7" vertical={false} />;
const tip = { contentStyle: { borderRadius: 12, border: "1px solid #e6e8f2", fontSize: 12, padding: "8px 12px", boxShadow: "0 12px 28px -10px rgba(15,17,38,.25)" }, labelStyle: { fontWeight: 600, color: "#0f1126" } };

// ── the chart renderer ──────────────────────────────────────────────────────
type ChartProps = { chart: Chart; data: TileData; currency?: string | null; height?: number; type?: string; compact?: boolean; accent?: string };

/** One colour per tile on a dashboard, so neighbouring charts read apart (like a designed report). */
export const ACCENTS = [C.blue, C.purple, C.teal, C.amber, C.pink, C.sky, C.green, C.orange, C.violet];

export function BiChart({ chart, data, currency, height = 240, type, compact, accent = C.blue }: ChartProps) {
  const t = type || chart.type;
  if (data?.error) return <div className="flex h-full min-h-[120px] items-center gap-2 rounded-lg bg-amber-50 px-3 text-[13px] text-amber-800"><AlertTriangle className="h-4 w-4 shrink-0" />{data.error}</div>;
  if (!data?.rows?.length) return <Empty>No rows for these filters.</Empty>;
  const cols = data.columns || [];
  const dims = cols.filter((c) => c.role === "dimension");
  const meas = cols.filter((c) => c.role === "measure" && !c.derived);
  const fmt = (c?: Col) => (v: number) => fmtValue(v, c?.format, currency);
  const grain = data.grain || data.meta?.grain;
  const xLabel = (c?: Col) => (v: any) => (c?.format === "date" ? periodLabel(v, grain) : String(v));

  if (t === "kpi") {
    const m = meas[0];
    return <div className="grid h-full min-h-[100px] place-items-center"><div className="text-center"><div className="text-[34px] font-bold tracking-tight text-ink-900">{fmtValue(data.rows[0]?.[m?.name], m?.format, currency)}</div><div className="text-[13px] text-ink-500">{m?.name}</div></div></div>;
  }
  if (t === "table") return <BiTable data={data} currency={currency} max={compact ? 8 : 200} />;
  if (chart.kind === "forecast" || t === "forecast") return <ForecastChart data={data} currency={currency} height={height} />;
  if (chart.kind === "anomalies" || t === "anomalies") return <AnomalyChart data={data} currency={currency} height={height} />;
  if (chart.kind === "histogram" || t === "histogram") {
    return (
      <Box h={height}><BarChart data={data.rows} margin={{ top: 6, right: 6, bottom: 0, left: -6 }} barCategoryGap={1}>
        {grid}<XAxis dataKey="bin" {...axis} interval="preserveStartEnd" minTickGap={20} /><YAxis {...axis} width={44} />
        <Tooltip {...tip} cursor={{ fill: "#f0f1f7" }} /><Bar dataKey="count" name="Rows" fill={accent} fillOpacity={0.85} radius={[3, 3, 0, 0]} isAnimationActive={false} />
      </BarChart></Box>
    );
  }
  if (chart.kind === "scatter" || t === "scatter") {
    const [x, y] = [chart.x, chart.y];
    const xc = cols.find((c) => c.name === x || c.source === x) || cols[0];
    const yc = cols.find((c) => c.name === y || c.source === y) || cols[1];
    return (
      <Box h={height}><ScatterChart margin={{ top: 6, right: 10, bottom: 14, left: -4 }}>
        <CartesianGrid stroke="#eef2f7" />
        <XAxis dataKey={xc?.name} type="number" {...axis} tickFormatter={fmt(xc)} name={xc?.label || xc?.name}
          label={{ value: xc?.label || xc?.name, position: "insideBottom", offset: -8, fontSize: 12, fill: "#334155" }} />
        <YAxis dataKey={yc?.name} type="number" {...axis} width={58} tickFormatter={fmt(yc)} name={yc?.label || yc?.name}
          label={{ value: yc?.label || yc?.name, angle: -90, position: "insideLeft", offset: 14, fontSize: 12, fill: "#334155", style: { textAnchor: "middle" } }} />
        <Tooltip {...tip} cursor={{ strokeDasharray: "3 3" }} formatter={(v: any, n: any) => [typeof v === "number" ? fmtValue(v, n === (xc?.label || xc?.name) ? xc?.format : yc?.format, currency) : v, n]} />
        <Scatter data={data.rows} fill={accent} fillOpacity={0.45} isAnimationActive={false} />
      </ScatterChart></Box>
    );
  }
  if (chart.kind === "correlation" || t === "heatmap") return <Heatmap data={data} currency={currency} />;
  if (chart.kind === "waterfall" || t === "waterfall") return <WaterfallChart data={data} currency={currency} height={height} />;
  if (chart.kind === "box" || t === "box") return <BoxPlot data={data} currency={currency} height={height} />;
  if (chart.kind === "bubble" || t === "bubble") return <BubbleChart data={data} currency={currency} height={height} />;
  if (t === "gauge") return <GaugeChart data={data} target={chart.target} currency={currency} height={height} />;
  if (t === "funnel") return <FunnelChart data={data} currency={currency} compact={compact} />;
  if (t === "combo") return <ComboChart data={data} currency={currency} height={height} />;
  if (t === "treemap") return <TreemapChart data={data} currency={currency} height={height} />;
  if (t === "map" && (data.shapes || (data.points && Object.keys(data.points).length))) return <MapChart data={data} currency={currency} height={height} compact={compact} />;

  const d0 = dims[0], m0 = meas[0];
  if (!m0) return <BiTable data={data} currency={currency} />;
  // two dimensions: one series per value of the second
  const pivot = dims.length > 1 ? pivotRows(data.rows, d0.name, dims[1].name, m0.name) : null;

  if (t === "donut") {
    const total = data.rows.reduce((a, r) => a + (Number(r[m0.name]) || 0), 0);
    const items = data.rows.map((r, i) => ({ name: String(r[d0.name]), value: Number(r[m0.name]) || 0, color: PALETTE[i % PALETTE.length] }));
    const size = compact ? 128 : 160;
    return (
      <div className="flex flex-wrap items-center justify-center gap-5" style={compact ? undefined : { minHeight: height }}>
        <Donut data={items} size={size} thickness={compact ? 18 : 22} center={<div><div className="text-[11.5px] text-ink-500">Total</div><div className="text-[15px] font-bold text-ink-900">{fmtValue(total, m0.format, currency)}</div></div>} />
        <ul className="min-w-[150px] flex-1 space-y-1.5 text-[13px]">
          {items.map((it) => (
            <li key={it.name} className="flex items-center gap-2">
              <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: it.color }} />
              <span className="min-w-0 flex-1 truncate text-ink-700" title={it.name}>{it.name}</span>
              <span className="shrink-0 font-medium text-ink-900">{total ? `${((it.value / total) * 100).toFixed(1)}%` : "–"}</span>
              {!compact && <span className="w-16 shrink-0 text-right text-ink-500">{fmtValue(it.value, m0.format, currency)}</span>}
            </li>
          ))}
        </ul>
      </div>
    );
  }
  if (t === "hbar" || t === "geo" || t === "map") {
    const vals = data.rows.map((r) => Number(r[m0.name]) || 0);
    const max = Math.max(...vals, 1);
    const total = vals.reduce((a, b) => a + b, 0);
    const showShare = total > 0 && vals.every((v) => v >= 0) && /sum|count|total|revenue|records/i.test(`${m0.source || ""} ${m0.name}`);
    return (
      <ul className="space-y-2 text-[13px]">
        {data.rows.slice(0, compact ? 8 : 30).map((r, i) => {
          const v = vals[i];
          const other = String(r[d0.name]) === "Other";
          return (
            <li key={i} className="grid grid-cols-[minmax(70px,34%)_1fr_auto] items-center gap-2.5">
              <span className="flex min-w-0 items-center gap-1.5 truncate text-ink-700" title={String(r[d0.name])}>
                {t !== "hbar" ? <MapPin className="h-3.5 w-3.5 shrink-0 text-ink-400" /> : <span className="w-4 shrink-0 text-right text-[11px] font-semibold tabular-nums text-ink-400">{other ? "" : i + 1}</span>}
                <span className="truncate">{String(r[d0.name] ?? "–")}</span>
              </span>
              <span className="relative h-[18px] overflow-hidden rounded-md bg-slate-50">
                <span className="absolute inset-y-0 left-0 rounded-md" style={{ width: `${Math.max(2, (v / max) * 100)}%`, background: t !== "hbar" ? PALETTE[i % PALETTE.length] : other ? "#cbd5e1" : `linear-gradient(90deg, ${accent}cc, ${accent})` }} />
              </span>
              <span className="flex w-[88px] items-baseline justify-end gap-1.5 text-right">
                <span className="font-semibold tabular-nums text-ink-900">{fmtValue(v, m0.format, currency)}</span>
                {showShare && <span className="text-[11px] tabular-nums text-ink-400">{((v / total) * 100).toFixed(0)}%</span>}
              </span>
            </li>
          );
        })}
      </ul>
    );
  }
  if (t === "line" || t === "area") {
    const partial = new Set(data.partial || []);
    const isPart = (r: any) => partial.has(String(r[d0.name]).slice(0, 10));
    // A single series draws partly covered periods as a dashed edge, so a half-week never reads as a real drop.
    const split = !pivot && partial.size > 0 && data.rows.some((r) => !isPart(r));
    const rows = pivot ? pivot.rows : split
      ? data.rows.map((r, i, a) => {
          const p = isPart(r), near = p || isPart(a[i - 1] || {}) || isPart(a[i + 1] || {});
          return { ...r, __full: p ? null : r[m0.name], __part: near ? r[m0.name] : null, __only: p ? r[m0.name] : null };
        })
      : data.rows;
    const series = pivot ? pivot.keys.map((k, i) => ({ key: k, color: PALETTE[i % PALETTE.length] })) : [{ key: split ? "__full" : m0.name, color: accent }];
    const Chart: any = split ? ComposedChart : t === "area" || series.length === 1 ? AreaChart : LineChart;
    return (
      <div>
        <Box h={height}>
          <Chart data={rows} margin={{ top: 6, right: 8, bottom: 0, left: -2 }}>
            <defs>{series.map((s, i) => <linearGradient key={i} id={`bi-g-${i}`} x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor={s.color} stopOpacity={0.25} /><stop offset="100%" stopColor={s.color} stopOpacity={0} /></linearGradient>)}</defs>
            {grid}
            <XAxis dataKey={d0.name} {...axis} tickFormatter={xLabel(d0)} interval="preserveStartEnd" minTickGap={18} />
            <YAxis {...axis} width={52} tickFormatter={fmt(m0)} />
            <Tooltip {...tip} labelFormatter={(v: any) => (d0.format === "date" ? periodLabel(v, grain, true) + (partial.has(String(v).slice(0, 10)) ? " (partial)" : "") : v)}
              formatter={(v: any, n: any) => [typeof v === "number" ? fmtValue(v, m0.format, currency) : v, n === "__full" || n === "__part" ? m0.label || m0.name : n]} />
            {series.map((s, i) => Chart !== LineChart
              ? <Area key={s.key} type="monotone" dataKey={s.key} stroke={s.color} strokeWidth={2} fill={`url(#bi-g-${i})`} isAnimationActive={false} connectNulls dot={rows.length <= 40 ? { r: 2.5, fill: s.color, strokeWidth: 0 } : false} />
              : <Line key={s.key} type="monotone" dataKey={s.key} stroke={s.color} strokeWidth={2} isAnimationActive={false} connectNulls dot={false} />)}
            {split && <Line type="monotone" dataKey="__part" name={m0.name} stroke={C.blue} strokeWidth={2} strokeDasharray="4 4" strokeOpacity={0.6} isAnimationActive={false} connectNulls={false} dot={{ r: 2.5, fill: "#fff", stroke: C.blue, strokeWidth: 1.5 }} legendType="none" tooltipType="none" />}
            {split && <Line dataKey="__only" name="__part" stroke="none" dot={false} activeDot={false} isAnimationActive={false} legendType="none" />}
          </Chart>
        </Box>
        {pivot && <SeriesLegend keys={pivot.keys} />}
        {partial.size > 0 && !compact && <div className="mt-1 text-[11.5px] text-ink-500">{partial.size === 1 ? "One" : "The first and last"} {grain || "period"}{partial.size === 1 ? " is" : "s are"} only partly covered by the data.</div>}
      </div>
    );
  }
  // bar / stacked bar / grouped bar (vertical)
  const grouped = t === "grouped_bar";
  const rows = pivot ? pivot.rows : data.rows;
  const keys = pivot ? pivot.keys : [m0.name];
  const growth = cols.find((c) => c.derived && /growth/i.test(c.name));
  return (
    <div>
      <Box h={height}>
        <BarChart data={rows} margin={{ top: 18, right: 6, bottom: 0, left: -4 }} maxBarSize={grouped ? 22 : 48} barGap={grouped ? 1 : 4}>
          {grid}
          <XAxis dataKey={d0.name} {...axis} tickFormatter={xLabel(d0)} interval="preserveStartEnd" minTickGap={10} />
          <YAxis {...axis} width={52} tickFormatter={fmt(m0)} />
          <Tooltip {...tip} cursor={{ fill: "#f0f1f7" }} labelFormatter={(v: any) => (d0.format === "date" ? periodLabel(v, grain, true) : v)}
            formatter={(v: any, n: any, p: any) => [typeof v === "number" ? fmtValue(v, m0.format, currency) + (growth && p?.payload?.[growth.name] != null ? ` (${(p.payload[growth.name] * 100).toFixed(1)}%)` : "") : v, n]} />
          {keys.map((k, i) => (
            <Bar key={k} dataKey={k} stackId={pivot && !grouped ? "s" : undefined} fill={pivot ? PALETTE[i % PALETTE.length] : accent} isAnimationActive={false}
              radius={pivot && !grouped ? (i === keys.length - 1 ? [4, 4, 0, 0] : [0, 0, 0, 0]) : [4, 4, 0, 0]}>
              {!pivot && t === "bar" && data.rows.length <= 12 && data.rows.map((r, j) => <Cell key={j} fill={String(r[d0.name]) === "Other" ? "#cbd5e1" : accent} />)}
              {!pivot && data.rows.length <= 12 && <LabelList dataKey={k} position="top" formatter={(v: any) => fmtValue(Number(v), m0.format, currency)} style={{ fontSize: 11, fontWeight: 600, fill: "#334155" }} />}
            </Bar>
          ))}
        </BarChart>
      </Box>
      {pivot && <SeriesLegend keys={pivot.keys} />}
    </div>
  );
}

function Box({ h, children }: { h: number; children: ReactNode }) {
  return <div style={{ height: h }}><ResponsiveContainer>{children as any}</ResponsiveContainer></div>;
}

function SeriesLegend({ keys }: { keys: string[] }) {
  return (
    <div className="mt-2 flex flex-wrap gap-x-3 gap-y-1 text-[12px] text-ink-700">
      {keys.map((k, i) => <span key={k} className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full" style={{ background: PALETTE[i % PALETTE.length] }} />{k}</span>)}
    </div>
  );
}

function pivotRows(rows: Record<string, any>[], x: string, s: string, m: string) {
  const keys: string[] = [];
  const byX = new Map<string, Record<string, any>>();
  for (const r of rows) {
    const sk = String(r[s] ?? "(missing)");
    if (!keys.includes(sk)) keys.push(sk);
    const xk = String(r[x]);
    if (!byX.has(xk)) byX.set(xk, { [x]: r[x] });
    byX.get(xk)![sk] = r[m];
  }
  return { rows: [...byX.values()], keys: keys.slice(0, 12) };
}

function ForecastChart({ data, currency, height }: { data: TileData; currency?: string | null; height: number }) {
  const grain = data.meta?.grain;
  const f = data.columns.find((c) => c.name === "actual")?.format;
  const rows = data.rows.map((r, i, all) => {
    const nextIsForecast = r.actual != null && all[i + 1]?.actual == null;
    return { ...r, band: r.lower != null ? [r.lower, r.upper] : null, forecast: r.forecast ?? (nextIsForecast ? r.actual : null) };
  });
  const firstF = data.rows.find((r) => r.actual == null)?.period;
  return (
    <div>
      <Box h={height}>
        <ComposedChart data={rows} margin={{ top: 6, right: 8, bottom: 0, left: -2 }}>
          {grid}
          <XAxis dataKey="period" {...axis} tickFormatter={(v) => periodLabel(v, grain)} interval="preserveStartEnd" minTickGap={18} />
          <YAxis {...axis} width={52} tickFormatter={(v) => fmtValue(v, f, currency)} />
          <Tooltip {...tip} labelFormatter={(v: any) => periodLabel(v, grain, true)}
            formatter={(v: any, n: any) => [Array.isArray(v) ? `${fmtValue(v[0], f, currency)} – ${fmtValue(v[1], f, currency)}` : fmtValue(v, f, currency), n]} />
          {firstF && <ReferenceLine x={firstF} stroke="#cbd5e1" strokeDasharray="3 3" />}
          <Area dataKey="band" name="95% range" stroke="none" fill={C.purple} fillOpacity={0.12} isAnimationActive={false} />
          <Line dataKey="actual" name="Actual" stroke={C.blue} strokeWidth={2} dot={false} isAnimationActive={false} />
          <Line dataKey="forecast" name="Forecast" stroke={C.purple} strokeWidth={2} strokeDasharray="5 4" dot={{ r: 2.5 }} isAnimationActive={false} />
        </ComposedChart>
      </Box>
      <div className="mt-1 flex flex-wrap gap-x-3 text-[11.5px] text-ink-500">
        <span>{data.meta?.method}</span>
        {data.meta?.backtest_mape != null && <span>Backtest error {Math.round(data.meta.backtest_mape * 100)}% (last {data.meta.backtest_points} periods)</span>}
      </div>
    </div>
  );
}

function AnomalyChart({ data, currency, height }: { data: TileData; currency?: string | null; height: number }) {
  const f = data.columns.find((c) => c.name === "value")?.format;
  const rows = data.rows.map((r) => ({ ...r, hit: r.anomaly ? r.value : null }));
  return (
    <div>
      <Box h={height}>
        <ComposedChart data={rows} margin={{ top: 6, right: 8, bottom: 0, left: -2 }}>
          {grid}
          <XAxis dataKey="period" {...axis} tickFormatter={(v) => periodLabel(v, "day")} interval="preserveStartEnd" minTickGap={24} />
          <YAxis {...axis} width={52} tickFormatter={(v) => fmtValue(v, f, currency)} />
          <Tooltip {...tip} labelFormatter={(v: any) => periodLabel(v, "day", true)} formatter={(v: any, n: any) => [fmtValue(v, f, currency), n]} />
          <Line dataKey="expected" name="Typical" stroke="#94a3b8" strokeDasharray="4 4" strokeWidth={1.5} dot={false} isAnimationActive={false} />
          <Line dataKey="value" name="Actual" stroke={C.blue} strokeWidth={1.6} dot={false} isAnimationActive={false} />
          <Scatter dataKey="hit" name="Unusual" fill={C.red} isAnimationActive={false} />
        </ComposedChart>
      </Box>
      <div className="mt-1 text-[11.5px] text-ink-500">{data.meta?.anomalies ?? 0} unusual · {data.meta?.method}</div>
    </div>
  );
}

function Heatmap({ data, currency }: { data: TileData; currency?: string | null }) {
  const xs = [...new Set(data.rows.map((r) => String(r.x)))];
  const ys = [...new Set(data.rows.map((r) => String(r.y)))];
  const val = new Map(data.rows.map((r) => [`${r.x}|${r.y}`, r.r]));
  const fmtc = data.columns.find((c) => c.name === "r")?.format;
  const absMax = Math.max(...data.rows.map((r) => Math.abs(Number(r.r) || 0)), 1e-9);
  const isCorr = !fmtc;
  const color = (v: number | null) => {
    if (v == null) return "#f8fafc";
    const a = Math.min(1, Math.abs(v) / (isCorr ? 1 : absMax));
    return v >= 0 ? `rgba(37,99,235,${0.08 + a * 0.75})` : `rgba(239,68,68,${0.08 + a * 0.75})`;
  };
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-separate border-spacing-[3px] text-[12px]">
        <thead><tr><th />{xs.map((x) => <th key={x} className="max-w-[90px] truncate px-1 pb-1 text-center font-medium text-ink-700" title={x}>{x}</th>)}</tr></thead>
        <tbody>
          {ys.map((y) => (
            <tr key={y}>
              <th className="max-w-[120px] truncate pr-2 text-right font-medium text-ink-700" title={y}>{y}</th>
              {xs.map((x) => {
                const v = val.get(`${x}|${y}`);
                const strong = v != null && Math.abs(v) / (isCorr ? 1 : absMax) > 0.55;
                return <td key={x} className="h-9 min-w-[54px] rounded-md text-center font-medium" style={{ background: color(v ?? null), color: strong ? "white" : "#0f172a" }}>
                  {v == null ? "–" : isCorr ? Number(v).toFixed(2) : fmtValue(v, fmtc, currency)}</td>;
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function BiTable({ data, currency, max = 200 }: { data: TileData; currency?: string | null; max?: number }) {
  const cols: Col[] = data.columns?.length ? data.columns : Object.keys(data.rows[0] || {}).map((n) => ({ name: n, role: "dimension" as const }));
  const grain = data.grain || data.meta?.grain;
  return (
    <div className="max-h-[420px] overflow-auto rounded-lg border border-line">
      <table className="w-full min-w-max text-[13px]">
        <thead className="sticky top-0 bg-slate-50"><tr>{cols.map((c) => <th key={c.name} className={cx("px-3 py-2 text-left font-semibold text-ink-700", c.role === "measure" && "text-right")}>{c.label || c.name}</th>)}</tr></thead>
        <tbody>
          {data.rows.slice(0, max).map((r, i) => (
            <tr key={i} className="border-t border-line/70">
              {cols.map((c) => <td key={c.name} className={cx("px-3 py-1.5 text-ink-900", c.role === "measure" && "text-right tabular-nums")}>
                {c.role === "measure" ? fmtValue(r[c.name], c.format, currency) : c.format === "date" ? periodLabel(r[c.name], grain, true) : String(r[c.name] ?? "–")}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
      {data.rows.length > max && <div className="border-t border-line px-3 py-1.5 text-[12px] text-ink-500">Showing {max} of {data.rows.length.toLocaleString()} rows</div>}
    </div>
  );
}

// ── KPI cards ────────────────────────────────────────────────────────────────
const KPI_TONE = ["bg-blue-50 text-blue-600", "bg-violet-50 text-violet-600", "bg-sky-50 text-sky-600", "bg-green-50 text-green-600", "bg-amber-50 text-amber-600"];
const KPI_STROKE = [C.blue, C.purple, C.sky, C.green, C.amber];

function kpiIcon(k: KpiCard) {
  if (k.format === "percent") return Percent;
  if (/^avg|average|per /i.test(k.label)) return Activity;
  if (k.format === "currency" || /revenue|sales|profit|cost|amount|spend/i.test(k.label)) return Wallet;
  if (/customer|user|employee|people|member/i.test(k.label)) return Users;
  if (k.format === "integer" || /records|orders|count/i.test(k.label)) return Hash;
  return BarChart3;
}

export function KpiCards({ cards, compare, loading }: { cards: KpiCard[]; compare?: string | null; loading?: boolean }) {
  return (
    <div className={cx("mb-4 grid grid-cols-1 gap-3 sm:grid-cols-2", cards.length >= 5 ? "lg:grid-cols-3 xl:grid-cols-5" : cards.length === 4 ? "xl:grid-cols-4" : cards.length === 3 ? "xl:grid-cols-3" : "")}
      aria-busy={loading || undefined}>
      {cards.map((k, i) => (
        <div key={k.id} className={cx("min-w-0 rounded-xl border border-line bg-white px-4 py-3.5 shadow-card transition-opacity", loading && "opacity-60")}>
          <div className="flex items-start justify-between gap-2">
            <div className="min-w-0">
              <div className="text-[13px] font-medium leading-snug text-ink-700" title={k.label}>{k.label}</div>
              <div className="mt-0.5 text-[26px] font-bold leading-tight tracking-tight text-ink-900">{k.display}</div>
            </div>
            {(() => { const I = kpiIcon(k); return <span className={cx("grid h-9 w-9 shrink-0 place-items-center rounded-lg", KPI_TONE[i % KPI_TONE.length])}><I className="h-[18px] w-[18px]" /></span>; })()}
          </div>
          <div className="mt-1 flex items-end justify-between gap-2">
            <div className="min-w-0 text-[12px] text-ink-500">
              {k.change != null ? (
                <span className={cx("mr-1 inline-flex items-center gap-0.5 font-semibold", k.good === false ? "text-red-600" : k.good ? "text-green-600" : "text-ink-700")}>
                  {k.change >= 0 ? <ArrowUp className="h-3 w-3" /> : <ArrowDown className="h-3 w-3" />}{Math.abs(k.change * 100).toFixed(1)}%
                </span>
              ) : !compare && <span>No earlier period</span>}
              {compare && <>{" "}<span className="whitespace-nowrap">{compare}</span></>}
            </div>
            <Spark values={k.spark} color={KPI_STROKE[i % KPI_STROKE.length]} />
          </div>
        </div>
      ))}
    </div>
  );
}

export function Spark({ values, color = C.blue, width = 96, height = 30 }: { values?: number[] | null; color?: string; width?: number; height?: number }) {
  if (!values || values.length < 2) return null;
  const data = values.map((v, i) => ({ i, v }));
  return (
    <div style={{ width, height }} aria-hidden>
      <ResponsiveContainer>
        <AreaChart data={data} margin={{ top: 2, right: 0, bottom: 0, left: 0 }}>
          <defs><linearGradient id={`sp-${color.slice(1)}`} x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor={color} stopOpacity={0.28} /><stop offset="100%" stopColor={color} stopOpacity={0} /></linearGradient></defs>
          <Area type="monotone" dataKey="v" stroke={color} strokeWidth={1.6} fill={`url(#sp-${color.slice(1)})`} dot={false} isAnimationActive={false} />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}

// ── insights ─────────────────────────────────────────────────────────────────
export function InsightList({ insights, onAsk, max = 6 }: { insights: Insight[]; onAsk?: (q: string) => void; max?: number }) {
  if (!insights.length) return <Empty>No notable patterns for these filters.</Empty>;
  const icon = (t: Insight["tone"]) => t === "positive" ? <TrendingUp className="h-4 w-4" /> : t === "negative" ? <TrendingDown className="h-4 w-4" />
    : t === "warning" ? <AlertTriangle className="h-4 w-4" /> : <Lightbulb className="h-4 w-4" />;
  const tone = { positive: "bg-green-50 text-green-600", negative: "bg-red-50 text-red-600", warning: "bg-amber-50 text-amber-600", neutral: "bg-blue-50 text-blue-600" };
  return (
    <ul className="space-y-3">
      {insights.slice(0, max).map((x, i) => (
        <li key={i} className="flex gap-2.5">
          <span className={cx("mt-0.5 grid h-7 w-7 shrink-0 place-items-center rounded-lg", tone[x.tone] || tone.neutral)}>{icon(x.tone)}</span>
          <div className="min-w-0">
            <div className="text-[13.5px] font-semibold leading-snug text-ink-900">{x.headline}</div>
            <div className="text-[12.5px] leading-snug text-ink-500">{x.detail}</div>
            {x.ask && onAsk && <button onClick={() => onAsk(x.ask!)} className="press mt-0.5 text-[12.5px] font-semibold text-brand-600 hover:underline">Explore: {x.ask}</button>}
          </div>
        </li>
      ))}
    </ul>
  );
}

// ── filters ──────────────────────────────────────────────────────────────────
/** The dimensions worth a filter: region, category, channel, segment first; few enough values to pick from. */
export function filterFields(fields: Field[], n = 4): Field[] {
  const pref = ["region", "category", "channel", "segment", "product", "city"];
  const ok = fields.filter((f) => (f.role === "dimension" || f.role === "geo") && f.members?.length && f.distinct <= 50);
  return ok.sort((a, b) => {
    const ra = pref.indexOf(a.business || ""), rb = pref.indexOf(b.business || "");
    return (ra < 0 ? 99 : ra) - (rb < 0 ? 99 : rb) || a.distinct - b.distinct;
  }).slice(0, n);
}

export function FilterBar({ fields, filters, onChange, right }: { fields: Field[]; filters: Filters; onChange: (f: Filters) => void; right?: ReactNode }) {
  const period = (filters.time_range as any)?.period || "all";
  const hasTime = fields.some((f) => f.role === "time");
  const cur = (col: string) => (filters.filters || []).find((x) => x.column === col)?.value ?? "";
  const sel = "h-9 cursor-pointer rounded-lg border border-line bg-white px-2.5 text-[13px] font-medium text-ink-900 shadow-sm outline-none focus:border-brand-500";
  return (
    <div className="mb-4 flex flex-wrap items-center gap-2">
      {hasTime && (
        <label className="flex items-center gap-1.5 text-[13px] text-ink-700"><span className="sr-only">Date range</span>
          <select aria-label="Date range" className={sel} value={period}
            onChange={(e) => onChange({ ...filters, time_range: { period: e.target.value } })}>
            {PERIODS.map((p) => <option key={p.value} value={p.value}>{p.label}</option>)}
          </select>
        </label>
      )}
      {filterFields(fields).map((f) => (
        <select key={f.name} aria-label={f.label} className={sel} value={String(cur(f.name))}
          onChange={(e) => onChange(mergeFilters(filters, f.name, e.target.value || null))}>
          <option value="">{f.label}: All</option>
          {f.members!.map((m) => <option key={String(m)} value={String(m)}>{String(m)}</option>)}
        </select>
      ))}
      {(filters.filters || []).length > 0 && <button onClick={() => onChange({ ...filters, filters: [] })} className="press text-[13px] font-semibold text-brand-600 hover:underline">Clear filters</button>}
      {right && <div className="ml-auto flex flex-wrap items-center gap-2">{right}</div>}
    </div>
  );
}

// ── Ask MLPilot AI ───────────────────────────────────────────────────────────
export const SUGGESTIONS = ["Show revenue by region", "Top products by revenue", "Monthly revenue trend", "Compare North vs South",
  "Customer segments", "Forecast next 3 months revenue"];

export function AskBox({ datasetId, filters, currency, suggestions = SUGGESTIONS, onAnswer, fixedDashboard, inputRef, compact }: {
  datasetId: string; filters?: Filters; currency?: string | null; suggestions?: string[]; onAnswer?: (a: Answer) => void;
  fixedDashboard?: { id: string; name: string }; inputRef?: React.RefObject<HTMLInputElement>; compact?: boolean;
}) {
  const { workspace } = useWorkspace();
  const [q, setQ] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [ans, setAns] = useState<Answer | null>(null);
  const [type, setType] = useState<string | null>(null);
  const [showSql, setShowSql] = useState(false);
  const run = async (question: string) => {
    if (!question.trim() || !datasetId) return;
    setQ(question); setBusy(true); setErr(null);
    try {
      const a = await askApi(workspace, datasetId, question.trim(), filters);
      setAns(a); setType(null); setShowSql(false); onAnswer?.(a);
    } catch (e: any) { setErr(e.message || String(e)); }
    setBusy(false);
  };
  // asked from elsewhere (an insight's "Explore" link)
  useEffect(() => {
    const h = (e: Event) => run((e as CustomEvent<string>).detail);
    window.addEventListener("mlp:bi-ask", h);
    return () => window.removeEventListener("mlp:bi-ask", h);
  });
  return (
    <div>
      <form onSubmit={(e) => { e.preventDefault(); run(q); }} className="flex items-center gap-2 rounded-xl border border-line bg-white px-3 py-2 shadow-sm focus-within:border-brand-500">
        <Sparkles className="h-4 w-4 shrink-0 text-violet-500" />
        <input ref={inputRef} value={q} onChange={(e) => setQ(e.target.value)} maxLength={500} aria-label="Ask a question about this data"
          placeholder="Ask anything about your data, e.g. 'revenue by region last 90 days'" className="min-w-0 flex-1 bg-transparent text-[14px] outline-none" />
        <button type="submit" disabled={busy || !q.trim()} aria-label="Ask" className="press grid h-8 w-8 place-items-center rounded-lg bg-brand-600 text-white disabled:opacity-50">
          {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
        </button>
      </form>
      <div className="mt-2 flex flex-wrap gap-1.5">
        {suggestions.map((s) => (
          <button key={s} onClick={() => run(s)} disabled={busy}
            className="press rounded-full border border-line bg-white px-2.5 py-1 text-[12.5px] text-ink-700 hover:border-brand-300 hover:bg-brand-50 hover:text-brand-700 disabled:opacity-50">{s}</button>
        ))}
      </div>
      {err && <div role="alert" className="mt-3 rounded-lg bg-amber-50 px-3 py-2 text-[13px] text-amber-800">{err}</div>}
      {ans && (
        <div className="mt-3 rounded-xl border border-line bg-white p-3">
          <div className="mb-2 flex flex-wrap items-start justify-between gap-2">
            <div className="min-w-0">
              <div className="text-[14px] font-semibold text-ink-900">{ans.chart.title}</div>
              <p className="text-[13px] leading-snug text-ink-700">{ans.answer}</p>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              {ans.types.length > 1 && <TypePicker types={ans.types} value={type || ans.chart.type} onChange={setType} />}
              <AddToDashboard chart={{ ...ans.chart, type: type || ans.chart.type }} datasetId={datasetId} fixed={fixedDashboard} />
            </div>
          </div>
          <BiChart chart={ans.chart} data={ans.data} type={type || ans.chart.type} currency={currency} height={compact ? 200 : 240} />
          <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[12px] text-ink-500">
            <span className="inline-flex items-center gap-1">{ans.source.startsWith("llm") ? <><Sparkles className="h-3.5 w-3.5 text-violet-500" />Understood by Claude, checked by MLPilot</> : "Answered by MLPilot's rules"}</span>
            {ans.sql && <button onClick={() => setShowSql((s) => !s)} className="press inline-flex items-center gap-1 font-semibold text-brand-600"><Code2 className="h-3.5 w-3.5" />{showSql ? "Hide" : "Show"} query</button>}
            {ans.warnings.map((w, i) => <span key={i} className="text-amber-700">{w}</span>)}
          </div>
          {showSql && ans.sql && <pre className="mt-2 overflow-x-auto rounded-lg bg-slate-900 p-3 text-[12px] leading-relaxed text-slate-100">{ans.sql}</pre>}
        </div>
      )}
    </div>
  );
}

export function TypePicker({ types, value, onChange }: { types: string[]; value: string; onChange: (t: string) => void }) {
  return (
    <label className="inline-flex h-8 items-center gap-1 rounded-lg border border-line bg-white px-2 text-[12.5px] shadow-sm">
      <span className="sr-only">Chart type</span>
      <select aria-label="Chart type" value={value} onChange={(e) => onChange(e.target.value)} className="cursor-pointer bg-transparent font-medium text-ink-900 outline-none">
        {types.map((t) => <option key={t} value={t}>{TYPE_LABEL[t] || t}</option>)}
      </select>
    </label>
  );
}

/** "Add to Dashboard": a saved dashboard you can edit, or a new one. */
export function AddToDashboard({ chart, datasetId, fixed }: { chart: Chart; datasetId: string; fixed?: { id: string; name: string } }) {
  const { workspace } = useWorkspace();
  const qc = useQueryClient();
  const [open, setOpen] = useState(false);
  const [state, setState] = useState<"idle" | "busy" | "done">("idle");
  const [msg, setMsg] = useState<string | null>(null);
  const ref = useRef<HTMLDivElement>(null);
  const list = useHub<DashCard[]>(open && !fixed ? "/api/workspaces/{ws}/autobi/dashboards" : null);
  const mine = (list.data || []).filter((d) => d.can_edit && d.dataset?.id === datasetId);
  useEffect(() => {
    if (!open) return;
    const h = (e: MouseEvent) => { if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false); };
    const k = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    window.addEventListener("mousedown", h); window.addEventListener("keydown", k);
    return () => { window.removeEventListener("mousedown", h); window.removeEventListener("keydown", k); };
  }, [open]);
  useEffect(() => { setState("idle"); setMsg(null); }, [chart.title, chart.type]);
  const add = async (id: string, name: string) => {
    setOpen(false); setState("busy"); setMsg(null);
    try {
      const { id: _drop, ...c } = chart;
      await api("POST", `/api/autobi/dashboards/${id}/tiles`, { chart: c });
      setState("done"); setMsg(`Added to ${name}`);
      qc.invalidateQueries({ queryKey: ["hub"] });
    } catch (e: any) { setState("idle"); setMsg(e.message); }
  };
  const create = async () => {
    const name = window.prompt("Name of the new dashboard", chart.title);
    if (!name) return;
    setOpen(false); setState("busy");
    try {
      const { id: _drop, ...c } = chart;
      const d = await api<DashCard>("POST", `/api/workspaces/${encodeURIComponent(workspace)}/autobi/dashboards`,
        { dataset_id: datasetId, name, spec: { name, tiles: [{ ...c, w: c.w || 2 }], kpis: [] } });
      setState("done"); setMsg(`Created ${d.name}`);
      qc.invalidateQueries({ queryKey: ["hub"] });
    } catch (e: any) { setState("idle"); setMsg(e.message); }
  };
  return (
    <div ref={ref} className="relative">
      <button onClick={() => (fixed ? add(fixed.id, fixed.name) : setOpen((o) => !o))} disabled={state === "busy"} aria-haspopup={!fixed || undefined} aria-expanded={fixed ? undefined : open}
        className={cx("press inline-flex h-8 items-center gap-1.5 rounded-lg border px-2.5 text-[12.5px] font-semibold shadow-sm",
          state === "done" ? "border-green-200 bg-green-50 text-green-700" : "border-brand-600 bg-brand-600 text-white hover:bg-brand-700")}>
        {state === "busy" ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : state === "done" ? <Check className="h-3.5 w-3.5" /> : <Plus className="h-3.5 w-3.5" />}
        {state === "done" ? "Added" : "Add to Dashboard"}{!fixed && state !== "done" && <ChevronDown className="h-3.5 w-3.5" />}
      </button>
      {open && (
        <div role="menu" className="pop absolute right-0 z-30 mt-1 w-64 overflow-hidden rounded-lg border border-line bg-white py-1 text-left shadow-xl">
          {list.isLoading && <div className="px-3 py-2 text-[13px] text-ink-500">Loading…</div>}
          {mine.map((d) => <button key={d.id} role="menuitem" onClick={() => add(d.id, d.name)} className="block w-full truncate px-3 py-1.5 text-left text-[13px] hover:bg-slate-50">{d.name}</button>)}
          {!list.isLoading && !mine.length && <div className="px-3 py-1.5 text-[12.5px] text-ink-500">No dashboard of yours on this dataset yet.</div>}
          <button role="menuitem" onClick={create} className="flex w-full items-center gap-1.5 border-t border-line px-3 py-1.5 text-left text-[13px] font-semibold text-brand-600 hover:bg-slate-50"><Plus className="h-3.5 w-3.5" />New dashboard…</button>
        </div>
      )}
      {msg && <div role="status" className={cx("absolute right-0 top-full z-20 mt-1 whitespace-nowrap text-[12px]", state === "done" ? "text-green-700" : "text-red-600")}>
        {msg}{state === "done" && <Link to="/autobi/dashboards" className="ml-1 font-semibold underline">Open</Link>}</div>}
    </div>
  );
}

export function AiBadge({ on }: { on: boolean }) {
  return (
    <span title={on ? "Questions are understood by Claude and checked against the data model; only the schema is sent, never rows." : "Questions are answered by MLPilot's rule parser (set ANTHROPIC_API_KEY on the Hub to use Claude)."}
      className={cx("inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11.5px] font-semibold", on ? "bg-violet-50 text-violet-700" : "bg-slate-100 text-slate-600")}>
      <Sparkles className="h-3 w-3" />{on ? "Claude + rules" : "Rules"}
    </span>
  );
}

export function useOutsideClose(open: boolean, close: () => void) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const h = (e: MouseEvent) => { if (ref.current && !ref.current.contains(e.target as Node)) close(); };
    const k = (e: KeyboardEvent) => e.key === "Escape" && close();
    window.addEventListener("mousedown", h); window.addEventListener("keydown", k);
    return () => { window.removeEventListener("mousedown", h); window.removeEventListener("keydown", k); };
  }, [open, close]);
  return ref;
}

export const fieldIcon = (role: string) => ({ time: "📅", measure: "#", dimension: "Aa", geo: "⌖", identifier: "ID", target: "◎", text: "¶" } as Record<string, string>)[role] || "·";

export function useMemoFields(fields?: Field[]) {
  return useMemo(() => {
    const f = fields || [];
    return { time: f.filter((x) => x.role === "time"), dims: f.filter((x) => ["dimension", "geo", "target"].includes(x.role)),
      measures: f.filter((x) => x.role === "measure"), other: f.filter((x) => ["identifier", "text"].includes(x.role)) };
  }, [fields]);
}
