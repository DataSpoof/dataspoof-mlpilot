// AutoBI: types, value formatting (the same rules as mlpilot.autobi.semantic.format_value) and API hooks.
import { useEffect, useState } from "react";
import { api, useHub, wsPath, auth } from "./api";
import { useWorkspace } from "./workspace";

export type Col = { name: string; role: "dimension" | "measure"; format?: string; source?: string; label?: string; derived?: boolean };
export type TileData = { rows: Record<string, any>[]; columns: Col[]; sql?: string; error?: string; meta?: Record<string, any>;
  grain?: string | null; partial?: string[]; truncated?: boolean;
  points?: Record<string, [number, number]>; unplaced?: string[];
  shapes?: { name: string; attribution?: string; features: { value: string | null; name: string; rings: [number, number][][] }[] } };
export type Chart = { id?: string; type: string; title: string; kind?: string; w?: number; query?: any; reason?: string;
  [k: string]: any };
export type Tile = Chart & { data: TileData; types: string[] };
export type KpiCard = { id: string; label: string; value: number | null; display: string; format: string; change: number | null;
  previous?: number | null; good: boolean | null; spark: number[]; source?: string };
export type Insight = { kind: string; headline: string; detail: string; tone: "positive" | "negative" | "neutral" | "warning";
  score: number; evidence?: any; ask?: string };
export type Field = { name: string; label: string; role: string; business?: string | null; agg: string; format: string;
  distinct: number; null_pct: number; dtype: string; members?: (string | number)[] | null };
export type Filters = { filters?: { column: string; op: string; value: any }[]; time_range?: Record<string, any> | null };
export type View = { name: string; description?: string; filters: Filters; currency?: string | null; kpis: KpiCard[];
  spark_periods: string[]; tiles: Tile[]; alerts: any[]; insights?: Insight[]; notices?: string[]; error?: string;
  period: { label: string; start?: string; end?: string; compare_label?: string | null } };
export type Answer = { question: string; chart: Chart; data: TileData; answer: string; source: string; intent?: string;
  warnings: string[]; sql?: string; explanation?: string; types: string[] };
export type Person = { id?: string; name?: string; email?: string } | null;
export type DashCard = { id: string; name: string; description?: string; folder?: string | null; tags: string[]; owner: Person;
  mine: boolean; access: "workspace" | "private"; shared_with: Person[]; starred: boolean; version: number; created_at: string;
  updated_at: string; auto_refresh_minutes?: number | null; last_refreshed_at?: string | null;
  dataset: { id: string; name: string; version: number } | null; tiles: number; can_edit: boolean; stage?: "raw" | "cleaned" | "transformed" | null;
  preview: { kpis?: { label: string; display: string; change: number | null; good: boolean | null; spark: number[] }[];
    tiles?: { type: string; title: string; values: number[] }[]; period?: string } };

// ── formatting ────────────────────────────────────────────────────────────────
const SYM: Record<string, string> = { INR: "₹", USD: "$", EUR: "€", GBP: "£" };

/** A typed amount: "7 crore", "50L", "2.5M", "1,20,000", "95%" (a share), "$4k". null when it isn't a number. */
export function parseAmount(text: string): number | null {
  const t = text.trim().toLowerCase().replace(/[₹$€£,\s]/g, "");
  const m = t.match(/^(-?\d*\.?\d+)(%|k|thousand|l|lakh|lakhs|lac|cr|crore|crores|m|mn|million|b|bn|billion)?$/);
  if (!m) return null;
  const n = parseFloat(m[1]);
  const scale: Record<string, number> = { "%": 0.01, k: 1e3, thousand: 1e3, l: 1e5, lakh: 1e5, lakhs: 1e5, lac: 1e5, cr: 1e7, crore: 1e7, crores: 1e7,
    m: 1e6, mn: 1e6, million: 1e6, b: 1e9, bn: 1e9, billion: 1e9 };
  return Number.isFinite(n) ? n * (m[2] ? scale[m[2]] : 1) : null;
}

export function fmtValue(v: any, format?: string, currency?: string | null): string {
  if (v === null || v === undefined || (typeof v === "number" && !Number.isFinite(v))) return "–";
  if (typeof v !== "number") return String(v);
  const a = Math.abs(v);
  const sign = v < 0 ? "-" : "";
  if (format === "percent") return `${(v * 100).toFixed(1).replace(/\.0$/, "")}%`;
  if (format === "currency" && currency === "INR") {
    const s = SYM.INR;
    if (a >= 1e7) return `${sign}${s}${(a / 1e7).toFixed(a >= 1e9 ? 0 : 1)}Cr`;
    if (a >= 1e5) return `${sign}${s}${(a / 1e5).toFixed(1)}L`;
    if (a >= 1e3) return `${sign}${s}${(a / 1e3).toFixed(1)}K`;
    return `${sign}${s}${a.toFixed(a < 10 ? 2 : 0)}`;
  }
  const s = format === "currency" ? (SYM[currency || ""] ?? (currency ? `${currency} ` : "")) : "";
  if (a >= 1e12) return `${sign}${s}${(a / 1e12).toFixed(1)}T`;
  if (a >= 1e9) return `${sign}${s}${(a / 1e9).toFixed(1)}B`;
  if (a >= 1e6) return `${sign}${s}${(a / 1e6).toFixed(1)}M`;
  if (a >= 1e5 || (a >= 1e3 && format !== "integer")) return `${sign}${s}${(a / 1e3).toFixed(1)}K`;
  if (format === "integer") return `${sign}${s}${Math.round(a).toLocaleString("en-US")}`;
  return `${sign}${s}${a.toLocaleString("en-US", { maximumFractionDigits: a < 10 ? 2 : 1 })}`;
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
/** A period label for an axis: "Jan 25", "06 Jan", "Q2 26", "2026". */
export function periodLabel(v: any, grain?: string | null, long = false): string {
  const s = String(v ?? "");
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(s);
  if (!m) return s;
  const [y, mo, d] = [m[1], Number(m[2]), m[3]];
  const yy = long ? y : y.slice(2);
  if (grain === "year") return y;
  if (grain === "quarter") return `Q${Math.floor((mo - 1) / 3) + 1} ${yy}`;
  if (grain === "month") return `${MONTHS[mo - 1]} ${yy}`;
  return long ? `${d} ${MONTHS[mo - 1]} ${y}` : `${d} ${MONTHS[mo - 1]}`;
}

export const PERIODS = [
  { value: "30d", label: "Last 30 days" }, { value: "90d", label: "Last 90 days" }, { value: "6m", label: "Last 6 months" },
  { value: "12m", label: "Last 12 months" }, { value: "ytd", label: "Year to date" }, { value: "all", label: "All time" },
];

export const TYPE_LABEL: Record<string, string> = {
  line: "Line", area: "Area", bar: "Bar", hbar: "Horizontal bar", donut: "Donut", geo: "Map (regions)", table: "Table",
  kpi: "Number", stacked_bar: "Stacked bar", heatmap: "Heatmap", forecast: "Forecast", anomalies: "Anomalies",
  histogram: "Histogram", scatter: "Scatter", gauge: "Gauge", grouped_bar: "Grouped bar", combo: "Combo (bar + line)",
  treemap: "Treemap", funnel: "Funnel", map: "Map", waterfall: "Waterfall", box: "Box plot", bubble: "Bubble",
};

// ── selected dataset (remembered per workspace) ─────────────────────────────
export function useBiDataset() {
  const { workspace } = useWorkspace();
  const key = `mlp_bi_dataset:${workspace}`;
  const list = useHub<{ id: string; name: string; version: number; rows: number; columns: number; zone?: string }[]>("/api/workspaces/{ws}/autobi/datasets");
  const [id, setIdState] = useState<string>(() => { try { return localStorage.getItem(key) || ""; } catch { return ""; } });
  useEffect(() => {
    if (!list.data?.length) return;
    if (!list.data.some((d) => d.id === id)) {
      // prefer a dataset that looks like business data
      const pick = list.data.find((d) => /sales|order|revenue|transaction/i.test(d.name)) || list.data[0];
      setIdState(pick.id);
    }
  }, [list.data, id]);
  const setId = (v: string) => { setIdState(v); try { localStorage.setItem(key, v); } catch { /* ignore */ } };
  return { datasets: list.data || [], loading: list.isLoading, error: list.error, id, setId, dataset: list.data?.find((d) => d.id === id) };
}

export const biPath = (ws: string, rest: string) => wsPath(ws, `/autobi${rest}`);

/** Download an export (the token goes in the header, never the URL). */
export async function download(path: string, fallbackName: string) {
  const res = await fetch(path, { headers: { Authorization: `Bearer ${auth.token}` } });
  if (!res.ok) {
    let msg = res.statusText;
    try { msg = (await res.json()).detail || msg; } catch { /* not json */ }
    throw new Error(msg);
  }
  const cd = res.headers.get("content-disposition") || "";
  const name = /filename="([^"]+)"/.exec(cd)?.[1] || fallbackName;
  const url = URL.createObjectURL(await res.blob());
  const a = document.createElement("a");
  a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

export const ask = (ws: string, dataset_id: string, question: string, filters?: Filters) =>
  api<Answer>("POST", biPath(ws, "/ask"), { dataset_id, question, filters });

export function mergeFilters(f: Filters, column: string, value: string | null): Filters {
  const rest = (f.filters || []).filter((x) => x.column !== column);
  return { ...f, filters: value ? [...rest, { column, op: "eq", value }] : rest };
}
