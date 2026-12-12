// Number, size, time and label formatting shared by every screen.

export const isNum = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

export function num(v: number | null | undefined, digits = 0): string {
  if (!isNum(v)) return "–";
  return v.toLocaleString("en-US", { maximumFractionDigits: digits, minimumFractionDigits: digits });
}

export function compact(v: number | null | undefined, digits = 1): string {
  if (!isNum(v)) return "–";
  const a = Math.abs(v);
  if (a >= 1e12) return `${(v / 1e12).toFixed(digits)}T`;
  if (a >= 1e9) return `${(v / 1e9).toFixed(digits)}B`;
  if (a >= 1e6) return `${(v / 1e6).toFixed(digits)}M`;
  if (a >= 1e3) return `${(v / 1e3).toFixed(digits)}K`;
  return `${Math.round(v)}`;
}

export function bytes(v: number | null | undefined, digits = 1): string {
  if (!isNum(v)) return "–";
  const units = ["B", "KB", "MB", "GB", "TB", "PB"];
  let i = 0;
  let x = v;
  while (Math.abs(x) >= 1000 && i < units.length - 1) { x /= 1000; i++; }
  return `${i === 0 ? Math.round(x) : x.toFixed(digits)} ${units[i]}`;
}

export function gb(v: number | null | undefined): string {
  if (!isNum(v)) return "–";
  return v >= 1000 ? `${(v / 1000).toFixed(1)} TB` : `${num(v, v < 10 ? 1 : 0)} GB`;
}

export const usd = (v: number | null | undefined, digits = 0) =>
  isNum(v) ? `$${v.toLocaleString("en-US", { maximumFractionDigits: digits, minimumFractionDigits: digits })}` : "–";

export const pct = (v: number | null | undefined, digits = 1) => (isNum(v) ? `${v.toFixed(digits)}%` : "–");

export const metric = (v: number | null | undefined, digits = 3) => (isNum(v) ? v.toFixed(digits) : "–");

export function duration(seconds: number | null | undefined): string {
  if (!isNum(seconds)) return "–";
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${String(s % 60).padStart(2, "0")}s`;
  const h = Math.floor(m / 60);
  if (h < 48) return `${h}h ${String(m % 60).padStart(2, "0")}m`;
  return `${Math.floor(h / 24)}d ${h % 24}h`;
}

export function minutes(m: number | null | undefined): string {
  if (!isNum(m)) return "–";
  if (m < 60) return `${Math.round(m)} min`;
  return `${Math.floor(m / 60)}h ${Math.round(m % 60)}m`;
}

export function ago(iso: string | null | undefined): string {
  if (!iso) return "–";
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} hr ago`;
  return `${Math.floor(s / 86400)}d ago`;
}

export function dateTime(iso: string | null | undefined): string {
  if (!iso) return "–";
  const d = new Date(iso);
  return d.toLocaleString("en-US", { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" });
}

export function date(iso: string | null | undefined): string {
  if (!iso) return "–";
  return new Date(iso).toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" });
}

export const dayLabel = (key: string) => {
  const d = new Date(`${key}T00:00:00Z`);
  return d.toLocaleDateString("en-US", { month: "short", day: "numeric", timeZone: "UTC" });
};

export const hourLabel = (key: string) => {
  const h = Number(key.slice(11, 13));
  return `${h % 12 === 0 ? 12 : h % 12} ${h < 12 ? "AM" : "PM"}`;
};

export const title = (s: string | null | undefined) =>
  (s || "").replace(/[_-]+/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());

export const ALGO: Record<string, string> = {
  xgboost: "XGBoost", lightgbm: "LightGBM", random_forest: "Random Forest", extra_trees: "Extra Trees",
  hist_gradient_boosting: "HistGradientBoosting", logistic_regression: "Logistic Regression", knn: "k-NN", mlp: "MLP",
  catboost: "CatBoost", ensemble: "Ensemble", baseline: "Baseline",
};
export const algo = (a: string | null | undefined) => (a ? ALGO[a] || title(a) : "–");
