import { type ReactNode, type ComponentType, useLayoutEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { AlertTriangle, ArrowDown, ArrowUp, ChevronRight, Inbox, Loader2 } from "lucide-react";
import { Cell, Pie, PieChart, ResponsiveContainer, Area, AreaChart } from "recharts";
import { isNum } from "../lib/format";

export const C = {
  blue: "#4f6ef7", sky: "#38bdf8", purple: "#8b5cf6", violet: "#a855f7", green: "#22c55e", amber: "#f59e0b",
  orange: "#f97316", red: "#ef4444", pink: "#ec4899", teal: "#14b8a6", gray: "#cbd5e1", slate: "#94a3b8",
};

export function cx(...c: (string | false | null | undefined)[]) { return c.filter(Boolean).join(" "); }

// ── layout pieces ────────────────────────────────────────────────────────────
export function Card({ title, action, children, className, bodyClass, subtitle }: {
  title?: ReactNode; action?: ReactNode; children: ReactNode; className?: string; bodyClass?: string; subtitle?: ReactNode;
}) {
  return (
    <section className={cx("min-w-0 rounded-2xl border border-line/90 bg-white shadow-card", className)}>
      {(title || action) && (
        <header className="flex items-center justify-between gap-3 px-4 pt-4">
          <h3 className="text-[15px] font-semibold tracking-[-0.01em] text-ink-900">{title}{subtitle && <span className="ml-1.5 font-normal text-ink-500">{subtitle}</span>}</h3>
          {action}
        </header>
      )}
      <div className={cx("px-4 pb-4 pt-3", bodyClass)}>{children}</div>
    </section>
  );
}

export function PageHeader({ crumbs, title, subtitle, actions }: {
  crumbs?: { label: string; to?: string }[]; title: string; subtitle?: string; actions?: ReactNode;
}) {
  return (
    <div className="mb-5">
      {crumbs && crumbs.length > 0 && (
        <nav className="mb-2 flex items-center gap-1.5 text-[13px]">
          {crumbs.map((c, i) => (
            <span key={i} className="flex items-center gap-1.5">
              {i > 0 && <ChevronRight className="h-3.5 w-3.5 text-ink-400" />}
              {c.to ? <Link to={c.to} className="font-medium text-brand-600 hover:text-brand-700">{c.label}</Link>
                : <span className="text-ink-500">{c.label}</span>}
            </span>
          ))}
        </nav>
      )}
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div className="min-w-0">
          <h1 className="text-[28px] font-bold leading-tight tracking-[-0.025em] text-ink-900">{title}</h1>
          {subtitle && <p className="mt-1 max-w-3xl text-[14px] text-ink-500">{subtitle}</p>}
        </div>
        {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
      </div>
    </div>
  );
}

export function Delta({ value, invert = false, suffix = "%", className }: { value: number | null | undefined; invert?: boolean; suffix?: string; className?: string }) {
  if (!isNum(value)) return null;
  const up = value >= 0;
  const good = invert ? !up : up;
  return (
    <span className={cx("tabular inline-flex items-center gap-0.5 rounded-full px-1.5 py-0.5 text-[11px] font-semibold ring-1 ring-inset",
      good ? "bg-emerald-50 text-emerald-700 ring-emerald-600/15" : "bg-rose-50 text-rose-600 ring-rose-600/15", className)}>
      {up ? <ArrowUp className="h-3 w-3" /> : <ArrowDown className="h-3 w-3" />}
      {Math.abs(value) >= 100 ? Math.round(Math.abs(value)) : Math.abs(value).toFixed(Math.abs(value) < 1 ? 2 : 1).replace(/\.0$/, "")}{suffix}
    </span>
  );
}

type Tone = "blue" | "green" | "amber" | "red" | "purple" | "gray" | "sky" | "orange" | "pink";
// KPI icon tiles: a small gradient with a matching soft shadow, so each figure has a colour of its own
const TONE_BG: Record<Tone, string> = {
  blue: "bg-gradient-to-br from-indigo-500 to-blue-500 text-white shadow-[0_6px_14px_-6px_rgba(79,110,247,.7)]",
  green: "bg-gradient-to-br from-emerald-400 to-teal-500 text-white shadow-[0_6px_14px_-6px_rgba(16,185,129,.7)]",
  amber: "bg-gradient-to-br from-amber-400 to-orange-400 text-white shadow-[0_6px_14px_-6px_rgba(245,158,11,.7)]",
  red: "bg-gradient-to-br from-rose-500 to-red-500 text-white shadow-[0_6px_14px_-6px_rgba(239,68,68,.7)]",
  purple: "bg-gradient-to-br from-violet-500 to-fuchsia-500 text-white shadow-[0_6px_14px_-6px_rgba(139,92,246,.7)]",
  gray: "bg-gradient-to-br from-slate-400 to-slate-500 text-white shadow-[0_6px_14px_-6px_rgba(100,116,139,.6)]",
  sky: "bg-gradient-to-br from-sky-400 to-cyan-500 text-white shadow-[0_6px_14px_-6px_rgba(14,165,233,.7)]",
  orange: "bg-gradient-to-br from-orange-400 to-rose-400 text-white shadow-[0_6px_14px_-6px_rgba(249,115,22,.7)]",
  pink: "bg-gradient-to-br from-pink-500 to-fuchsia-500 text-white shadow-[0_6px_14px_-6px_rgba(236,72,153,.7)]",
};

export function KpiCard({ icon: Icon, label, value, delta, invert, tone = "blue", extra, highlight }: {
  icon: ComponentType<{ className?: string }>; label: string; value: ReactNode; delta?: number | null; invert?: boolean;
  tone?: Tone; extra?: ReactNode; highlight?: "red" | "orange" | "amber";
}) {
  const hl = highlight === "red" ? "bg-gradient-to-br from-rose-50 to-white border-rose-200/70" : highlight === "orange" ? "bg-gradient-to-br from-orange-50 to-white border-orange-200/70"
    : highlight === "amber" ? "bg-gradient-to-br from-amber-50 to-white border-amber-200/70" : "bg-white border-line/90";
  return (
    // a size container: in a narrow tile (8 across) the icon moves above the label, so words never break mid-way
    <div className={cx("kpi lift min-w-0 rounded-2xl border px-3.5 py-3.5 shadow-card", hl)}>
      <div className="kpi-body">
        <div className={cx("kpi-icon grid h-10 w-10 shrink-0 place-items-center rounded-xl", TONE_BG[tone])}><Icon className="h-5 w-5" /></div>
        <div className="min-w-0 max-w-full">
          <div className="line-clamp-2 text-[12.5px] font-medium leading-[1.25] text-ink-500" title={label}>{label}</div>
          <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
            <span className="tabular whitespace-nowrap text-[23px] font-bold leading-tight tracking-[-0.02em] text-ink-900">{value}</span>
            {delta !== undefined && <Delta value={delta} invert={invert} />}
            {extra}
          </div>
        </div>
      </div>
    </div>
  );
}

export function KpiRow({ children, cols = 7 }: { children: ReactNode; cols?: number }) {
  const grid: Record<number, string> = {
    4: "xl:grid-cols-4", 5: "xl:grid-cols-5", 6: "xl:grid-cols-6", 7: "xl:grid-cols-7", 8: "xl:grid-cols-8",
  };
  return <div className={cx("mb-4 grid grid-cols-2 gap-3 md:grid-cols-4", grid[cols])}>{children}</div>;
}

export function Badge({ tone = "gray", children, dot, className }: { tone?: Tone; children: ReactNode; dot?: boolean; className?: string }) {
  const map: Record<Tone, string> = {
    blue: "bg-indigo-50 text-indigo-700 ring-indigo-600/15", green: "bg-emerald-50 text-emerald-700 ring-emerald-600/20", amber: "bg-amber-50 text-amber-800 ring-amber-600/20",
    red: "bg-rose-50 text-rose-700 ring-rose-600/20", purple: "bg-violet-50 text-violet-700 ring-violet-600/15", gray: "bg-slate-50 text-slate-600 ring-slate-500/20",
    sky: "bg-sky-50 text-sky-700 ring-sky-600/20", orange: "bg-orange-50 text-orange-700 ring-orange-600/20", pink: "bg-pink-50 text-pink-700 ring-pink-600/15",
  };
  return (
    <span className={cx("inline-flex items-center gap-1.5 whitespace-nowrap rounded-full px-2 py-0.5 text-[12px] font-semibold ring-1 ring-inset", map[tone], className)}>
      {dot && <span className="h-1.5 w-1.5 rounded-full bg-current" />}{children}
    </span>
  );
}

const STATUS: Record<string, [Tone, string]> = {
  running: ["green", "Running"], active: ["green", "Active"], healthy: ["green", "Healthy"], completed: ["green", "Completed"],
  succeeded: ["green", "Succeeded"], production: ["green", "Production"], resolved: ["green", "Resolved"], connected: ["green", "Connected"],
  staging: ["blue", "Staging"], queued: ["sky", "Queued"], in_progress: ["blue", "In Progress"], available: ["blue", "Available"],
  paused: ["amber", "Paused"], at_risk: ["amber", "At Risk"], unverified: ["amber", "Unverified"], moderate: ["amber", "Moderate"],
  medium: ["amber", "Medium"], waiting_approval: ["amber", "Awaiting approval"], provisioning: ["sky", "Provisioning"],
  failed: ["red", "Failed"], error: ["red", "Error"], open: ["red", "Open"], critical: ["red", "Critical"], high: ["red", "High"],
  rolled_back: ["red", "Rolled Back"], cancelled: ["gray", "Cancelled"], stopped: ["gray", "Stopped"], archived: ["gray", "Archived"],
  retired: ["gray", "Archived"], dev: ["purple", "Development"], development: ["purple", "Development"], low: ["green", "Low"],
  none: ["green", "None"], draft: ["gray", "Draft"], qa: ["sky", "QA"],
};

export function StatusBadge({ status, dot = false, label }: { status: string | null | undefined; dot?: boolean; label?: string }) {
  const [tone, text] = STATUS[(status || "").toLowerCase()] || ["gray", status || "–"];
  return <Badge tone={tone} dot={dot}>{label || text}</Badge>;
}

export function Tabs({ tabs, active, onChange }: {
  tabs: { key: string; label: string; icon?: ComponentType<{ className?: string }>; count?: number }[]; active: string; onChange: (k: string) => void;
}) {
  // one indicator that slides to the active tab; placed without a transition the first time, so it doesn't fly in
  const wrap = useRef<HTMLDivElement>(null);
  const activeRef = useRef(active);
  activeRef.current = active;
  const [ind, setInd] = useState<{ x: number; w: number; instant: boolean } | null>(null);
  const place = (instant: boolean) => {
    const el = wrap.current?.querySelector<HTMLElement>(`[data-tab="${CSS.escape(activeRef.current)}"]`);
    if (el) setInd((p) => (p && p.x === el.offsetLeft && p.w === el.offsetWidth ? p : { x: el.offsetLeft, w: el.offsetWidth, instant: instant || p === null }));
  };
  // a tab change slides the indicator (the first placement doesn't: it would fly in from the left)
  useLayoutEffect(() => place(false), [active, tabs.length]);
  // a resize (fonts loading, window, counts changing) re-places it without animation; the observer's
  // initial callback is skipped so it can't cancel a slide in progress
  useLayoutEffect(() => {
    let first = true;
    const ro = new ResizeObserver(() => { if (first) { first = false; return; } place(true); });
    if (wrap.current) [wrap.current, ...wrap.current.querySelectorAll<HTMLElement>("[data-tab]")].forEach((e) => ro.observe(e));
    return () => ro.disconnect();
  }, [tabs.length]);
  return (
    <div ref={wrap} role="tablist" className="no-scrollbar relative mb-5 flex gap-1 overflow-x-auto overflow-y-hidden border-b border-line">
      {tabs.map((t) => (
        <button key={t.key} data-tab={t.key} role="tab" aria-selected={active === t.key} onClick={() => onChange(t.key)}
          className={cx("flex shrink-0 items-center gap-2 px-3.5 py-2.5 text-[14px] font-medium transition-colors",
            active === t.key ? "text-brand-700" : "text-ink-500 hover:text-ink-900")}>
          {t.icon && <t.icon className="h-4 w-4" />}{t.label}
          {t.count !== undefined && <span className={cx("tabular rounded-full px-1.5 text-[11.5px] font-semibold", active === t.key ? "bg-brand-100 text-brand-700" : "bg-slate-100 text-ink-500")}>{t.count}</span>}
        </button>
      ))}
      {ind && <span aria-hidden data-instant={ind.instant || undefined} className="tab-indicator pointer-events-none absolute bottom-0 left-0 h-[2.5px] w-px rounded-full bg-gradient-to-r from-brand-500 to-violet-500"
        style={{ transform: `translateX(${ind.x}px) scaleX(${ind.w})` }} />}
    </div>
  );
}

export function Progress({ value, tone = "blue", className }: { value: number | null | undefined; tone?: "blue" | "green" | "red" | "amber" | "sky" | "purple"; className?: string }) {
  const v = Math.max(0, Math.min(100, (value ?? 0)));
  const color = { blue: "bg-gradient-to-r from-indigo-500 to-blue-500", green: "bg-gradient-to-r from-emerald-400 to-teal-500", red: "bg-gradient-to-r from-rose-500 to-red-500",
    amber: "bg-gradient-to-r from-amber-300 to-amber-500", sky: "bg-gradient-to-r from-sky-400 to-cyan-400", purple: "bg-gradient-to-r from-violet-500 to-fuchsia-500" }[tone];
  return (
    <div role="progressbar" aria-valuenow={Math.round(v)} aria-valuemin={0} aria-valuemax={100} className={cx("h-2 w-full overflow-hidden rounded-full bg-ink-100", className)}>
      <div className={cx("progress-fill h-full rounded-full", color)} style={{ transform: `translateX(${v - 100}%)` }} />
    </div>
  );
}

export function Donut({ data, center, size = 150, thickness = 18 }: {
  data: { name: string; value: number; color: string }[]; center?: ReactNode; size?: number; thickness?: number;
}) {
  const total = data.reduce((a, d) => a + (d.value || 0), 0);
  const shown = total > 0 ? data : [{ name: "none", value: 1, color: "#e2e8f0" }];
  return (
    <div className="relative shrink-0" style={{ width: size, height: size }}>
      <ResponsiveContainer>
        <PieChart>
          <Pie data={shown} dataKey="value" innerRadius={size / 2 - thickness} outerRadius={size / 2} startAngle={90} endAngle={-270}
            stroke="none" isAnimationActive={false}>
            {shown.map((d, i) => <Cell key={i} fill={d.color} />)}
          </Pie>
        </PieChart>
      </ResponsiveContainer>
      {center && <div className="absolute inset-0 grid place-items-center text-center">{center}</div>}
    </div>
  );
}

export function Ring({ value, color, size = 96, thickness = 11, children }: { value: number | null | undefined; color: string; size?: number; thickness?: number; children?: ReactNode }) {
  const v = Math.max(0, Math.min(100, value ?? 0));
  return <Donut size={size} thickness={thickness} data={[{ name: "v", value: v, color }, { name: "r", value: 100 - v, color: "#e8edf5" }]} center={children} />;
}

export function Gauge({ value, size = 150, color = C.green, children }: { value: number | null | undefined; size?: number; color?: string; children?: ReactNode }) {
  const v = Math.max(0, Math.min(100, value ?? 0));
  return (
    <div className="relative" style={{ width: size, height: size * 0.78 }}>
      <ResponsiveContainer>
        <PieChart>
          <Pie data={[{ v }, { v: 100 - v }]} dataKey="v" cy="62%" startAngle={215} endAngle={-35} innerRadius={size / 2 - 16}
            outerRadius={size / 2} stroke="none" isAnimationActive={false}>
            <Cell fill={color} /><Cell fill="#e8edf5" />
          </Pie>
        </PieChart>
      </ResponsiveContainer>
      <div className="absolute inset-0 grid place-items-center pt-2 text-center">{children}</div>
    </div>
  );
}

export function Legend({ items, className }: { items: { label: ReactNode; color: string; value?: ReactNode }[]; className?: string }) {
  return (
    <ul className={cx("space-y-1.5 text-[13px]", className)}>
      {items.map((it, i) => (
        <li key={i} className="flex items-center gap-2">
          <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: it.color }} />
          <span className="min-w-0 flex-1 truncate text-ink-700">{it.label}</span>
          {it.value !== undefined && <span className="shrink-0 font-medium text-ink-900">{it.value}</span>}
        </li>
      ))}
    </ul>
  );
}

export function InlineLegend({ items }: { items: { label: string; color: string }[] }) {
  return (
    <div className="flex flex-wrap items-center gap-3 text-[12.5px] text-ink-700">
      {items.map((i) => <span key={i.label} className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full" style={{ background: i.color }} />{i.label}</span>)}
    </div>
  );
}

export function Avatar({ name, initials, size = 28 }: { name?: string | null; initials?: string | null; size?: number }) {
  const palette = ["linear-gradient(135deg,#8b5cf6,#d946ef)", "linear-gradient(135deg,#6366f1,#3b82f6)", "linear-gradient(135deg,#0ea5e9,#22d3ee)",
    "linear-gradient(135deg,#ec4899,#f43f5e)", "linear-gradient(135deg,#f97316,#f59e0b)", "linear-gradient(135deg,#14b8a6,#10b981)", "linear-gradient(135deg,#4f46e5,#8b5cf6)"];
  const s = (name || initials || "?");
  const color = palette[[...s].reduce((a, c) => a + c.charCodeAt(0), 0) % palette.length];
  const ini = initials || s.split(/\s+/).map((p) => p[0]).join("").slice(0, 2).toUpperCase();
  return <span className="inline-grid shrink-0 place-items-center rounded-full font-semibold text-white shadow-sm ring-2 ring-white/10" style={{ width: size, height: size, background: color, fontSize: size * 0.38 }}>{ini}</span>;
}

export type Column<T> = { key: string; header: ReactNode; render?: (row: T) => ReactNode; align?: "left" | "right" | "center"; className?: string };

export function DataTable<T extends Record<string, any>>({ columns, rows, rowKey, onRowClick, selected, empty = "Nothing here yet.", checkbox, dense }: {
  columns: Column<T>[]; rows: T[]; rowKey: (r: T) => string; onRowClick?: (r: T) => void; selected?: string | null; empty?: string;
  checkbox?: boolean; dense?: boolean;
}) {
  return (
    <div className="-mx-4 overflow-x-auto">
      <table className="w-full min-w-max text-[13px]">
        <thead>
          <tr className="border-b border-line bg-ink-50/70 text-left text-[11.5px] font-semibold uppercase tracking-[0.04em] text-ink-500">
            {checkbox && <th className="w-10 px-4 py-2"><input type="checkbox" className="h-3.5 w-3.5 rounded border-slate-300" aria-label="select all" /></th>}
            {columns.map((c) => <th key={c.key} className={cx("px-3 py-2.5 first:pl-4 last:pr-4", c.align === "right" && "text-right", c.align === "center" && "text-center")}>{c.header}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.length === 0 && <tr><td colSpan={columns.length + (checkbox ? 1 : 0)} className="px-4 py-10 text-center text-ink-500">
            <Inbox className="mx-auto mb-2 h-6 w-6 text-ink-300" />{empty}</td></tr>}
          {rows.map((r) => {
            const k = rowKey(r);
            return (
              <tr key={k} onClick={onRowClick ? () => onRowClick(r) : undefined}
                className={cx("border-b border-line/60 transition-colors last:border-0", onRowClick && "cursor-pointer hover:bg-brand-50/40",
                  selected === k && "bg-brand-50/70 shadow-[inset_3px_0_0_#6366f1]")}>
                {checkbox && <td className="px-4"><input type="checkbox" readOnly checked={selected === k} className="h-3.5 w-3.5 rounded border-slate-300" aria-label="select row" /></td>}
                {columns.map((c) => (
                  <td key={c.key} className={cx("px-3 first:pl-4 last:pr-4 text-ink-900", dense ? "py-1.5" : "py-2.5", c.align === "right" && "text-right", c.align === "center" && "text-center", c.className)}>
                    {c.render ? c.render(r) : (r[c.key] ?? "–")}
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function Sparkline({ a, b, width = 110, height = 26 }: { a?: number[] | null; b?: number[] | null; width?: number; height?: number }) {
  if (!a?.length) return <span className="text-ink-400">–</span>;
  const data = a.map((v, i) => ({ i, a: v, b: b?.[i] ?? null }));
  return (
    <div style={{ width, height }}>
      <ResponsiveContainer>
        <AreaChart data={data} margin={{ top: 2, right: 0, bottom: 0, left: 0 }}>
          <Area type="monotone" dataKey="a" stroke={C.blue} fill={C.blue} fillOpacity={0.15} strokeWidth={1.2} isAnimationActive={false} dot={false} />
          {b && <Area type="monotone" dataKey="b" stroke={C.purple} fill={C.purple} fillOpacity={0.15} strokeWidth={1.2} isAnimationActive={false} dot={false} />}
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}

type BtnProps = { children: ReactNode; onClick?: () => void; variant?: "primary" | "secondary" | "danger" | "ghost" | "danger-solid"; icon?: ComponentType<{ className?: string }>; disabled?: boolean; loading?: boolean; className?: string; type?: "button" | "submit"; title?: string };
export function Button({ children, onClick, variant = "secondary", icon: Icon, disabled, loading, className, type = "button", title }: BtnProps) {
  const v = {
    primary: "border-brand-600 bg-gradient-to-b from-brand-500 to-brand-600 text-white shadow-[0_6px_16px_-6px_rgba(79,70,229,.65),inset_0_1px_0_rgba(255,255,255,.2)] hover:from-brand-500 hover:to-brand-700",
    secondary: "bg-white text-ink-900 hover:bg-ink-50 hover:border-ink-300 border-line shadow-sm",
    danger: "bg-white text-rose-600 hover:bg-rose-50 border-rose-300 shadow-sm",
    "danger-solid": "bg-gradient-to-b from-rose-500 to-rose-600 text-white hover:to-rose-700 border-rose-600 shadow-[0_6px_16px_-6px_rgba(225,29,72,.6)]",
    ghost: "bg-transparent text-brand-600 hover:bg-brand-50 border-transparent",
  }[variant];
  return (
    <button type={type} title={title} onClick={onClick} disabled={disabled || loading}
      className={cx("press inline-flex items-center justify-center gap-2 rounded-xl border px-3.5 py-2 text-[14px] font-semibold disabled:cursor-not-allowed disabled:opacity-60", v, className)}>
      {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : Icon && <Icon className="h-4 w-4" />}{children}
    </button>
  );
}

export function Select({ value, onChange, options, label, className }: {
  value: string; onChange: (v: string) => void; options: { value: string; label: string }[]; label?: string; className?: string;
}) {
  return (
    <label className={cx("inline-flex items-center gap-1.5 rounded-xl border border-line bg-white px-2.5 py-1.5 text-[13px] text-ink-500 shadow-sm transition-colors hover:border-ink-300 focus-within:border-brand-400 focus-within:ring-4 focus-within:ring-brand-500/10", className)}>
      {label && <span className="whitespace-nowrap">{label}</span>}
      <select value={value} onChange={(e) => onChange(e.target.value)} className="cursor-pointer bg-transparent font-medium text-ink-900 outline-none">
        {options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
      </select>
    </label>
  );
}

export function Loading({ text = "Loading" }: { text?: string }) {
  return (
    <div role="status" className="flex flex-col items-center justify-center gap-3 py-20 text-[13.5px] text-ink-500">
      <span className="grid h-11 w-11 place-items-center rounded-2xl bg-white shadow-card ring-1 ring-line"><Loader2 className="h-5 w-5 animate-spin text-brand-500" /></span>
      {text}…
    </div>
  );
}

export function ErrorBox({ error }: { error: unknown }) {
  return (
    <div role="alert" className="flex items-start gap-3 rounded-2xl border border-rose-200 bg-gradient-to-br from-rose-50 to-white p-4 text-[14px] text-rose-800 shadow-card">
      <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-rose-500" />
      <span className="min-w-0 break-words">{error instanceof Error ? error.message : String(error)}</span>
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return (
    <div className="grid place-items-center gap-2 rounded-2xl border border-dashed border-ink-200 bg-gradient-to-b from-white to-ink-50/60 px-4 py-9 text-center text-[13px] text-ink-500">
      <span className="grid h-10 w-10 place-items-center rounded-xl bg-brand-50 text-brand-500"><Inbox className="h-5 w-5" /></span>
      <div>{children}</div>
    </div>
  );
}

export function KV({ rows }: { rows: [ReactNode, ReactNode, ComponentType<{ className?: string }>?][] }) {
  return (
    <dl className="space-y-2 text-[13px]">
      {rows.map(([k, v, Icon], i) => (
        <div key={i} className="flex items-start justify-between gap-3">
          <dt className="flex items-center gap-2 text-ink-700">{Icon && <Icon className="h-4 w-4 text-ink-500" />}{k}</dt>
          <dd className="min-w-0 text-right font-medium text-ink-900">{v}</dd>
        </div>
      ))}
    </dl>
  );
}

export const LEVEL_TONE: Record<string, Tone> = { high: "red", moderate: "amber", low: "green", none: "green", critical: "red", medium: "amber" };
export function Level({ level }: { level: string | null | undefined }) {
  const l = (level || "none").toLowerCase();
  const label = { none: "Low", low: "Low", moderate: "Moderate", high: "High", critical: "Critical", medium: "Medium" }[l] || l;
  return <Badge tone={LEVEL_TONE[l] || "gray"} className="min-w-[72px] justify-center">{label}</Badge>;
}
