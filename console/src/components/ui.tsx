import { type ReactNode, type ComponentType, useLayoutEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowDown, ArrowUp, ChevronRight, Loader2 } from "lucide-react";
import { Cell, Pie, PieChart, ResponsiveContainer, Area, AreaChart } from "recharts";
import { isNum } from "../lib/format";

export const C = {
  blue: "#2563eb", sky: "#38bdf8", purple: "#8b5cf6", violet: "#a855f7", green: "#22c55e", amber: "#f59e0b",
  orange: "#f97316", red: "#ef4444", pink: "#ec4899", teal: "#14b8a6", gray: "#cbd5e1", slate: "#94a3b8",
};

export function cx(...c: (string | false | null | undefined)[]) { return c.filter(Boolean).join(" "); }

// ── layout pieces ────────────────────────────────────────────────────────────
export function Card({ title, action, children, className, bodyClass, subtitle }: {
  title?: ReactNode; action?: ReactNode; children: ReactNode; className?: string; bodyClass?: string; subtitle?: ReactNode;
}) {
  return (
    <section className={cx("min-w-0 rounded-xl border border-line bg-white shadow-card", className)}>
      {(title || action) && (
        <header className="flex items-center justify-between gap-3 px-4 pt-3.5">
          <h3 className="text-[15px] font-semibold text-ink-900">{title}{subtitle && <span className="ml-1.5 font-normal text-ink-500">{subtitle}</span>}</h3>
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
    <div className="mb-4">
      {crumbs && crumbs.length > 0 && (
        <nav className="mb-1.5 flex items-center gap-1.5 text-[13px]">
          {crumbs.map((c, i) => (
            <span key={i} className="flex items-center gap-1.5">
              {i > 0 && <ChevronRight className="h-3.5 w-3.5 text-ink-400" />}
              {c.to ? <Link to={c.to} className="font-semibold text-brand-600 hover:underline">{c.label}</Link>
                : <span className="text-ink-700">{c.label}</span>}
            </span>
          ))}
        </nav>
      )}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex min-w-0 flex-wrap items-baseline gap-x-3 gap-y-1">
          <h1 className="text-[26px] font-bold tracking-tight text-ink-900">{title}</h1>
          {subtitle && <p className="text-[14px] text-ink-700">{subtitle}</p>}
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
    <span className={cx("inline-flex items-center gap-0.5 rounded-md px-1.5 py-0.5 text-[11px] font-semibold",
      good ? "bg-green-50 text-green-700" : "bg-red-50 text-red-600", className)}>
      {up ? <ArrowUp className="h-3 w-3" /> : <ArrowDown className="h-3 w-3" />}
      {Math.abs(value) >= 100 ? Math.round(Math.abs(value)) : Math.abs(value).toFixed(Math.abs(value) < 1 ? 2 : 1).replace(/\.0$/, "")}{suffix}
    </span>
  );
}

type Tone = "blue" | "green" | "amber" | "red" | "purple" | "gray" | "sky" | "orange" | "pink";
const TONE_BG: Record<Tone, string> = {
  blue: "bg-blue-50 text-blue-600", green: "bg-green-50 text-green-600", amber: "bg-amber-50 text-amber-600",
  red: "bg-red-50 text-red-600", purple: "bg-violet-50 text-violet-600", gray: "bg-slate-100 text-slate-500",
  sky: "bg-sky-50 text-sky-600", orange: "bg-orange-50 text-orange-600", pink: "bg-pink-50 text-pink-600",
};

export function KpiCard({ icon: Icon, label, value, delta, invert, tone = "blue", extra, highlight }: {
  icon: ComponentType<{ className?: string }>; label: string; value: ReactNode; delta?: number | null; invert?: boolean;
  tone?: Tone; extra?: ReactNode; highlight?: "red" | "orange" | "amber";
}) {
  const hl = highlight === "red" ? "bg-red-50/70 border-red-100" : highlight === "orange" ? "bg-orange-50/70 border-orange-100"
    : highlight === "amber" ? "bg-amber-50/60 border-amber-100" : "bg-white border-line";
  return (
    <div className={cx("flex min-w-0 items-center gap-2.5 rounded-xl border px-3 py-3 shadow-card", hl)}>
      <div className={cx("grid h-9 w-9 shrink-0 place-items-center rounded-lg", TONE_BG[tone])}><Icon className="h-5 w-5" /></div>
      <div className="min-w-0">
        <div className="truncate text-[12.5px] font-medium text-ink-700" title={label}>{label}</div>
        <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
          <span className="text-[22px] font-bold leading-tight tracking-tight text-ink-900">{value}</span>
          {delta !== undefined && <Delta value={delta} invert={invert} />}
          {extra}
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
    blue: "bg-blue-50 text-blue-700", green: "bg-green-50 text-green-700", amber: "bg-amber-50 text-amber-700",
    red: "bg-red-50 text-red-700", purple: "bg-violet-50 text-violet-700", gray: "bg-slate-100 text-slate-600",
    sky: "bg-sky-50 text-sky-700", orange: "bg-orange-50 text-orange-700", pink: "bg-pink-50 text-pink-700",
  };
  return (
    <span className={cx("inline-flex items-center gap-1.5 whitespace-nowrap rounded-md px-2 py-0.5 text-[12px] font-semibold", map[tone], className)}>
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
    <div ref={wrap} role="tablist" className="relative mb-4 flex gap-1 overflow-x-auto overflow-y-hidden border-b border-line">
      {tabs.map((t) => (
        <button key={t.key} data-tab={t.key} role="tab" aria-selected={active === t.key} onClick={() => onChange(t.key)}
          className={cx("flex shrink-0 items-center gap-2 px-3.5 py-2.5 text-[14px] font-medium transition-colors",
            active === t.key ? "text-brand-600" : "text-ink-700 hover:text-ink-900")}>
          {t.icon && <t.icon className="h-4 w-4" />}{t.label}{t.count !== undefined && <span className="text-ink-500">({t.count})</span>}
        </button>
      ))}
      {ind && <span aria-hidden data-instant={ind.instant || undefined} className="tab-indicator pointer-events-none absolute bottom-0 left-0 h-0.5 w-px bg-brand-600"
        style={{ transform: `translateX(${ind.x}px) scaleX(${ind.w})` }} />}
    </div>
  );
}

export function Progress({ value, tone = "blue", className }: { value: number | null | undefined; tone?: "blue" | "green" | "red" | "amber" | "sky" | "purple"; className?: string }) {
  const v = Math.max(0, Math.min(100, (value ?? 0)));
  const color = { blue: "bg-blue-600", green: "bg-green-500", red: "bg-red-500", amber: "bg-amber-400", sky: "bg-sky-400", purple: "bg-violet-500" }[tone];
  return (
    <div role="progressbar" aria-valuenow={Math.round(v)} aria-valuemin={0} aria-valuemax={100} className={cx("h-2 w-full overflow-hidden rounded-full bg-slate-100", className)}>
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
  const palette = ["#8b5cf6", "#2563eb", "#0ea5e9", "#ec4899", "#f97316", "#14b8a6", "#6366f1"];
  const s = (name || initials || "?");
  const color = palette[[...s].reduce((a, c) => a + c.charCodeAt(0), 0) % palette.length];
  const ini = initials || s.split(/\s+/).map((p) => p[0]).join("").slice(0, 2).toUpperCase();
  return <span className="inline-grid shrink-0 place-items-center rounded-full font-semibold text-white" style={{ width: size, height: size, background: color, fontSize: size * 0.38 }}>{ini}</span>;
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
          <tr className="border-b border-line text-left text-[12.5px] font-semibold text-ink-700">
            {checkbox && <th className="w-10 px-4 py-2"><input type="checkbox" className="h-3.5 w-3.5 rounded border-slate-300" aria-label="select all" /></th>}
            {columns.map((c) => <th key={c.key} className={cx("px-3 py-2 first:pl-4 last:pr-4", c.align === "right" && "text-right", c.align === "center" && "text-center")}>{c.header}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.length === 0 && <tr><td colSpan={columns.length + (checkbox ? 1 : 0)} className="px-4 py-8 text-center text-ink-500">{empty}</td></tr>}
          {rows.map((r) => {
            const k = rowKey(r);
            return (
              <tr key={k} onClick={onRowClick ? () => onRowClick(r) : undefined}
                className={cx("border-b border-line/70 last:border-0", onRowClick && "cursor-pointer hover:bg-slate-50", selected === k && "bg-brand-50/60")}>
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
    primary: "bg-brand-600 text-white hover:bg-brand-700 border-brand-600",
    secondary: "bg-white text-ink-900 hover:bg-slate-50 border-line",
    danger: "bg-white text-red-600 hover:bg-red-50 border-red-300",
    "danger-solid": "bg-red-500 text-white hover:bg-red-600 border-red-500",
    ghost: "bg-transparent text-brand-600 hover:bg-brand-50 border-transparent",
  }[variant];
  return (
    <button type={type} title={title} onClick={onClick} disabled={disabled || loading}
      className={cx("press inline-flex items-center justify-center gap-2 rounded-lg border px-3.5 py-2 text-[14px] font-semibold shadow-sm disabled:cursor-not-allowed disabled:opacity-60", v, className)}>
      {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : Icon && <Icon className="h-4 w-4" />}{children}
    </button>
  );
}

export function Select({ value, onChange, options, label, className }: {
  value: string; onChange: (v: string) => void; options: { value: string; label: string }[]; label?: string; className?: string;
}) {
  return (
    <label className={cx("inline-flex items-center gap-1.5 rounded-lg border border-line bg-white px-2.5 py-1.5 text-[13px] text-ink-700 shadow-sm", className)}>
      {label && <span className="whitespace-nowrap">{label}</span>}
      <select value={value} onChange={(e) => onChange(e.target.value)} className="cursor-pointer bg-transparent font-medium text-ink-900 outline-none">
        {options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
      </select>
    </label>
  );
}

export function Loading({ text = "Loading" }: { text?: string }) {
  return <div className="flex items-center justify-center gap-2 py-16 text-ink-500"><Loader2 className="h-5 w-5 animate-spin" />{text}…</div>;
}

export function ErrorBox({ error }: { error: unknown }) {
  return <div className="rounded-xl border border-red-200 bg-red-50 p-4 text-[14px] text-red-700">{error instanceof Error ? error.message : String(error)}</div>;
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="grid place-items-center rounded-lg border border-dashed border-line py-8 text-center text-[13px] text-ink-500">{children}</div>;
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
