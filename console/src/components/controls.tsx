import { type ComponentType, type ReactNode, useEffect, useRef, useState } from "react";
import { ArrowRight, CalendarDays, ChevronLeft, ChevronRight, MoreHorizontal, RefreshCw, Search, X } from "lucide-react";
import { useIsFetching, useQueryClient } from "@tanstack/react-query";
import { useWorkspace } from "../lib/workspace";
import { cx } from "./ui";

export function PeriodSelect() {
  const { days, setDays } = useWorkspace();
  return (
    <label className="inline-flex h-10 items-center gap-2 rounded-lg border border-line bg-white px-3 text-[14px] font-medium text-ink-900 shadow-sm">
      <CalendarDays className="h-4 w-4 text-ink-700" />
      <select aria-label="Period" value={days} onChange={(e) => setDays(Number(e.target.value))} className="cursor-pointer bg-transparent outline-none">
        <option value={1}>Last 24 Hours</option><option value={7}>Last 7 Days</option><option value={14}>Last 14 Days</option><option value={30}>Last 30 Days</option>
      </select>
    </label>
  );
}

export function RefreshButton() {
  const qc = useQueryClient();
  const busy = useIsFetching() > 0;
  return (
    <button aria-label="Refresh" onClick={() => qc.invalidateQueries()} className="press grid h-10 w-10 place-items-center rounded-lg border border-line bg-white text-brand-600 shadow-sm hover:bg-slate-50">
      <RefreshCw className={cx("h-[18px] w-[18px]", busy && "animate-spin")} />
    </button>
  );
}

export function Modal({ title, open, onClose, children, footer, width = 560 }: {
  title: string; open: boolean; onClose: () => void; children: ReactNode; footer?: ReactNode; width?: number;
}) {
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const h = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", h);
    // focus moves into the dialog and back to whatever opened it; the page behind doesn't scroll
    const back = document.activeElement as HTMLElement | null;
    const first = box.current?.querySelector<HTMLElement>("input, select, textarea, [autofocus]") || box.current;
    first?.focus({ preventScroll: true });
    const overflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => { window.removeEventListener("keydown", h); document.body.style.overflow = overflow; back?.focus?.({ preventScroll: true }); };
  }, [open, onClose]);
  if (!open) return null;
  return (
    <div className="backdrop fixed inset-0 z-[60] grid place-items-center bg-slate-900/40 p-4" onMouseDown={onClose}>
      <div ref={box} tabIndex={-1} role="dialog" aria-modal="true" aria-label={title} className="dialog max-h-[90vh] w-full overflow-auto rounded-2xl bg-white shadow-2xl outline-none"
        style={{ maxWidth: width }} onMouseDown={(e) => e.stopPropagation()}>
        <div className="flex items-center justify-between border-b border-line px-5 py-3.5">
          <h2 className="text-[17px] font-semibold">{title}</h2>
          <button aria-label="Close" onClick={onClose} className="press rounded-lg p-1 text-ink-500 hover:bg-slate-100"><X className="h-5 w-5" /></button>
        </div>
        <div className="px-5 py-4">{children}</div>
        {footer && <div className="flex justify-end gap-2 border-t border-line px-5 py-3">{footer}</div>}
      </div>
    </div>
  );
}

export function Field({ label, children, hint, required }: { label: string; children: ReactNode; hint?: ReactNode; required?: boolean }) {
  return (
    <label className="block">
      <span className="mb-1 block text-[13px] font-medium text-ink-700">{label}{required && <span className="text-red-500"> *</span>}</span>
      {children}
      {hint && <span className="mt-1 block text-[12px] text-ink-500">{hint}</span>}
    </label>
  );
}

export const inputCls = "w-full rounded-lg border border-line bg-white px-3 py-2 text-[14px] outline-none focus:border-brand-500";

/** The "…" actions menu of a table row (clicks inside don't select the row). */
export function RowMenu({ items, label = "Actions" }: { items: { label: string; onClick: () => void; danger?: boolean; disabled?: boolean }[]; label?: string }) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const h = (e: MouseEvent) => { if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false); };
    const k = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    window.addEventListener("mousedown", h);
    window.addEventListener("keydown", k);
    return () => { window.removeEventListener("mousedown", h); window.removeEventListener("keydown", k); };
  }, [open]);
  return (
    <div ref={ref} className="relative inline-block" onClick={(e) => e.stopPropagation()}>
      <button aria-label={label} aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen((o) => !o)} className={cx("press rounded-md p-1 text-ink-700 hover:bg-slate-100", open && "bg-slate-100")}><MoreHorizontal className="h-4 w-4" /></button>
      {open && (
        <div role="menu" className="pop absolute right-0 z-30 mt-1 min-w-[150px] overflow-hidden rounded-lg border border-line bg-white py-1 text-left shadow-xl">
          {items.map((it) => (
            <button key={it.label} role="menuitem" disabled={it.disabled} onClick={() => { setOpen(false); it.onClick(); }}
              className={cx("block w-full px-3 py-1.5 text-left text-[13px] hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-40", it.danger ? "text-red-600" : "text-ink-900")}>{it.label}</button>
          ))}
        </div>
      )}
    </div>
  );
}

/** "Showing 1–8 of 42" with page buttons. */
export function Pager({ page, perPage, total, onPage, onPerPage, noun = "items" }: {
  page: number; perPage: number; total: number; onPage: (p: number) => void; onPerPage?: (n: number) => void; noun?: string;
}) {
  const pages = Math.max(1, Math.ceil(total / perPage));
  const from = total ? (page - 1) * perPage + 1 : 0;
  const to = Math.min(total, page * perPage);
  const show = Array.from(new Set([1, page - 1, page, page + 1, pages])).filter((p) => p >= 1 && p <= pages).sort((a, b) => a - b);
  const btn = "press grid h-8 min-w-8 place-items-center rounded-md border px-2 text-[13px]";
  return (
    <div className="mt-3 flex flex-wrap items-center justify-between gap-3 text-[13px] text-ink-700">
      <span>Showing {from}–{to} of {total.toLocaleString()} {noun}</span>
      <div className="flex items-center gap-1">
        <button aria-label="Previous page" disabled={page <= 1} onClick={() => onPage(page - 1)} className={cx(btn, "border-line disabled:opacity-40")}><ChevronLeft className="h-4 w-4" /></button>
        {show.map((p, i) => (
          <span key={p} className="flex items-center gap-1">
            {i > 0 && p - show[i - 1] > 1 && <span className="px-1">…</span>}
            <button onClick={() => onPage(p)} className={cx(btn, p === page ? "border-brand-500 bg-brand-50 font-semibold text-brand-700" : "border-line hover:bg-slate-50")}>{p}</button>
          </span>
        ))}
        <button aria-label="Next page" disabled={page >= pages} onClick={() => onPage(page + 1)} className={cx(btn, "border-line disabled:opacity-40")}><ChevronRight className="h-4 w-4" /></button>
      </div>
      {onPerPage && (
        <label className="flex items-center gap-2">Rows per page:
          <select value={perPage} onChange={(e) => onPerPage(Number(e.target.value))} className="rounded-md border border-line bg-white px-2 py-1">{[8, 15, 25, 50].map((n) => <option key={n}>{n}</option>)}</select>
        </label>
      )}
    </div>
  );
}

export function Toggle({ on, onChange, label, disabled }: { on: boolean; onChange: (v: boolean) => void; label: string; disabled?: boolean }) {
  return (
    <button role="switch" aria-checked={on} aria-label={label} disabled={disabled} onClick={() => onChange(!on)}
      className={cx("relative h-6 w-11 shrink-0 rounded-full transition-colors duration-200 disabled:opacity-50", on ? "bg-brand-600" : "bg-slate-300")}>
      <span className="absolute left-0.5 top-0.5 h-5 w-5 rounded-full bg-white shadow transition-transform duration-200"
        style={{ transform: on ? "translateX(20px)" : "translateX(0)", transitionTimingFunction: "var(--ease-out)" }} />
    </button>
  );
}

export function SearchInput({ value, onChange, placeholder }: { value: string; onChange: (v: string) => void; placeholder: string }) {
  return (
    <label className="flex h-9 min-w-[180px] flex-1 items-center gap-2 rounded-lg border border-line bg-white px-2.5 text-[13px] shadow-sm sm:flex-none">
      <Search className="h-4 w-4 text-ink-500" />
      <input value={value} onChange={(e) => onChange(e.target.value)} placeholder={placeholder} className="min-w-0 flex-1 bg-transparent outline-none" aria-label={placeholder} />
    </label>
  );
}

/** Boxes joined by arrows (lineage, lifecycle); wraps on narrow screens. */
export function Flow({ steps }: { steps: { title: ReactNode; sub?: ReactNode; icon?: ComponentType<{ className?: string }>; tone?: "blue" | "purple" | "green" | "amber" }[] }) {
  const tone = { blue: "border-blue-200 bg-blue-50/60 text-blue-700", purple: "border-violet-200 bg-violet-50/60 text-violet-700",
    green: "border-green-200 bg-green-50/60 text-green-700", amber: "border-amber-200 bg-amber-50/60 text-amber-700" };
  return (
    <div className="flex flex-wrap items-center gap-2">
      {steps.map((s, i) => (
        <div key={i} className="flex items-center gap-2">
          {i > 0 && <ArrowRight className="h-4 w-4 shrink-0 text-ink-400" />}
          <div className={cx("flex min-w-[110px] items-center gap-2 rounded-xl border px-3 py-2", tone[s.tone || "blue"])}>
            {s.icon && <s.icon className="h-5 w-5 shrink-0" />}
            <div className="min-w-0"><div className="truncate text-[13px] font-semibold text-ink-900">{s.title}</div>{s.sub && <div className="truncate text-[11.5px] text-ink-700">{s.sub}</div>}</div>
          </div>
        </div>
      ))}
    </div>
  );
}

/** A toast that waits while you read it: the 5 s timer pauses on hover and while the tab is hidden,
 *  and it leaves the way it came (down), faster than it arrived. Errors are announced assertively. */
export function Toast({ message, tone = "green", onClose }: { message: string | null; tone?: "green" | "red"; onClose: () => void }) {
  const [shown, setShown] = useState<{ text: string; tone: "green" | "red" } | null>(null);
  const [leaving, setLeaving] = useState(false);
  const [paused, setPaused] = useState(false);
  const left = useRef(5000);
  useEffect(() => { if (message) { setShown({ text: message, tone }); setLeaving(false); left.current = 5000; } else if (shown) setLeaving(true); }, [message, tone]);
  useEffect(() => {
    const vis = () => setPaused(document.hidden);
    document.addEventListener("visibilitychange", vis);
    return () => document.removeEventListener("visibilitychange", vis);
  }, []);
  useEffect(() => {
    if (!shown || leaving || paused) return;
    const start = Date.now();
    const t = setTimeout(() => setLeaving(true), left.current);
    return () => { clearTimeout(t); left.current = Math.max(800, left.current - (Date.now() - start)); };
  }, [shown, leaving, paused]);
  useEffect(() => {
    if (!leaving) return;
    const t = setTimeout(() => { setShown(null); setLeaving(false); if (message) onClose(); }, 200);
    return () => clearTimeout(t);
  }, [leaving]);
  if (!shown) return null;
  return (
    <div role={shown.tone === "red" ? "alert" : "status"} data-leaving={leaving || undefined}
      onMouseEnter={() => setPaused(true)} onMouseLeave={() => setPaused(document.hidden)}
      className={cx("toast fixed bottom-5 right-5 z-[70] flex max-w-md items-start gap-3 rounded-xl px-4 py-3 text-[14px] shadow-xl",
        shown.tone === "green" ? "bg-green-600 text-white" : "bg-red-600 text-white")}>
      <span className="min-w-0 flex-1">{shown.text}</span>
      <button aria-label="Dismiss" onClick={() => setLeaving(true)} className="press -mr-1 rounded-md p-0.5 text-white/80 hover:bg-white/15 hover:text-white"><X className="h-4 w-4" /></button>
    </div>
  );
}
