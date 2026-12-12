import { useEffect, useMemo, useRef, useState, type ComponentType, type ReactNode } from "react";
import { Link, NavLink, useLocation, useNavigate } from "react-router-dom";
import {
  AudioLines, Bell, Boxes, ChevronDown, CornerDownLeft, Cpu, FlaskConical, FolderOpen, Gauge, GitBranch, HelpCircle, Home,
  Image, LayoutGrid, LogOut, MessageSquareText, Rocket, Search, Settings, ShieldCheck, Sparkles, Table2, Target, Video,
  Waves, Warehouse, Workflow, RefreshCw, ArrowRight, Menu, X, PieChart,
} from "lucide-react";
import { useQueryClient } from "@tanstack/react-query";
import { useConsole, auth } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { ago } from "../lib/format";
import { Avatar, cx } from "./ui";

type Item = { label: string; to?: string; icon: ComponentType<{ className?: string }>; children?: { label: string; to: string }[] };

const NAV: Item[] = [
  { label: "Home", to: "/", icon: Home },
  { label: "Projects", to: "/projects", icon: FolderOpen },
  { label: "Datasets", to: "/datasets", icon: Table2 },
  { label: "Workspace", icon: FlaskConical, children: [
    { label: "Notebooks", to: "/notebooks" }, { label: "SQL Editor", to: "/sql" }, { label: "Python Console", to: "/console" },
    { label: "Data Explorer", to: "/explore" }, { label: "Experiments", to: "/experiments" }] },
  { label: "Pipelines", to: "/pipelines", icon: Workflow },
  { label: "Intelligent Execution", to: "/goals", icon: Target },
  { label: "AutoML", to: "/automl", icon: Sparkles },
  { label: "Models", icon: Boxes, children: [
    { label: "Model Registry", to: "/models" }, { label: "Model Compare", to: "/models/compare" }, { label: "Model Serving", to: "/models/serving" }] },
  { label: "Deployments", icon: Rocket, children: [
    { label: "Overview", to: "/deployments" }, { label: "Deploy Model", to: "/deployments/new" },
    { label: "Deployment Registry", to: "/deployments/registry" }, { label: "Release & Rollback", to: "/deployments/releases" },
    { label: "A/B Testing", to: "/deployments/ab-testing" }, { label: "Batch Jobs", to: "/deployments/batch-jobs" }] },
  { label: "Monitoring", icon: Gauge, children: [
    { label: "Model Monitoring", to: "/monitoring/models" }, { label: "Data Monitoring", to: "/monitoring/data" },
    { label: "Drift Detection", to: "/monitoring/drift" }, { label: "Alerts & Incidents", to: "/monitoring/incidents" }] },
  { label: "Data Lake", to: "/data-lake", icon: Warehouse },
  { label: "Compute", icon: Cpu, children: [
    { label: "Compute Overview", to: "/compute" }, { label: "ZeroGPU (larger than RAM)", to: "/compute/zerogpu" }, { label: "Clusters", to: "/compute/clusters" }, { label: "Jobs", to: "/compute/jobs" },
    { label: "Scheduling", to: "/compute/scheduling" }, { label: "Images & Environments", to: "/compute/environments" },
    { label: "Cost & Usage", to: "/compute/costs" }] },
  { label: "Governance", icon: ShieldCheck, children: [
    { label: "Overview", to: "/governance" }, { label: "Audit Log", to: "/governance/audit" }, { label: "Settings", to: "/settings" }] },
];

const ENGINES: Item[] = [
  { label: "Tabular", to: "/engines/tabular", icon: LayoutGrid }, { label: "Text (NLP)", to: "/engines/text", icon: MessageSquareText },
  { label: "Vision (Images)", to: "/engines/vision", icon: Image }, { label: "Audio (Speech)", to: "/engines/audio", icon: AudioLines },
  { label: "Video", to: "/engines/video", icon: Video }, { label: "Multimodal", to: "/engines/multimodal", icon: Waves },
];
const BI: Item = { label: "AutoBI", to: "/autobi", icon: PieChart, children: [
  { label: "BI Overview", to: "/autobi" }, { label: "Interactive Analysis", to: "/autobi/analysis" }, { label: "BI Reports", to: "/autobi/reports" },
  { label: "Saved Dashboards", to: "/autobi/dashboards" }, { label: "Model Performance Dashboards", to: "/autobi/models" }] };
const ENGINE_COLOR: Record<string, string> = { Tabular: "text-emerald-400", "Text (NLP)": "text-sky-400", "Vision (Images)": "text-pink-400",
  "Audio (Speech)": "text-violet-400", Video: "text-red-400", Multimodal: "text-green-400" };

function SidebarNav() {
  const loc = useLocation();
  const active = (to: string) => (to === "/" ? loc.pathname === "/" : loc.pathname === to);
  const groupActive = (it: Item) => !!it.children?.some((c) => loc.pathname === c.to || (c.to !== "/" && loc.pathname.startsWith(c.to + "/")));
  const [open, setOpen] = useState<Record<string, boolean>>({});
  useEffect(() => {
    const g = NAV.find((it) => groupActive(it));
    if (g) setOpen((o) => ({ ...o, [g.label]: true }));
  }, [loc.pathname]);
  return (
    <>
      <nav className="space-y-0.5">
        {NAV.map((it) => it.children ? (
          <div key={it.label}>
            <button onClick={() => setOpen((o) => ({ ...o, [it.label]: !o[it.label] }))} aria-expanded={!!open[it.label]}
              className={cx("flex w-full items-center gap-3 rounded-lg px-3 py-2 text-left transition-colors hover:bg-white/5", groupActive(it) && !open[it.label] && "bg-brand-600 text-white")}>
              <it.icon className="h-[18px] w-[18px] text-slate-300" /><span className="flex-1">{it.label}</span>
              <ChevronDown className={cx("chevron h-4 w-4 text-slate-400", open[it.label] && "rotate-180")} />
            </button>
            {open[it.label] && (
              <div className="mb-1 mt-0.5 space-y-0.5 pl-4">
                {it.children.map((c) => (
                  <NavLink key={c.to} to={c.to} end
                    className={cx("flex items-center gap-2.5 rounded-lg px-3 py-1.5 text-[13.5px] transition-colors", active(c.to) ? "bg-brand-600 font-medium text-white" : "text-slate-300 hover:bg-white/5")}>
                    <span className={cx("h-1.5 w-1.5 rounded-full border", active(c.to) ? "border-white" : "border-slate-400")} />{c.label}
                  </NavLink>
                ))}
              </div>
            )}
          </div>
        ) : (
          <NavLink key={it.label} to={it.to!} end
            className={cx("flex items-center gap-3 rounded-lg px-3 py-2 transition-colors", active(it.to!) ? "bg-brand-600 font-medium text-white" : "hover:bg-white/5")}>
            <it.icon className="h-[18px] w-[18px]" />{it.label}
          </NavLink>
        ))}
      </nav>
      <div className="mb-1.5 mt-5 px-3 text-[13.5px] font-semibold text-slate-300">ML Engines</div>
      <nav className="space-y-0.5">
        {ENGINES.map((it) => (
          <NavLink key={it.label} to={it.to!}
            className={cx("flex items-center gap-3 rounded-lg px-3 py-1.5 transition-colors", active(it.to!) ? "bg-brand-600 text-white" : "hover:bg-white/5")}>
            <it.icon className={cx("h-[18px] w-[18px]", ENGINE_COLOR[it.label])} />{it.label}
          </NavLink>
        ))}
      </nav>
      <div className="mb-1.5 mt-5 px-3 text-[13.5px] font-semibold text-slate-300">Business Intelligence</div>
      <nav className="space-y-0.5">
        <NavLink to="/autobi"
          className={cx("flex items-center gap-3 rounded-lg px-3 py-1.5 transition-colors", loc.pathname === "/autobi" || loc.pathname.startsWith("/autobi/") ? "bg-brand-600 text-white" : "hover:bg-white/5")}>
          <PieChart className="h-[18px] w-[18px] text-amber-400" />AutoBI
        </NavLink>
      </nav>
    </>
  );
}

function Sidebar() {
  return (
    <aside className="sticky top-[60px] hidden h-[calc(100vh-60px)] w-[226px] shrink-0 overflow-y-auto bg-navy-900 px-3 pb-6 pt-3 text-[14.5px] text-slate-200 lg:block">
      <SidebarNav />
    </aside>
  );
}

/** The sidebar as a drawer below the lg breakpoint. Opened occasionally, so it animates: in from the left with an
 *  iOS-style drawer curve, out the same way and faster. Closes on navigation, Esc, or a tap outside. */
function MobileNav() {
  const [open, setOpen] = useState(false);
  const [leaving, setLeaving] = useState(false);
  const loc = useLocation();
  const close = () => setLeaving(true);
  useEffect(() => { if (open) close(); }, [loc.pathname]);
  useEffect(() => {
    if (!leaving) return;
    const t = setTimeout(() => { setOpen(false); setLeaving(false); }, 200);
    return () => clearTimeout(t);
  }, [leaving]);
  useEffect(() => {
    if (!open) return;
    const k = (e: KeyboardEvent) => e.key === "Escape" && close();
    window.addEventListener("keydown", k);
    const overflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => { window.removeEventListener("keydown", k); document.body.style.overflow = overflow; };
  }, [open]);
  return (
    <>
      <button onClick={() => { setLeaving(false); setOpen(true); }} aria-label="Open navigation" aria-expanded={open}
        className="press -ml-1 mr-1 grid h-9 w-9 shrink-0 place-items-center rounded-lg hover:bg-white/10 lg:hidden"><Menu className="h-5 w-5" /></button>
      {open && (
        <div className="fixed inset-0 z-[75] lg:hidden" data-leaving={leaving || undefined}>
          <div className="drawer-backdrop absolute inset-0 bg-slate-900/50" onClick={close} />
          <aside role="dialog" aria-modal="true" aria-label="Navigation"
            className="drawer absolute inset-y-0 left-0 w-[min(286px,85vw)] overflow-y-auto bg-navy-900 px-3 pb-6 pt-3 text-[14.5px] text-slate-200 shadow-2xl">
            <div className="mb-2 flex items-center justify-between px-2">
              <span className="flex items-center gap-2 text-[18px] font-bold text-white"><Logo />MLPilot</span>
              <button onClick={close} aria-label="Close navigation" autoFocus className="press grid h-9 w-9 place-items-center rounded-lg hover:bg-white/10"><X className="h-5 w-5" /></button>
            </div>
            <SidebarNav />
          </aside>
        </div>
      )}
    </>
  );
}

function useClickAway(ref: React.RefObject<HTMLElement>, onAway: () => void) {
  useEffect(() => {
    const h = (e: MouseEvent) => { if (ref.current && !ref.current.contains(e.target as Node)) onAway(); };
    const k = (e: KeyboardEvent) => e.key === "Escape" && onAway();
    document.addEventListener("mousedown", h);
    document.addEventListener("keydown", k);
    return () => { document.removeEventListener("mousedown", h); document.removeEventListener("keydown", k); };
  }, [ref, onAway]);
}

const SEARCH_ROUTE: Record<string, (id: string) => string> = {
  dataset: () => "/datasets", project: () => "/projects", model: (id) => `/models?model=${encodeURIComponent(id)}`,
  deployment: (id) => `/deployments?selected=${id}`, job: (id) => `/deployments/batch-jobs?selected=${id}`,
};

const IS_MAC = typeof navigator !== "undefined" && /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
const SHORTCUT = IS_MAC ? "⌘K" : "Ctrl K";

type Cmd = { id: string; group: "Pages" | "Results" | "Actions"; label: string; hint?: string; run: () => void };

/** Search everything and jump anywhere from the keyboard (Ctrl/⌘ K). No open/close animation: it is used many
 *  times an hour and has to feel instant. Arrow keys move, Enter runs, Esc closes. */
function CommandPalette({ open, onClose }: { open: boolean; onClose: () => void }) {
  // mounted fresh on every open: empty query, first item selected, and the input focused synchronously on mount,
  // so keys typed right after Ctrl/⌘ K land in it
  return open ? <PaletteBody onClose={onClose} /> : null;
}

function PaletteBody({ onClose }: { onClose: () => void }) {
  const [q, setQ] = useState("");
  const [deb, setDeb] = useState("");
  const [sel, setSel] = useState(0);
  const nav = useNavigate();
  const qc = useQueryClient();
  const input = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLDivElement>(null);
  useEffect(() => { const t = setTimeout(() => setDeb(q), 150); return () => clearTimeout(t); }, [q]);
  const res = useConsole<any[]>("search", { q: deb }, { enabled: deb.trim().length >= 2 });
  const go = (to: string) => () => { onClose(); nav(to); };
  const cmds = useMemo<Cmd[]>(() => {
    const pages: Cmd[] = [];
    for (const it of [...NAV, ...ENGINES, BI]) {
      if (it.to && it !== BI) pages.push({ id: it.to, group: "Pages", label: it.label, hint: ENGINES.includes(it) ? "ML engine" : undefined, run: go(it.to) });
      for (const c of it.children || []) pages.push({ id: `${it.label}:${c.to}`, group: "Pages", label: c.label, hint: it.label, run: go(c.to) });
    }
    const actions: Cmd[] = [
      { id: "refresh", group: "Actions", label: "Refresh all data", run: () => { onClose(); qc.invalidateQueries(); } },
      { id: "settings", group: "Actions", label: "Settings & API tokens", run: go("/settings") },
      { id: "signout", group: "Actions", label: "Sign out", run: () => { onClose(); auth.clear(); window.dispatchEvent(new Event("mlp:signed-out")); } },
    ];
    const needle = q.trim().toLowerCase();
    const match = (c: Cmd) => !needle || `${c.label} ${c.hint || ""}`.toLowerCase().includes(needle);
    const found: Cmd[] = needle.length >= 2 ? (res.data || []).map((r) => ({
      id: `${r.kind}-${r.id}`, group: "Results" as const, label: r.label, hint: r.kind, run: go(SEARCH_ROUTE[r.kind]?.(r.id) || "/"),
    })) : [];
    return [...pages.filter(match), ...found, ...actions.filter(match)];
  }, [q, res.data]);
  useEffect(() => { setSel((s) => Math.min(s, Math.max(0, cmds.length - 1))); }, [cmds.length]);
  useEffect(() => { list.current?.querySelector<HTMLElement>(`[data-i="${sel}"]`)?.scrollIntoView({ block: "nearest" }); }, [sel]);
  const onKey = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowDown") { e.preventDefault(); setSel((s) => (s + 1) % Math.max(1, cmds.length)); }
    else if (e.key === "ArrowUp") { e.preventDefault(); setSel((s) => (s - 1 + cmds.length) % Math.max(1, cmds.length)); }
    else if (e.key === "Enter") { e.preventDefault(); cmds[sel]?.run(); }
    else if (e.key === "Escape") { e.preventDefault(); onClose(); }
  };
  let last = "";
  return (
    <div className="fixed inset-0 z-[80] bg-slate-900/40 px-4 pt-[12vh]" onMouseDown={onClose}>
      <div role="dialog" aria-modal="true" aria-label="Command palette" onMouseDown={(e) => e.stopPropagation()}
        className="mx-auto w-full max-w-[600px] overflow-hidden rounded-2xl border border-line bg-white shadow-2xl">
        <div className="flex items-center gap-3 border-b border-line px-4">
          <Search className="h-[18px] w-[18px] shrink-0 text-ink-500" />
          <input ref={input} autoFocus value={q} onChange={(e) => { setQ(e.target.value); setSel(0); }} onKeyDown={onKey}
            role="combobox" aria-expanded="true" aria-controls="cmdk-list" aria-activedescendant={cmds[sel] ? `cmdk-${sel}` : undefined}
            placeholder="Jump to a page, or search datasets, models, deployments…" aria-label="Search or jump to"
            className="h-14 min-w-0 flex-1 bg-transparent text-[15px] text-ink-900 outline-none placeholder:text-ink-400" />
          {res.isFetching && <RefreshCw className="h-4 w-4 animate-spin text-ink-400" />}
          <kbd className="key bg-slate-100 text-ink-500">Esc</kbd>
        </div>
        <div ref={list} id="cmdk-list" role="listbox" className="max-h-[min(420px,60vh)] overflow-auto py-1.5">
          {cmds.length === 0 && <div className="px-4 py-8 text-center text-[13.5px] text-ink-500">{res.isFetching ? "Searching…" : `Nothing matches "${q}".`}</div>}
          {cmds.map((c, i) => {
            const head = c.group !== last ? (last = c.group) : null;
            return (
              <div key={c.group + c.id}>
                {head && <div className="px-4 pb-1 pt-2.5 text-[11.5px] font-semibold uppercase tracking-wide text-ink-500">{head}</div>}
                <div id={`cmdk-${i}`} data-i={i} role="option" aria-selected={i === sel} onMouseMove={() => i !== sel && setSel(i)} onClick={c.run}
                  className={cx("mx-1.5 flex cursor-pointer items-center gap-3 rounded-lg px-2.5 py-2 text-[14px]", i === sel ? "bg-brand-50 text-brand-700" : "text-ink-900")}>
                  {c.group === "Actions" ? <ArrowRight className="h-4 w-4 shrink-0 opacity-60" /> : <Search className="h-4 w-4 shrink-0 opacity-40" />}
                  <span className="min-w-0 flex-1 truncate">{c.label}</span>
                  {c.hint && <span className="shrink-0 text-[12px] capitalize text-ink-500">{c.hint}</span>}
                  {i === sel && <CornerDownLeft className="h-3.5 w-3.5 shrink-0 opacity-60" />}
                </div>
              </div>
            );
          })}
        </div>
        <div className="flex items-center gap-4 border-t border-line bg-slate-50 px-4 py-2 text-[12px] text-ink-500">
          <span className="flex items-center gap-1.5"><kbd className="key bg-white shadow-sm">↑</kbd><kbd className="key bg-white shadow-sm">↓</kbd>move</span>
          <span className="flex items-center gap-1.5"><kbd className="key bg-white shadow-sm">↵</kbd>open</span>
          <span className="flex items-center gap-1.5"><kbd className="key bg-white shadow-sm">Esc</kbd>close</span>
        </div>
      </div>
    </div>
  );
}

function GlobalSearch() {
  const [open, setOpen] = useState(false);
  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") { e.preventDefault(); setOpen((o) => !o); }
    };
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  }, []);
  return (
    <>
      <button onClick={() => setOpen(true)} aria-label="Search or jump to" aria-keyshortcuts={IS_MAC ? "Meta+K" : "Control+K"}
        className="relative mx-4 hidden h-10 max-w-[500px] flex-1 items-center gap-2.5 rounded-lg border border-white/10 bg-white/10 pl-3 pr-2 text-left text-[14px] text-slate-300 transition-colors hover:border-white/20 hover:bg-white/[0.14] md:flex">
        <Search className="h-4 w-4 shrink-0" /><span className="min-w-0 flex-1 truncate">Search datasets, projects, models, pipelines…</span>
        <kbd className="key bg-white/10 text-slate-200">{SHORTCUT}</kbd>
      </button>
      <button onClick={() => setOpen(true)} aria-label="Search or jump to" className="press grid h-9 w-9 shrink-0 place-items-center rounded-lg hover:bg-white/10 md:hidden"><Search className="h-5 w-5" /></button>
      <CommandPalette open={open} onClose={() => setOpen(false)} />
    </>
  );
}

function Notifications() {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useClickAway(ref, () => setOpen(false));
  const n = useConsole<any>("notifications", undefined, { refetchInterval: 60_000 });
  const unread = n.data?.unread || 0;
  return (
    <div ref={ref} className="relative">
      <button onClick={() => setOpen(!open)} aria-expanded={open} className={cx("press relative grid h-9 w-9 place-items-center rounded-lg hover:bg-white/10", open && "bg-white/10")} aria-label="Notifications">
        <Bell className="h-5 w-5" />{unread > 0 && <span className="absolute right-1.5 top-1.5 h-2 w-2 rounded-full bg-red-500 ring-2 ring-navy-950" />}
      </button>
      {open && (
        <div className="pop absolute right-0 top-11 z-50 w-80 rounded-xl border border-line bg-white text-ink-900 shadow-xl">
          <div className="flex items-center justify-between border-b border-line px-4 py-2.5 text-[13.5px] font-semibold">Notifications<span className="text-ink-500">{unread} new</span></div>
          {n.data?.pending_approvals > 0 && <Link to="/governance" onClick={() => setOpen(false)} className="block border-b border-line px-4 py-2.5 text-[13px] text-amber-700 hover:bg-amber-50">{n.data.pending_approvals} promotion(s) waiting for approval</Link>}
          <div className="max-h-80 overflow-auto">
            {(n.data?.alerts || []).map((a: any) => (
              <Link key={a.id} to="/monitoring/incidents" onClick={() => setOpen(false)} className="flex gap-2.5 px-4 py-2.5 text-[13px] hover:bg-slate-50">
                <span className={cx("mt-1.5 h-2 w-2 shrink-0 rounded-full", a.severity === "critical" || a.severity === "high" ? "bg-red-500" : a.severity === "medium" ? "bg-amber-400" : "bg-blue-500")} />
                <span className="min-w-0 flex-1"><span className="line-clamp-2">{a.title}</span><span className="text-[12px] text-ink-500">{ago(a.at)}</span></span>
              </Link>
            ))}
            {(n.data?.alerts || []).length === 0 && <div className="px-4 py-6 text-center text-[13px] text-ink-500">You're all caught up.</div>}
          </div>
        </div>
      )}
    </div>
  );
}

function UserMenu() {
  const { me, workspace, setWorkspace, role } = useWorkspace();
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useClickAway(ref, () => setOpen(false));
  const name = me?.name || me?.email || me?.subject?.replace("local:", "") || "user";
  return (
    <div ref={ref} className="relative">
      <button onClick={() => setOpen(!open)} aria-expanded={open} className={cx("press flex items-center gap-2.5 rounded-lg px-2 py-1 hover:bg-white/10", open && "bg-white/10")}>
        <Avatar name={name} size={36} />
        <span className="hidden text-left leading-tight sm:block"><span className="block text-[13.5px] font-semibold">{name}</span>
          <span className="block text-[12px] text-slate-300">{workspace || "no workspace"} · {role || "–"}</span></span>
        <ChevronDown className={cx("chevron h-4 w-4 text-slate-300", open && "rotate-180")} />
      </button>
      {open && (
        <div className="pop absolute right-0 top-12 z-50 w-64 rounded-xl border border-line bg-white py-1 text-[13.5px] text-ink-900 shadow-xl">
          <div className="px-3 py-1.5 text-[11.5px] font-semibold uppercase tracking-wide text-ink-500">Workspace</div>
          {Object.entries(me?.workspaces || {}).map(([w, r]) => (
            <button key={w} onClick={() => { setWorkspace(w); setOpen(false); }}
              className={cx("flex w-full items-center justify-between px-3 py-2 text-left hover:bg-slate-50", w === workspace && "font-semibold text-brand-600")}>
              {w}<span className="text-[12px] text-ink-500">{r}</span>
            </button>
          ))}
          <div className="my-1 border-t border-line" />
          <Link to="/settings" onClick={() => setOpen(false)} className="flex items-center gap-2 px-3 py-2 hover:bg-slate-50"><Settings className="h-4 w-4" />Settings & tokens</Link>
          <a href="/classic" className="flex items-center gap-2 px-3 py-2 hover:bg-slate-50"><GitBranch className="h-4 w-4" />Classic Command Center</a>
          <button onClick={() => { auth.clear(); window.dispatchEvent(new Event("mlp:signed-out")); }}
            className="flex w-full items-center gap-2 px-3 py-2 text-left text-red-600 hover:bg-red-50"><LogOut className="h-4 w-4" />Sign out</button>
        </div>
      )}
    </div>
  );
}

export function Logo() {
  return (
    <svg viewBox="0 0 32 32" className="h-9 w-9" aria-hidden>
      <path d="M16 2 4 9v14l12 7 12-7V9z" fill="#2563eb" /><path d="M16 8 9 12v8l7 4 7-4v-8z" fill="#7dd3fc" />
      <path d="M16 13l-3 2v3l3 2 3-2v-3z" fill="#fff" />
    </svg>
  );
}

export function Shell({ children }: { children: ReactNode }) {
  return (
    <div className="min-h-screen bg-navy-900">
      <header className="sticky top-0 z-40 flex h-[60px] items-center bg-navy-950 px-3 text-white sm:px-4">
        <MobileNav />
        <Link to="/" className="flex min-w-0 items-center gap-2 lg:w-[210px] lg:shrink-0"><Logo /><span className="text-[22px] font-bold tracking-tight">MLPilot</span></Link>
        <span className="hidden text-[16px] text-slate-200 xl:block">Enterprise Data Science Platform</span>
        <GlobalSearch />
        <div className="ml-auto flex shrink-0 items-center gap-0.5 sm:gap-1">
          <Notifications />
          <a href="https://dataspoof.github.io/dataspoof-mlpilot/" target="_blank" rel="noreferrer" className="press hidden h-9 w-9 place-items-center rounded-lg hover:bg-white/10 sm:grid" aria-label="Help"><HelpCircle className="h-5 w-5" /></a>
          <Link to="/settings" className="press mr-2 hidden h-9 w-9 place-items-center rounded-lg hover:bg-white/10 sm:grid" aria-label="Settings"><Settings className="h-5 w-5" /></Link>
          <UserMenu />
        </div>
      </header>
      <div className="flex">
        <Sidebar />
        <main className="min-h-[calc(100vh-60px)] min-w-0 flex-1 rounded-tl-2xl bg-canvas px-5 py-4 lg:px-6"><div className="mx-auto max-w-[1600px]">{children}</div></main>
      </div>
    </div>
  );
}

