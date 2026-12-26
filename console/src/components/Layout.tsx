import { useEffect, useMemo, useRef, useState, type ComponentType, type ReactNode } from "react";
import { Link, NavLink, useLocation, useNavigate } from "react-router-dom";
import {
  AudioLines, Bell, Boxes, ChevronDown, CornerDownLeft, Cpu, FlaskConical, FolderOpen, Gauge, GitBranch, HelpCircle, Home,
  Image, LayoutGrid, LogOut, MessageSquareText, Rocket, Search, Settings, ShieldCheck, Sparkles, Table2, Target, Video,
  Waves, Warehouse, Workflow, RefreshCw, ArrowRight, Menu, X, PieChart, Lightbulb,
} from "lucide-react";
import { useQueryClient } from "@tanstack/react-query";
import { useConsole, auth } from "../lib/api";
import { LanguagePicker, useT } from "../lib/i18n";
import { useWorkspace } from "../lib/workspace";
import { ago } from "../lib/format";
import { Avatar, cx } from "./ui";

type Item = { label: string; to?: string; icon: ComponentType<{ className?: string }>; children?: { label: string; to: string }[] };

const NAV: Item[] = [
  { label: "Home", to: "/", icon: Home },
  { label: "Quick Start", to: "/start", icon: Rocket },
  { label: "Solutions", to: "/solutions", icon: Lightbulb },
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
    { label: "Drift Detection", to: "/monitoring/drift" }, { label: "Alerts & Incidents", to: "/monitoring/incidents" },
    { label: "Performance & Reliability", to: "/performance" }] },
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
  const t = useT();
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
              className={cx("group flex w-full items-center gap-3 rounded-xl px-3 py-2 text-left transition-colors hover:bg-white/[0.06] hover:text-white", groupActive(it) && (open[it.label] ? "text-white" : "nav-active"))}>
              <it.icon className={cx("h-[18px] w-[18px]", groupActive(it) ? "text-brand-300" : "text-slate-400 group-hover:text-slate-200", groupActive(it) && !open[it.label] && "text-white")} /><span className="flex-1">{t(it.label)}</span>
              <ChevronDown className={cx("chevron h-4 w-4 text-slate-500", open[it.label] && "rotate-180")} />
            </button>
            {open[it.label] && (
              <div className="relative mb-1 ml-[21px] mt-0.5 space-y-0.5 border-l border-white/10 pl-2.5">
                {it.children.map((c) => (
                  <NavLink key={c.to} to={c.to} end
                    className={cx("flex items-center gap-2.5 rounded-lg px-2.5 py-1.5 text-[13.5px] transition-colors", active(c.to) ? "nav-active font-medium" : "text-slate-400 hover:bg-white/[0.06] hover:text-white")}>
                    {t(c.label)}
                  </NavLink>
                ))}
              </div>
            )}
          </div>
        ) : (
          <NavLink key={it.label} to={it.to!} end
            className={cx("group flex items-center gap-3 rounded-xl px-3 py-2 transition-colors", active(it.to!) ? "nav-active font-medium" : "hover:bg-white/[0.06] hover:text-white")}>
            <it.icon className={cx("h-[18px] w-[18px]", active(it.to!) ? "text-white" : "text-slate-400 group-hover:text-slate-200")} />{t(it.label)}
          </NavLink>
        ))}
      </nav>
      <div className="mb-1.5 mt-6 px-3 text-[11px] font-semibold uppercase tracking-[0.12em] text-slate-500">{t("ML Engines")}</div>
      <nav className="space-y-0.5">
        {ENGINES.map((it) => (
          <NavLink key={it.label} to={it.to!}
            className={cx("flex items-center gap-3 rounded-xl px-3 py-1.5 transition-colors", active(it.to!) ? "nav-active" : "hover:bg-white/[0.06] hover:text-white")}>
            <it.icon className={cx("h-[18px] w-[18px]", active(it.to!) ? "text-white" : ENGINE_COLOR[it.label])} />{it.label}
          </NavLink>
        ))}
      </nav>
      <div className="mb-1.5 mt-6 px-3 text-[11px] font-semibold uppercase tracking-[0.12em] text-slate-500">Business Intelligence</div>
      <nav className="space-y-0.5">
        <NavLink to="/autobi"
          className={cx("flex items-center gap-3 rounded-xl px-3 py-1.5 transition-colors", loc.pathname === "/autobi" || loc.pathname.startsWith("/autobi/") ? "nav-active" : "hover:bg-white/[0.06] hover:text-white")}>
          <PieChart className={cx("h-[18px] w-[18px]", loc.pathname === "/autobi" || loc.pathname.startsWith("/autobi/") ? "text-white" : "text-amber-400")} />AutoBI
        </NavLink>
      </nav>
    </>
  );
}

function Sidebar() {
  return (
    <aside className="shell-side sticky top-[60px] hidden h-[calc(100vh-60px)] w-[236px] shrink-0 overflow-y-auto px-3 pb-6 pt-4 text-[14px] text-slate-300 lg:block">
      <SidebarNav />
      <SideFooter />
    </aside>
  );
}

/** The bottom of the sidebar: where the docs are and which version is running. */
function SideFooter() {
  return (
    <a href="https://dataspoof.github.io/dataspoof-mlpilot/" target="_blank" rel="noreferrer"
      className="group mt-6 block rounded-2xl border border-white/[0.08] bg-gradient-to-br from-brand-500/15 via-violet-500/10 to-transparent p-3.5 transition-colors hover:border-white/15">
      <div className="flex items-center gap-2 text-[13px] font-semibold text-white"><Sparkles className="h-4 w-4 text-violet-300" />MLPilot guide</div>
      <p className="mt-1 text-[12px] leading-snug text-slate-400">Walkthroughs for every screen, from upload to monitoring.</p>
      <span className="mt-2 inline-flex items-center gap-1 text-[12px] font-semibold text-brand-300 group-hover:text-brand-200">Open the docs<ArrowRight className="h-3.5 w-3.5" /></span>
    </a>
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
          <div className="drawer-backdrop absolute inset-0 bg-[#0d1026]/60 backdrop-blur-[2px]" onClick={close} />
          <aside role="dialog" aria-modal="true" aria-label="Navigation"
            className="shell-side drawer absolute inset-y-0 left-0 w-[min(286px,85vw)] overflow-y-auto px-3 pb-6 pt-3 text-[14px] text-slate-300 shadow-2xl">
            <div className="mb-2 flex items-center justify-between px-2">
              <span className="flex items-center gap-2 text-[18px] font-bold text-white"><Logo />MLPilot</span>
              <button onClick={close} aria-label="Close navigation" autoFocus className="press grid h-9 w-9 place-items-center rounded-lg hover:bg-white/10"><X className="h-5 w-5" /></button>
            </div>
            <SidebarNav />
            <SideFooter />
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
    <div className="fixed inset-0 z-[80] bg-[#0d1026]/50 px-4 pt-[12vh] backdrop-blur-[3px]" onMouseDown={onClose}>
      <div role="dialog" aria-modal="true" aria-label="Command palette" onMouseDown={(e) => e.stopPropagation()}
        className="mx-auto w-full max-w-[620px] overflow-hidden rounded-3xl border border-line bg-white shadow-[0_30px_80px_-20px_rgba(15,17,38,.5)]">
        <div className="flex items-center gap-3 border-b border-line px-4">
          <Search className="h-[18px] w-[18px] shrink-0 text-brand-500" />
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
                  className={cx("mx-1.5 flex cursor-pointer items-center gap-3 rounded-xl px-2.5 py-2 text-[14px]", i === sel ? "bg-gradient-to-r from-brand-50 to-violet-50 text-brand-700" : "text-ink-900")}>
                  {c.group === "Actions" ? <ArrowRight className="h-4 w-4 shrink-0 opacity-60" /> : <Search className="h-4 w-4 shrink-0 opacity-40" />}
                  <span className="min-w-0 flex-1 truncate">{c.label}</span>
                  {c.hint && <span className="shrink-0 text-[12px] capitalize text-ink-500">{c.hint}</span>}
                  {i === sel && <CornerDownLeft className="h-3.5 w-3.5 shrink-0 opacity-60" />}
                </div>
              </div>
            );
          })}
        </div>
        <div className="flex items-center gap-4 border-t border-line bg-ink-50 px-4 py-2 text-[12px] text-ink-500">
          <span className="flex items-center gap-1.5"><kbd className="key bg-white shadow-sm">↑</kbd><kbd className="key bg-white shadow-sm">↓</kbd>move</span>
          <span className="flex items-center gap-1.5"><kbd className="key bg-white shadow-sm">↵</kbd>open</span>
          <span className="flex items-center gap-1.5"><kbd className="key bg-white shadow-sm">Esc</kbd>close</span>
        </div>
      </div>
    </div>
  );
}

function GlobalSearch() {
  const t = useT();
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
        className="relative mx-4 hidden h-10 min-w-0 max-w-[520px] flex-1 items-center gap-2.5 rounded-xl border border-white/[0.09] bg-white/[0.06] pl-3 pr-2 text-left text-[14px] text-slate-400 shadow-[inset_0_1px_0_rgba(255,255,255,.04)] transition-colors hover:border-white/20 hover:bg-white/[0.09] hover:text-slate-300 md:flex">
        <Search className="h-4 w-4 shrink-0" /><span className="min-w-0 flex-1 truncate">{t("Search datasets, projects, models, pipelines…")}</span>
        <kbd className="key border border-white/10 bg-white/[0.06] text-slate-300">{SHORTCUT}</kbd>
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
      <button onClick={() => setOpen(!open)} aria-expanded={open} className={cx("press relative grid h-9 w-9 place-items-center rounded-lg text-slate-300 hover:bg-white/[0.07] hover:text-white", open && "bg-white/[0.07] text-white")} aria-label="Notifications">
        <Bell className="h-5 w-5" />{unread > 0 && <span className="absolute right-1.5 top-1.5 h-2 w-2 rounded-full bg-gradient-to-br from-rose-400 to-red-500 ring-2 ring-navy-950" />}
      </button>
      {open && (
        <div className="pop absolute right-0 top-11 z-50 w-80 overflow-hidden rounded-2xl border border-line bg-white text-ink-900 shadow-[0_20px_50px_-12px_rgba(15,17,38,.35)]">
          <div className="flex items-center justify-between border-b border-line px-4 py-3 text-[14px] font-semibold">Notifications<span className="rounded-full bg-brand-50 px-2 py-0.5 text-[12px] font-semibold text-brand-700">{unread} new</span></div>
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

function SampleBanner() {
  const { me, workspace, setWorkspace, isSample } = useWorkspace();
  if (!workspace || !isSample(workspace)) return null;
  const own = Object.keys(me?.workspaces || {}).find((w) => !isSample(w));
  return (
    <div role="status" className="mb-4 flex flex-wrap items-center gap-2 rounded-2xl border border-amber-200/80 bg-gradient-to-r from-amber-50 to-orange-50/60 px-3.5 py-2.5 text-[13px] text-amber-900 shadow-sm">
      <Sparkles className="h-4 w-4 shrink-0 text-amber-600" />
      <span><b>You're looking at sample data</b> in the <b>{workspace}</b> workspace. None of it is yours, and it never opens unless you choose it.</span>
      {own && <button onClick={() => setWorkspace(own)} className="press ml-auto rounded-lg border border-amber-300 bg-white px-2.5 py-1 font-semibold text-amber-900 shadow-sm hover:bg-amber-100">
        Back to {own}</button>}
    </div>
  );
}

function UserMenu() {
  const t = useT();
  const { me, workspace, setWorkspace, role, isSample } = useWorkspace();
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useClickAway(ref, () => setOpen(false));
  const name = me?.name || me?.email || me?.subject?.replace("local:", "") || "user";
  return (
    <div ref={ref} className="relative">
      <button onClick={() => setOpen(!open)} aria-expanded={open} className={cx("press flex items-center gap-2.5 rounded-xl px-2 py-1 hover:bg-white/[0.07]", open && "bg-white/[0.07]")}>
        <Avatar name={name} size={36} />
        <span className="hidden text-left leading-tight sm:block"><span className="block text-[13.5px] font-semibold">{name}</span>
          <span className="block text-[12px] text-slate-400">{workspace || "no workspace"} · {role || "–"}</span></span>
        <ChevronDown className={cx("chevron h-4 w-4 text-slate-300", open && "rotate-180")} />
      </button>
      {open && (
        <div className="pop absolute right-0 top-12 z-50 w-64 rounded-2xl border border-line bg-white p-1 text-[13.5px] text-ink-900 shadow-[0_20px_50px_-12px_rgba(15,17,38,.35)]">
          {([["Your workspaces", false], ["Sample data", true]] as const).map(([label, sample]) => {
            const list = Object.entries(me?.workspaces || {}).filter(([w]) => isSample(w) === sample);
            if (!list.length) return null;
            return (
              <div key={label}>
                <div className="px-2.5 pb-1 pt-2 text-[11px] font-semibold uppercase tracking-[0.08em] text-ink-400">{label}</div>
                {list.map(([w, r]) => (
                  <button key={w} onClick={() => { setWorkspace(w); setOpen(false); }}
                    className={cx("flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-left hover:bg-ink-100", w === workspace && "bg-brand-50 font-semibold text-brand-700 hover:bg-brand-50")}>
                    <span className="flex items-center gap-1.5">{w}{sample && <span className="rounded bg-amber-100 px-1.5 text-[10.5px] font-semibold uppercase text-amber-800">sample</span>}</span>
                    <span className="text-[12px] text-ink-500">{r}</span>
                  </button>
                ))}
              </div>
            );
          })}
          <div className="my-1 border-t border-line" />
          <Link to="/settings" onClick={() => setOpen(false)} className="flex items-center gap-2 rounded-lg px-2.5 py-2 hover:bg-ink-100"><Settings className="h-4 w-4" />Settings & tokens</Link>
          <a href="/classic" className="flex items-center gap-2 rounded-lg px-2.5 py-2 hover:bg-ink-100"><GitBranch className="h-4 w-4" />Classic Command Center</a>
          <button onClick={() => { auth.clear(); window.dispatchEvent(new Event("mlp:signed-out")); }}
            className="flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left text-rose-600 hover:bg-rose-50"><LogOut className="h-4 w-4" />{t("Sign out")}</button>
        </div>
      )}
    </div>
  );
}

export function Logo() {
  return (
    <svg viewBox="0 0 32 32" className="h-9 w-9 drop-shadow-[0_4px_10px_rgba(99,102,241,.55)]" aria-hidden>
      <defs>
        <linearGradient id="mlp-logo-a" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stopColor="#818cf8" /><stop offset="1" stopColor="#7c3aed" /></linearGradient>
        <linearGradient id="mlp-logo-b" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stopColor="#c7d2fe" /><stop offset="1" stopColor="#a5b4fc" /></linearGradient>
      </defs>
      <path d="M16 2 4 9v14l12 7 12-7V9z" fill="url(#mlp-logo-a)" /><path d="M16 8 9 12v8l7 4 7-4v-8z" fill="url(#mlp-logo-b)" />
      <path d="M16 13l-3 2v3l3 2 3-2v-3z" fill="#fff" />
    </svg>
  );
}

export function Shell({ children }: { children: ReactNode }) {
  const t = useT();
  return (
    <div className="min-h-screen bg-navy-900">
      <header className="shell-header sticky top-0 z-40 flex h-[60px] items-center px-3 text-white sm:px-4">
        <MobileNav />
        <Link to="/" className="flex min-w-0 items-center gap-2 lg:w-[220px] lg:shrink-0"><Logo /><span className="text-[21px] font-bold tracking-[-0.02em]">ML<span className="bg-gradient-to-r from-brand-300 to-violet-300 bg-clip-text text-transparent">Pilot</span></span></Link>
        <span className="hidden rounded-full border border-white/10 bg-white/[0.04] px-2.5 py-0.5 text-[12px] font-medium text-slate-400 xl:block">{t("Enterprise Data Science Platform")}</span>
        <GlobalSearch />
        <div className="ml-auto flex shrink-0 items-center gap-0.5 sm:gap-1">
          <LanguagePicker dark />
          <Notifications />
          <a href="https://dataspoof.github.io/dataspoof-mlpilot/" target="_blank" rel="noreferrer" className="press hidden h-9 w-9 place-items-center rounded-lg text-slate-300 hover:bg-white/[0.07] hover:text-white sm:grid" aria-label="Help"><HelpCircle className="h-5 w-5" /></a>
          <Link to="/settings" className="press mr-2 hidden h-9 w-9 place-items-center rounded-lg text-slate-300 hover:bg-white/[0.07] hover:text-white sm:grid" aria-label="Settings"><Settings className="h-5 w-5" /></Link>
          <UserMenu />
        </div>
      </header>
      <div className="flex">
        <Sidebar />
        <main className="canvas-bg min-h-[calc(100vh-60px)] min-w-0 flex-1 px-4 py-5 sm:px-5 lg:rounded-tl-[28px] lg:px-7 lg:py-6"><div className="mx-auto max-w-[1600px]"><SampleBanner />{children}</div></main>
      </div>
    </div>
  );
}

