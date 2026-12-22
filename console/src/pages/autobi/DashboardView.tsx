import { useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { keepPreviousData, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowDown, ArrowUp, BarChart3, Bell, Calendar, Check, ChevronRight, Clock, Copy, Database, Download, Gauge, LayoutDashboard, Lock, Pencil, RefreshCw, Sparkles, Star, Target, Trash2, User, Wand2 } from "lucide-react";
import { Button, Card, cx, ErrorBox, Loading } from "../../components/ui";
import { Modal, Toast } from "../../components/controls";
import { ACCENTS, AskBox, BiChart, FilterBar, InsightList, KpiCards, TypePicker } from "../../components/bi";
import { api, useHub } from "../../lib/api";
import { useWorkspace } from "../../lib/workspace";
import { ago } from "../../lib/format";
import { biPath, type DashCard, download, type Field, type Filters, fmtValue, parseAmount, type View } from "../../lib/bi";
import { type DataStage, DataStagePanel, StagePill } from "./stage";

type Full = DashCard & { spec: any; view: View & { error?: string }; fields: Field[]; kpis: { id: string; label: string }[]; currency?: string | null; suggestions?: string[];
  data_stage?: DataStage | null };

/** A section title inside the dashboard: an accent bar, the title, an optional note and actions. */
function Section({ icon: Icon, title, note, right }: { icon: typeof BarChart3; title: string; note?: string; right?: React.ReactNode }) {
  return (
    <div className="mb-3 mt-7 flex flex-wrap items-end justify-between gap-2 first:mt-0">
      <div className="flex min-w-0 items-center gap-2.5">
        <span className="grid h-8 w-8 shrink-0 place-items-center rounded-xl bg-brand-50 text-brand-600 ring-1 ring-inset ring-brand-100"><Icon className="h-4 w-4" /></span>
        <div className="min-w-0"><h2 className="text-[16px] font-bold leading-tight tracking-[-0.01em] text-ink-900">{title}</h2>
          {note && <p className="truncate text-[12.5px] text-ink-500">{note}</p>}</div>
      </div>
      {right}
    </div>
  );
}

export default function BiDashboardView() {
  const { id = "" } = useParams();
  const { workspace } = useWorkspace();
  const qc = useQueryClient();
  const nav = useNavigate();
  const full = useHub<Full>(`/api/autobi/dashboards/${id}`);
  const [filters, setFilters] = useState<Filters | null>(null);
  const [edit, setEdit] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [alertsOpen, setAlertsOpen] = useState(false);
  const [toast, setToast] = useState<{ text: string; tone: "green" | "red" } | null>(null);
  const askRef = useRef<HTMLInputElement>(null);
  const d = full.data;
  const filtered = useQuery<View>({
    queryKey: ["bi-dash-view", id, filters],
    queryFn: () => api("POST", `/api/autobi/dashboards/${id}/view`, { filters }),
    enabled: !!d && filters !== null, placeholderData: keepPreviousData,
  });
  const v: View | undefined = filters !== null ? filtered.data || d?.view : d?.view;
  const refresh = () => qc.invalidateQueries({ queryKey: ["hub"] }).then(() => qc.invalidateQueries({ queryKey: ["bi-dash-view", id] }));
  const act = async (key: string, fn: () => Promise<any>, ok?: string) => {
    setBusy(key);
    try { await fn(); await refresh(); if (ok) setToast({ text: ok, tone: "green" }); } catch (e: any) { setToast({ text: e.message, tone: "red" }); }
    setBusy(null);
  };
  const saveSpec = (spec: any, note: string) => act("spec", () => api("PATCH", `/api/autobi/dashboards/${id}`, { spec, note }), `Saved: ${note}`);

  if (full.error) return <ErrorBox error={full.error} />;
  if (!d || !v) return <Loading text="Loading the dashboard" />;
  if (v.error) return (
    // the saved layout no longer fits the data (a column renamed or removed): say so and offer the way out
    <div className="mx-auto max-w-2xl py-10">
      <h1 className="mb-3 text-[22px] font-bold tracking-[-0.02em]">{d.name}</h1>
      <ErrorBox error={`This dashboard can't be drawn from the current data: ${v.error}`} />
      <p className="mt-3 text-[13.5px] text-ink-700">The data changed since the dashboard was saved. Rebuild picks its KPIs and charts afresh; the current layout is kept as a version you can restore.</p>
      <div className="mt-4 flex gap-2">
        {d.can_edit && <Button icon={Wand2} variant="primary" loading={busy === "rebuild"} onClick={() => act("rebuild", () => api("POST", `/api/autobi/dashboards/${id}/rebuild`), "Rebuilt: the previous layout is saved as a version")}>Rebuild</Button>}
        <Link to="/autobi/dashboards"><Button>Back to dashboards</Button></Link>
      </div>
      <Toast message={toast?.text || null} tone={toast?.tone} onClose={() => setToast(null)} />
    </div>
  );
  const spec = d.spec;
  const tiles = spec.tiles as any[];
  const moveTile = (i: number, by: number) => { const t = [...tiles]; const [x] = t.splice(i, 1); t.splice(i + by, 0, x); saveSpec({ ...spec, tiles: t }, `moved ${x.title}`); };
  const removeTile = (i: number) => saveSpec({ ...spec, tiles: tiles.filter((_, j) => j !== i) }, `removed ${tiles[i].title}`);
  const retype = (i: number, type: string) => saveSpec({ ...spec, tiles: tiles.map((t, j) => (j === i ? { ...t, type } : t)) }, `${tiles[i].title} as ${type}`);
  const resize = (i: number) => saveSpec({ ...spec, tiles: tiles.map((t, j) => (j === i ? { ...t, w: t.w === 2 ? 1 : 2 } : t)) }, `resized ${tiles[i].title}`);
  const retitle = (i: number) => { const n = window.prompt("Chart title", tiles[i].title); if (n?.trim()) saveSpec({ ...spec, tiles: tiles.map((t, j) => (j === i ? { ...t, title: n.trim().slice(0, 200) } : t)) }, "renamed a chart"); };
  const setTarget = (i: number) => {
    const t = v.tiles[i];
    const m = (t.data?.columns || []).find((c: any) => c.role === "measure");
    const cur = tiles[i].target != null ? fmtValue(tiles[i].target, m?.format, d.currency).replace(/[₹$€£]/g, "") : "";
    const n = window.prompt(`Target for ${t.title} (for example 7 crore, 50L, 2.5M or 95%). Leave empty to compare with the previous period instead.`, cur);
    if (n === null) return;
    if (!n.trim()) {
      const { target: _drop, ...rest } = tiles[i];
      saveSpec({ ...spec, tiles: tiles.map((x, j) => (j === i ? rest : x)) }, `${t.title}: no target`);
      return;
    }
    const val = parseAmount(n);
    if (val === null) { setToast({ text: `"${n}" isn't a number the gauge can use`, tone: "red" }); return; }
    saveSpec({ ...spec, tiles: tiles.map((x, j) => (j === i ? { ...x, target: val } : x)) }, `${t.title}: target ${fmtValue(val, m?.format, d.currency)}`);
  };
  const saveFilters = () => filters && saveSpec({ ...spec, filters: v.filters }, "saved the filters as default");
  const exportPdf = () => act("export", async () => {
    const r = await api<any>("POST", biPath(workspace, "/reports"), { dashboard_id: id, name: `${d.name} report`, filters: filters || undefined });
    if (r.status !== "ready") throw new Error(r.error || "The report failed");
    await download(`/api/autobi/reports/${r.id}/export?format=pdf`, `${d.name}.pdf`);
  }, "Report downloaded");

  return (
    <div>
      <header className="relative mb-5 overflow-hidden rounded-3xl bg-hero-gradient px-5 py-5 text-white shadow-lift sm:px-7 sm:py-6">
        <div aria-hidden className="pointer-events-none absolute -right-16 -top-24 h-64 w-64 rounded-full bg-violet-500/25 blur-3xl" />
        <div aria-hidden className="pointer-events-none absolute -bottom-24 left-1/3 h-56 w-56 rounded-full bg-indigo-400/20 blur-3xl" />
        <nav aria-label="Breadcrumb" className="relative mb-3 flex flex-wrap items-center gap-1.5 text-[12.5px] text-white/70">
          <Link to="/autobi" className="font-medium hover:text-white">AutoBI</Link><ChevronRight className="h-3.5 w-3.5" />
          <Link to="/autobi/dashboards" className="font-medium hover:text-white">Saved Dashboards</Link><ChevronRight className="h-3.5 w-3.5" />
          <span className="truncate text-white/90">{d.name}</span>
        </nav>
        <div className="relative flex flex-wrap items-start justify-between gap-4">
          <div className="min-w-0 max-w-3xl">
            <div className="mb-2 flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1 rounded-full bg-white/10 px-2 py-0.5 text-[11.5px] font-semibold text-white/90 ring-1 ring-inset ring-white/20"><LayoutDashboard className="h-3 w-3" />Dashboard · v{d.version}</span>
              <StagePill stage={d.data_stage && (d.data_stage.kind !== "raw" || d.data_stage.after || d.data_stage.counterpart) ? d.data_stage.kind : d.stage} dark />
              {d.access === "private" && <span className="inline-flex items-center gap-1 rounded-full bg-white/10 px-2 py-0.5 text-[11.5px] font-semibold text-white/90 ring-1 ring-inset ring-white/20"><Lock className="h-3 w-3" />Private</span>}
            </div>
            <h1 className="text-[26px] font-bold leading-tight tracking-[-0.025em] sm:text-[30px]">{d.name}</h1>
            {d.description && <p className="mt-1.5 text-[14px] leading-relaxed text-white/75">{d.description}</p>}
            <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1.5 text-[12.5px] text-white/70">
              {d.dataset && <span className="inline-flex items-center gap-1.5"><Database className="h-3.5 w-3.5" />{d.dataset.name} v{d.dataset.version}</span>}
              <span className="inline-flex items-center gap-1.5"><User className="h-3.5 w-3.5" />{d.owner?.name}</span>
              <span className="inline-flex items-center gap-1.5"><Clock className="h-3.5 w-3.5" />Refreshed {ago(d.last_refreshed_at)}</span>
              {d.auto_refresh_minutes ? <span className="inline-flex items-center gap-1.5"><RefreshCw className="h-3.5 w-3.5" />Every {d.auto_refresh_minutes} min</span> : null}
              <span className="inline-flex items-center gap-1.5"><Calendar className="h-3.5 w-3.5" />{v.period.label}</span>
            </div>
            {d.tags.length > 0 && <div className="mt-3 flex flex-wrap gap-1.5">{d.tags.map((t) => <span key={t} className="rounded-full bg-white/10 px-2 py-0.5 text-[11.5px] font-medium text-white/85 ring-1 ring-inset ring-white/15">{t}</span>)}</div>}
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button aria-label={d.starred ? "Remove from favorites" : "Add to favorites"} aria-pressed={d.starred} onClick={() => act("star", () => api("POST", `/api/autobi/dashboards/${id}/star`))}
              className={cx("press grid h-10 w-10 place-items-center rounded-xl bg-white/10 ring-1 ring-inset ring-white/20 hover:bg-white/20", d.starred ? "text-amber-300" : "text-white/80")}><Star className={cx("h-[18px] w-[18px]", d.starred && "fill-current")} /></button>
            <Button icon={RefreshCw} loading={busy === "refresh"} onClick={() => act("refresh", () => api("POST", `/api/autobi/dashboards/${id}/refresh`), "Refreshed; alert rules checked")}>Refresh</Button>
            <Button icon={Bell} onClick={() => setAlertsOpen(true)} disabled={!d.can_edit}>Alerts{spec.alerts?.length ? ` (${spec.alerts.length})` : ""}</Button>
            <Button icon={Download} loading={busy === "export"} onClick={exportPdf}>Export PDF</Button>
            <Button icon={Copy} onClick={() => act("dup", async () => { const c = await api<DashCard>("POST", `/api/autobi/dashboards/${id}/duplicate`, {}); nav(`/autobi/dashboards/${c.id}`); }, "Copied")}>Duplicate</Button>
            {d.can_edit && <Button icon={Wand2} loading={busy === "rebuild"} title="Pick the KPIs and charts afresh from the data, with the latest automatic design"
              onClick={() => { if (window.confirm("Rebuild this dashboard automatically? Its KPIs and charts are picked afresh from the data; the current layout is kept as a version you can restore.")) act("rebuild", () => api("POST", `/api/autobi/dashboards/${id}/rebuild`), "Rebuilt: the previous layout is saved as a version"); }}>Rebuild</Button>}
            {d.can_edit && <Button variant={edit ? "primary" : "secondary"} icon={edit ? Check : Pencil} onClick={() => setEdit((e) => !e)}>{edit ? "Done" : "Edit"}</Button>}
          </div>
        </div>
      </header>
      {d.data_stage && <DataStagePanel stage={d.data_stage} datasetId={d.dataset?.id || ""} canBuild={d.can_edit} />}
      <Section icon={Gauge} title="Key metrics" note={v.period.compare_label ? `${v.period.label}, compared with ${v.period.compare_label}` : v.period.label} />
      <FilterBar fields={d.fields} filters={v.filters} onChange={setFilters}
        right={filters && d.can_edit ? <Button onClick={saveFilters} loading={busy === "spec"}>Save filters as default</Button> : <span className="text-[12.5px] text-ink-500">{v.period.label}</span>} />
      {v.notices?.map((n) => <div key={n} role="status" className="mb-3 rounded-lg border border-sky-200 bg-sky-50 px-3 py-2 text-[13px] text-sky-800">{n}</div>)}
      {v.alerts.length > 0 && <div role="alert" className="mb-3 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-[13px] text-amber-800"><Bell className="mr-1.5 inline h-4 w-4" />{v.alerts.map((a: any) => a.message).join(" · ")}</div>}
      <KpiCards cards={v.kpis} compare={v.period.compare_label} loading={filtered.isFetching} />
      <Section icon={BarChart3} title="Charts" note={`${v.tiles.length} chart${v.tiles.length === 1 ? "" : "s"}${edit ? " · editing: rename, resize, reorder or remove" : ""}`} />
      <div className={cx("grid gap-4 transition-opacity md:grid-cols-2 xl:grid-cols-3", (filtered.isFetching || busy === "spec") && "opacity-70")}>
        {v.tiles.map((t, i) => (
          <Card key={t.id || i} className={cx("relative overflow-hidden", t.w === 2 && "md:col-span-2")} title={<span className="inline-flex items-center gap-2"><span aria-hidden className="h-3.5 w-1 rounded-full" style={{ background: ACCENTS[i % ACCENTS.length] }} />{t.title}</span>}
            action={<div className="flex items-center gap-1">
              {edit && t.types.length > 1 && <TypePicker types={t.types} value={t.type} onChange={(x) => retype(i, x)} />}
              {edit && <>
                <IconBtn label="Rename" onClick={() => retitle(i)}><Pencil className="h-3.5 w-3.5" /></IconBtn>
                {t.type === "gauge" && <IconBtn label="Set target" onClick={() => setTarget(i)}><Target className="h-3.5 w-3.5" /></IconBtn>}
                <IconBtn label={t.w === 2 ? "Make narrow" : "Make wide"} onClick={() => resize(i)}><span className="text-[11px] font-bold">{t.w === 2 ? "½" : "1"}</span></IconBtn>
                <IconBtn label="Move up" disabled={i === 0} onClick={() => moveTile(i, -1)}><ArrowUp className="h-3.5 w-3.5" /></IconBtn>
                <IconBtn label="Move down" disabled={i === v.tiles.length - 1} onClick={() => moveTile(i, 1)}><ArrowDown className="h-3.5 w-3.5" /></IconBtn>
                <IconBtn label="Remove" danger onClick={() => { if (window.confirm(`Remove "${t.title}"?`)) removeTile(i); }}><Trash2 className="h-3.5 w-3.5" /></IconBtn></>}
            </div>}>
            <BiChart chart={t} data={t.data} currency={d.currency} height={t.w === 2 ? 260 : 230} accent={ACCENTS[i % ACCENTS.length]} />
          </Card>
        ))}
        {!v.tiles.length && <Card className="md:col-span-2"><p className="text-[13px] text-ink-500">No charts yet: ask a question below and add the answer.</p></Card>}
      </div>
      <Section icon={Sparkles} title="Explore further" note="Ask a question in plain words, or start from an insight" />
      <div className="grid gap-4 xl:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
        <Card title={<span className="inline-flex items-center gap-2"><Sparkles className="h-4 w-4 text-violet-500" />Ask MLPilot AI</span>}
          action={d.can_edit ? <span className="text-[12px] text-ink-500">“Add to Dashboard” adds the chart here</span> : undefined}>
          <AskBox datasetId={d.dataset?.id || ""} filters={v.filters} currency={d.currency} suggestions={d.suggestions} inputRef={askRef}
            fixedDashboard={d.can_edit ? { id, name: d.name } : undefined} onAnswer={() => undefined} />
        </Card>
        <Card title="Insights"><InsightList insights={filtered.data?.insights || []} max={5}
          onAsk={(q) => { askRef.current?.focus(); window.dispatchEvent(new CustomEvent("mlp:bi-ask", { detail: q })); }} />
          {!filtered.data?.insights && <button onClick={() => setFilters(v.filters)} className="press mt-2 text-[13px] font-semibold text-brand-600 hover:underline">Find insights for this view</button>}</Card>
      </div>
      <AlertsModal open={alertsOpen} onClose={() => setAlertsOpen(false)} spec={spec} kpis={d.kpis} onSave={(alerts) => { setAlertsOpen(false); saveSpec({ ...spec, alerts }, "alert rules"); }} />
      <p className="mt-4 text-[12px] text-ink-500"><Link to="/autobi/dashboards" className="font-semibold text-brand-600 hover:underline">Back to saved dashboards</Link></p>
      <Toast message={toast?.text || null} tone={toast?.tone} onClose={() => setToast(null)} />
    </div>
  );
}

function IconBtn({ label, onClick, children, disabled, danger }: { label: string; onClick: () => void; children: React.ReactNode; disabled?: boolean; danger?: boolean }) {
  return <button aria-label={label} title={label} disabled={disabled} onClick={onClick}
    className={cx("press grid h-7 w-7 place-items-center rounded-md border border-line bg-white disabled:opacity-40", danger ? "text-red-600 hover:bg-red-50" : "text-ink-700 hover:bg-slate-50")}>{children}</button>;
}

const OPS = [{ v: "lt", l: "falls below" }, { v: "gt", l: "rises above" }, { v: "change_lt", l: "changes by less than (%)" }, { v: "change_gt", l: "changes by more than (%)" }];

function AlertsModal({ open, onClose, spec, kpis, onSave }: { open: boolean; onClose: () => void; spec: any; kpis: { id: string; label: string }[]; onSave: (a: any[]) => void }) {
  // change thresholds are fractions on the server (-0.1) and percent here (-10)
  const toUi = (a: any[]) => a.map((r) => ({ ...r, value: r.op?.startsWith("change") ? Math.round(r.value * 1000) / 10 : r.value }));
  const [rules, setRules] = useState<any[]>(toUi(spec.alerts || []));
  const [prevOpen, setPrevOpen] = useState(open);
  if (open !== prevOpen) { setPrevOpen(open); if (open) setRules(toUi(spec.alerts || [])); }
  const set = (i: number, k: string, val: any) => setRules((r) => r.map((x, j) => (j === i ? { ...x, [k]: val } : x)));
  return (
    <Modal title="Alert rules (AutoMonitor)" open={open} onClose={onClose} width={640}
      footer={<><Button onClick={onClose}>Cancel</Button><Button variant="primary" onClick={() => onSave(rules.map((r) => ({ ...r, value: r.op.startsWith("change") ? Number(r.value) / 100 : Number(r.value) })))}>Save rules</Button></>}>
      <p className="mb-3 text-[13px] text-ink-500">Checked on every refresh (and by auto refresh). A rule that trips opens an alert under Monitoring → Alerts & Incidents, once a day.</p>
      <div className="space-y-2">
        {rules.map((r, i) => (
          <div key={i} className="flex flex-wrap items-center gap-2 rounded-lg border border-line p-2 text-[13px]">
            <select aria-label="KPI" value={r.kpi} onChange={(e) => set(i, "kpi", e.target.value)} className="rounded-md border border-line px-1.5 py-1">{kpis.map((k) => <option key={k.id} value={k.id}>{k.label}</option>)}</select>
            <select aria-label="Condition" value={r.op} onChange={(e) => set(i, "op", e.target.value)} className="rounded-md border border-line px-1.5 py-1">{OPS.map((o) => <option key={o.v} value={o.v}>{o.l}</option>)}</select>
            <input aria-label="Threshold" type="number" value={r.value} onChange={(e) => set(i, "value", e.target.value)} className="w-28 rounded-md border border-line px-1.5 py-1" />
            <select aria-label="Severity" value={r.severity || "medium"} onChange={(e) => set(i, "severity", e.target.value)} className="rounded-md border border-line px-1.5 py-1">{["low", "medium", "high", "critical"].map((s) => <option key={s}>{s}</option>)}</select>
            <button onClick={() => setRules((x) => x.filter((_, j) => j !== i))} className="ml-auto text-[12.5px] font-semibold text-red-600 hover:underline">Remove</button>
          </div>
        ))}
        {!rules.length && <p className="text-[13px] text-ink-500">No rules yet.</p>}
        <Button onClick={() => setRules((x) => [...x, { kpi: kpis[0]?.id, op: "change_lt", value: -10, severity: "high" }])} disabled={!kpis.length}>Add a rule</Button>
      </div>
      <p className="mt-3 text-[12px] text-ink-500">Change thresholds are percent of the previous period: -10 means a drop of more than 10%.</p>
    </Modal>
  );
}
