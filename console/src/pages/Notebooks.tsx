import { Fragment, useCallback, useEffect, useRef, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { ArrowDown, ArrowUp, BookOpen, Check, ChevronsRight, CheckCheck, Code2, Cpu, Database, Eraser, FileUp, FlaskConical, Keyboard, ListTree, Loader2, Play, Plus, Power,
  RotateCcw, Save, Square, Trash2, Type, X } from "lucide-react";
import { api, useAction, useHub, wsPath } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { ago, dateTime, num } from "../lib/format";
import { useKernel, type Execution, type KernelState, type Output } from "../lib/kernel";
import { Badge, Button, Card, DataTable, Empty, ErrorBox, Loading, PageHeader, StatusBadge, cx } from "../components/ui";
import { Field, inputCls, Modal, Toast } from "../components/controls";
import { CodeArea, Markdown, Outputs } from "../components/notebook";

type Cell = { id: string; cell_type: "code" | "markdown" | "raw"; source: string; outputs?: Output[]; execution_count?: number | null; metadata?: any;
  _status?: Execution["status"]; _seconds?: number | null };

const uid = () => Math.random().toString(36).slice(2, 10);
const KSTATE: Record<KernelState, [string, string]> = { off: ["No kernel", "text-ink-500"], starting: ["Starting…", "text-amber-600"], idle: ["Idle", "text-green-600"],
  busy: ["Busy", "text-brand-600"], dead: ["Stopped", "text-red-600"], error: ["Error", "text-red-600"] };

export function NotebookList() {
  const nav = useNavigate();
  const { workspace } = useWorkspace();
  const list = useHub<any[]>("/api/workspaces/{ws}/notebooks");
  const ds = useHub<any[]>("/api/workspaces/{ws}/datasets");
  const [open, setOpen] = useState(false);
  const [f, setF] = useState({ name: "", experiment: "", dataset_id: "" });
  const [toast, setToast] = useState<string | null>(null);
  const create = useAction((body: any) => api("POST", wsPath(workspace, "/notebooks"), body));
  const importFile = async (file: File) => {
    try {
      const content = JSON.parse(await file.text());
      const r = await create.mutateAsync({ name: file.name.replace(/\.ipynb$/i, ""), content });
      nav(`/notebooks/${r.id}`);
    } catch (e: any) { setToast(e.message || "Couldn't import that file"); }
  };
  const latest = Object.values((ds.data || []).reduce((acc: any, d: any) => { if (!acc[d.name] || acc[d.name].version < d.version) acc[d.name] = d; return acc; }, {}));
  return (
    <>
      <PageHeader crumbs={[{ label: "Workspace" }, { label: "Notebooks" }]} title="Notebooks" subtitle="Python notebooks on the Hub, connected to your datasets and experiments."
        actions={<><label className="press inline-flex cursor-pointer items-center gap-2 whitespace-nowrap rounded-xl border border-line bg-white px-3.5 py-2 text-[14px] font-semibold shadow-sm hover:border-ink-300 hover:bg-ink-50 focus-within:ring-4 focus-within:ring-brand-500/20">
          <FileUp className="h-4 w-4" />Import .ipynb<input type="file" accept=".ipynb,application/json" className="sr-only" onChange={(e) => e.target.files?.[0] && importFile(e.target.files[0])} /></label>
          <Button variant="primary" icon={Plus} onClick={() => setOpen(true)}>New notebook</Button></>} />
      {list.isLoading ? <Loading /> : list.error ? <ErrorBox error={list.error} /> : (
        <Card>
          <DataTable rows={list.data || []} rowKey={(r: any) => r.id} onRowClick={(r: any) => nav(`/notebooks/${r.id}`)} empty="No notebooks yet. Create one, or import an .ipynb." columns={[
            { key: "n", header: "Notebook", render: (r: any) => <span className="flex items-center gap-2 font-medium text-brand-700"><BookOpen className="h-4 w-4" />{r.name}</span> },
            { key: "e", header: "Experiment", render: (r: any) => <span className="flex items-center gap-1.5"><FlaskConical className="h-3.5 w-3.5 text-violet-600" />{r.experiment}</span> },
            { key: "c", header: "Cells", align: "right", render: (r: any) => num(r.cells) },
            { key: "k", header: "Kernel", render: (r: any) => r.kernel ? <Badge tone={r.kernel.state === "busy" ? "blue" : "green"} dot>{r.kernel.state}</Badge> : <span className="text-ink-500">–</span> },
            { key: "u", header: "Last edited", render: (r: any) => <span>{ago(r.updated_at)}{r.updated_by ? ` by ${r.updated_by.name}` : ""}</span> },
            { key: "o", header: "Owner", render: (r: any) => r.created_by?.name || "–" }]} />
        </Card>
      )}
      <Modal open={open} onClose={() => setOpen(false)} title="New notebook" width={520}
        footer={<><Button onClick={() => setOpen(false)}>Cancel</Button><Button variant="primary" loading={create.isPending} disabled={!f.name.trim()}
          onClick={() => create.mutate({ name: f.name.trim(), experiment: f.experiment.trim() || null, dataset_id: f.dataset_id || null }, { onSuccess: (r: any) => nav(`/notebooks/${r.id}`) })}>Create</Button></>}>
        <div className="space-y-3">
          <Field label="Name" required><input className={inputCls} value={f.name} onChange={(e) => setF({ ...f, name: e.target.value })} placeholder="churn exploration" autoFocus /></Field>
          <Field label="Experiment" hint="Runs logged from this notebook go here (defaults to the notebook name)"><input className={inputCls} value={f.experiment} onChange={(e) => setF({ ...f, experiment: e.target.value })} /></Field>
          <Field label="Start from a dataset" hint="Adds cells that load and profile it"><select className={inputCls} value={f.dataset_id} onChange={(e) => setF({ ...f, dataset_id: e.target.value })}>
            <option value="">None</option>{latest.map((d: any) => <option key={d.id} value={d.id}>{d.name} (v{d.version}, {num(d.rows)} rows)</option>)}</select></Field>
          {create.error && <p className="text-[13px] text-red-600">{create.error.message}</p>}
        </div>
      </Modal>
      <Toast message={toast} tone="red" onClose={() => setToast(null)} />
    </>
  );
}

export function NotebookEditor() {
  const { id = "" } = useParams();
  const nb = useHub<any>(`/api/notebooks/${id}`, undefined, { refetchOnWindowFocus: false });
  if (nb.isLoading) return <Loading />;
  if (nb.error) return <ErrorBox error={nb.error} />;
  return <Editor key={id} nb={nb.data} reload={() => nb.refetch()} />;
}

function Editor({ nb, reload }: { nb: any; reload: () => void }) {
  const nav = useNavigate();
  const { role } = useWorkspace();
  const canEdit = role !== "viewer";
  const [cells, setCells] = useState<Cell[]>(() => (nb.content?.cells || []).map((c: any) => ({ ...c, id: c.id || uid() })));
  const [name, setName] = useState(nb.name);
  const [active, setActive] = useState(0);
  const [editing, setEditing] = useState<string | null>(null);     // the text cell being edited (others render)
  const [dirty, setDirty] = useState(false);
  const [saving, setSaving] = useState(false);
  const [savedAt, setSavedAt] = useState<string | null>(nb.updated_at);
  const [toast, setToast] = useState<{ m: string; tone?: "green" | "red" } | null>(null);
  const [comp, setComp] = useState<{ cell: string; matches: string[]; apply: (m: string) => void } | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const k = useKernel(nb.id, nb.kernel);
  const cellsRef = useRef(cells);
  cellsRef.current = cells;
  const stopAll = useRef(false);

  const update = (cid: string, patch: Partial<Cell>) => { setCells((cs) => cs.map((c) => (c.id === cid ? { ...c, ...patch } : c))); };
  const edit = (cid: string, patch: Partial<Cell>) => { update(cid, patch); setDirty(true); };

  const save = useCallback(async (quiet = false) => {
    if (!canEdit) return;
    setSaving(true);
    try {
      const content = { ...nb.content, cells: cellsRef.current.map(({ _status, _seconds, ...c }) => c) };
      const r = await api("PUT", `/api/notebooks/${nb.id}`, { content, name: name.trim() || nb.name });
      setDirty(false); setSavedAt(r.updated_at);
      if (!quiet) setToast({ m: "Saved" });
    } catch (e: any) { setToast({ m: e.message, tone: "red" }); } finally { setSaving(false); }
  }, [nb, name, canEdit]);

  useEffect(() => { if (!dirty) return; const t = setTimeout(() => save(true), 2500); return () => clearTimeout(t); }, [dirty, cells, save]);
  useEffect(() => {
    const h = (e: KeyboardEvent) => { if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") { e.preventDefault(); save(); } };
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  }, [save]);

  const runCell = async (cid: string): Promise<boolean> => {
    const c = cellsRef.current.find((x) => x.id === cid);
    if (!c || c.cell_type !== "code" || !c.source.trim()) return true;
    update(cid, { _status: "queued", outputs: [] });
    try {
      const ex = await k.execute(c.source, (e) => update(cid, { outputs: e.outputs, _status: e.status, execution_count: e.execution_count ?? c.execution_count, _seconds: e.seconds }));
      update(cid, { outputs: ex.outputs, _status: ex.status, execution_count: ex.execution_count, _seconds: ex.seconds });
      setDirty(true);
      return ex.status === "ok";
    } catch (e: any) {
      update(cid, { _status: "error", outputs: [{ output_type: "error", ename: "Kernel", evalue: e.message, traceback: [e.message] }] });
      return false;
    }
  };
  const runAndNext = async (i: number) => {
    const c = cellsRef.current[i];
    setEditing(null);
    if (i + 1 >= cellsRef.current.length) addCell(i, "code");
    setActive(i + 1);
    if (c.cell_type === "code") await runCell(c.id);
  };
  const runAll = async (from = 0) => {
    stopAll.current = false;
    for (const c of cellsRef.current.slice(from)) {
      if (stopAll.current) break;
      if (c.cell_type !== "code") continue;
      const ok = await runCell(c.id);
      if (!ok) { setToast({ m: "Stopped at a cell that raised an error", tone: "red" }); break; }
    }
  };
  const addCell = (after: number, type: Cell["cell_type"]) => {
    const cell: Cell = { id: uid(), cell_type: type, source: "", metadata: {}, ...(type === "code" ? { outputs: [], execution_count: null } : {}) };
    setCells((cs) => [...cs.slice(0, after + 1), cell, ...cs.slice(after + 1)]);
    setActive(after + 1); setDirty(true);
    if (type === "markdown") setEditing(cell.id);
  };
  const move = (i: number, d: number) => {
    setCells((cs) => { const j = i + d; if (j < 0 || j >= cs.length) return cs; const n = [...cs]; [n[i], n[j]] = [n[j], n[i]]; return n; });
    setActive(i + d); setDirty(true);
  };
  const del = (i: number) => { setCells((cs) => cs.filter((_, j) => j !== i)); setDirty(true); setActive(Math.max(0, i - 1)); };
  const insertLoad = (d: any) => {
    const code = `df_${d.name.replace(/[^A-Za-z0-9_]/g, "_")} = hub.dataset(ws, ${JSON.stringify(d.name)})  # v${d.version}\ndf_${d.name.replace(/[^A-Za-z0-9_]/g, "_")}.head()`;
    const cell: Cell = { id: uid(), cell_type: "code", source: code, outputs: [], execution_count: null, metadata: {} };
    setCells((cs) => [...cs.slice(0, active + 1), cell, ...cs.slice(active + 1)]);
    setActive(active + 1); setDirty(true);
  };
  const completeFor = (cid: string) => async (code: string, cursor: number, apply: (s: number, e: number, t: string) => void) => {
    if (!k.sid) { setToast({ m: "Start the kernel (run a cell) to get completions" }); return; }
    const r = await k.complete(code, cursor);
    if (r.matches.length === 1) apply(r.cursor_start, r.cursor_end, r.matches[0]);
    else if (r.matches.length > 1) setComp({ cell: cid, matches: r.matches, apply: (m) => { apply(r.cursor_start, r.cursor_end, m); setComp(null); } });
  };

  const datasets = useHub<any[]>("/api/workspaces/{ws}/datasets");
  const latest = Object.values((datasets.data || []).reduce((acc: any, d: any) => { if (!acc[d.name] || acc[d.name].version < d.version) acc[d.name] = d; return acc; }, {})) as any[];
  const [label] = KSTATE[k.state];
  const [panel, setPanel] = useState<Panel | null>("toc");
  const lastRun = cells.reduce((m, c) => Math.max(m, c.execution_count || 0), 0);
  const toc = cells.flatMap((c) => c.cell_type !== "markdown" ? [] : c.source.split("\n").map((l) => /^(#{1,3})\s+(.+)/.exec(l)).filter(Boolean)
    .map((m) => ({ id: c.id, level: m![1].length, text: m![2].replace(/[*`]/g, "").replace(/(^|[^A-Za-z0-9])_([^_]+)_(?![A-Za-z0-9])/g, "$1$2") })));
  const goTo = (cid: string) => { const i = cellsRef.current.findIndex((c) => c.id === cid); if (i >= 0) setActive(i); document.getElementById(`cell-${cid}`)?.scrollIntoView({ behavior: "smooth", block: "center" }); };
  const clearOutputs = () => { setCells((cs) => cs.map((c) => (c.cell_type === "code" ? { ...c, outputs: [], execution_count: null, _status: undefined, _seconds: null } : c))); setDirty(true); };
  const runOnly = async (cs: Cell[]) => { stopAll.current = false; for (const c of cs) { if (stopAll.current) break; if (c.cell_type !== "code") continue; if (!(await runCell(c.id))) { setToast({ m: "Stopped at a cell that raised an error", tone: "red" }); break; } } };
  const downloadIpynb = async () => {
    await save(true);
    const r = await fetch(`/api/notebooks/${nb.id}/ipynb`, { headers: { Authorization: `Bearer ${sessionStorage.getItem("ach_token")}` } });
    const url = URL.createObjectURL(await r.blob()); const a = document.createElement("a"); a.href = url; a.download = `${name || "notebook"}.ipynb`; a.click(); URL.revokeObjectURL(url);
  };
  const toggleType = (c: Cell) => edit(c.id, c.cell_type === "code" ? { cell_type: "markdown", outputs: undefined, execution_count: undefined } : { cell_type: "code", outputs: [], execution_count: null });
  const cur = cells[active];
  const noRun = !canEdit || !nb.kernels_enabled;
  const menus: MenuDef[] = [
    { label: "File", items: [{ label: "Save", hint: "Ctrl+S", onClick: () => save(), disabled: !canEdit }, { label: "Download .ipynb", onClick: downloadIpynb }, "-",
      { label: "All notebooks", onClick: () => nav("/notebooks") }, { label: "Open the experiment", onClick: () => nav(`/experiments?experiment=${encodeURIComponent(nb.experiment)}`) }, "-",
      { label: "Delete notebook", danger: true, disabled: !canEdit, onClick: () => setConfirmDelete(true) }] },
    { label: "Edit", items: [{ label: "Move cell up", disabled: !canEdit || active === 0, onClick: () => move(active, -1) }, { label: "Move cell down", disabled: !canEdit || active >= cells.length - 1, onClick: () => move(active, 1) },
      { label: cur?.cell_type === "code" ? "Change to text cell" : "Change to code cell", disabled: !canEdit || !cur, onClick: () => cur && toggleType(cur) },
      { label: "Delete cell", danger: true, disabled: !canEdit || !cur, onClick: () => del(active) }, "-", { label: "Clear all outputs", disabled: !canEdit, onClick: clearOutputs }] },
    { label: "View", items: (Object.keys(PANELS) as Panel[]).map((p) => ({ label: `${panel === p ? "Hide" : "Show"} ${PANELS[p].label.toLowerCase()}`, onClick: () => setPanel(panel === p ? null : p) })) },
    { label: "Insert", items: [{ label: "Code cell", hint: "below", disabled: !canEdit, onClick: () => addCell(active, "code") }, { label: "Text cell", hint: "below", disabled: !canEdit, onClick: () => addCell(active, "markdown") },
      { label: "Load a dataset…", disabled: !canEdit, onClick: () => setPanel("data") }] },
    { label: "Runtime", items: [{ label: "Run all", hint: "Ctrl+F9", disabled: noRun, onClick: () => runAll(0) }, { label: "Run the selected cell", hint: "Ctrl+Enter", disabled: noRun || !cur, onClick: () => cur && runCell(cur.id) },
      { label: "Run before", disabled: noRun, onClick: () => runOnly(cellsRef.current.slice(0, active)) }, { label: "Run selected and after", disabled: noRun, onClick: () => runAll(active) }, "-",
      { label: "Interrupt execution", disabled: k.state !== "busy", onClick: () => { stopAll.current = true; k.action("interrupt"); } },
      { label: "Restart runtime", disabled: !k.sid, onClick: () => k.action("restart").then(() => setToast({ m: "Runtime restarted: variables are cleared" })) },
      { label: "Restart and run all", disabled: noRun || !k.sid, onClick: () => k.action("restart").then(() => runAll(0)) }, "-",
      { label: "Disconnect and delete runtime", danger: true, disabled: !k.sid, onClick: () => k.action("shutdown") }] },
    { label: "Help", items: [{ label: "Keyboard shortcuts", onClick: () => setPanel("keys") }] },
  ];
  useEffect(() => {
    const h = (e: KeyboardEvent) => { if (e.ctrlKey && e.key === "F9") { e.preventDefault(); if (!noRun) runAll(0); } };
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  });

  return (
    <div className="-mx-1">
      {/* ── header: name, menus, runtime ─────────────────────────────────────────── */}
      <div className="z-30 mb-3 rounded-2xl md:sticky md:top-[68px] border border-line bg-white/95 shadow-card backdrop-blur">
        <div className="flex flex-wrap items-center gap-3 px-3.5 pt-3">
          <button aria-label="All notebooks" title="All notebooks" onClick={() => nav("/notebooks")}
            className="press grid h-10 w-10 shrink-0 place-items-center rounded-xl bg-gradient-to-br from-amber-400 to-orange-500 text-white shadow-lg shadow-orange-500/30"><BookOpen className="h-5 w-5" /></button>
          <div className="min-w-0 flex-1">
            <div className="flex min-w-0 items-center gap-2">
              <input aria-label="Notebook name" value={name} readOnly={!canEdit} onChange={(e) => { setName(e.target.value); setDirty(true); }}
                className="min-w-0 max-w-[460px] flex-1 truncate rounded-md border border-transparent bg-transparent px-1 py-0.5 text-[18px] font-semibold text-ink-900 hover:border-line focus:border-brand-500 focus:outline-none" />
              <span className="hidden shrink-0 font-mono text-[12px] text-ink-400 sm:inline">.ipynb</span>
              <span className={cx("hidden shrink-0 items-center gap-1 text-[12px] md:inline-flex", dirty ? "text-amber-600" : "text-ink-500")}>
                {saving ? <><Loader2 className="h-3 w-3 animate-spin" />Saving…</> : dirty ? "Unsaved changes" : savedAt ? <><CheckCheck className="h-3.5 w-3.5" />Saved {ago(savedAt)}</> : ""}</span>
            </div>
            <MenuBar menus={menus} />
          </div>
          <div className="flex shrink-0 items-center gap-2">
            <RuntimeChip state={k.state} label={label} enabled={nb.kernels_enabled} />
            <Button className="!py-1.5" icon={Save} disabled={!canEdit || !dirty} loading={saving} onClick={() => save()}>Save</Button>
          </div>
        </div>
        <div className="mt-2 flex flex-wrap items-center gap-1 border-t border-line px-2.5 py-1.5">
          <ToolBtn icon={Plus} label="Code" onClick={() => addCell(active, "code")} disabled={!canEdit} />
          <ToolBtn icon={Plus} label="Text" onClick={() => addCell(active, "markdown")} disabled={!canEdit} />
          <span className="mx-1.5 h-5 w-px bg-line" />
          <ToolBtn icon={ChevronsRight} label="Run all" onClick={() => runAll(0)} disabled={noRun} />
          <ToolBtn icon={Square} label="Interrupt" onClick={() => { stopAll.current = true; k.action("interrupt"); }} disabled={k.state !== "busy"} />
          <ToolBtn icon={RotateCcw} label="Restart" onClick={() => k.action("restart").then(() => setToast({ m: "Runtime restarted: variables are cleared" }))} disabled={!k.sid} />
          <ToolBtn icon={Eraser} label="Clear outputs" onClick={clearOutputs} disabled={!canEdit} />
          <span className="ml-auto hidden items-center gap-3 pr-1 text-[12px] text-ink-500 lg:flex"><span><kbd className="kbd">Shift</kbd>+<kbd className="kbd">Enter</kbd> run & next</span><span><kbd className="kbd">Ctrl</kbd>+<kbd className="kbd">Enter</kbd> run</span></span>
        </div>
      </div>
      {!nb.kernels_enabled && <div className="mb-3 flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-[13px] text-amber-900">
        <Power className="mt-0.5 h-4 w-4 shrink-0" /><span>Runtimes are off on this Hub, so cells can be edited but not run. An operator turns them on by starting the Hub with <code className="rounded bg-amber-100 px-1">AC_HUB_NOTEBOOKS=1</code>.</span></div>}
      {k.error && <div role="alert" className="mb-3 rounded-xl bg-red-50 px-3.5 py-2.5 text-[13px] text-red-700">{k.error}</div>}

      <div className="flex items-start gap-3">
        {/* ── left rail + side panel ─────────────────────────────────────────────── */}
        <nav aria-label="Notebook panels" className="sticky top-[206px] hidden shrink-0 flex-col gap-1 rounded-2xl border border-line bg-white p-1.5 shadow-card md:flex">
          {(Object.keys(PANELS) as Panel[]).map((p) => { const P = PANELS[p]; return (
            <button key={p} aria-label={P.label} title={P.label} aria-pressed={panel === p} onClick={() => setPanel(panel === p ? null : p)}
              className={cx("press grid h-9 w-9 place-items-center rounded-xl", panel === p ? "bg-brand-50 text-brand-700 ring-1 ring-inset ring-brand-200" : "text-ink-500 hover:bg-slate-100 hover:text-ink-900")}><P.icon className="h-[18px] w-[18px]" /></button>); })}
        </nav>
        {panel && (
          <aside aria-label={PANELS[panel].label} className="sticky top-[206px] hidden max-h-[calc(100vh-226px)] w-[260px] shrink-0 overflow-y-auto rounded-2xl border border-line bg-white p-3.5 shadow-card lg:block">
            <div className="mb-2.5 flex items-center justify-between"><h2 className="text-[13.5px] font-bold text-ink-900">{PANELS[panel].label}</h2>
              <button aria-label="Close panel" onClick={() => setPanel(null)} className="rounded-md p-1 text-ink-400 hover:bg-slate-100 hover:text-ink-900"><X className="h-4 w-4" /></button></div>
            {panel === "toc" && (toc.length ? <ul className="space-y-0.5 text-[13px]">{toc.map((t, i) => (
              <li key={i}><button onClick={() => goTo(t.id)} style={{ paddingLeft: 8 + (t.level - 1) * 14 }} className={cx("w-full truncate rounded-lg py-1 pr-2 text-left hover:bg-slate-50", t.level === 1 ? "font-semibold text-ink-900" : "text-ink-700",
                cells[active]?.id === t.id && "bg-brand-50 text-brand-700")}>{t.text}</button></li>))}</ul>
              : <p className="text-[12.5px] text-ink-500">Headings in text cells (<code>#</code>, <code>##</code>, <code>###</code>) show up here, so you can jump between sections.</p>)}
            {panel === "data" && (latest.length ? <ul className="space-y-1 text-[13px]">{latest.map((d) => (
              <li key={d.id} className="flex items-center gap-2 rounded-lg px-1.5 py-1.5 hover:bg-slate-50"><Database className="h-3.5 w-3.5 shrink-0 text-brand-600" />
                <span className="min-w-0 flex-1"><span className="block truncate font-medium text-ink-900">{d.name}</span><span className="text-[11.5px] text-ink-500">v{d.version} · {num(d.rows)} rows</span></span>
                {canEdit && <button className="shrink-0 rounded-md px-1.5 py-0.5 text-[12px] font-semibold text-brand-600 hover:bg-brand-50" onClick={() => insertLoad(d)}>Insert</button>}</li>))}</ul>
              : <Empty>No datasets yet.</Empty>)}
            {panel === "runs" && (nb.runs?.length ? <ul className="space-y-2 text-[13px]">{nb.runs.slice(0, 12).map((r: any) => (
              <li key={r.id} className="rounded-lg border border-line px-2.5 py-2"><div className="flex items-center justify-between gap-2"><b className="truncate">{r.name}</b><StatusBadge status={r.status === "finished" ? "completed" : r.status} /></div>
                <div className="text-[11.5px] text-ink-500">{dateTime(r.started_at)}</div></li>))}
              <li><button className="text-[12.5px] font-semibold text-brand-600 hover:underline" onClick={() => nav(`/experiments?experiment=${encodeURIComponent(nb.experiment)}`)}>Open {nb.experiment} →</button></li></ul>
              : <p className="text-[12.5px] text-ink-600">Use <code className="rounded bg-slate-100 px-1">with hub.run(ws, name="…") as run:</code> in a cell. Runs land in <b>{nb.experiment}</b>, tagged with this notebook. <button className="font-semibold text-brand-700 hover:underline" onClick={reload}>Refresh</button></p>)}
            {panel === "keys" && <dl className="grid grid-cols-[auto_1fr] items-center gap-x-3 gap-y-2 text-[12.5px]">
              {[["Shift+Enter", "Run, then move on"], ["Ctrl+Enter", "Run the cell"], ["Ctrl+F9", "Run all"], ["Tab", "Complete or indent"], ["Ctrl+S", "Save (it also saves itself)"], ["Double-click", "Edit a text cell"]].map(([key, what]) => (
                <Fragment key={key}><dt className="whitespace-nowrap">{key.split("+").map((x, i) => <Fragment key={x}>{i > 0 && "+"}<kbd className="kbd">{x}</kbd></Fragment>)}</dt><dd className="text-ink-700">{what}</dd></Fragment>))}</dl>}
          </aside>
        )}

        {/* ── cells ─────────────────────────────────────────────────────────────── */}
        <div className="min-w-0 flex-1 rounded-2xl border border-line bg-white px-2 py-3 shadow-card sm:px-4">
          {canEdit && <Inserter onCode={() => addCell(-1, "code")} onText={() => addCell(-1, "markdown")} always={!cells.length} />}
          {cells.map((c, i) => {
            const isActive = i === active;
            const running = c._status === "running" || c._status === "queued";
            return (
              <Fragment key={c.id}>
                <div id={`cell-${c.id}`} onClick={() => { setActive(i); if (editing && editing !== c.id) setEditing(null); }}
                  className={cx("group/cell relative rounded-xl border transition-shadow", isActive ? "border-line bg-white shadow-[0_2px_10px_rgba(15,23,42,0.08)]" : "border-transparent hover:border-line/70")}>
                  {isActive && <span aria-hidden className="absolute -left-px bottom-2 top-2 w-[3px] rounded-full bg-brand-500" />}
                  {canEdit && (
                    <div className={cx("absolute -top-3.5 right-3 z-10 flex items-center gap-0.5 rounded-lg border border-line bg-white p-0.5 shadow-md transition-opacity", isActive ? "opacity-100" : "pointer-events-none opacity-0 group-hover/cell:pointer-events-auto group-hover/cell:opacity-100")}>
                      <CellBtn label="Move up" disabled={i === 0} onClick={() => move(i, -1)}><ArrowUp className="h-3.5 w-3.5" /></CellBtn>
                      <CellBtn label="Move down" disabled={i === cells.length - 1} onClick={() => move(i, 1)}><ArrowDown className="h-3.5 w-3.5" /></CellBtn>
                      <CellBtn label={c.cell_type === "code" ? "Change to text" : "Change to code"} onClick={() => toggleType(c)}>{c.cell_type === "code" ? <Type className="h-3.5 w-3.5" /> : <Code2 className="h-3.5 w-3.5" />}</CellBtn>
                      {c.cell_type === "code" && <CellBtn label="Clear output" onClick={() => edit(c.id, { outputs: [], _seconds: null, _status: undefined })}><Eraser className="h-3.5 w-3.5" /></CellBtn>}
                      <span className="mx-0.5 h-4 w-px bg-line" />
                      <CellBtn label="Delete cell" danger onClick={() => del(i)}><Trash2 className="h-3.5 w-3.5" /></CellBtn>
                    </div>
                  )}
                  <div className="flex gap-2 py-2 pl-1.5 pr-2.5">
                    <div className="flex w-11 shrink-0 flex-col items-center pt-0.5">
                      {c.cell_type === "code" ? (
                        <>
                          <button aria-label={running ? "Running" : "Run cell"} title="Run cell (Ctrl+Enter)" disabled={noRun} onClick={(e) => { e.stopPropagation(); runCell(c.id); }}
                            className={cx("press relative grid h-8 w-8 place-items-center rounded-full transition-colors disabled:cursor-not-allowed",
                              running ? "text-brand-600" : isActive ? "bg-ink-900 text-white hover:bg-brand-600" : "text-ink-500 hover:bg-ink-900 hover:text-white")}>
                            {running ? <><span className="absolute inset-0 animate-spin rounded-full border-2 border-brand-200 border-t-brand-600" /><Square className="h-3 w-3 fill-current" /></>
                              : isActive ? <Play className="ml-0.5 h-3.5 w-3.5 fill-current" />
                              : <><span className="font-mono text-[11.5px] group-hover/cell:hidden">[{c.execution_count ?? " "}]</span><Play className="ml-0.5 hidden h-3.5 w-3.5 fill-current group-hover/cell:block" /></>}
                          </button>
                          {c._seconds != null && !running && (
                            <span className={cx("mt-1 flex items-center gap-0.5 font-mono text-[10.5px]", c._status === "ok" ? "text-emerald-600" : "text-red-600")} title={`${c._status} in ${c._seconds.toFixed(2)}s`}>
                              {c._status === "ok" ? <Check className="h-3 w-3" /> : <X className="h-3 w-3" />}{c._seconds < 10 ? c._seconds.toFixed(1) : Math.round(c._seconds)}s</span>)}
                          {c._seconds == null && !running && isActive && c.execution_count != null && <span className="mt-1 font-mono text-[10.5px] text-ink-400">[{c.execution_count}]</span>}
                        </>
                      ) : <span className="mt-1.5 grid h-6 w-6 place-items-center rounded-md text-ink-400"><Type className="h-3.5 w-3.5" /></span>}
                    </div>
                    <div className="min-w-0 flex-1">
                      {c.cell_type === "markdown" && editing !== c.id ? (
                        <div className="min-h-[28px] cursor-text rounded-lg px-2 py-1" title="Double-click to edit" onDoubleClick={() => canEdit && setEditing(c.id)}>
                          {c.source.trim() ? <Markdown text={c.source} /> : <span className="text-[13.5px] italic text-ink-400">Double-click to write text (Markdown)</span>}</div>
                      ) : c.cell_type === "markdown" ? (
                        <div className="grid gap-2 lg:grid-cols-2">
                          <div className="rounded-lg border border-line bg-[#fbfbfd] px-3 py-2 focus-within:border-brand-400 focus-within:ring-4 focus-within:ring-brand-500/10">
                            <CodeArea value={c.source} readOnly={!canEdit} autoFocus placeholder="# A heading, **bold**, a list…" onChange={(v) => edit(c.id, { source: v })}
                              onRun={() => setEditing(null)} onRunNext={() => runAndNext(i)} /></div>
                          <div className="rounded-lg border border-dashed border-line px-3 py-2"><div className="mb-1 text-[10.5px] font-semibold uppercase tracking-wide text-ink-400">Preview</div>
                            {c.source.trim() ? <Markdown text={c.source} /> : <span className="text-[13px] text-ink-400">Nothing yet</span>}</div>
                        </div>
                      ) : (
                        <div className={cx("rounded-lg border bg-[#f8f9fb] px-3 py-2.5 transition-colors", isActive ? "border-slate-300 focus-within:border-brand-400 focus-within:bg-white focus-within:ring-4 focus-within:ring-brand-500/10" : "border-transparent")}>
                          <CodeArea value={c.source} readOnly={!canEdit} autoFocus={isActive && !c.source} highlight minRows={1}
                            placeholder="Start coding. Shift+Enter runs the cell and moves on; Tab completes"
                            onChange={(v) => edit(c.id, { source: v })} onRun={() => runCell(c.id)} onRunNext={() => runAndNext(i)} onComplete={completeFor(c.id)} />
                        </div>
                      )}
                      {comp?.cell === c.id && (
                        <div className="pop mt-1 max-h-48 w-72 overflow-auto rounded-xl border border-line bg-white py-1 shadow-xl" style={{ ["--origin" as any]: "top left" }}>
                          {comp.matches.map((m) => <button key={m} onClick={() => comp.apply(m)} className="block w-full px-3 py-1 text-left font-mono text-[12.5px] hover:bg-brand-50">{m}</button>)}
                          <button onClick={() => setComp(null)} className="block w-full px-3 py-1 text-left text-[12px] text-ink-500 hover:bg-slate-50">Close</button>
                        </div>
                      )}
                      {c.cell_type === "code" && (c.outputs?.length || 0) > 0 && (
                        <div className="relative mt-1.5 max-h-[640px] overflow-auto rounded-lg px-1 py-1.5"><Outputs outputs={c.outputs || []} /></div>)}
                    </div>
                  </div>
                </div>
                {canEdit && <Inserter onCode={() => addCell(i, "code")} onText={() => addCell(i, "markdown")} />}
              </Fragment>
            );
          })}
          {!cells.length && <p className="py-8 text-center text-[13.5px] text-ink-500">This notebook is empty. Add a code or text cell to begin.</p>}
        </div>
      </div>

      {/* ── status bar ──────────────────────────────────────────────────────────── */}
      <div className="z-20 mt-3 flex flex-wrap md:sticky md:bottom-0 items-center gap-x-4 gap-y-1 rounded-xl border border-line bg-white/95 px-3.5 py-1.5 text-[12px] text-ink-500 shadow-card backdrop-blur">
        <span className="inline-flex items-center gap-1.5"><span className={cx("h-2 w-2 rounded-full", k.state === "idle" ? "bg-emerald-500" : k.state === "busy" || k.state === "starting" ? "animate-pulse bg-brand-500" : k.state === "off" ? "bg-slate-300" : "bg-red-500")} />Python 3 · {label}</span>
        <span>{cells.length} cell{cells.length === 1 ? "" : "s"}</span>
        {cells.length > 0 && <span>Cell {Math.min(active, cells.length - 1) + 1} selected</span>}
        {lastRun > 0 && <span>Last run [{lastRun}]</span>}
        <span className="inline-flex items-center gap-1"><FlaskConical className="h-3 w-3 text-violet-500" />{nb.experiment}</span>
        <span className="ml-auto">{saving ? "Saving…" : dirty ? "Unsaved changes" : savedAt ? `All changes saved ${ago(savedAt)}` : ""}</span>
      </div>

      <Modal open={confirmDelete} onClose={() => setConfirmDelete(false)} title="Delete this notebook?" width={420}
        footer={<><Button onClick={() => setConfirmDelete(false)}>Cancel</Button><Button variant="danger-solid" onClick={async () => { await api("DELETE", `/api/notebooks/${nb.id}`); nav("/notebooks"); }}>Delete</Button></>}>
        <p className="text-[14px]">“{nb.name}” and its saved outputs will be deleted, and its runtime stopped. Runs it logged stay in the experiment. This can't be undone.</p>
      </Modal>
      {toast && <Toast message={toast.m} tone={toast.tone} onClose={() => setToast(null)} />}
    </div>
  );
}

type Panel = "toc" | "data" | "runs" | "keys";
const PANELS: Record<Panel, { label: string; icon: typeof ListTree }> = {
  toc: { label: "Table of contents", icon: ListTree }, data: { label: "Datasets", icon: Database },
  runs: { label: "Runs", icon: FlaskConical }, keys: { label: "Keyboard shortcuts", icon: Keyboard },
};

type MenuItem = { label: string; hint?: string; onClick: () => void; disabled?: boolean; danger?: boolean } | "-";
type MenuDef = { label: string; items: MenuItem[] };

/** File / Edit / View … menus: click to open, hover to move between them, Esc or a click outside closes. */
function MenuBar({ menus }: { menus: MenuDef[] }) {
  const [open, setOpen] = useState<string | null>(null);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const out = (e: MouseEvent) => { if (!ref.current?.contains(e.target as Node)) setOpen(null); };
    const key = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(null); };
    document.addEventListener("mousedown", out); document.addEventListener("keydown", key);
    return () => { document.removeEventListener("mousedown", out); document.removeEventListener("keydown", key); };
  }, [open]);
  return (
    <div ref={ref} role="menubar" aria-label="Notebook menu" className="-ml-1 flex flex-wrap items-center">
      {menus.map((m) => (
        <div key={m.label} className="relative">
          <button role="menuitem" aria-haspopup="menu" aria-expanded={open === m.label} onClick={() => setOpen((o) => (o === m.label ? null : m.label))}
            onMouseEnter={() => open && setOpen(m.label)}
            className={cx("rounded-md px-2 py-1 text-[13px] text-ink-700 hover:bg-slate-100 hover:text-ink-900", open === m.label && "bg-slate-100 text-ink-900")}>{m.label}</button>
          {open === m.label && (
            <div role="menu" aria-label={m.label} className="pop absolute left-0 top-full z-40 mt-1 min-w-[240px] rounded-xl border border-line bg-white py-1.5 shadow-xl" style={{ ["--origin" as any]: "top left" }}>
              {m.items.map((it, i) => it === "-" ? <div key={i} className="my-1 h-px bg-line" /> : (
                <button key={it.label} role="menuitem" disabled={it.disabled} onClick={() => { setOpen(null); it.onClick(); }}
                  className={cx("flex w-full items-center justify-between gap-6 px-3.5 py-1.5 text-left text-[13px] disabled:cursor-not-allowed disabled:opacity-40", it.danger ? "text-red-600 hover:bg-red-50" : "text-ink-800 hover:bg-brand-50")}>
                  <span>{it.label}</span>{it.hint && <span className="text-[11.5px] text-ink-400">{it.hint}</span>}</button>))}
            </div>
          )}
        </div>
      ))}
    </div>
  );
}

function RuntimeChip({ state, label, enabled }: { state: KernelState; label: string; enabled: boolean }) {
  const on = state === "idle" || state === "busy";
  const tone = !enabled ? "bg-slate-100 text-ink-500 ring-line" : on ? "bg-emerald-50 text-emerald-700 ring-emerald-200" : state === "starting" ? "bg-amber-50 text-amber-700 ring-amber-200"
    : state === "off" ? "bg-slate-50 text-ink-700 ring-line" : "bg-red-50 text-red-700 ring-red-200";
  return (
    <span className={cx("hidden items-center gap-2 rounded-xl px-2.5 py-1.5 text-[12.5px] font-semibold ring-1 ring-inset sm:inline-flex", tone)} title={enabled ? "The Python runtime for this notebook" : "Runtimes are off on this Hub"}>
      {state === "busy" || state === "starting" ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Cpu className="h-3.5 w-3.5" />}
      <span className="flex flex-col leading-tight"><span>{!enabled ? "Runtime off" : on ? "Connected" : state === "off" ? "Not connected" : label}</span>
        <span className="text-[10.5px] font-medium opacity-75">Python 3 · MLPilot{on ? ` · ${label.toLowerCase()}` : state === "off" && enabled ? " · starts on first run" : ""}</span></span>
    </span>
  );
}

function ToolBtn({ icon: Icon, label, onClick, disabled }: { icon: typeof Plus; label: string; onClick: () => void; disabled?: boolean }) {
  return <button onClick={onClick} disabled={disabled}
    className="press inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[13px] font-medium text-ink-700 hover:bg-slate-100 hover:text-ink-900 disabled:cursor-not-allowed disabled:opacity-40"><Icon className="h-4 w-4" />{label}</button>;
}

function CellBtn({ label, onClick, children, disabled, danger }: { label: string; onClick: () => void; children: React.ReactNode; disabled?: boolean; danger?: boolean }) {
  return <button aria-label={label} title={label} disabled={disabled} onClick={(e) => { e.stopPropagation(); onClick(); }}
    className={cx("grid h-7 w-7 place-items-center rounded-md disabled:opacity-30", danger ? "text-red-600 hover:bg-red-50" : "text-ink-600 hover:bg-slate-100 hover:text-ink-900")}>{children}</button>;
}

/** The "+ Code  + Text" bar between cells: shows on hover (always when the notebook is empty). */
function Inserter({ onCode, onText, always }: { onCode: () => void; onText: () => void; always?: boolean }) {
  return (
    <div className={cx("group/ins relative flex h-4 items-center justify-center", always && "h-12")}>
      <span aria-hidden className={cx("absolute inset-x-6 top-1/2 h-px bg-brand-200 transition-opacity", always ? "opacity-0" : "opacity-0 group-hover/ins:opacity-100")} />
      <div className={cx("relative flex gap-1.5 transition-opacity", always ? "opacity-100" : "opacity-0 focus-within:opacity-100 group-hover/ins:opacity-100")}>
        {([["Code", onCode], ["Text", onText]] as const).map(([l, fn]) => (
          <button key={l} onClick={fn} className="press inline-flex items-center gap-1 rounded-full border border-line bg-white px-2.5 py-0.5 text-[12px] font-semibold text-ink-700 shadow-sm hover:border-brand-300 hover:text-brand-700"><Plus className="h-3 w-3" />{l}</button>))}
      </div>
    </div>
  );
}
