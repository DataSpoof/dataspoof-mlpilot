import { useCallback, useEffect, useRef, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { ArrowDown, ArrowUp, BookOpen, ChevronsRight, Circle, Database, Download, FileUp, FlaskConical, Loader2, Play, Plus, Power,
  RotateCcw, Save, Square, Trash2, Type } from "lucide-react";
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
        actions={<><label className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-line bg-white px-3.5 py-2 text-[14px] font-semibold shadow-sm hover:bg-slate-50">
          <FileUp className="h-4 w-4" />Import .ipynb<input type="file" accept=".ipynb,application/json" className="hidden" onChange={(e) => e.target.files?.[0] && importFile(e.target.files[0])} /></label>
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
  const [label, color] = KSTATE[k.state];

  return (
    <>
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <button className="text-[13px] font-semibold text-brand-600 hover:underline" onClick={() => nav("/notebooks")}>Notebooks</button><span className="text-ink-400">/</span>
        <input aria-label="Notebook name" value={name} readOnly={!canEdit} onChange={(e) => { setName(e.target.value); setDirty(true); }}
          className="min-w-[200px] rounded-md border border-transparent bg-transparent px-1.5 py-0.5 text-[22px] font-bold hover:border-line focus:border-brand-500 focus:outline-none" />
        <span className="text-[12.5px] text-ink-500">{saving ? "Saving…" : dirty ? "Unsaved changes" : savedAt ? `Saved ${ago(savedAt)}` : ""}</span>
      </div>
      <div className="sticky top-0 z-20 -mx-1 mb-3 flex flex-wrap items-center gap-2 rounded-xl border border-line bg-white/95 px-3 py-2 shadow-card backdrop-blur">
        <Button className="!py-1.5" icon={Play} disabled={!canEdit || !nb.kernels_enabled} onClick={() => cells[active] && runCell(cells[active].id)} title="Run the selected cell (Ctrl+Enter)">Run</Button>
        <Button className="!py-1.5" icon={ChevronsRight} disabled={!canEdit || !nb.kernels_enabled} onClick={() => runAll(0)}>Run all</Button>
        <Button className="!py-1.5" icon={Square} disabled={k.state !== "busy"} onClick={() => { stopAll.current = true; k.action("interrupt"); }}>Interrupt</Button>
        <Button className="!py-1.5" icon={RotateCcw} disabled={!k.sid} onClick={() => k.action("restart").then(() => setToast({ m: "Kernel restarted: variables are cleared" }))}>Restart</Button>
        <Button className="!py-1.5" icon={Power} disabled={!k.sid} onClick={() => k.action("shutdown")}>Shut down</Button>
        <span className="mx-1 h-6 w-px bg-line" />
        <Button className="!py-1.5" icon={Plus} disabled={!canEdit} onClick={() => addCell(active, "code")}>Code</Button>
        <Button className="!py-1.5" icon={Type} disabled={!canEdit} onClick={() => addCell(active, "markdown")}>Text</Button>
        <Button className="!py-1.5" icon={Save} disabled={!canEdit || !dirty} loading={saving} onClick={() => save()}>Save</Button>
        <a className="inline-flex items-center gap-2 rounded-lg border border-line bg-white px-3.5 py-1.5 text-[14px] font-semibold shadow-sm hover:bg-slate-50" href="#"
          onClick={async (e) => { e.preventDefault(); await save(true); const r = await fetch(`/api/notebooks/${nb.id}/ipynb`, { headers: { Authorization: `Bearer ${sessionStorage.getItem("ach_token")}` } });
            const url = URL.createObjectURL(await r.blob()); const a = document.createElement("a"); a.href = url; a.download = `${name || "notebook"}.ipynb`; a.click(); URL.revokeObjectURL(url); }}>
          <Download className="h-4 w-4" />.ipynb</a>
        <span className={cx("ml-auto flex items-center gap-1.5 text-[13px] font-medium", color)}>
          {k.state === "busy" || k.state === "starting" ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Circle className="h-3 w-3 fill-current" />}MLPilot (Python) · {label}</span>
      </div>
      {!nb.kernels_enabled && <div className="mb-3 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-[13px] text-amber-800">
        Kernels are off on this Hub, so cells can be edited but not run. An operator turns them on by starting the Hub with <code>AC_HUB_NOTEBOOKS=1</code>.</div>}
      {k.error && <div className="mb-3 rounded-lg bg-red-50 px-3 py-2 text-[13px] text-red-700">{k.error}</div>}

      <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_300px]">
        <div className="min-w-0 space-y-2">
          {cells.map((c, i) => (
            <div key={c.id} onClick={() => { setActive(i); if (editing && editing !== c.id) setEditing(null); }} className={cx("group rounded-xl border bg-white shadow-card", i === active ? "border-brand-500 ring-1 ring-brand-500/30" : "border-line")}>
              <div className="flex items-start gap-2 px-2 py-2">
                <div className="w-14 shrink-0 pt-1 text-right font-mono text-[12px] text-ink-500">
                  {c.cell_type === "code" ? (c._status === "running" || c._status === "queued" ? <Loader2 className="ml-auto h-4 w-4 animate-spin text-brand-600" /> : `[${c.execution_count ?? " "}]`) : <Type className="ml-auto h-4 w-4" />}
                </div>
                <div className="min-w-0 flex-1">
                  {c.cell_type === "markdown" && editing !== c.id ? (
                    <div className="min-h-[24px] cursor-text px-1 py-0.5" title="Double-click to edit" onDoubleClick={() => canEdit && setEditing(c.id)}>{c.source.trim() ? <Markdown text={c.source} /> : <span className="text-ink-400">Empty text cell</span>}</div>
                  ) : (
                    <div className={cx("rounded-lg px-2 py-1.5", c.cell_type === "code" ? "bg-slate-50" : "bg-amber-50/40")}>
                      <CodeArea value={c.source} readOnly={!canEdit} autoFocus={i === active && !c.source} placeholder={c.cell_type === "code" ? "# Python. Shift+Enter runs the cell and moves on; Tab completes" : "Text (Markdown)"}
                        onChange={(v) => edit(c.id, { source: v })} onRun={() => (c.cell_type === "code" ? runCell(c.id) : setEditing(null))} onRunNext={() => runAndNext(i)}
                        onComplete={c.cell_type === "code" ? completeFor(c.id) : undefined} />
                    </div>
                  )}
                  {comp?.cell === c.id && (
                    <div className="pop mt-1 max-h-48 w-72 overflow-auto rounded-lg border border-line bg-white py-1 shadow-xl" style={{ ["--origin" as any]: "top left" }}>
                      {comp.matches.map((m) => <button key={m} onClick={() => comp.apply(m)} className="block w-full px-3 py-1 text-left font-mono text-[12.5px] hover:bg-brand-50">{m}</button>)}
                      <button onClick={() => setComp(null)} className="block w-full px-3 py-1 text-left text-[12px] text-ink-500 hover:bg-slate-50">Close</button>
                    </div>
                  )}
                  {c.cell_type === "code" && (c.outputs?.length || 0) > 0 && <div className="mt-2 max-h-[640px] overflow-auto px-1"><Outputs outputs={c.outputs || []} /></div>}
                  {c.cell_type === "code" && c._seconds != null && c._status !== "running" && <div className="mt-1 px-1 text-[11px] text-ink-500">{c._status === "ok" ? "✓" : c._status} · {c._seconds.toFixed(2)}s</div>}
                </div>
                {canEdit && <div className="flex shrink-0 flex-col gap-0.5 opacity-0 transition-opacity group-hover:opacity-100">
                  {c.cell_type === "code" && <button aria-label="Run cell" title="Run" className="rounded p-1 hover:bg-slate-100" onClick={(e) => { e.stopPropagation(); runCell(c.id); }}><Play className="h-3.5 w-3.5" /></button>}
                  <button aria-label="Move up" title="Move up" className="rounded p-1 hover:bg-slate-100" onClick={(e) => { e.stopPropagation(); move(i, -1); }}><ArrowUp className="h-3.5 w-3.5" /></button>
                  <button aria-label="Move down" title="Move down" className="rounded p-1 hover:bg-slate-100" onClick={(e) => { e.stopPropagation(); move(i, 1); }}><ArrowDown className="h-3.5 w-3.5" /></button>
                  <button aria-label="Switch cell type" title={c.cell_type === "code" ? "Make text" : "Make code"} className="rounded p-1 hover:bg-slate-100"
                    onClick={(e) => { e.stopPropagation(); edit(c.id, c.cell_type === "code" ? { cell_type: "markdown", outputs: undefined, execution_count: undefined } : { cell_type: "code", outputs: [], execution_count: null }); }}><Type className="h-3.5 w-3.5" /></button>
                  <button aria-label="Delete cell" title="Delete" className="rounded p-1 text-red-600 hover:bg-red-50" onClick={(e) => { e.stopPropagation(); del(i); }}><Trash2 className="h-3.5 w-3.5" /></button>
                </div>}
              </div>
            </div>
          ))}
          {canEdit && <div className="flex justify-center gap-2 py-2"><Button className="!py-1" icon={Plus} onClick={() => addCell(cells.length - 1, "code")}>Code</Button>
            <Button className="!py-1" icon={Type} onClick={() => addCell(cells.length - 1, "markdown")}>Text</Button></div>}
        </div>
        <div className="min-w-0 space-y-4">
          <Card title="Runs from this notebook" action={<button className="text-[13px] font-semibold text-brand-600 hover:underline" onClick={() => nav(`/experiments?experiment=${encodeURIComponent(nb.experiment)}`)}>Experiment →</button>}>
            {nb.runs?.length ? <ul className="space-y-2 text-[13px]">{nb.runs.slice(0, 8).map((r: any) => (
              <li key={r.id} className="flex items-center justify-between gap-2"><span className="min-w-0 truncate"><b>{r.name}</b> <span className="text-ink-500">{dateTime(r.started_at)}</span></span><StatusBadge status={r.status === "finished" ? "completed" : r.status} /></li>))}</ul>
              : <p className="text-[12.5px] text-ink-700">Use <code>with hub.run(ws, name="…") as run:</code> in a cell. Runs land in <b>{nb.experiment}</b>, tagged with this notebook. <button className="text-brand-700 underline" onClick={reload}>Refresh</button></p>}
          </Card>
          <Card title="Datasets">
            {latest.length ? <ul className="space-y-1.5 text-[13px]">{latest.map((d) => (
              <li key={d.id} className="flex items-center justify-between gap-2"><span className="flex min-w-0 items-center gap-1.5"><Database className="h-3.5 w-3.5 shrink-0 text-brand-600" /><span className="truncate">{d.name}</span></span>
                {canEdit && <button className="shrink-0 text-[12px] font-semibold text-brand-600 hover:underline" onClick={() => insertLoad(d)}>Insert</button>}</li>))}</ul> : <Empty>No datasets yet.</Empty>}
          </Card>
          <Card title="Shortcuts">
            <ul className="space-y-1 text-[12.5px] text-ink-700"><li><b>Shift+Enter</b> run and move on</li><li><b>Ctrl+Enter</b> run</li><li><b>Tab</b> complete / indent</li><li><b>Ctrl+S</b> save (it also saves itself)</li></ul>
          </Card>
          {canEdit && <Button variant="danger" icon={Trash2} className="w-full" onClick={() => setConfirmDelete(true)}>Delete notebook</Button>}
        </div>
      </div>
      <Modal open={confirmDelete} onClose={() => setConfirmDelete(false)} title="Delete this notebook?" width={420}
        footer={<><Button onClick={() => setConfirmDelete(false)}>Cancel</Button><Button variant="danger-solid" onClick={async () => { await api("DELETE", `/api/notebooks/${nb.id}`); nav("/notebooks"); }}>Delete</Button></>}>
        <p className="text-[14px]">“{nb.name}” and its saved outputs will be deleted, and its kernel stopped. Runs it logged stay in the experiment. This can't be undone.</p>
      </Modal>
      {toast && <Toast message={toast.m} tone={toast.tone} onClose={() => setToast(null)} />}
    </>
  );
}
