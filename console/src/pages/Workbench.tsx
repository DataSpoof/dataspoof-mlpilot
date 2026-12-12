import { useEffect, useMemo, useRef, useState } from "react";
import { ChevronRight, Circle, Database, Download, History, Loader2, Play, Power, RotateCcw, Square, Table2, Terminal } from "lucide-react";
import { api, useHub, wsPath } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { num } from "../lib/format";
import { useKernel, type Output } from "../lib/kernel";
import { Button, Card, Empty, ErrorBox, Loading, PageHeader, cx } from "../components/ui";
import { CodeArea, Outputs } from "../components/notebook";

// ── Python console ────────────────────────────────────────────────────────────
type Entry = { id: number; code: string; outputs: Output[]; status: string; count: number | null };

export function PythonConsole() {
  const kernels = useHub<any[]>("/api/kernels");
  const { workspace } = useWorkspace();
  const existing = (kernels.data || []).find((k: any) => k.key === "console" && k.workspace === workspace);
  if (kernels.isLoading) return <Loading />;
  return <ConsoleView key={existing?.id || "new"} initial={existing || null} />;
}

function ConsoleView({ initial }: { initial: any }) {
  const k = useKernel("console", initial);
  const [code, setCode] = useState("");
  const [log, setLog] = useState<Entry[]>([]);
  const [hist, setHist] = useState<string[]>([]);
  const [hi, setHi] = useState(-1);
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => { end.current?.scrollIntoView({ block: "end" }); }, [log]);
  const run = async () => {
    const src = code;
    if (!src.trim()) return;
    const id = Date.now();
    setLog((l) => [...l, { id, code: src, outputs: [], status: "queued", count: null }]);
    setHist((h) => [...h.filter((x) => x !== src), src].slice(-200)); setHi(-1); setCode("");
    try {
      await k.execute(src, (ex) => setLog((l) => l.map((e) => (e.id === id ? { ...e, outputs: ex.outputs, status: ex.status, count: ex.execution_count } : e))));
    } catch (e: any) {
      setLog((l) => l.map((x) => (x.id === id ? { ...x, status: "error", outputs: [{ output_type: "error", traceback: [e.message] }] } : x)));
    }
  };
  const [label, color] = ({ off: ["Not started", "text-ink-500"], starting: ["Starting…", "text-amber-600"], idle: ["Idle", "text-green-600"], busy: ["Busy", "text-brand-600"],
    dead: ["Stopped", "text-red-600"], error: ["Error", "text-red-600"] } as const)[k.state];
  return (
    <>
      <PageHeader crumbs={[{ label: "Workspace" }, { label: "Python Console" }]} title="Python Console" subtitle="An interactive Python session on the Hub, with mlpilot and your workspace's data."
        actions={<><Button icon={Square} disabled={k.state !== "busy"} onClick={() => k.action("interrupt")}>Interrupt</Button>
          <Button icon={RotateCcw} disabled={!k.sid} onClick={() => k.action("restart").then(() => setLog([]))}>Restart</Button>
          <Button icon={Power} disabled={!k.sid} onClick={() => k.action("shutdown")}>Shut down</Button></>} />
      {k.error && <div className="mb-3"><ErrorBox error={k.error} /></div>}
      <div className="overflow-hidden rounded-xl border border-line bg-white shadow-card">
        <div className="flex items-center gap-2 border-b border-line bg-slate-50 px-4 py-2 text-[13px]">
          <Terminal className="h-4 w-4 text-brand-600" /><b>MLPilot (Python)</b>
          <span className={cx("ml-auto flex items-center gap-1.5", color)}>{k.state === "busy" || k.state === "starting" ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Circle className="h-3 w-3 fill-current" />}{label}</span>
        </div>
        <div className="max-h-[60vh] min-h-[280px] space-y-3 overflow-auto px-4 py-3">
          {log.length === 0 && <p className="text-[13px] text-ink-700">Try <code>hub.datasets(ws)</code>, <code>df = hub.dataset(ws, "…")</code> or <code>hub.sql(ws, "select …")</code>.
            <code>hub</code> (signed in as you) and <code>ws</code> (this workspace) are ready.</p>}
          {log.map((e) => (
            <div key={e.id}>
              <div className="flex gap-2 font-mono text-[13px]"><span className="shrink-0 text-brand-600">In [{e.count ?? " "}]:</span><pre className="whitespace-pre-wrap text-ink-900">{e.code}</pre></div>
              {e.status === "queued" || e.status === "running" ? <Loader2 className="ml-16 mt-1 h-4 w-4 animate-spin text-brand-600" /> : <div className="ml-16 mt-1"><Outputs outputs={e.outputs} /></div>}
            </div>
          ))}
          <div ref={end} />
        </div>
        <div className="flex items-start gap-2 border-t border-line px-4 py-3">
          <ChevronRight className="mt-1 h-4 w-4 shrink-0 text-brand-600" />
          <div className="min-w-0 flex-1" onKeyDown={(e) => {
            if (e.key === "ArrowUp" && !code.includes("\n") && hist.length) { e.preventDefault(); const n = hi < 0 ? hist.length - 1 : Math.max(0, hi - 1); setHi(n); setCode(hist[n]); }
            if (e.key === "ArrowDown" && !code.includes("\n") && hi >= 0) { e.preventDefault(); const n = hi + 1; if (n >= hist.length) { setHi(-1); setCode(""); } else { setHi(n); setCode(hist[n]); } }
          }}>
            <CodeArea value={code} onChange={setCode} onRun={run} onRunNext={run} minRows={1} autoFocus placeholder="Python. Shift+Enter or Ctrl+Enter runs; ↑ ↓ browse history"
              onComplete={async (src, cur, apply) => { const r = await k.complete(src, cur); if (r.matches.length) apply(r.cursor_start, r.cursor_end, r.matches[0]); }} />
          </div>
          <Button variant="primary" className="!py-1.5" icon={Play} onClick={run}>Run</Button>
        </div>
      </div>
    </>
  );
}

// ── SQL editor ────────────────────────────────────────────────────────────────
const HKEY = "mlp_sql_history";

export function SqlEditor() {
  const { workspace } = useWorkspace();
  const tables = useHub<any[]>("/api/workspaces/{ws}/sql/tables");
  const [q, setQ] = useState("");
  const [busy, setBusy] = useState(false);
  const [res, setRes] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  const [history, setHistory] = useState<string[]>(() => { try { return JSON.parse(localStorage.getItem(HKEY) || "[]"); } catch { return []; } });
  useEffect(() => { if (!q && tables.data?.[0]) setQ(`select *\nfrom ${/^[A-Za-z_][A-Za-z0-9_]*$/.test(tables.data[0].name) ? tables.data[0].name : `"${tables.data[0].name}"`}\nlimit 100`); }, [tables.data]);
  const run = async () => {
    if (!q.trim()) return;
    setBusy(true); setErr(null);
    try {
      const r = await api("POST", wsPath(workspace, "/sql"), { query: q, limit: 1000 });
      setRes(r);
      const h = [q, ...history.filter((x) => x !== q)].slice(0, 30);
      setHistory(h); try { localStorage.setItem(HKEY, JSON.stringify(h)); } catch { /* storage off */ }
    } catch (e: any) { setErr(e.message); setRes(null); } finally { setBusy(false); }
  };
  const csv = useMemo(() => res && [res.columns.map((c: any) => c.name).join(","), ...res.rows.map((r: any[]) => r.map((v) => (v == null ? "" : /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v))).join(","))].join("\n"), [res]);
  return (
    <>
      <PageHeader crumbs={[{ label: "Workspace" }, { label: "SQL Editor" }]} title="SQL Editor" subtitle="Query your workspace's datasets with SQL (DuckDB). Each dataset is a table named after it, at its newest version." />
      <div className="grid gap-4 xl:grid-cols-[260px_minmax(0,1fr)]">
        <Card title="Tables" className="min-w-0">
          {tables.isLoading ? <Loading /> : (tables.data || []).length === 0 ? <Empty>No datasets yet.</Empty> : (
            <ul className="space-y-0.5 text-[13px]">{(tables.data || []).map((t: any) => (
              <li key={t.name}>
                <button className="flex w-full items-center gap-1.5 rounded px-1 py-1 text-left hover:bg-slate-50" onClick={() => setOpen(open === t.name ? null : t.name)}>
                  <ChevronRight className={cx("h-3.5 w-3.5 shrink-0 transition-transform", open === t.name && "rotate-90")} /><Table2 className="h-3.5 w-3.5 shrink-0 text-brand-600" />
                  <span className="truncate font-medium">{t.name}</span><span className="ml-auto shrink-0 text-[11.5px] text-ink-500">{num(t.rows)}</span></button>
                {open === t.name && <ul className="mb-1 ml-7 space-y-0.5">{t.columns.map((c: any) => (
                  <li key={c.name} className="flex justify-between gap-2 text-[12px]"><button className="truncate text-left hover:text-brand-700" onClick={() => setQ((x) => `${x}${x.endsWith(" ") || x.endsWith("\n") ? "" : " "}${c.name}`)}>{c.name}</button>
                    <span className="shrink-0 font-mono text-ink-500">{c.type.replace(/\(.*\)/, "")}</span></li>))}</ul>}
              </li>))}</ul>)}
          {history.length > 0 && <>
            <div className="mb-1 mt-4 flex items-center gap-1.5 text-[12.5px] font-semibold text-ink-700"><History className="h-3.5 w-3.5" />Recent queries</div>
            <ul className="space-y-1">{history.slice(0, 8).map((h, i) => <li key={i}><button className="w-full truncate rounded px-1 py-0.5 text-left font-mono text-[11.5px] text-ink-700 hover:bg-slate-50" title={h} onClick={() => setQ(h)}>{h.replace(/\s+/g, " ")}</button></li>)}</ul></>}
        </Card>
        <div className="min-w-0 space-y-4">
          <Card>
            <div className="rounded-lg border border-line bg-slate-50 px-3 py-2"><CodeArea value={q} onChange={setQ} onRun={run} minRows={6} placeholder="select … from …   (Ctrl+Enter runs)" /></div>
            <div className="mt-3 flex flex-wrap items-center gap-2">
              <Button variant="primary" icon={Play} loading={busy} onClick={run}>Run</Button>
              {res && <span className="text-[13px] text-ink-700">{num(res.row_count)} row{res.row_count === 1 ? "" : "s"}{res.truncated ? " (first 1,000)" : ""} · {res.seconds}s{res.tables?.length ? ` · ${res.tables.join(", ")}` : ""}</span>}
              {res && <Button className="ml-auto !py-1.5" icon={Download} onClick={() => { const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" })); a.download = "query.csv"; a.click(); }}>CSV</Button>}
            </div>
            <p className="mt-2 text-[11.5px] text-ink-500">Queries can read the workspace's datasets only: file and network access is switched off. Every query is recorded in the audit log.</p>
          </Card>
          {err && <ErrorBox error={err} />}
          {res && (
            <Card title="Result" bodyClass="pt-1">
              {res.rows.length === 0 ? <Empty>No rows.</Empty> : (
                <div className="max-h-[520px] overflow-auto rounded-lg border border-line">
                  <table className="w-full min-w-max text-[12.5px]">
                    <thead className="sticky top-0 bg-slate-50"><tr>{res.columns.map((c: any) => <th key={c.name} className="border-b border-line px-3 py-1.5 text-left font-semibold">{c.name}<span className="ml-1 font-mono text-[10.5px] font-normal text-ink-500">{c.type}</span></th>)}</tr></thead>
                    <tbody>{res.rows.map((r: any[], i: number) => <tr key={i} className="border-b border-line/60 hover:bg-slate-50">{r.map((v, j) => (
                      <td key={j} className={cx("px-3 py-1", typeof v === "number" && "text-right font-mono")}>{v == null ? <span className="text-ink-400">null</span> : typeof v === "number" ? (Number.isInteger(v) ? v : +v.toFixed(6)).toLocaleString() : String(v)}</td>))}</tr>)}</tbody>
                  </table>
                </div>)}
            </Card>
          )}
          {!res && !err && <Card><div className="flex items-center gap-2 text-[13px] text-ink-700"><Database className="h-4 w-4 text-brand-600" />Pick a table on the left or write a query, then press Run.</div></Card>}
        </div>
      </div>
    </>
  );
}
