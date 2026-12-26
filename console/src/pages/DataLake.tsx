import { useState } from "react";
import { AlertTriangle, ArrowRight, CheckCircle2, Cloud, Code2, Database, FileText, FolderOpen, Gauge, GitBranch, Info, Layers, Lock,
  MoreHorizontal, Plus, Radio, RefreshCw, Settings2, ShieldCheck, Table2, Upload, Wallet, Workflow } from "lucide-react";
import { useConsole, useAction, api, wsPath, auth } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { ago, bytes, compact, dayLabel, hourLabel, num, dateTime, title as tt } from "../lib/format";
import { AreaLines, StackedBars } from "../components/charts";
import { Badge, Button, C, Card, DataTable, Donut, ErrorBox, Gauge as GaugeChart, KpiCard, KpiRow, Legend, Loading, PageHeader,
  Progress, Select, StatusBadge, Tabs, cx, Delta } from "../components/ui";
import { Field, inputCls, Modal, PeriodSelect, RefreshButton, Toast } from "../components/controls";

const ZONE_STYLE: Record<string, { box: string; tone: any; label: string; sub: string; color: string }> = {
  bronze: { box: "bg-orange-50 border-orange-200", tone: "orange", label: "Bronze Zone", sub: "(Raw)", color: C.purple },
  silver: { box: "bg-blue-50 border-blue-200", tone: "blue", label: "Silver Zone", sub: "(Cleansed)", color: C.blue },
  gold: { box: "bg-amber-50 border-amber-200", tone: "amber", label: "Gold Zone", sub: "(Curated)", color: C.green },
};
const SOURCE_ICON: Record<string, any> = { database: Database, file_storage: FolderOpen, api: Code2, streaming: Radio, external: Cloud };
const SOURCE_LABEL: Record<string, string> = { database: "Databases", file_storage: "File Storage", api: "APIs", streaming: "Streaming", external: "External Data" };
// Indian business apps: example settings (credentials only as secret references) and what can be pulled
const BUSINESS: Record<string, { label: string; config: string; entities: string[] }> = {
  tally: { label: "Tally Prime / ERP 9", config: '{"url": "http://tally-pc:9000", "company": "ABC Traders Pvt Ltd"}', entities: ["vouchers", "ledgers"] },
  zoho_books: { label: "Zoho Books", config: '{"organization_id": "60012345", "dc": "in", "client_id": "env://ZOHO_CLIENT_ID", "client_secret": "env://ZOHO_CLIENT_SECRET", "refresh_token": "vault://secret/zoho#refresh_token"}',
    entities: ["invoices", "bills", "contacts", "items", "salesorders", "purchaseorders", "expenses", "customerpayments", "journals"] },
  sap_b1: { label: "SAP Business One", config: '{"url": "https://sap-b1:50000/b1s/v1", "company_db": "SBODEMOIN", "username": "manager", "password": "vault://secret/sap#password"}',
    entities: ["Invoices", "Orders", "BusinessPartners", "Items", "PurchaseInvoices", "IncomingPayments", "JournalEntries"] },
  busy: { label: "Busy Accounting", config: '{"export_path": "D:/Busy/exports/sales_register.xlsx"}', entities: ["report"] },
  google_sheets: { label: "Google Sheets", config: '{"sheet": "https://docs.google.com/spreadsheets/d/<id>/edit#gid=0"}', entities: ["sheet"] },
};

const CONNECTOR_COLOR: Record<string, string> = { tally: "#1d4ed8", zoho_books: "#e42527", sap_b1: "#0a6ed1", busy: "#7c3aed", google_sheets: "#0f9d58", s3: "#f59e0b", azure_blob: "#0ea5e9", gcs: "#ea4335", snowflake: "#38bdf8", databricks: "#ef4444",
  redshift: "#2563eb", kafka: "#111827", mysql: "#0e7490", postgresql: "#1d4ed8", local: "#64748b" };

export default function DataLake() {
  const { days } = useWorkspace();
  const [tab, setTab] = useState("overview");
  const [zone, setZone] = useState("");
  const [fmt, setFmt] = useState("");
  const [status, setStatus] = useState("");
  const [ingest, setIngest] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const q = useConsole<any>("lake", { days, zone, fmt, status });
  if (q.isLoading) return <Loading />;
  if (q.error) return <ErrorBox error={q.error} />;
  const d = q.data;
  const k = d.kpis;
  const totalBytes = Object.values(d.zones as Record<string, any>).reduce((a: number, z: any) => a + z.bytes, 0);
  const storage = [["bronze", "Bronze (Raw)", C.purple], ["silver", "Silver (Cleansed)", C.blue], ["gold", "Gold (Curated)", C.green], ["other", "Other", C.gray]] as const;
  const dims = d.quality.dimensions;

  const datasetsTable = (
    <DataTable checkbox rows={d.datasets} rowKey={(r: any) => r.id} empty="No datasets match these filters." columns={[
      { key: "name", header: "Dataset Name", render: (r: any) => <span className="flex items-center gap-2 font-medium"><Database className="h-4 w-4 text-brand-600" />{r.name}</span> },
      { key: "zone", header: "Zone", render: (r: any) => r.zone ? <Badge tone={ZONE_STYLE[r.zone]?.tone}>{tt(r.zone)}</Badge> : "–" },
      { key: "format", header: "Format", render: (r: any) => tt(r.format) },
      { key: "size", header: "Size", align: "right" as const, render: (r: any) => bytes(r.size_bytes) },
      { key: "rows", header: "Records", align: "right" as const, render: (r: any) => compact(r.rows) },
      { key: "q", header: "Quality", render: (r: any) => r.quality == null ? "–" : <Badge tone={r.quality >= 95 ? "green" : r.quality >= 90 ? "amber" : "red"}>{r.quality.toFixed(1)}%</Badge> },
      { key: "updated", header: "Updated", render: (r: any) => dateTime(r.updated_at) },
      { key: "status", header: "Status", render: (r: any) => <StatusBadge status={r.status} /> },
      { key: "m", header: "", render: () => <MoreHorizontal className="h-4 w-4 text-ink-500" /> },
    ]} />
  );

  return (
    <>
      <PageHeader crumbs={[{ label: "Data Lake", to: "/data-lake" }, { label: "Data Lake" }]} title="Data Lake"
        subtitle="Centralized, scalable, and secure data foundation for your AI and analytics workloads."
        actions={<><PeriodSelect /><RefreshButton /><Button variant="primary" icon={Plus} onClick={() => setIngest(true)}>Ingest Data</Button></>} />
      <KpiRow cols={7}>
        <KpiCard icon={Database} label="Total Datasets" value={num(k.datasets)} delta={k.datasets_change} />
        <KpiCard icon={Layers} label="Total Data Volume" value={bytes(k.volume_bytes)} delta={k.volume_change} />
        <KpiCard icon={Layers} label="Data Sources" value={num(k.sources)} tone="purple" extra={k.sources_new ? <Badge tone="green">↑ +{k.sources_new}</Badge> : null} />
        <KpiCard icon={Workflow} label="Active Ingestions" value={num(k.active_ingestions)} extra={<span className="h-2 w-2 rounded-full bg-green-500" />} />
        <KpiCard icon={CheckCircle2} label="Healthy Jobs" value={k.healthy_jobs_pct == null ? "–" : `${k.healthy_jobs_pct}%`} />
        <KpiCard icon={AlertTriangle} label="Data Quality" value={k.quality == null ? "–" : `${k.quality}%`} tone="amber" delta={k.quality_change_pp} />
        <KpiCard icon={ShieldCheck} label="Governed Assets" value={num(k.governed)} delta={k.governed_change} />
      </KpiRow>
      <Tabs active={tab} onChange={setTab} tabs={[
        { key: "overview", label: "Overview", icon: Gauge }, { key: "datasets", label: "Datasets", icon: Database }, { key: "catalog", label: "Data Catalog", icon: FileText },
        { key: "ingestion", label: "Ingestion", icon: Upload }, { key: "transformations", label: "Transformations", icon: Workflow },
        { key: "lineage", label: "Data Lineage", icon: GitBranch }, { key: "access", label: "Access & Policies", icon: Lock },
        { key: "storage", label: "Storage", icon: Layers }, { key: "cost", label: "Cost & Usage", icon: Wallet }, { key: "settings", label: "Settings", icon: Settings2 }]} />
      {tab === "overview" ? (
        <>
          <div className="mb-4 grid gap-4 xl:grid-cols-[1.55fr_1fr_1fr]">
            <Card title="Data Lake Architecture & Zones">
              <div className="-mx-4 flex items-center gap-3 overflow-x-auto px-4 pb-1">
                <div className="space-y-2">
                  {Object.keys(SOURCE_LABEL).map((g) => {
                    const I = SOURCE_ICON[g];
                    return <div key={g} className="flex w-[130px] items-center gap-2 rounded-lg border border-line px-2.5 py-1.5 text-[12.5px]"><I className="h-4 w-4 text-brand-600" />{SOURCE_LABEL[g]}<span className="ml-auto text-ink-500">{d.sources[g] || 0}</span></div>;
                  })}
                </div>
                <ArrowRight className="h-5 w-5 shrink-0 text-ink-700" />
                {(["bronze", "silver", "gold"] as const).map((z, i) => (
                  <div key={z} className="flex flex-1 items-center gap-3">
                    <div className={cx("flex-1 rounded-xl border px-2 py-4 text-center", ZONE_STYLE[z].box)}>
                      <Database className="mx-auto mb-1.5 h-7 w-7 text-ink-700" />
                      <div className="text-[14px] font-semibold">{ZONE_STYLE[z].label}</div><div className="text-[12.5px] text-ink-700">{ZONE_STYLE[z].sub}</div>
                      <div className="mt-2 text-[17px] font-bold">{bytes(d.zones[z].bytes)}</div><div className="text-[12.5px] text-ink-700">{num(d.zones[z].datasets)} datasets</div>
                    </div>
                    {i < 2 && <ArrowRight className="h-5 w-5 shrink-0 text-ink-700" />}
                  </div>
                ))}
              </div>
            </Card>
            <Card title={`Storage Usage (${bytes(totalBytes)})`}>
              <div className="flex flex-wrap items-center gap-4">
                <Donut size={150} thickness={20} data={storage.map(([z, , c]) => ({ name: z, value: d.zones[z].bytes, color: c }))}
                  center={<div><div className="text-[18px] font-bold leading-tight">{bytes(totalBytes)}</div><div className="text-[12.5px] text-ink-700">Total</div></div>} />
                <Legend className="flex-1" items={storage.map(([z, l, c]) => ({ label: l, color: c, value: `${bytes(d.zones[z].bytes)} (${totalBytes ? ((d.zones[z].bytes / totalBytes) * 100).toFixed(1) : 0}%)` }))} />
              </div>
            </Card>
            <Card title={`Data Ingestion (Last ${days} Days)`} action={<Badge tone="green">↑ {bytes(d.ingestion.total)}</Badge>}>
              <StackedBars labels={d.ingestion.days.map(dayLabel)} height={190} barSize={20} yFormat={(v) => bytes(v, 0)}
                series={[{ key: "bytes", label: "Ingested", color: C.blue }]} data={{ bytes: d.ingestion.bytes }} />
            </Card>
          </div>
          <div className="mb-4 grid gap-4 xl:grid-cols-[2fr_1fr]">
            <Card title="Recent Datasets" action={<div className="flex flex-wrap gap-2">
              <Select label="Zone:" value={zone} onChange={setZone} options={[{ value: "", label: "All" }, ...["bronze", "silver", "gold"].map((z) => ({ value: z, label: tt(z) }))]} />
              <Select label="Format:" value={fmt} onChange={setFmt} options={[{ value: "", label: "All" }, ...["parquet", "delta", "json", "csv", "iceberg"].map((z) => ({ value: z, label: tt(z) }))]} />
              <Select label="Status:" value={status} onChange={setStatus} options={[{ value: "", label: "All" }, ...["active", "deprecated", "archived"].map((z) => ({ value: z, label: tt(z) }))]} />
            </div>}>{datasetsTable}</Card>
            <Card title="Data Quality Overview">
              <div className="flex flex-col items-center gap-4 sm:flex-row">
                <GaugeChart value={d.quality.overall} size={160}>
                  <div><div className="text-[26px] font-bold leading-none">{d.quality.overall == null ? "–" : `${d.quality.overall}%`}</div><div className="mt-1 text-[13px] text-ink-700">Overall Quality</div>
                    {d.quality.change_pp != null && <Delta value={d.quality.change_pp} suffix=" pp" className="mt-1.5" />}</div>
                </GaugeChart>
                <div className="w-full flex-1 space-y-3">
                  {["completeness", "validity", "uniqueness", "consistency", "timeliness"].map((dim) => (
                    <div key={dim} className="grid grid-cols-[96px_1fr_48px] items-center gap-2 text-[13px]">
                      <span>{tt(dim)}</span><Progress value={dims[dim]} tone={(dims[dim] ?? 0) >= 95 ? "green" : "amber"} /><span className="text-right font-medium">{dims[dim] == null ? "–" : `${dims[dim]}%`}</span>
                    </div>
                  ))}
                </div>
              </div>
            </Card>
          </div>
          <div className="grid gap-4 xl:grid-cols-[1.35fr_1.35fr_1fr]">
            <Card title={`Data Sources & Connectors (${d.connectors.length})`} action={<button onClick={() => setIngest(true)} className="text-[13.5px] font-semibold text-brand-600 hover:underline">Add</button>}>
              <ConnectorsGrid connectors={d.connectors} onAdd={() => setIngest(true)} onToast={setToast} />
            </Card>
            <Card title="Data Lake Activity" subtitle="(Last 24 Hours)">
              <AreaLines labels={d.activity.hours.map(hourLabel)} height={170} dots series={[{ key: "a", label: "Operations", color: C.purple }]} data={{ a: d.activity.series }} yFormat={(v) => compact(v, 0)} />
              <div className="mt-2 grid grid-cols-4 gap-2 text-[12.5px]">
                {[["ingestions", "Ingestions"], ["transformations", "Transformations"], ["reads", "Data Reads"], ["writes", "Data Writes"]].map(([key, l]) => (
                  <div key={key}><div className="text-ink-700">{l}</div><div className="flex items-center gap-1.5"><span className="text-[15px] font-bold">{compact(d.activity.totals[key]?.value)}</span><Delta value={d.activity.totals[key]?.change} /></div></div>
                ))}
              </div>
            </Card>
            <Card title="Recent Activities">
              <ul className="space-y-3 text-[13px]">
                {d.recent.map((r: any, i: number) => (
                  <li key={i} className="flex gap-2.5">
                    {r.kind === "alert" ? <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-500" /> : r.action?.includes("failed") ? <Info className="mt-0.5 h-4 w-4 shrink-0 text-red-500" />
                      : r.action?.includes("submitted") || r.action?.includes("tested") ? <RefreshCw className="mt-0.5 h-4 w-4 shrink-0 text-brand-600" /> : <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-green-500" />}
                    <span className="min-w-0 flex-1 text-ink-900">{r.text}</span><span className="shrink-0 text-ink-500">{ago(r.at)}</span>
                  </li>
                ))}
                {d.recent.length === 0 && <li className="text-ink-500">No activity yet.</li>}
              </ul>
            </Card>
          </div>
        </>
      ) : tab === "datasets" || tab === "catalog" ? (
        <Card title={`Datasets (${d.datasets.length})`}>{datasetsTable}</Card>
      ) : tab === "ingestion" ? (
        <Card title="Connectors"><ConnectorsGrid connectors={d.connectors} onAdd={() => setIngest(true)} onToast={setToast} /></Card>
      ) : (
        <Card title={tt(tab)}><p className="max-w-3xl text-[14px] leading-relaxed text-ink-700">{{
          transformations: "Transformations are Data Studio step pipelines applied to a dataset version; each saves a new version with its lineage (Datasets → open a dataset → Studio).",
          lineage: "Every dataset version records the version it was derived from and the steps applied; models record their training dataset; the Models page shows dataset → pipeline → model → deployment.",
          access: "Workspace roles (viewer, data scientist, approver, admin) apply to every dataset; OPA policies can further restrict access; every read and write is in the tamper-evident audit log.",
          storage: "Uploaded versions are immutable, checksummed objects in the Hub's artifact store (disk, S3, GCS or Azure); lake datasets are registered in place and never copied.",
          cost: "Storage cost follows the artifact store's pricing; compute cost of ingestion and transformation jobs is on the Compute page.",
          settings: "Zones, environments and status of each dataset are set with PATCH /api/datasets/{id}/meta; connectors keep credentials only as secret references.",
        }[tab]}</p></Card>
      )}
      <IngestModal open={ingest} onClose={() => setIngest(false)} onDone={(m) => { setIngest(false); setToast(m); }} />
      <Toast message={toast} onClose={() => setToast(null)} />
    </>
  );
}

function ConnectorsGrid({ connectors, onAdd, onToast }: { connectors: any[]; onAdd: () => void; onToast: (m: string) => void }) {
  const test = useAction((id: string) => api("POST", `/api/connectors/${id}/test`));
  const [pull, setPull] = useState<any>(null);
  return (
    <div className="grid grid-cols-3 gap-2.5 sm:grid-cols-5">
      {connectors.slice(0, 9).map((c) => (
        <div key={c.id} className="rounded-xl border border-line px-2 py-2.5 text-center hover:border-brand-500">
          <button title={`Test ${c.name}`} className="w-full" onClick={() => test.mutate(c.id, { onSuccess: (r: any) => onToast(`${c.name}: ${r.status} (${r.note})`), onError: (e: any) => onToast(`${c.name}: ${e.message}`) })}>
            <span className="mx-auto mb-1 grid h-7 w-7 place-items-center rounded-md text-[11px] font-bold text-white" style={{ background: CONNECTOR_COLOR[c.kind] || "#64748b" }}>{c.name.slice(0, 2).toUpperCase()}</span>
            <div className="truncate text-[12.5px] font-semibold">{c.name}</div>
            <StatusBadge status={c.status} dot />
          </button>
          {BUSINESS[c.kind] && <button onClick={() => setPull(c)} className="mt-1 text-[11.5px] font-semibold text-brand-600 hover:underline">Pull data</button>}
        </div>
      ))}
      <PullModal connector={pull} onClose={() => setPull(null)} onDone={(m) => { setPull(null); onToast(m); }} />
      <button onClick={onAdd} className="rounded-xl border border-dashed border-line px-2 py-2.5 text-center text-brand-600 hover:border-brand-500">
        <Plus className="mx-auto mb-1 h-6 w-6" /><div className="text-[12.5px] font-semibold">Add Source</div><div className="text-[11px] text-ink-500">25+ connectors</div>
      </button>
    </div>
  );
}

function PullModal({ connector: c, onClose, onDone }: { connector: any; onClose: () => void; onDone: (msg: string) => void }) {
  const b = c ? BUSINESS[c.kind] : null;
  const [entity, setEntity] = useState("");
  const [dataset, setDataset] = useState("");
  const [from, setFrom] = useState("2024-04-01");
  const [to, setTo] = useState("2025-03-31");
  const [query, setQuery] = useState("");
  const ent = entity || b?.entities[0] || "";
  const m = useAction(() => api("POST", `/api/connectors/${c.id}/pull`, {
    dataset: dataset || `${c.name}_${ent}`.replace(/[^A-Za-z0-9_.-]+/g, "_").slice(0, 100), entity: ent,
    ...(c.kind === "tally" && ent === "vouchers" ? { from_date: from, to_date: to } : {}), ...(query ? { filter: query } : {}) }));
  if (!c || !b) return null;
  return (
    <Modal open={!!c} onClose={onClose} title={`Pull from ${c.name}`}
      footer={<><Button onClick={onClose}>Cancel</Button><Button variant="primary" loading={m.isPending}
        onClick={() => m.mutate(undefined, { onSuccess: (r: any) => onDone(`${r.name} v${r.version}: ${num(r.rows)} rows from ${c.name}`) })}>Pull into a dataset</Button></>}>
      <div className="grid grid-cols-2 gap-3">
        {b.entities.length > 1 && <Field label="What to read"><select className={inputCls} value={ent} onChange={(e) => setEntity(e.target.value)}>{b.entities.map((x) => <option key={x}>{x}</option>)}</select></Field>}
        <Field label="Dataset name" hint="A new version if it exists"><input className={inputCls} value={dataset} placeholder={`${c.name}_${ent}`} onChange={(e) => setDataset(e.target.value)} /></Field>
        {c.kind === "tally" && ent === "vouchers" && <>
          <Field label="From"><input type="date" className={inputCls} value={from} onChange={(e) => setFrom(e.target.value)} /></Field>
          <Field label="To"><input type="date" className={inputCls} value={to} onChange={(e) => setTo(e.target.value)} /></Field></>}
        {c.kind === "sap_b1" && <div className="col-span-2"><Field label="Filter (OData, optional)"><input className={inputCls} value={query} placeholder="DocDate ge '2024-04-01'" onChange={(e) => setQuery(e.target.value)} /></Field></div>}
        {c.kind === "busy" && c.config?.url && <div className="col-span-2"><Field label="SQL query"><textarea className={cx(inputCls, "h-20 font-mono text-[12.5px]")} value={query} onChange={(e) => setQuery(e.target.value)} placeholder="SELECT * FROM Tran1" /></Field></div>}
      </div>
      <p className="mt-3 text-[12.5px] text-ink-500">Amounts in lakh/crore, Dr/Cr balances, day-first dates and total rows are tidied on the way in.</p>
      {m.error && <p role="alert" className="mt-3 text-[13px] text-red-600">{m.error.message}</p>}
    </Modal>
  );
}

function IngestModal({ open, onClose, onDone }: { open: boolean; onClose: () => void; onDone: (msg: string) => void }) {
  const { workspace } = useWorkspace();
  const [mode, setMode] = useState<"register" | "upload" | "connector">("register");
  const [f, setF] = useState({ name: "", uri: "", zone: "bronze", environment: "production", kind: "s3", config: "{}" });
  const [file, setFile] = useState<File | null>(null);
  const set = (k: string, v: any) => setF((o) => ({ ...o, [k]: v }));
  const m = useAction(async () => {
    if (mode === "register") return api("POST", wsPath(workspace, "/lake/datasets"), { name: f.name, uri: f.uri, zone: f.zone, environment: f.environment });
    if (mode === "connector") return api("POST", wsPath(workspace, "/connectors"), { name: f.name, kind: f.kind, config: JSON.parse(f.config || "{}") });
    const fd = new FormData();
    fd.append("file", file!);
    if (f.name) fd.append("name", f.name);
    const res = await fetch(wsPath(workspace, "/datasets"), { method: "POST", headers: auth.headers(), body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Upload failed");
    await api("PATCH", `/api/datasets/${data.id}/meta`, { zone: f.zone, environment: f.environment });
    return data;
  });
  const ready = mode === "register" ? f.name && f.uri : mode === "upload" ? !!file : f.name && f.kind;
  return (
    <Modal open={open} onClose={onClose} title="Ingest data"
      footer={<><Button onClick={onClose}>Cancel</Button><Button variant="primary" loading={m.isPending} disabled={!ready}
        onClick={() => m.mutate(undefined, { onSuccess: () => onDone(mode === "connector" ? `Connector ${f.name} added` : `Dataset ${f.name || file?.name} ingested`) })}>
        {mode === "connector" ? "Add connector" : "Ingest"}</Button></>}>
      <div className="mb-4 flex gap-2">
        {([["register", "Register in place"], ["upload", "Upload a file"], ["connector", "Add a connector"]] as const).map(([k, l]) => (
          <button key={k} onClick={() => setMode(k)} className={cx("rounded-lg border px-3 py-1.5 text-[13px] font-medium", mode === k ? "border-brand-600 bg-brand-50 text-brand-700" : "border-line")}>{l}</button>
        ))}
      </div>
      <div className="grid grid-cols-2 gap-3">
        <Field label="Name" required={mode !== "upload"}><input className={inputCls} value={f.name} onChange={(e) => set("name", e.target.value)} placeholder={mode === "connector" ? "Amazon S3" : "transactions_raw"} /></Field>
        {mode === "register" && <Field label="URI" required hint="Folder, glob or bucket prefix: rows come from file footers, nothing is copied."><input className={inputCls} value={f.uri} onChange={(e) => set("uri", e.target.value)} placeholder="s3://company-data/events/" /></Field>}
        {mode === "upload" && <Field label="File" required hint="CSV, Parquet, JSON or Excel"><input type="file" className={inputCls} onChange={(e) => setFile(e.target.files?.[0] || null)} /></Field>}
        {mode === "connector" && <Field label="Kind"><select className={inputCls} value={f.kind} onChange={(e) => { const k = e.target.value; set("kind", k);
          if (BUSINESS[k] && (f.config.trim() === "{}" || Object.values(BUSINESS).some((b) => b.config === f.config))) set("config", BUSINESS[k].config); }}>
          <optgroup label="Indian business apps">{Object.entries(BUSINESS).map(([k, b]) => <option key={k} value={k}>{b.label}</option>)}</optgroup>
          <optgroup label="Storage, databases, streams">{["s3", "gcs", "azure_blob", "local", "postgresql", "mysql", "snowflake", "redshift", "databricks", "bigquery", "kafka", "rest"].map((x) => <option key={x}>{x}</option>)}</optgroup></select></Field>}
        {mode !== "connector" && <>
          <Field label="Zone"><select className={inputCls} value={f.zone} onChange={(e) => set("zone", e.target.value)}><option value="bronze">Bronze (raw)</option><option value="silver">Silver (cleansed)</option><option value="gold">Gold (curated)</option></select></Field>
          <Field label="Environment"><select className={inputCls} value={f.environment} onChange={(e) => set("environment", e.target.value)}><option>production</option><option>staging</option><option>dev</option></select></Field>
        </>}
        {mode === "connector" && <div className="col-span-2"><Field label="Settings (JSON)" hint="Credentials only as secret references (vault://, aws-sm://, env://): plain secrets are refused.">
          <textarea className={cx(inputCls, "h-24 font-mono text-[12.5px]")} value={f.config} onChange={(e) => set("config", e.target.value)} placeholder='{"uri": "s3://bucket/prefix", "storage_options": {"key": "env://AWS_KEY"}}' /></Field></div>}
      </div>
      {m.error && <p className="mt-3 text-[13px] text-red-600">{m.error.message}</p>}
      {mode === "register" && <p className="mt-3 flex items-center gap-1.5 text-[12.5px] text-ink-500"><Table2 className="h-4 w-4" />Quality and profile are computed on a uniform sample of the dataset.</p>}
    </Modal>
  );
}
