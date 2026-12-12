import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { Boxes, CalendarDays, CheckCircle2, Copy, Cpu, Database, Download, FileCode2, Hammer, HardDrive, Layers, Package, PlayCircle, Plus,
  Rocket, ScanLine, ShieldAlert, ShieldCheck, TriangleAlert, User as UserIcon, Warehouse } from "lucide-react";
import { useConsole, useAction, api, wsPath } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { ago, bytes, date, dateTime, dayLabel, num, title as tt } from "../lib/format";
import { AreaLines } from "../components/charts";
import { Badge, Button, C, Card, DataTable, Donut, Empty, ErrorBox, InlineLegend, KV, KpiCard, KpiRow, Legend, Loading, PageHeader, Tabs,
  cx } from "../components/ui";
import { Field, inputCls, Modal, Pager, PeriodSelect, RefreshButton, RowMenu, SearchInput, Toast } from "../components/controls";

const IMG_TONE: Record<string, any> = { training: "purple", inference: "sky", automl: "amber", etl: "orange", base: "gray", custom: "pink" };
const IMG_COLOR: Record<string, string> = { training: C.blue, inference: C.purple, automl: C.amber, etl: C.orange, base: C.green, custom: C.pink };
const ENV_LABEL: Record<string, [string, any]> = { ml_ds: ["ML/DS", "purple"], genai: ["GenAI", "pink"], computer_vision: ["Computer Vision", "blue"],
  nlp: ["NLP", "amber"], time_series: ["Time Series", "green"], rag_llm: ["RAG/LLM", "orange"], inference: ["Inference", "sky"], etl: ["ETL", "green"], other: ["Other", "gray"] };
const ACT: Record<string, [string, any]> = { "image.built": ["Image built", Hammer], "image.scanned": ["Scan completed", ShieldCheck],
  "environment.created": ["Environment created", Layers] };

function Vuln({ scan }: { scan: any }) {
  if (!scan || scan.status === "not_scanned") return <span className="text-[12px] text-ink-500">not scanned</span>;
  if (scan.status === "pending") return <Badge tone="sky">scanning</Badge>;
  if (scan.status === "error") return <Badge tone="red">scan error</Badge>;
  const bad = (scan.critical || 0) + (scan.high || 0);
  return <span className="flex items-center gap-1.5">{bad ? <ShieldAlert className="h-4 w-4 text-red-500" /> : <ShieldCheck className="h-4 w-4 text-green-500" />}
    <span className={bad ? "font-semibold text-red-600" : ""}>{bad}</span></span>;
}

export default function Images() {
  const { days } = useWorkspace();
  const nav = useNavigate();
  const [selected, setSelected] = useState<string | null>(null);
  const [tab, setTab] = useState("overview");
  const [sub, setSub] = useState("details");
  const [qi, setQi] = useState("");
  const [qe, setQe] = useState("");
  const [pi, setPi] = useState(1);
  const [pe, setPe] = useState(1);
  const [modal, setModal] = useState<null | "env" | "image" | "dockerfile">(null);
  const [toast, setToast] = useState<string | null>(null);
  const query = useConsole<any>("images", { days, selected }, { placeholderData: (p: any) => p } as any);
  const scan = useAction((id: string) => api("POST", `/api/images/${id}/scan/run`));
  if (query.isLoading) return <Loading />;
  if (query.error) return <ErrorBox error={query.error} />;
  const d = query.data;
  const k = d.kpis;
  const s = d.selected;
  const per = 8;
  const imgs = d.images.filter((i: any) => !qi || `${i.name}:${i.tag}`.toLowerCase().includes(qi.toLowerCase()));
  const envs = d.environments.filter((e: any) => !qe || e.name.toLowerCase().includes(qe.toLowerCase()));
  const stackTotal = d.stack.images + d.stack.environments;
  const storTotal = d.storage_by_type.reduce((a: number, x: any) => a + x.bytes, 0);
  const copy = (text: string, what: string) => { navigator.clipboard?.writeText(text); setToast(`${what} copied`); };

  const imageTable = (full: boolean) => (
    <Card title={`Container Images (${d.images.length})`} className="min-w-0" action={<SearchInput value={qi} onChange={(v) => { setQi(v); setPi(1); }} placeholder="Search images…" />}>
      <DataTable checkbox dense rows={full ? imgs : imgs.slice((pi - 1) * per, pi * per)} rowKey={(r: any) => r.id} selected={s?.id} onRowClick={(r: any) => setSelected(r.id)}
        empty="No images registered. CI registers them with POST /api/workspaces/{ws}/images." columns={[
          { key: "n", header: "Image Name", render: (r: any) => <span className="flex items-center gap-2 font-medium"><Boxes className="h-4 w-4 text-brand-600" />{r.name}</span> },
          { key: "t", header: "Tag", render: (r: any) => <span className="rounded border border-line px-1.5 py-0.5 font-mono text-[11.5px]">{r.tag}</span> },
          { key: "sz", header: "Size", align: "right", render: (r: any) => bytes(r.size_bytes) },
          { key: "k", header: "Type", render: (r: any) => <Badge tone={IMG_TONE[r.kind]}>{r.kind === "automl" ? "AutoML" : r.kind === "etl" ? "ETL" : tt(r.kind)}</Badge> },
          { key: "v", header: "Vuln", render: (r: any) => <Vuln scan={r.scan} /> },
          { key: "u", header: "Updated", render: (r: any) => dateTime(r.updated_at) },
          { key: "a", header: "", render: (r: any) => <RowMenu items={[{ label: "Open", onClick: () => setSelected(r.id) },
            { label: "Copy pull command", onClick: () => copy(`docker pull ${r.ref}`, "Pull command") }]} /> }]} />
      {!full && <Pager page={pi} perPage={per} total={imgs.length} noun="images" onPage={setPi} />}
    </Card>
  );
  const envTable = (full: boolean) => (
    <Card title={`Python Environments (${d.environments.length})`} className="min-w-0" action={<SearchInput value={qe} onChange={(v) => { setQe(v); setPe(1); }} placeholder="Search environments…" />}>
      <DataTable checkbox dense rows={full ? envs : envs.slice((pe - 1) * per, pe * per)} rowKey={(r: any) => r.id} empty="No environments yet." columns={[
        { key: "n", header: "Environment", render: (r: any) => <span className="flex items-center gap-2 font-medium"><Package className="h-4 w-4 text-brand-600" />{r.name}</span> },
        { key: "p", header: "Python", render: (r: any) => r.python },
        { key: "k", header: "Packages", align: "right", render: (r: any) => num(r.packages) },
        { key: "t", header: "Type", render: (r: any) => <Badge tone={(ENV_LABEL[r.kind] || ENV_LABEL.other)[1]}>{(ENV_LABEL[r.kind] || ENV_LABEL.other)[0]}</Badge> },
        { key: "u", header: "Updated", render: (r: any) => date(r.updated_at) },
        ...(full ? [{ key: "i", header: "Images", render: (r: any) => r.images.join(", ") || "–" }, { key: "l", header: "Lock", render: (r: any) => <span className="font-mono text-[11.5px]">{r.lock_sha256.slice(0, 12)}</span> }] : [])]} />
      {!full && <Pager page={pe} perPage={per} total={envs.length} noun="environments" onPage={setPe} />}
    </Card>
  );

  const sc = s?.scan || {};
  const panel = s ? (
    <Card className="min-w-0">
      <div className="flex items-start justify-between gap-2"><h2 className="flex min-w-0 items-center gap-2 text-[17px] font-bold"><Boxes className="h-5 w-5 shrink-0 text-brand-600" />
        <span className="truncate">{s.name}:{s.tag}</span></h2>
        {s.signed ? <Badge tone="green"><CheckCircle2 className="h-3.5 w-3.5" />Verified</Badge> : <Badge tone="amber">Unsigned</Badge>}</div>
      {s.description && <p className="mt-1 text-[13px] text-ink-700">{s.description}</p>}
      <div className="mt-3 flex flex-wrap gap-2">
        <Button variant="primary" className="!py-1.5" icon={PlayCircle} onClick={() => nav("/compute/jobs")}>Run Job</Button>
        <Button className="!py-1.5" icon={FileCode2} disabled={!s.dockerfile} title={s.dockerfile ? "Dockerfile to build a new version" : "No environment linked"} onClick={() => setModal("dockerfile")}>Build New</Button>
        <Button className="!py-1.5" icon={Download} onClick={() => copy(`docker pull ${s.ref}`, "Pull command")}>Pull</Button>
        <RowMenu items={[{ label: s.trivy_available ? "Scan now (Trivy)" : "Scan now (Trivy not installed)", disabled: !s.trivy_available,
          onClick: () => scan.mutate(s.id, { onSuccess: () => setToast("Scan started"), onError: (e) => setToast(e.message) }) },
          { label: "Copy image URI", onClick: () => copy(s.ref, "Image URI") }]} />
      </div>
      <div className="mt-3"><Tabs active={sub} onChange={setSub} tabs={[{ key: "details", label: "Details" }, { key: "packages", label: "Packages" },
        { key: "vulns", label: "Vulnerabilities" }, { key: "dockerfile", label: "Dockerfile" }]} /></div>
      {sub === "details" && <KV rows={[
        ["Image URI", <span className="break-all font-mono text-[12px]">{s.ref}</span>, Rocket], ["Size", bytes(s.size_bytes), HardDrive],
        ["Base Image", s.base_image || "–", Layers], ["Digest", s.digest ? <span className="font-mono text-[11.5px]">{s.digest.slice(0, 19)}…</span> : "–", Database],
        ["Created On", dateTime(s.created_at), CalendarDays], ["Created By", s.created_by?.name || "–", UserIcon],
        ["Architecture", <span className="flex flex-wrap justify-end gap-1">{s.architectures.map((a: string) => <Badge key={a}>{a}</Badge>)}</span>, Cpu],
        ["Frameworks", <span className="flex flex-wrap justify-end gap-1">{s.frameworks.map((a: string) => <Badge key={a} tone="blue">{a}</Badge>)}</span>, Package],
        ["Environment", s.environment ? `${s.environment.name} (Python ${s.environment.python})` : "–", Layers]]} />}
      {sub === "packages" && (s.environment ? <div className="max-h-72 overflow-auto"><table className="w-full text-[12.5px]"><tbody>
        {s.environment.packages.map((p: any) => <tr key={p.name} className="border-b border-line/70"><td className="py-1">{p.name}</td><td className="py-1 text-right font-mono">{p.version || "–"}</td></tr>)}
      </tbody></table></div> : <Empty>No Python environment is linked to this image.</Empty>)}
      {sub === "vulns" && (s.findings.length ? <DataTable dense rows={s.findings} rowKey={(r: any) => `${r.id}${r.package}`} columns={[
        { key: "id", header: "ID", render: (r: any) => r.id }, { key: "sev", header: "Severity", render: (r: any) => <Badge tone={r.severity === "critical" || r.severity === "high" ? "red" : r.severity === "medium" ? "amber" : "gray"}>{tt(r.severity)}</Badge> },
        { key: "p", header: "Package", render: (r: any) => `${r.package} ${r.installed || ""}` }, { key: "f", header: "Fixed in", render: (r: any) => r.fixed || "–" }]} />
        : <Empty>{sc.status === "not_scanned" ? "Not scanned yet." : "The scanner reported counts only (no per-finding detail)."}</Empty>)}
      {sub === "dockerfile" && (s.dockerfile ? <pre className="max-h-72 overflow-auto rounded-lg bg-navy-950 p-3 text-[12px] text-slate-100">{s.dockerfile}</pre>
        : <Empty>No Dockerfile: link an environment to generate one.</Empty>)}
      <div className="mt-4 flex items-center gap-3 rounded-xl border border-line p-3">
        {sc.status === "passed" ? <ShieldCheck className="h-7 w-7 text-green-500" /> : sc.status === "failed" ? <ShieldAlert className="h-7 w-7 text-red-500" /> : <ScanLine className="h-7 w-7 text-ink-400" />}
        <div className="min-w-0 flex-1"><div className="text-[14px] font-semibold">Security Scan</div>
          <div className="text-[12px] text-ink-700">{sc.status === "passed" ? "No critical or high vulnerabilities" : sc.status === "failed" ? "Critical or high vulnerabilities found"
            : sc.status === "pending" ? "Scanning…" : "Not scanned"}{sc.scanner ? ` · ${sc.scanner}` : ""}{sc.at ? ` · ${ago(sc.at)}` : ""}</div></div>
        {["critical", "high", "medium", "low"].map((x) => <div key={x} className="text-center"><div className={cx("text-[17px] font-bold", (x === "critical" || x === "high") && sc[x] ? "text-red-600" : x === "low" ? "text-brand-600" : "")}>{sc[x] ?? "–"}</div>
          <div className="text-[11px] text-ink-500">{tt(x)}</div></div>)}
      </div>
    </Card>
  ) : <Card><Empty>No images yet.</Empty></Card>;

  const overview = (
    <>
      <div className="mb-4 grid gap-4 md:grid-cols-2 2xl:grid-cols-4">
        <Card title="Compute Stack Overview">
          <div className="flex flex-wrap items-center gap-4">
            <Donut size={128} thickness={18} data={[{ name: "images", value: d.stack.images, color: C.blue }, { name: "envs", value: d.stack.environments, color: C.purple }]}
              center={<div><div className="text-[24px] font-bold leading-none">{stackTotal}</div><div className="text-[12px] text-ink-700">Total</div></div>} />
            <Legend className="min-w-[160px] flex-1" items={[{ label: "Container Images", color: C.blue, value: `${d.stack.images}` }, { label: "Python Environments", color: C.purple, value: `${d.stack.environments}` },
              { label: "Base Images", color: C.green, value: `${d.stack.base}` }, { label: "Custom Images", color: C.amber, value: `${d.stack.custom}` }]} />
          </div>
        </Card>
        <Card title="Image Pulls & Builds" action={<InlineLegend items={[{ label: "Pulls", color: C.blue }, { label: "Builds", color: C.purple }]} />}>
          <AreaLines height={160} labels={d.trend.days.map(dayLabel)} series={[{ key: "pulls", label: "Pulls", color: C.blue }, { key: "builds", label: "Builds", color: C.purple }]} data={d.trend} />
        </Card>
        <Card title={`Storage by Type (${bytes(storTotal)})`}>
          <div className="flex flex-wrap items-center gap-4">
            <Donut size={128} thickness={18} data={d.storage_by_type.map((x: any) => ({ name: x.kind, value: x.bytes, color: IMG_COLOR[x.kind] || C.slate }))}
              center={<div><div className="text-[18px] font-bold leading-none">{bytes(storTotal, 0)}</div><div className="text-[12px] text-ink-700">Used</div></div>} />
            <Legend className="min-w-[160px] flex-1" items={d.storage_by_type.map((x: any) => ({ label: `${tt(x.kind)}`, color: IMG_COLOR[x.kind] || C.slate,
              value: `${bytes(x.bytes, 0)} (${storTotal ? ((x.bytes / storTotal) * 100).toFixed(1) : 0}%)` }))} />
          </div>
        </Card>
        <Card title="Recent Activity">
          {d.activity.length ? <ul className="space-y-2.5">{d.activity.slice(0, 5).map((a: any, i: number) => {
            const [label, I] = ACT[a.action] || [a.action, Hammer];
            return <li key={i} className="flex items-center gap-2.5 text-[13px]"><I className="h-4 w-4 shrink-0 text-brand-600" />
              <span className="min-w-0 flex-1 truncate">{label}: <b>{a.target}</b>{a.details?.status ? ` · ${a.details.status}` : ""}</span><span className="shrink-0 text-[12px] text-ink-500">{ago(a.at)}</span></li>;
          })}</ul> : <Empty>No activity yet.</Empty>}
        </Card>
      </div>
      <div className="grid gap-4 xl:grid-cols-2 2xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)_400px]">
        {imageTable(false)}{envTable(false)}<div className="min-w-0 xl:col-span-2 2xl:col-span-1">{panel}</div>
      </div>
    </>
  );

  return (
    <>
      <PageHeader crumbs={[{ label: "Compute", to: "/compute" }, { label: "Images & Environments" }]} title="Images & Environments"
        subtitle="Manage container images and Python environments for reproducible, scalable, and consistent ML workloads."
        actions={<><PeriodSelect /><RefreshButton /><Button variant="primary" icon={Plus} onClick={() => setModal("env")}>New Environment</Button>
          <Button icon={Boxes} onClick={() => setModal("image")}>Register Image</Button></>} />
      <KpiRow cols={8}>
        <KpiCard icon={Boxes} label="Total Images" value={num(k.images)} delta={k.images_change} />
        <KpiCard icon={Layers} label="Total Environments" value={num(k.environments)} delta={k.environments_change} tone="purple" />
        <KpiCard icon={Warehouse} label="Registries" value={num(k.registries)} />
        <KpiCard icon={Database} label="Storage Used" value={bytes(k.storage_bytes, 0)} delta={k.storage_change} />
        <KpiCard icon={ShieldCheck} label="Secure Images" value={<>{num(k.secure)}<span className="ml-1 text-[14px] font-semibold text-ink-700">({k.secure_pct ?? 0}%)</span></>} tone="green" />
        <KpiCard icon={TriangleAlert} label="Vulnerabilities" value={num(k.vulnerabilities)} tone="red" highlight={k.vulnerabilities ? "red" : undefined} />
        <KpiCard icon={Rocket} label={`Builds (${days}d)`} value={num(k.builds)} delta={k.builds_change} />
        <KpiCard icon={Download} label={`Pulls (${days}d)`} value={num(k.pulls)} delta={k.pulls_change} />
      </KpiRow>
      <Tabs active={tab} onChange={setTab} tabs={[{ key: "overview", label: "Overview", icon: Boxes }, { key: "images", label: "Images", icon: Layers },
        { key: "envs", label: "Environments", icon: Package }, { key: "scan", label: "Build & Scan", icon: ScanLine }]} />
      {tab === "overview" && overview}
      {tab === "images" && <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_400px]">{imageTable(true)}{panel}</div>}
      {tab === "envs" && envTable(true)}
      {tab === "scan" && (
        <Card title="Vulnerability scans" subtitle="(critical / high fail the scan)">
          <DataTable rows={d.images} rowKey={(r: any) => r.id} onRowClick={(r: any) => { setSelected(r.id); setTab("images"); }} columns={[
            { key: "n", header: "Image", render: (r: any) => <b>{r.name}:{r.tag}</b> }, { key: "s", header: "Status", render: (r: any) => <Badge tone={r.scan.status === "passed" ? "green" : r.scan.status === "failed" ? "red" : "gray"}>{tt(r.scan.status)}</Badge> },
            ...["critical", "high", "medium", "low"].map((x) => ({ key: x, header: tt(x), align: "right" as const, render: (r: any) => r.scan[x] ?? "–" })),
            { key: "sc", header: "Scanner", render: (r: any) => r.scan.scanner || "–" }, { key: "at", header: "Scanned", render: (r: any) => (r.scan.at ? ago(r.scan.at) : "–") },
            { key: "sig", header: "Signed", render: (r: any) => (r.signed ? "Yes" : "No") }]} />
          <p className="mt-3 text-[12.5px] text-ink-500">CI pushes scan results with <code>PUT /api/images/&#123;id&#125;/scan</code>. With Trivy installed on the Hub machine, "Scan now" runs it in place.</p>
        </Card>
      )}
      {modal === "env" && <NewEnv onClose={() => setModal(null)} onDone={(n) => { setModal(null); setToast(`Environment ${n} created`); }} />}
      {modal === "image" && <RegisterImage envs={d.environments} onClose={() => setModal(null)} onDone={(n) => { setModal(null); setToast(`Image ${n} registered`); }} />}
      {modal === "dockerfile" && s && <Modal open title={`Build ${s.name}`} onClose={() => setModal(null)} width={640}
        footer={<><Button onClick={() => copy(s.dockerfile, "Dockerfile")} icon={Copy}>Copy</Button><Button variant="primary" onClick={() => setModal(null)}>Done</Button></>}>
        <p className="mb-2 text-[13px] text-ink-700">Generated from the pinned environment <b>{s.environment?.name}</b>. Build it with <code>docker build -t {s.ref.replace(/:[^:]+$/, ":next")} .</code>, push it, then register the new tag.</p>
        <pre className="max-h-96 overflow-auto rounded-lg bg-navy-950 p-3 text-[12px] text-slate-100">{s.dockerfile}</pre></Modal>}
      <Toast message={toast} onClose={() => setToast(null)} />
    </>
  );
}

function NewEnv({ onClose, onDone }: { onClose: () => void; onDone: (n: string) => void }) {
  const { workspace } = useWorkspace();
  const [f, setF] = useState({ name: "", kind: "ml_ds", python: "3.11", requirements: "", capture: false, description: "" });
  const set = (k: string, v: any) => setF((o) => ({ ...o, [k]: v }));
  const m = useAction(() => api("POST", wsPath(workspace, "/environments"), { ...f, python: f.capture ? null : f.python, requirements: f.capture ? null : f.requirements }));
  return (
    <Modal open title="New Python environment" onClose={onClose} width={600}
      footer={<><Button onClick={onClose}>Cancel</Button><Button variant="primary" loading={m.isPending} disabled={!f.name || (!f.capture && !f.requirements.trim())}
        onClick={() => m.mutate(undefined, { onSuccess: () => onDone(f.name) })}>Create</Button></>}>
      <div className="grid grid-cols-2 gap-3">
        <Field label="Name" required><input className={inputCls} value={f.name} onChange={(e) => set("name", e.target.value)} placeholder="ds-env-3.12" /></Field>
        <Field label="Type"><select className={inputCls} value={f.kind} onChange={(e) => set("kind", e.target.value)}>{Object.entries(ENV_LABEL).map(([kk, [l]]) => <option key={kk} value={kk}>{l}</option>)}</select></Field>
        <Field label="Python"><select className={inputCls} disabled={f.capture} value={f.python} onChange={(e) => set("python", e.target.value)}>{["3.10", "3.11", "3.12", "3.13"].map((x) => <option key={x}>{x}</option>)}</select></Field>
        <Field label="Description"><input className={inputCls} value={f.description} onChange={(e) => set("description", e.target.value)} /></Field>
      </div>
      <label className="mt-3 flex items-center gap-2 text-[13px]"><input type="checkbox" checked={f.capture} onChange={(e) => set("capture", e.target.checked)} />
        Capture the Hub's own interpreter and installed packages</label>
      {!f.capture && <div className="mt-3"><Field label="requirements.txt" required hint="One package per line; pin with == for a reproducible lock"><textarea rows={8} className={cx(inputCls, "font-mono text-[12.5px]")}
        value={f.requirements} onChange={(e) => set("requirements", e.target.value)} placeholder={"pandas==2.2.3\nscikit-learn==1.5.2"} /></Field></div>}
      {m.error && <p className="mt-3 text-[13px] text-red-600">{m.error.message}</p>}
    </Modal>
  );
}

function RegisterImage({ envs, onClose, onDone }: { envs: any[]; onClose: () => void; onDone: (n: string) => void }) {
  const { workspace } = useWorkspace();
  const [f, setF] = useState({ name: "", tag: "", kind: "training", registry: "", size_gb: 0, base_image: "", environment_id: "", signed: false });
  const set = (k: string, v: any) => setF((o) => ({ ...o, [k]: v }));
  const m = useAction(() => api("POST", wsPath(workspace, "/images"), { name: f.name, tag: f.tag, kind: f.kind, registry: f.registry, size_bytes: Math.round(f.size_gb * 1e9),
    base_image: f.base_image || null, environment_id: f.environment_id || null, signed: f.signed }));
  return (
    <Modal open title="Register a container image" onClose={onClose} width={600}
      footer={<><Button onClick={onClose}>Cancel</Button><Button variant="primary" loading={m.isPending} disabled={!f.name || !f.tag || !f.registry}
        onClick={() => m.mutate(undefined, { onSuccess: () => onDone(`${f.name}:${f.tag}`) })}>Register</Button></>}>
      <p className="mb-3 text-[13px] text-ink-700">Usually your CI does this after <code>docker push</code>. It counts as one build; push a scan next.</p>
      <div className="grid grid-cols-2 gap-3">
        <Field label="Registry" required><input className={inputCls} value={f.registry} onChange={(e) => set("registry", e.target.value)} placeholder="registry.example.com/team" /></Field>
        <Field label="Image name" required><input className={inputCls} value={f.name} onChange={(e) => set("name", e.target.value)} placeholder="mlpilot-train" /></Field>
        <Field label="Tag" required><input className={inputCls} value={f.tag} onChange={(e) => set("tag", e.target.value)} placeholder="v2.2.0" /></Field>
        <Field label="Type"><select className={inputCls} value={f.kind} onChange={(e) => set("kind", e.target.value)}>{Object.keys(IMG_TONE).map((x) => <option key={x} value={x}>{tt(x)}</option>)}</select></Field>
        <Field label="Size (GB)"><input type="number" min={0} step="0.1" className={inputCls} value={f.size_gb} onChange={(e) => set("size_gb", +e.target.value)} /></Field>
        <Field label="Base image"><input className={inputCls} value={f.base_image} onChange={(e) => set("base_image", e.target.value)} placeholder="python:3.11-slim" /></Field>
        <Field label="Environment"><select className={inputCls} value={f.environment_id} onChange={(e) => set("environment_id", e.target.value)}><option value="">None</option>
          {envs.map((e: any) => <option key={e.id} value={e.id}>{e.name}</option>)}</select></Field>
        <label className="mt-6 flex items-center gap-2 text-[13px]"><input type="checkbox" checked={f.signed} onChange={(e) => set("signed", e.target.checked)} />Signed (cosign / Notary)</label>
      </div>
      {m.error && <p className="mt-3 text-[13px] text-red-600">{m.error.message}</p>}
    </Modal>
  );
}
