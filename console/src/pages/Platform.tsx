// Home, Projects, Datasets, Pipelines, AutoML, Audit, Settings and the ML engine pages,
// on the Hub's existing APIs (projects, datasets, workflows, AutoPilot, audit, tokens, platform).
import { useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";
import { AlertTriangle, AudioLines, Box, Cpu, Database, FileText, FolderOpen, Image, KeyRound, LayoutGrid, MessageSquareText,
  Play, Plus, Rocket, ShieldCheck, Sparkles, Table2, Upload, Video, Waves, Workflow, Gauge, ArrowRight, PieChart } from "lucide-react";
import { api, auth, useAction, useConsole, useHub, wsPath } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { ago, bytes, compact, dateTime, metric, num, title as tt } from "../lib/format";
import { Badge, Button, Card, DataTable, Empty, ErrorBox, KpiCard, KpiRow, Loading, PageHeader, Progress, StatusBadge, Tabs, cx } from "../components/ui";
import DatasetJourney from "./DatasetJourney";
import { download } from "../lib/bi";
import { useT } from "../lib/i18n";
import { Field, inputCls, Modal, Toast } from "../components/controls";
import { SecondFactorSetup, SecurityPosture } from "../components/security";
import { DirectoryCard, LicenseCard, PowerBICard, RolesCard } from "../components/enterprise";

export function Home() {
  const t = useT();
  const { workspace, me } = useWorkspace();
  const ov = useHub<any>("/api/workspaces/{ws}/overview");
  const dep = useConsole<any>("deployments", { page_size: 5 });
  const inc = useConsole<any>("incidents", { days: 7 });
  if (ov.isLoading) return <Loading />;
  if (ov.error) return <ErrorBox error={ov.error} />;
  const c = ov.data.counts;
  const name = me?.name || me?.email || "there";
  const hour = new Date().getHours();
  const greet = hour < 12 ? "Good morning" : hour < 18 ? "Good afternoon" : "Good evening";
  const quick: [string, string, string, typeof Upload][] = [
    ["Upload a dataset", "CSV, Excel or Parquet", "/datasets", Upload],
    ["Train with AutoPilot", "Describe the goal in words", "/automl", Sparkles],
    ["Open a notebook", "Python, with your data loaded", "/notebooks", FileText],
    ["Explore with AutoBI", "Charts and answers, no code", "/autobi/analysis", PieChart],
  ];
  return (
    <>
      <section className="relative mb-5 overflow-hidden rounded-3xl bg-hero-gradient p-6 text-white shadow-[0_24px_60px_-24px_rgba(49,46,129,.8)] sm:p-7">
        <div aria-hidden className="pointer-events-none absolute -right-24 -top-24 h-72 w-72 rounded-full bg-fuchsia-500/30 blur-3xl" />
        <div aria-hidden className="pointer-events-none absolute -bottom-32 left-1/3 h-72 w-72 rounded-full bg-sky-400/20 blur-3xl" />
        <div aria-hidden className="pointer-events-none absolute inset-0 opacity-[0.08] [background-image:radial-gradient(rgba(255,255,255,.9)_1px,transparent_1px)] [background-size:18px_18px] [mask-image:linear-gradient(90deg,transparent,black_60%)]" />
        <div className="relative flex flex-wrap items-end justify-between gap-5">
          <div className="min-w-0">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-white/15 bg-white/10 px-2.5 py-0.5 text-[12px] font-medium text-indigo-100 backdrop-blur">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 shadow-[0_0_8px_#34d399]" />Workspace · {workspace}</span>
            <h1 className="mt-3 text-[30px] font-bold leading-tight tracking-[-0.03em] sm:text-[34px]">{t(greet)}, {name.split(" ")[0]}</h1>
            <p className="mt-1.5 max-w-xl text-[14.5px] text-indigo-100/85">Your data science platform at a glance: what's training, what's live and what needs you.</p>
          </div>
          <Link to="/start" className="press inline-flex items-center gap-2 rounded-xl bg-white px-4 py-2.5 text-[14px] font-semibold text-brand-700 shadow-[0_10px_30px_-10px_rgba(0,0,0,.5)] hover:bg-indigo-50">
            <Sparkles className="h-4 w-4" />Quick Start: data to answers</Link>
        </div>
        <div className="relative mt-6 grid gap-2.5 sm:grid-cols-2 xl:grid-cols-4">
          {quick.map(([label, sub, to, Icon]) => (
            <Link key={to} to={to} className="group flex items-center gap-3 rounded-2xl border border-white/10 bg-white/[0.07] px-3.5 py-3 backdrop-blur transition-colors hover:border-white/25 hover:bg-white/[0.12]">
              <span className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-white/15 text-white"><Icon className="h-[18px] w-[18px]" /></span>
              <span className="min-w-0 flex-1"><span className="block truncate text-[14px] font-semibold">{t(label)}</span><span className="block truncate text-[12.5px] text-indigo-100/70">{t(sub)}</span></span>
              <ArrowRight className="h-4 w-4 shrink-0 text-white/50 transition-transform duration-200 group-hover:translate-x-0.5 group-hover:text-white" />
            </Link>
          ))}
        </div>
      </section>
      <KpiRow cols={6}>
        <KpiCard icon={FolderOpen} label="Projects" value={num(c.projects)} />
        <KpiCard icon={Table2} label="Datasets" value={num(c.datasets)} />
        <KpiCard icon={Box} label="Models" value={num(c.models)} tone="purple" />
        <KpiCard icon={Rocket} label="Active Deployments" value={num(c.active_deployments)} tone="green" />
        <KpiCard icon={ShieldCheck} label="Pending Approvals" value={num(c.pending_approvals)} tone="amber" />
        <KpiCard icon={AlertTriangle} label="Open Incidents" value={num(inc.data?.kpis.open_incidents)} tone="red" />
      </KpiRow>
      <div className="grid gap-4 xl:grid-cols-3">
        <Card title="Production models" action={<Link to="/monitoring/models" className="text-[13px] font-semibold text-brand-600">Monitoring →</Link>}>
          <DataTable dense rows={dep.data?.deployments || []} rowKey={(r: any) => r.id} empty="No deployments yet." columns={[
            { key: "name", header: "Deployment", render: (r: any) => <Link to={`/deployments?selected=${r.id}`} className="font-medium text-brand-600">{r.name}</Link> },
            { key: "env", header: "Env", render: (r: any) => <StatusBadge status={r.environment === "dev" ? "development" : r.environment} /> },
            { key: "req", header: "Req (24h)", align: "right" as const, render: (r: any) => compact(r.requests_24h) }]} />
        </Card>
        <Card title="Recent AutoPilot runs" action={<Link to="/automl" className="text-[13px] font-semibold text-brand-600">AutoML →</Link>}>
          <ul className="-mx-1 space-y-0.5 text-[13px]">{ov.data.recent_runs.map((r: any) => <li key={r.id}><Link to="/automl" className="flex items-center gap-2.5 rounded-xl px-2 py-2 hover:bg-ink-50"><StatusBadge status={r.status} dot /><span className="min-w-0 flex-1 truncate font-medium">{r.goal}</span><span className="shrink-0 text-[12px] text-ink-400">{ago(r.created_at)}</span></Link></li>)}
            {ov.data.recent_runs.length === 0 && <li><Empty>No runs yet. <Link to="/automl" className="font-semibold text-brand-600">Start one</Link></Empty></li>}</ul>
        </Card>
        <Card title="Activity" action={<Link to="/governance/audit" className="text-[13px] font-semibold text-brand-600">Audit →</Link>}>
          <ol className="relative space-y-3 text-[13px] before:absolute before:bottom-2 before:left-[7px] before:top-2 before:w-px before:bg-line">{ov.data.activity.slice(0, 8).map((a: any) => <li key={a.id} className="relative flex gap-3"><span className="relative z-[1] mt-1 h-[15px] w-[15px] shrink-0 rounded-full border-[3px] border-white bg-gradient-to-br from-brand-400 to-violet-500 shadow-[0_0_0_1px_#e0e7ff]" /><span className="min-w-0 flex-1 truncate"><span className="font-medium text-ink-900">{tt(a.action.replace(".", " "))}</span><span className="text-ink-500">: {a.target}</span></span><span className="shrink-0 text-[12px] text-ink-400">{ago(a.ts)}</span></li>)}
            {ov.data.activity.length === 0 && <li><Empty>Nothing has happened here yet.</Empty></li>}</ol>
        </Card>
      </div>
    </>
  );
}

export function Projects() {
  const { workspace } = useWorkspace();
  const p = useHub<any[]>("/api/workspaces/{ws}/projects");
  const [open, setOpen] = useState(false);
  const [f, setF] = useState({ name: "", description: "", domain: "" });
  const m = useAction(() => api("POST", wsPath(workspace, "/projects"), { ...f, domain: f.domain || null }));
  return (
    <>
      <PageHeader title="Projects" subtitle="Group datasets, models, workflows and runs by business problem." actions={<Button variant="primary" icon={Plus} onClick={() => setOpen(true)}>New Project</Button>} />
      {p.isLoading ? <Loading /> : p.error ? <ErrorBox error={p.error} /> : (
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {(p.data || []).map((x) => (
            <Card key={x.id} title={<span className="flex items-center gap-2"><FolderOpen className="h-5 w-5 text-brand-600" />{x.name}</span>} action={<StatusBadge status={x.status} />}>
              <p className="min-h-[40px] text-[13.5px] text-ink-700">{x.description || "–"}</p>
              <div className="mt-3 flex flex-wrap gap-3 text-[12.5px] text-ink-700">{x.domain && <Badge tone="purple">{tt(x.domain)}</Badge>}{Object.entries(x.counts || {}).map(([k, v]: any) => <span key={k}>{v} {k}</span>)}</div>
            </Card>
          ))}
          {(p.data || []).length === 0 && <Empty>No projects yet.</Empty>}
        </div>
      )}
      <Modal open={open} onClose={() => setOpen(false)} title="New project" footer={<><Button onClick={() => setOpen(false)}>Cancel</Button><Button variant="primary" disabled={!f.name} loading={m.isPending} onClick={() => m.mutate(undefined, { onSuccess: () => setOpen(false) })}>Create</Button></>}>
        <div className="space-y-3"><Field label="Name" required><input className={inputCls} value={f.name} onChange={(e) => setF({ ...f, name: e.target.value })} /></Field>
          <Field label="Description"><input className={inputCls} value={f.description} onChange={(e) => setF({ ...f, description: e.target.value })} /></Field>
          <Field label="Industry (optional)"><input className={inputCls} value={f.domain} onChange={(e) => setF({ ...f, domain: e.target.value })} placeholder="retail, banking, healthcare…" /></Field></div>
        {m.error && <p className="mt-2 text-[13px] text-red-600">{m.error.message}</p>}
      </Modal>
    </>
  );
}

export function Datasets() {
  const { workspace } = useWorkspace();
  const ds = useHub<any[]>("/api/workspaces/{ws}/datasets");
  const projects = useHub<any[]>("/api/workspaces/{ws}/projects");
  const [params, setParams] = useSearchParams();
  const tab = params.get("tab") === "journey" ? "journey" : "list";
  const sel = params.get("dataset");
  const setSel = (id: string | null, t: string = tab) => setParams((p) => {
    const n = new URLSearchParams(p);
    if (id) n.set("dataset", id); else n.delete("dataset");
    if (t === "journey") n.set("tab", "journey"); else n.delete("tab");
    return n;
  }, { replace: true });
  const [uploadProject, setUploadProject] = useState("");
  const detail = useHub<any>(sel ? `/api/datasets/${sel}` : null);
  const [toast, setToast] = useState<string | null>(null);
  const up = useAction(async (file: File) => {
    const fd = new FormData(); fd.append("file", file);
    if (uploadProject) fd.append("project_id", uploadProject);
    const r = await fetch(wsPath(workspace, "/datasets"), { method: "POST", headers: auth.headers(), body: fd });
    const j = await r.json(); if (!r.ok) throw new Error(typeof j.detail === "string" ? j.detail : "Upload failed"); return j;
  });
  const d = detail.data;
  return (
    <>
      <PageHeader title="Datasets" subtitle="Versioned datasets with profiles, quality scores and lineage."
        actions={<div className="flex items-center gap-2">
          <select aria-label="Project for the upload" className={cx(inputCls, "h-10 w-48")} value={uploadProject} onChange={(e) => setUploadProject(e.target.value)}>
            <option value="">No project</option>{(projects.data || []).map((p: any) => <option key={p.id} value={p.id}>{p.name}</option>)}</select>
          <label className="press inline-flex h-10 cursor-pointer items-center gap-2 whitespace-nowrap rounded-xl border border-brand-600 bg-gradient-to-b from-brand-500 to-brand-600 px-3.5 text-[14px] font-semibold text-white shadow-[0_6px_16px_-6px_rgba(79,70,229,.65),inset_0_1px_0_rgba(255,255,255,.2)] hover:to-brand-700 focus-within:ring-4 focus-within:ring-brand-500/25"><Upload className="h-4 w-4" />Upload dataset
          <input type="file" className="sr-only" onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ""; if (f) up.mutate(f, {
            onSuccess: (r: any) => { setToast(`${r.name} v${r.version} uploaded`); ds.refetch(); setSel(r.id, "journey"); }, onError: (er) => setToast(er.message) }); }} /></label></div>} />
      <Tabs active={tab} onChange={(t) => setSel(sel, t)} tabs={[{ key: "list", label: "Datasets", icon: Database }, { key: "journey", label: "Journey", icon: Workflow }]} />
      {tab === "journey" ? (ds.isLoading ? <Loading /> : <DatasetJourney datasets={ds.data || []} datasetId={sel} onPick={(id) => setSel(id, "journey")} />) : (
      <div className="grid gap-4 xl:grid-cols-[1.4fr_1fr]">
        <Card title={`Datasets (${ds.data?.length ?? 0})`}>
          {ds.isLoading ? <Loading /> : <DataTable rows={ds.data || []} rowKey={(r: any) => r.id} selected={sel} onRowClick={(r: any) => setSel(r.id)} columns={[
            { key: "name", header: "Name", render: (r: any) => <span className="flex items-center gap-2 font-medium"><Database className="h-4 w-4 text-brand-600" />{r.name}</span> },
            { key: "v", header: "Versions", align: "right" as const, render: (r: any) => r.versions }, { key: "rows", header: "Rows", align: "right" as const, render: (r: any) => num(r.rows) },
            { key: "cols", header: "Columns", align: "right" as const, render: (r: any) => num(r.columns) },
            { key: "q", header: "Quality", render: (r: any) => r.quality_score == null ? "–" : <Badge tone={r.quality_score >= 95 ? "green" : r.quality_score >= 90 ? "amber" : "red"}>{r.quality_score}</Badge> },
            { key: "zone", header: "Zone", render: (r: any) => r.zone ? tt(r.zone) : "–" }, { key: "c", header: "Updated", render: (r: any) => ago(r.created_at) }]} />}
        </Card>
        <Card title={d ? `${d.name} v${d.version}` : "Dataset"} action={d ? <div className="flex gap-2">
          <Button icon={Table2} title="Download as an Excel workbook" onClick={() => download(`/api/datasets/${d.id}/export?format=xlsx`, `${d.name}-v${d.version}.xlsx`).catch((e) => alert(e.message))}>Excel</Button>
          <Button icon={Workflow} onClick={() => setSel(d.id, "journey")}>View journey</Button></div> : undefined}>
          {!sel ? <Empty>Select a dataset.</Empty> : !d ? <Loading /> : (
            <div className="space-y-4 text-[13px]">
              <div className="grid grid-cols-3 gap-2">{[["Rows", num(d.rows)], ["Columns", num(d.columns)], ["Size", bytes(d.size_bytes)]].map(([l, v]) => <div key={l} className="rounded-lg border border-line p-2"><div className="text-ink-700">{l}</div><div className="text-[17px] font-bold">{v}</div></div>)}</div>
              {d.quality?.dimensions && <div className="space-y-2">{Object.entries(d.quality.dimensions).map(([k, v]: any) => <div key={k} className="grid grid-cols-[100px_1fr_44px] items-center gap-2"><span>{tt(k)}</span><Progress value={v} tone={v >= 95 ? "green" : "amber"} /><span className="text-right">{v}</span></div>)}</div>}
              <div><div className="mb-1 font-semibold">Issues</div><ul className="space-y-1">{(d.quality?.issues || []).slice(0, 6).map((i: any, n: number) => <li key={n} className="flex gap-2"><AlertTriangle className={cx("h-4 w-4 shrink-0", i.severity === "high" ? "text-red-500" : "text-amber-500")} />{i.title || i.check}: {i.message}</li>)}</ul></div>
              <div><div className="mb-1 font-semibold">Versions</div>{d.versions.map((v: any) => <div key={v.id} className="flex justify-between border-b border-line py-1 last:border-0"><span>v{v.version}</span><span>{num(v.rows)} rows</span><span>{dateTime(v.created_at)}</span></div>)}</div>
            </div>
          )}
        </Card>
      </div>)}
      <Toast message={toast} onClose={() => setToast(null)} />
    </>
  );
}

export function Pipelines() {
  const wf = useHub<any[]>("/api/workspaces/{ws}/workflows");
  const runs = useHub<any[]>("/api/workspaces/{ws}/autopilot/runs");
  return (
    <>
      <PageHeader title="Pipelines" subtitle="Versioned workflows and their runs (plan → train → evaluate → register → deploy)." actions={<Link to="/automl"><Button variant="primary" icon={Plus}>New Pipeline</Button></Link>} />
      <div className="grid gap-4 xl:grid-cols-2">
        <Card title={`Workflows (${wf.data?.length ?? 0})`}>
          <DataTable rows={wf.data || []} rowKey={(r: any) => r.id} empty="No saved workflows." columns={[{ key: "name", header: "Name", render: (r: any) => <span className="flex items-center gap-2"><Workflow className="h-4 w-4 text-brand-600" />{r.name}</span> },
            { key: "v", header: "Version", render: (r: any) => `v${r.version}` }, { key: "steps", header: "Steps", render: (r: any) => (r.steps || []).length }, { key: "s", header: "Schedule", render: (r: any) => r.schedule || "–" }, { key: "runs", header: "Runs", align: "right" as const }]} />
        </Card>
        <Card title={`Runs (${runs.data?.length ?? 0})`}>
          <DataTable rows={runs.data || []} rowKey={(r: any) => r.id} empty="No runs yet." columns={[{ key: "goal", header: "Goal", render: (r: any) => <span className="line-clamp-1 max-w-[260px]">{r.goal?.description || r.goal?.name || "–"}</span> },
            { key: "status", header: "Status", render: (r: any) => <StatusBadge status={r.status} /> }, { key: "m", header: "Model", render: (r: any) => r.model_name ? `${r.model_name} v${r.model_version}` : "–" },
            { key: "c", header: "Started", render: (r: any) => ago(r.created_at) }]} />
        </Card>
      </div>
    </>
  );
}

export function AutoML() {
  const { workspace } = useWorkspace();
  const ds = useHub<any[]>("/api/workspaces/{ws}/datasets");
  const runs = useHub<any[]>("/api/workspaces/{ws}/autopilot/runs", undefined, { refetchInterval: 5000 });
  const [text, setText] = useState("");
  const [dataset, setDataset] = useState("");
  const [toast, setToast] = useState<string | null>(null);
  const plan = useAction(() => api("POST", wsPath(workspace, "/autopilot/plan"), { text, dataset_id: dataset || null }));
  const run = useAction((goal: any) => api("POST", wsPath(workspace, "/autopilot/runs"), { goal, dataset_id: dataset || null }));
  const p = plan.data as any;
  return (
    <>
      <PageHeader title="AutoML" subtitle="Describe the goal in plain English: AutoPilot plans and runs the whole workflow with gates and approvals." />
      <div className="grid gap-4 xl:grid-cols-[1.1fr_1fr]">
        <Card title="New AutoPilot run">
          <Field label="Goal" hint='e.g. "predict churn from customer data, AUC at least 0.85, explainable, latency under 100 ms"'>
            <textarea className={cx(inputCls, "h-24")} value={text} onChange={(e) => setText(e.target.value)} /></Field>
          <div className="mt-3"><Field label="Dataset"><select className={inputCls} value={dataset} onChange={(e) => setDataset(e.target.value)}><option value="">Select…</option>{(ds.data || []).map((d) => <option key={d.id} value={d.id}>{d.name} v{d.version}</option>)}</select></Field></div>
          <div className="mt-4 flex gap-2"><Button icon={Sparkles} disabled={text.length < 3} loading={plan.isPending} onClick={() => plan.mutate(undefined)}>Plan</Button>
            <Button variant="primary" icon={Play} disabled={!p} loading={run.isPending} onClick={() => run.mutate(p.goal, { onSuccess: () => setToast("Run started"), onError: (e) => setToast(e.message) })}>Run</Button></div>
          {plan.error && <p className="mt-2 text-[13px] text-red-600">{plan.error.message}</p>}
          {p && <div className="mt-4"><div className="mb-1 text-[13.5px] font-semibold">Plan</div><ol className="space-y-1 text-[13px]">{p.steps.map((s: any, i: number) => <li key={i} className="flex gap-2"><span className="text-ink-500">{i + 1}.</span>{s.tool || s.name}</li>)}</ol></div>}
        </Card>
        <Card title="AutoPilot runs">
          <DataTable rows={runs.data || []} rowKey={(r: any) => r.id} empty="No runs yet." columns={[{ key: "g", header: "Goal", render: (r: any) => <span className="line-clamp-1 max-w-[240px]">{r.goal?.description || r.goal?.name}</span> },
            { key: "s", header: "Status", render: (r: any) => <StatusBadge status={r.status} /> }, { key: "m", header: "Metric", render: (r: any) => Object.entries(r.metrics || {}).slice(0, 1).map(([k, v]: any) => `${k}: ${metric(v)}`).join("") || "–" },
            { key: "c", header: "Started", render: (r: any) => ago(r.created_at) }]} />
        </Card>
      </div>
      <Toast message={toast} onClose={() => setToast(null)} />
    </>
  );
}

export function Audit() {
  const { workspace } = useWorkspace();
  const a = useHub<any[]>("/api/audit", { workspace_name: workspace, limit: 300 });
  const v = useHub<any>("/api/audit/verify");
  return (
    <>
      <PageHeader title="Audit Log" subtitle="Tamper-evident: every entry is hash-chained to the one before it." actions={v.data && <Badge tone={v.data.ok !== false ? "green" : "red"}>{v.data.ok !== false ? "Chain verified" : "Chain broken"}</Badge>} />
      <Card>{a.isLoading ? <Loading /> : a.error ? <ErrorBox error={a.error} /> : <DataTable dense rows={a.data || []} rowKey={(r: any) => String(r.id)} columns={[
        { key: "ts", header: "Time", render: (r: any) => dateTime(r.ts) }, { key: "actor", header: "Actor" }, { key: "action", header: "Action", render: (r: any) => <code className="text-[12px]">{r.action}</code> },
        { key: "target", header: "Target", render: (r: any) => <span className="line-clamp-1 max-w-[320px]">{r.target}</span> }, { key: "hash", header: "Hash", render: (r: any) => <code className="text-[11px] text-ink-500">{r.hash?.slice(0, 12)}</code> }]} />}</Card>
    </>
  );
}

export function Settings() {
  const { workspace, me } = useWorkspace();
  const members = useHub<any[]>("/api/workspaces/{ws}/members");
  const tokens = useHub<any[]>("/api/tokens");
  const plat = useHub<any>("/api/platform");
  const [name, setName] = useState("console");
  const [newTok, setNewTok] = useState<string | null>(null);
  const create = useAction(() => api("POST", "/api/tokens", { name, days: 30 }));
  const revoke = useAction((id: string) => api("DELETE", `/api/tokens/${id}`));
  return (
    <>
      <PageHeader title="Settings" subtitle={`Workspace ${workspace}: members, API tokens and platform.`} />
      <div className="grid gap-4 xl:grid-cols-2">
        <Card title="Members"><DataTable dense rows={members.data || []} rowKey={(r: any) => r.user_id} columns={[{ key: "name", header: "Name", render: (r: any) => r.name || r.user }, { key: "user", header: "Identity" }, { key: "role", header: "Role", render: (r: any) => <Badge tone="blue">{r.role}</Badge> }]} /></Card>
        <Card title="Your API tokens">
          <DataTable dense rows={tokens.data || []} rowKey={(r: any) => r.id} columns={[{ key: "name", header: "Name" }, { key: "c", header: "Created", render: (r: any) => dateTime(r.created_at) }, { key: "e", header: "Expires", render: (r: any) => dateTime(r.expires_at) },
            { key: "x", header: "", render: (r: any) => !r.revoked && <Button className="!py-1" variant="danger" onClick={() => revoke.mutate(r.id)}>Revoke</Button> }]} />
          <div className="mt-3 flex gap-2"><input className={inputCls} value={name} onChange={(e) => setName(e.target.value)} /><Button icon={KeyRound} onClick={() => create.mutate(undefined, { onSuccess: (r: any) => setNewTok(r.token) })}>Create</Button></div>
          {newTok && <div className="mt-3 break-all rounded-lg bg-amber-50 p-3 text-[12.5px] text-amber-800">Copy it now, it won't be shown again:<br /><code>{newTok}</code></div>}
        </Card>
        <SecondFactorSetup enrolled={!!me?.mfa_enrolled} />
        <SecurityPosture />
        <PowerBICard workspace={workspace} />
        {me?.is_admin && <LicenseCard />}
        {me?.is_admin && <RolesCard />}
        {me?.is_admin && <DirectoryCard />}
        <Card title="Platform" className="xl:col-span-2">
          {plat.data && <div className="grid gap-4 md:grid-cols-3 text-[13px]"><div>MLPilot <b>{plat.data.version || "source tree"}</b><br />AutoPilot: {plat.data.autopilot_mode}</div>
            <div><div className="mb-1 font-semibold">Engines</div>{plat.data.engines.map((e: any) => <div key={e.name}>{e.name} {e.available ? "✓" : "– not installed"}</div>)}</div>
            <div><div className="mb-1 font-semibold">Industry packs</div>{plat.data.domains.length} packs</div></div>}
        </Card>
      </div>
    </>
  );
}

const ENGINE: Record<string, { title: string; icon: any; module: string; text: string; install: string; links: [string, string][] }> = {
  tabular: { title: "Tabular", icon: LayoutGrid, module: "mlpilot (core)", install: "dataspoof-mlpilot-tabular", text: "Cleaning pipelines, quality, features, AutoML, evaluation, SHAP, fairness and model cards for tables.", links: [["AutoML", "/automl"], ["Datasets", "/datasets"], ["Model Compare", "/models/compare"]] },
  text: { title: "Text (NLP)", icon: MessageSquareText, module: "mlpilot.text", install: "dataspoof-mlpilot-text", text: "50+ languages offline: normalization, tokenization, quality, keyphrases, topics, entities, embeddings, hybrid search, documents, classifiers and drift.", links: [["Datasets", "/datasets"], ["AutoML", "/automl"]] },
  vision: { title: "Vision (Images)", icon: Image, module: "mlpilot.vision", install: "dataspoof-mlpilot-vision", text: "Dataset intelligence, embeddings, classifiers, detection / segmentation / OCR, annotation, curation, leakage, drift and AutoCV.", links: [["Models", "/models"]] },
  audio: { title: "Audio (Speech)", icon: AudioLines, module: "mlpilot.audio", install: "dataspoof-mlpilot-audio", text: "Audio dataset intelligence, DSP, augmentation, speech (VAD, diarization, transcription), sound events, music and AutoAudio.", links: [["Models", "/models"]] },
  video: { title: "Video", icon: Video, module: "mlpilot.media.video", install: "dataspoof-mlpilot-video", text: "Video quality audits, frame sampling, scene cuts, motion features and clip-level features for AutoML.", links: [["Datasets", "/datasets"]] },
  multimodal: { title: "Multimodal", icon: Waves, module: "mlpilot.engines.multimodal", install: "dataspoof-mlpilot-multimodal", text: "One table mixing values, text and paths to images / audio / video: per-modality features, fusion and modality importance.", links: [["AutoML", "/automl"]] },
};

export function Engine() {
  const { modality = "tabular" } = useParams();
  const nav = useNavigate();
  const plat = useHub<any>("/api/platform");
  const e = ENGINE[modality] || ENGINE.tabular;
  const eng = plat.data?.engines?.find((x: any) => x.name === modality || x.modality === modality);
  return (
    <>
      <PageHeader crumbs={[{ label: "ML Engines" }, { label: e.title }]} title={`${e.title} Engine`} subtitle={e.text} />
      <div className="grid gap-4 xl:grid-cols-3">
        <Card title="Status"><div className="flex items-center gap-3"><e.icon className="h-10 w-10 text-brand-600" /><div>
          <div className="text-[17px] font-bold">{eng ? (eng.available === false ? "Not installed" : "Installed") : plat.isLoading ? "…" : "Available"}</div><div className="text-[13px] text-ink-700">{e.module}</div></div></div>
          {eng?.available === false && <pre className="mt-3 rounded-lg bg-navy-950 p-3 text-[12px] text-slate-100">pip install {e.install}</pre>}</Card>
        <Card title="Get started"><div className="flex flex-wrap gap-2">{e.links.map(([l, to]) => <Button key={to} onClick={() => nav(to)}>{l}</Button>)}</div>
          <p className="mt-3 text-[12.5px] text-ink-500">Python: <code>import mlpilot; mlpilot.{modality === "tabular" ? "AutoML" : modality === "video" ? "media.video" : modality === "multimodal" ? "engines" : modality}</code></p></Card>
        <Card title="Capability package"><div className="text-[13.5px]"><code>{e.install}</code></div><p className="mt-2 text-[12.5px] text-ink-500">Installs MLPilot with exactly this engine's optional dependencies.</p></Card>
      </div>
    </>
  );
}


export function NotFound() {
  return <div className="grid place-items-center py-24 text-center"><Gauge className="mb-3 h-10 w-10 text-ink-400" /><h1 className="text-[22px] font-bold">Page not found</h1><Link to="/" className="mt-2 text-brand-600">Go home</Link></div>;
}

export { Cpu, FileText };
