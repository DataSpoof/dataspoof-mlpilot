import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { AlertTriangle, Archive, Box, CheckCircle2, Database, FileCheck2, FileText, GitBranch, Hourglass, KeyRound, Layers, Rocket,
  Scale, ScrollText, Settings2, ShieldCheck, ShieldAlert, Users, Workflow, XCircle } from "lucide-react";
import { useConsole, useHub, useAction, api, wsPath } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { algo, dateTime, dayLabel, num, title as tt } from "../lib/format";
import { AreaLines } from "../components/charts";
import { Avatar, Badge, Button, C, Card, DataTable, Donut, Empty, ErrorBox, KpiCard, KpiRow, Legend, Loading, PageHeader, StatusBadge, Tabs,
  cx } from "../components/ui";
import { Flow, Modal, PeriodSelect, RefreshButton, Toast } from "../components/controls";

const ST: Record<string, [string, string]> = { compliant: ["Compliant", C.blue], minor: ["Minor Issues", C.amber], major: ["Major Issues", C.red], non_compliant: ["Non-Compliant", C.gray] };
const ROLE: Record<string, [string, string]> = { admin: ["Admins", C.blue], approver: ["Approvers", C.purple], data_scientist: ["Data Scientists", C.green], viewer: ["Viewers", C.sky] };
const VIOL: Record<string, [string, any]> = { open: ["Open", "red"], in_progress: ["In Progress", "blue"], blocked: ["Blocked", "amber"] };
const AUDIT_ICON: Record<string, any> = { policy: ShieldCheck, access: Users, approvals: Box, deployments: Rocket, data: Database };

function Lineage({ l }: { l: any }) {
  if (!l) return <Empty>No staging or production model yet.</Empty>;
  return <Flow steps={[
    ...(l.dataset ? [{ title: l.dataset.name, sub: [l.dataset.zone && tt(l.dataset.zone), l.dataset.format].filter(Boolean).join(" · ") || "dataset", icon: Database, tone: "blue" as const }] : []),
    ...(l.pipeline ? [{ title: l.pipeline, sub: "training pipeline", icon: Workflow, tone: "blue" as const }] : []),
    ...(l.features ? [{ title: `${l.features} features`, sub: "feature set", icon: Layers, tone: "purple" as const }] : []),
    { title: `${l.model} v${l.version}`, sub: `${algo(l.algorithm)} · ${tt(l.stage)}`, icon: Box, tone: "purple" as const },
    ...l.deployments.map((dp: any) => ({ title: dp.name, sub: `deployment · ${dp.environment}`, icon: Rocket, tone: "green" as const }))]} />;
}

export default function Governance() {
  const { days, workspace } = useWorkspace();
  const nav = useNavigate();
  const [tab, setTab] = useState("overview");
  const [toast, setToast] = useState<string | null>(null);
  const [policyEdit, setPolicyEdit] = useState<string | null>(null);
  const q = useConsole<any>("governance", { days });
  const g = useHub<any>(tab === "model" || tab === "policies" ? "/api/workspaces/{ws}/governance" : null);
  const decide = useAction((v: { id: string; ok: boolean }) => api("POST", `/api/promotions/${v.id}/${v.ok ? "approve" : "reject"}`, { note: v.ok ? "approved in console" : "rejected in console" }));
  const risk = useAction((v: { model: string; version: number; risk: string }) => api("PUT", wsPath(workspace, `/models/${v.model}/versions/${v.version}/risk`), { risk: v.risk, note: "set in console" }));
  const savePolicy = useAction((policy: any) => api("PUT", wsPath(workspace, "/policy"), { policy }));
  if (q.isLoading) return <Loading />;
  if (q.error) return <ErrorBox error={q.error} />;
  const d = q.data;
  const k = d.kpis;
  const h = d.health;
  const riskTotal = d.risk.high + d.risk.medium + d.risk.low;
  const accessTotal = d.access.reduce((a: number, x: any) => a + x.count, 0);
  const trendVals = (d.trend.compliance as (number | null)[]).filter((v): v is number => v != null);
  const trendFloor = trendVals.length ? Math.max(0, Math.floor((Math.min(...trendVals) - 5) / 10) * 10) : 0;

  const overview = (
    <>
      <div className="mb-4 grid gap-4 md:grid-cols-2 2xl:grid-cols-4">
        <Card title="Governance Health Score">
          <div className="flex flex-wrap items-center gap-4">
            <Donut size={132} thickness={16} data={Object.keys(ST).map((s) => ({ name: s, value: h[s], color: ST[s][1] }))}
              center={<div><div className="text-[24px] font-bold leading-none">{h.score == null ? "–" : `${h.score}%`}</div><div className="text-[12px] text-ink-700">{h.score == null ? "" : h.score >= 90 ? "Healthy" : h.score >= 75 ? "Fair" : "At risk"}</div></div>} />
            <Legend className="min-w-[160px] flex-1" items={Object.keys(ST).map((s) => ({ label: ST[s][0], color: ST[s][1], value: `${h[s]} (${h.total ? ((h[s] / h.total) * 100).toFixed(1) : 0}%)` }))} />
          </div>
          <p className="mt-2 text-[11.5px] text-ink-500">{h.total} assets: datasets, staging / production models, live deployments and pipelines.</p>
        </Card>
        <Card title="Compliance Trend" subtitle="(policy compliance of governed models)">
          <AreaLines height={170} labels={d.trend.days.map(dayLabel)} yFormat={(v) => `${Math.round(v)}%`} yDomain={[trendFloor, 100]}
            series={[{ key: "compliance", label: "Compliance", color: C.purple }]} data={d.trend} />
        </Card>
        <Card title="AI Risk Overview">
          <div className="flex flex-wrap items-center gap-4">
            <Donut size={132} thickness={16} data={[{ name: "high", value: d.risk.high, color: C.red }, { name: "medium", value: d.risk.medium, color: C.orange }, { name: "low", value: d.risk.low, color: C.green }]}
              center={<div><div className="text-[24px] font-bold leading-none">{k.open_risks}</div><div className="text-[12px] text-ink-700">Open Risks</div></div>} />
            <Legend className="min-w-[160px] flex-1" items={[{ label: "High", color: C.red, value: d.risk.high }, { label: "Medium", color: C.orange, value: d.risk.medium },
              { label: "Low", color: C.green, value: d.risk.low }, { label: "Unclassified", color: C.gray, value: d.risk.unclassified }]} />
          </div>
          <p className="mt-2 text-[11.5px] text-ink-500">Risk class of {riskTotal + d.risk.unclassified} staging / production model versions; high + medium count as open.</p>
        </Card>
        <Card title="Assets by Governance Status">
          <div className="space-y-3.5 pt-1">
            {d.assets.map((a: any) => (
              <div key={a.key} className="grid grid-cols-[92px_1fr_52px] items-center gap-2 text-[13px]">
                <span className="text-ink-700">{a.label}</span>
                <div className="flex h-2.5 overflow-hidden rounded-full bg-slate-100" title={Object.entries(a.counts).map(([s, n]) => `${ST[s][0]}: ${n}`).join(" · ")}>
                  {a.total ? Object.keys(ST).map((s) => <div key={s} style={{ width: `${(a.counts[s] / a.total) * 100}%`, background: s === "compliant" ? C.green : ST[s][1] }} />) : null}
                </div>
                <span className="text-right font-semibold">{a.compliant_pct == null ? "–" : `${a.compliant_pct}%`}</span>
              </div>))}
          </div>
          <p className="mt-3 text-[11.5px] text-ink-500">Share of each kind of asset that is fully compliant.</p>
        </Card>
      </div>
      <div className="mb-4 grid gap-4 xl:grid-cols-[1.25fr_1fr] 2xl:grid-cols-[1.2fr_1.15fr_1fr]">
        <Card title={`Recent Policy Violations (${d.violations_total})`} className="min-w-0">
          <DataTable dense rows={d.violations} rowKey={(r: any) => `${r.at}${r.asset}${r.policy}`} empty="No policy violations." columns={[
            { key: "t", header: "Time", render: (r: any) => <span className="whitespace-nowrap">{dateTime(r.at)}</span> },
            { key: "a", header: "Asset", render: (r: any) => <span className="flex items-center gap-1.5" title={r.detail}>{r.asset_kind === "dataset" ? <Database className="h-3.5 w-3.5 text-brand-600" />
              : r.asset_kind === "access" ? <KeyRound className="h-3.5 w-3.5 text-brand-600" /> : <Box className="h-3.5 w-3.5 text-violet-600" />}<span className="max-w-[170px] truncate text-brand-700">{r.asset}</span></span> },
            { key: "p", header: "Policy", render: (r: any) => <span title={r.detail}>{r.policy}</span> },
            { key: "s", header: "Severity", render: (r: any) => <StatusBadge status={r.severity} /> },
            { key: "st", header: "Status", render: (r: any) => <Badge tone={(VIOL[r.status] || ["", "gray"])[1]}>{(VIOL[r.status] || [tt(r.status)])[0]}</Badge> }]} />
        </Card>
        <Card title="Model Lifecycle Governance">
          <div className="flex flex-wrap items-stretch justify-between gap-2">
            {d.lifecycle.map((s: any, i: number) => {
              const I = [FileText, Hourglass, CheckCircle2, Rocket, Archive][i];
              const tone = ["text-brand-600", "text-violet-600", "text-green-600", "text-violet-600", "text-red-500"][i];
              return (
                <div key={s.key} className="flex items-center gap-2">
                  {i > 0 && <span className="text-ink-400">→</span>}
                  <div className="min-w-[64px] rounded-xl border border-line px-2.5 py-2 text-center"><I className={cx("mx-auto h-5 w-5", tone)} />
                    <div className="mt-1 text-[12px] text-ink-700">{s.label}</div><div className="text-[18px] font-bold">{s.count}</div></div>
                </div>);
            })}
          </div>
          <p className="mt-3 text-[11.5px] text-ink-500">Model versions by stage; In Review are pending promotion requests.</p>
        </Card>
        <Card title="Regulatory & Standards Compliance" className="xl:col-span-2 2xl:col-span-1">
          <ul className="space-y-2">{d.frameworks.map((f: any) => (
            <li key={f.name} className="flex items-center gap-2.5 text-[13px]" title={f.gaps.length ? `Gaps: ${f.gaps.join("; ")}` : "All mapped controls in place"}>
              {f.in_place === f.total ? <CheckCircle2 className="h-4 w-4 shrink-0 text-green-500" /> : <AlertTriangle className="h-4 w-4 shrink-0 text-amber-500" />}
              <span className="min-w-0 flex-1 truncate"><b>{f.name}</b> <span className="text-ink-500">({f.theme})</span></span>
              <Badge tone={f.in_place === f.total ? "green" : "amber"}>{f.in_place}/{f.total} controls</Badge></li>))}</ul>
          <p className="mt-3 text-[11.5px] text-ink-500">Self-assessment: which MLPilot controls are in place for each framework's themes. Not a certification or audit.</p>
        </Card>
      </div>
      <div className="grid gap-4 xl:grid-cols-[1fr_1.6fr_1fr]">
        <Card title="Access Control Summary">
          <div className="flex flex-wrap items-center gap-4">
            <Donut size={132} thickness={18} data={d.access.map((a: any) => ({ name: a.role, value: a.count, color: (ROLE[a.role] || [a.role, C.slate])[1] }))}
              center={<div><div className="text-[24px] font-bold leading-none">{k.users}</div><div className="text-[12px] text-ink-700">Users</div></div>} />
            <Legend className="min-w-[160px] flex-1" items={d.access.map((a: any) => ({ label: (ROLE[a.role] || [tt(a.role)])[0], color: (ROLE[a.role] || [a.role, C.slate])[1],
              value: `${a.count} (${accessTotal ? ((a.count / accessTotal) * 100).toFixed(1) : 0}%)` }))} />
          </div>
        </Card>
        <Card title="Data & Model Lineage" action={d.lineage.length > 1 ? <button className="text-[13px] font-semibold text-brand-600 hover:underline" onClick={() => setTab("lineage")}>All models →</button> : null}>
          <Lineage l={d.lineage[0]} />
        </Card>
        <Card title="Audit Activity" subtitle={`(Last ${days} Days)`} action={<button className="text-[13px] font-semibold text-brand-600 hover:underline" onClick={() => nav("/governance/audit")}>View All</button>}>
          <ul className="space-y-2.5">{d.audit_groups.map((a: any) => { const I = AUDIT_ICON[a.key] || FileText; return (
            <li key={a.key} className="flex items-center gap-2.5 text-[13.5px]"><I className="h-4 w-4 text-ink-700" /><span className="flex-1">{a.label}</span><b>{num(a.count)}</b></li>); })}</ul>
        </Card>
      </div>
    </>
  );

  const ga = g.data;
  return (
    <>
      <PageHeader crumbs={[{ label: "Governance", to: "/governance" }, { label: tab === "overview" ? "Overview" : TABS.find((t) => t.key === tab)?.label || "" }]} title="Governance"
        subtitle="Ensure responsible, secure, compliant, and auditable AI/ML across data, models, and deployments."
        actions={<><PeriodSelect /><RefreshButton /><Button variant="primary" icon={ShieldCheck} onClick={() => setTab("policies")}>Policies</Button></>} />
      <KpiRow cols={8}>
        <KpiCard icon={ShieldCheck} label="Policy Compliance" value={k.compliance_pct == null ? "–" : `${k.compliance_pct}%`} delta={k.compliance_change_pp} tone="blue" />
        <KpiCard icon={Layers} label="Total Policies" value={num(k.policies)} tone="purple" />
        <KpiCard icon={Users} label="Users & Roles" value={<>{num(k.users)}<span className="ml-1 text-[13px] font-medium text-ink-700">/ {k.roles} roles</span></>} />
        <KpiCard icon={Database} label="Data Assets" value={num(k.data_assets)} delta={k.data_assets_change} />
        <KpiCard icon={Box} label="Models" value={num(k.models)} delta={k.models_change} />
        <KpiCard icon={Rocket} label="Deployments" value={num(k.deployments)} />
        <KpiCard icon={AlertTriangle} label="Open Risks" value={<span className={k.open_risks ? "text-red-600" : ""}>{k.open_risks}</span>} tone="amber" />
        <KpiCard icon={ScrollText} label="Audit Events" value={num(k.audit_events)} delta={k.audit_change} />
      </KpiRow>
      <Tabs active={tab} onChange={(t) => (t === "audit" ? nav("/governance/audit") : setTab(t))} tabs={TABS} />
      {tab === "overview" && overview}
      {tab === "access" && (
        <div className="grid gap-4 xl:grid-cols-[1fr_2fr]">
          <Card title="Roles">
            <ul className="space-y-2 text-[13px]">
              <li><b>Viewer</b>: read everything in the workspace.</li><li><b>Data scientist</b>: + upload data, register models, run jobs and schedules.</li>
              <li><b>Approver</b>: + approve promotions, classify risk, deploy.</li><li><b>Admin</b>: + members, policies, clusters.</li></ul>
            <p className="mt-3 text-[12px] text-ink-500">Change roles in Settings → Members (admins).</p>
          </Card>
          <Card title={`Members (${d.members.length})`}>
            <DataTable rows={d.members} rowKey={(r: any) => r.id} columns={[{ key: "n", header: "Name", render: (r: any) => <span className="flex items-center gap-2"><Avatar name={r.name} initials={r.initials} size={26} />{r.name}</span> },
              { key: "e", header: "Email", render: (r: any) => r.email || "–" }, { key: "r", header: "Role", render: (r: any) => <Badge tone={r.role === "admin" ? "blue" : r.role === "approver" ? "purple" : r.role === "viewer" ? "sky" : "green"}>{tt(r.role)}</Badge> }]} />
          </Card>
        </div>
      )}
      {tab === "policies" && (
        <div className="grid gap-4 xl:grid-cols-[2fr_1fr]">
          <Card title={`Active policies (${d.policies.length})`}>
            <DataTable rows={d.policies} rowKey={(r: any) => r.name} columns={[{ key: "n", header: "Policy", render: (r: any) => <b>{r.name}</b> }, { key: "r", header: "Rule", render: (r: any) => r.rule },
              { key: "a", header: "Applies to", render: (r: any) => r.applies_to }]} />
          </Card>
          <Card title="Workspace policy" action={<Button className="!py-1" icon={Settings2} disabled={!ga} onClick={() => setPolicyEdit(JSON.stringify(ga?.policy || {}, null, 2))}>Edit</Button>}>
            {ga ? <pre className="overflow-auto rounded-lg bg-slate-50 p-3 text-[12.5px]">{JSON.stringify({ require_approval: ga.require_approval, ...ga.policy }, null, 2)}</pre> : <Loading />}
            <p className="mt-2 text-[12px] text-ink-500">Keys: min_metrics, max_metrics, require_signed, require_risk_review, max_risk. Admins only; every change is audited.</p>
          </Card>
        </div>
      )}
      {tab === "compliance" && (
        <div className="grid gap-4 xl:grid-cols-2">
          <Card title="Controls">
            <ul className="space-y-2">{d.controls.map((c: any) => <li key={c.key} className="flex items-center gap-2 text-[13px]">{c.ok ? <CheckCircle2 className="h-4 w-4 text-green-500" /> : <XCircle className="h-4 w-4 text-red-500" />}{c.text}</li>)}</ul>
            <div className="mt-4 space-y-3">{d.frameworks.map((f: any) => (
              <div key={f.name} className="rounded-lg border border-line p-3"><div className="flex items-center justify-between"><b className="text-[13.5px]">{f.name}</b>
                <Badge tone={f.in_place === f.total ? "green" : "amber"}>{f.in_place}/{f.total}</Badge></div>
                <div className="mt-1 text-[12px] text-ink-700">{f.controls.map((c: any) => <span key={c.key} className={cx("mr-2", !c.ok && "text-red-600")}>{c.ok ? "✓" : "✗"} {c.text}</span>)}</div></div>))}</div>
            <p className="mt-3 text-[11.5px] text-ink-500">A self-assessment of MLPilot's controls, not a certification.</p>
          </Card>
          <Card title="Governed models">
            <DataTable rows={d.models} rowKey={(r: any) => `${r.model}${r.version}`} columns={[{ key: "m", header: "Model", render: (r: any) => `${r.model} v${r.version}` },
              { key: "s", header: "Stage", render: (r: any) => <StatusBadge status={r.stage} /> },
              { key: "c", header: "Status", render: (r: any) => <Badge tone={r.status === "compliant" ? "green" : r.status === "minor" ? "amber" : "red"}>{ST[r.status][0]}</Badge> },
              { key: "f", header: "Failures", render: (r: any) => r.failures.length ? <span className="text-[12px] text-red-700">{r.failures.join("; ")}</span> : "–" }]} />
          </Card>
        </div>
      )}
      {tab === "model" && (ga ? (
        <Card title="Promotion approvals">
          <DataTable rows={ga.approvals} rowKey={(r: any) => r.id} empty="No promotion requests." columns={[{ key: "m", header: "Model", render: (r: any) => `${r.model} v${r.version}` },
            { key: "to", header: "To", render: (r: any) => tt(r.to_stage) }, { key: "at", header: "Requested", render: (r: any) => dateTime(r.created_at) },
            { key: "s", header: "Status", render: (r: any) => <StatusBadge status={r.status === "pending" ? "waiting_approval" : r.status === "approved" ? "completed" : "failed"} label={tt(r.status)} /> },
            { key: "a", header: "", render: (r: any) => r.status === "pending" && <span className="flex gap-1.5">
              <Button className="!py-1" onClick={() => decide.mutate({ id: r.id, ok: true }, { onSuccess: () => setToast("Approved"), onError: (e) => setToast(e.message) })}>Approve</Button>
              <Button className="!py-1" variant="danger" onClick={() => decide.mutate({ id: r.id, ok: false }, { onSuccess: () => setToast("Rejected"), onError: (e) => setToast(e.message) })}>Reject</Button></span> }]} />
        </Card>) : <Loading />)}
      {tab === "risk" && (
        <Card title="Risk classification" subtitle="(approvers set the risk class of each governed model version)">
          <DataTable rows={d.models} rowKey={(r: any) => `${r.model}${r.version}`} columns={[{ key: "m", header: "Model", render: (r: any) => <b>{r.model} v{r.version}</b> },
            { key: "s", header: "Stage", render: (r: any) => <StatusBadge status={r.stage} /> }, { key: "sg", header: "Signed", render: (r: any) => (r.signed ? "Yes" : "No") },
            { key: "r", header: "Risk", render: (r: any) => (
              <select aria-label={`Risk of ${r.model} v${r.version}`} value={r.risk || ""} className="rounded-md border border-line bg-white px-2 py-1 text-[13px]"
                onChange={(e) => { const v = e.target.value; if (v) risk.mutate({ model: r.model, version: r.version, risk: v }, { onSuccess: () => setToast(`${r.model} v${r.version}: ${v} risk`), onError: (er) => setToast(er.message) }); }}>
                <option value="">Unclassified</option><option value="low">Low</option><option value="medium">Medium</option><option value="high">High</option></select>) }]} />
          <p className="mt-3 text-[12px] text-ink-500">Bias and fairness metrics by group come from <code>mlpilot.evaluation.fairness</code> and appear in the model card.</p>
        </Card>
      )}
      {tab === "lineage" && <div className="space-y-4">{d.lineage.length ? d.lineage.map((l: any) => <Card key={`${l.model}${l.version}`} title={`${l.model} v${l.version}`} subtitle={`(${l.stage})`}><Lineage l={l} /></Card>)
        : <Card><Empty>No staging or production model yet.</Empty></Card>}</div>}
      {policyEdit !== null && (
        <Modal open title="Edit workspace policy" onClose={() => setPolicyEdit(null)} width={560}
          footer={<><Button onClick={() => setPolicyEdit(null)}>Cancel</Button><Button variant="primary" loading={savePolicy.isPending} onClick={() => {
            let p: any; try { p = JSON.parse(policyEdit); } catch { setToast("That isn't valid JSON"); return; }
            savePolicy.mutate(p, { onSuccess: () => { setPolicyEdit(null); setToast("Policy saved"); }, onError: (e) => setToast(e.message) }); }}>Save</Button></>}>
          <textarea rows={12} className="w-full rounded-lg border border-line p-3 font-mono text-[12.5px] outline-none focus:border-brand-500" value={policyEdit} onChange={(e) => setPolicyEdit(e.target.value)} />
          {savePolicy.error && <p className="mt-2 text-[13px] text-red-600">{savePolicy.error.message}</p>}
        </Modal>
      )}
      <Toast message={toast} onClose={() => setToast(null)} />
    </>
  );
}

const TABS = [{ key: "overview", label: "Overview", icon: ShieldCheck }, { key: "access", label: "Access Control", icon: Users }, { key: "policies", label: "Policies", icon: FileCheck2 },
  { key: "compliance", label: "Compliance", icon: ShieldAlert }, { key: "model", label: "Model Governance", icon: Box }, { key: "risk", label: "Risk & Bias", icon: Scale },
  { key: "audit", label: "Audit Logs", icon: ScrollText }, { key: "lineage", label: "Lineage", icon: GitBranch }];
