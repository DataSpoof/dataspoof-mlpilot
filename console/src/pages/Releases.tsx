import { useState } from "react";
import { useSearchParams } from "react-router-dom";
import { CalendarDays, CheckCircle2, Clock, FileText, FlaskConical, GitBranch, Info, Layers, Plus, RotateCcw, Rocket,
  Settings2, ShieldCheck, TrendingUp, User, BarChart3, Gauge, Filter } from "lucide-react";
import { useConsole, useAction, api } from "../lib/api";
import { algo, dateTime, duration, dayLabel, metric, num, title as tt } from "../lib/format";
import { AreaLines } from "../components/charts";
import { Badge, Button, C, Card, DataTable, ErrorBox, KpiCard, KpiRow, Loading, PageHeader, StatusBadge, Tabs, cx, Empty, InlineLegend } from "../components/ui";
import { RowMenu, Toast } from "../components/controls";
import { ModelIcon, envBadge, useDeploymentAction } from "../components/deploy";

export default function Releases() {
  const [params] = useSearchParams();
  const [deployment, setDeployment] = useState<string | undefined>(params.get("deployment") || undefined);
  const [tab, setTab] = useState("overview");
  const [target, setTarget] = useState("");
  const [strategy, setStrategy] = useState<string | null>(null);
  const [canary, setCanary] = useState(10);
  const [toast, setToast] = useState<string | null>(null);
  const q = useConsole<any>("releases", { deployment });
  const rollback = useAction((v: { id: string; target_id: string }) => api("POST", `/api/deployments/${v.id}/rollback-to`, { target_id: v.target_id, reason: "manual rollback" }));
  const traffic = useAction((v: { id: string; strategy: string; traffic_pct: number }) => api("POST", `/api/deployments/${v.id}/traffic`, v));
  const update = useDeploymentAction();
  if (q.isLoading) return <Loading />;
  if (q.error) return <ErrorBox error={q.error} />;
  const d = q.data;
  const k = d.kpis;
  const cur = d.current;
  const st = strategy ?? d.traffic?.strategy ?? "direct";
  const pipe = d.pipeline || {};
  const tgt = target || d.rollback_targets[0]?.id || "";
  const versionsBehind = d.versions.filter((v: any) => cur && v.version > cur.version && v.stage);

  return (
    <>
      <PageHeader crumbs={[{ label: "Deployments", to: "/deployments" }, { label: "Release & Rollback" }]} title="Release & Rollback"
        subtitle="Manage model releases, rollouts and quick rollbacks with zero or minimal downtime." />
      <KpiRow cols={6}>
        <KpiCard icon={Layers} label="Total Releases" value={num(k.releases)} delta={k.releases_change} />
        <KpiCard icon={Rocket} label="Active Release" value={k.active_version ? `v${k.active_version}` : "–"} extra={k.active_environment && <Badge tone="green" dot>{tt(k.active_environment)}</Badge>} />
        <KpiCard icon={GitBranch} label="Rollbacks" value={num(k.rollbacks)} tone="purple" />
        <KpiCard icon={FlaskConical} label="A/B Tests" value={num(k.ab_tests)} tone="purple" />
        <KpiCard icon={Clock} label="Avg. Release Time" value={k.avg_release_s == null ? "–" : duration(k.avg_release_s < 1 ? 1 : k.avg_release_s)} />
        <KpiCard icon={ShieldCheck} label="Success Rate" value={k.success_rate == null ? "–" : `${k.success_rate}%`} />
      </KpiRow>
      <div className="grid gap-4 xl:grid-cols-[280px_1fr]">
        <Card title="Select Deployment" action={<Filter className="h-4 w-4 text-ink-500" />} className="self-start">
          <ul className="space-y-1">
            {d.deployments.map((r: any) => (
              <li key={r.name}><button onClick={() => { setDeployment(r.name); setStrategy(null); setTarget(""); }} className={cx("flex w-full items-center gap-3 rounded-xl border px-3 py-2.5 text-left", d.selected === r.name ? "border-brand-200 bg-brand-50" : "border-transparent hover:bg-slate-50")}>
                <ModelIcon modality={r.modality} className="h-7 w-7 shrink-0" />
                <span className="min-w-0"><span className="block truncate text-[14px] font-semibold">{r.name}</span><span className="flex items-center gap-2 text-[12.5px] text-ink-700">{algo(r.algorithm)}{envBadge(r.environment)}</span></span>
              </button></li>
            ))}
            {d.deployments.length === 0 && <Empty>No deployments yet.</Empty>}
          </ul>
        </Card>
        {cur ? (
          <div className="min-w-0 space-y-4">
            <div className="flex flex-wrap items-center gap-3">
              <ModelIcon className="h-9 w-9" /><div className="min-w-0 flex-1"><div className="flex items-center gap-2 text-[20px] font-bold">{d.selected}<StatusBadge status={cur.environment} dot /></div>
                <div className="text-[13px] text-ink-700">{algo(cur.algorithm)} (v{cur.version}) | Deployed: {dateTime(cur.released_at)}</div></div>
              <Button variant="primary" icon={Plus} disabled={!versionsBehind.length} onClick={() => update.mutate({ id: cur.id, action: "update", version: versionsBehind[0].version }, { onSuccess: () => setToast(`Released v${versionsBehind[0].version}`), onError: (e: any) => setToast(e.message) })}>Create Release</Button>
              <Button icon={CalendarDays} onClick={() => setTab("traffic")}>Plan rollout</Button>
              <RowMenu button label={`More actions for ${d.selected}`} items={[{ label: "Release history", onClick: () => setTab("history") },
                { label: "Roll back", onClick: () => setTab("rollback") }, { label: "Approvals", onClick: () => setTab("approval") }, { label: "Release settings", onClick: () => setTab("settings") }]} />
            </div>
            <Tabs active={tab} onChange={setTab} tabs={[{ key: "overview", label: "Release Overview", icon: Gauge }, { key: "history", label: "Release History", icon: Clock },
              { key: "rollback", label: "Rollback", icon: RotateCcw }, { key: "traffic", label: "Traffic & Rollout", icon: TrendingUp }, { key: "comparison", label: "Comparison", icon: BarChart3 },
              { key: "approval", label: "Approval", icon: ShieldCheck }, { key: "settings", label: "Settings", icon: Settings2 }]} />
            <div className="grid gap-4 lg:grid-cols-[1fr_1.15fr_1fr]">
              <Card title="Current Release" subtitle={`(${tt(cur.environment)})`}>
                <div className="flex gap-3"><ModelIcon className="h-10 w-10 text-green-500" />
                  <div className="text-[13px]"><div className="flex items-center gap-2 text-[20px] font-bold">v{cur.version}<Badge tone="green" dot>Active</Badge></div>
                    <div className="mt-1.5 space-y-1 text-ink-700"><div className="flex items-center gap-1.5"><CalendarDays className="h-4 w-4" />Released: {dateTime(cur.released_at)}</div>
                      <div className="flex items-center gap-1.5"><User className="h-4 w-4" />By: {cur.by?.name || "–"}</div><div className="flex items-center gap-1.5"><FileText className="h-4 w-4" />Release Type: {tt(cur.environment)}</div>
                      {cur.notes && <div className="flex items-center gap-1.5"><Info className="h-4 w-4" />Notes: {cur.notes}</div>}</div></div></div>
              </Card>
              <Card title="Release Pipeline">
                <div className="flex items-start justify-between px-2">
                  {[["Build", pipe.build], ["Test", pipe.test], ["Validate", pipe.validate], ["Deploy", pipe.build != null ? 0.2 : null]].map(([l, v]: any, i) => (
                    <div key={l} className="relative flex flex-1 flex-col items-center text-center">
                      {i > 0 && <span className="absolute right-1/2 top-4 h-0.5 w-full bg-green-500" />}
                      <CheckCircle2 className={cx("relative z-10 h-8 w-8 rounded-full bg-white", v != null ? "text-green-500" : "text-slate-300")} />
                      <div className="mt-1 text-[13px] font-semibold">{l}</div><div className="text-[12px] text-ink-500">({v == null ? "–" : `${v}s`})</div>
                    </div>
                  ))}
                </div>
                <div className="mt-3 flex items-center gap-2 rounded-lg bg-green-50 px-3 py-2 text-[13px] font-semibold text-green-700"><CheckCircle2 className="h-4 w-4" />Release v{cur.version} deployed successfully</div>
                {!d.pipeline && <p className="mt-1.5 text-[11.5px] text-ink-500">Timings are recorded for releases made through Deploy Model.</p>}
              </Card>
              <Card title="Traffic Strategy" action={<Badge tone="purple">Current: {d.traffic?.traffic_pct ?? 100}% to v{cur.version}</Badge>}>
                <div className="space-y-2.5 text-[13.5px]">
                  {[["direct", "All Traffic (100%)"], ["canary", "Canary Release"], ["blue_green", "Blue / Green (Switch)"], ["gradual", "Gradual Rollout"]].map(([key, l]) => (
                    <label key={key} className="flex items-center gap-2.5"><input type="radio" name="strategy" checked={st === key} onChange={() => setStrategy(key)} className="h-4 w-4 accent-brand-600" />{l}
                      {key === "canary" && <span className="ml-auto flex items-center gap-1"><input type="number" min={1} max={99} value={canary} onChange={(e) => setCanary(+e.target.value)} className="w-14 rounded-md border border-line px-1.5 py-0.5 text-[13px]" />%</span>}
                      {key === "gradual" && <span className="ml-auto rounded-md border border-line px-2 py-0.5 text-[12px]">25% → 50% → 100%</span>}</label>
                  ))}
                </div>
                <Button className="mt-3 w-full" disabled={!strategy} loading={traffic.isPending} onClick={() => traffic.mutate({ id: cur.id, strategy: st, traffic_pct: st === "canary" ? canary : 100 }, { onSuccess: () => { setStrategy(null); setToast("Traffic strategy saved"); }, onError: (e) => setToast(e.message) })}>Apply strategy</Button>
              </Card>
            </div>
            <div className="grid gap-4 lg:grid-cols-[1.25fr_1fr_0.9fr]">
              <Card title="Version History">
                <DataTable dense rows={d.versions} rowKey={(r: any) => r.id} columns={[
                  { key: "v", header: "Version", render: (r: any) => <span className="flex items-center gap-2"><input type="radio" readOnly checked={r.version === cur.version} className="accent-brand-600" />v{r.version}</span> },
                  { key: "env", header: "Environment", render: (r: any) => <StatusBadge status={r.stage === "archived" ? "archived" : r.environment} /> },
                  { key: "status", header: "Status", render: (r: any) => <StatusBadge status={r.raw_status === "active" ? "active" : r.raw_status === "rolled_back" ? "rolled_back" : r.status === "archived" ? "archived" : "available"} /> },
                  { key: "t", header: "Traffic", render: (r: any) => (r.traffic_pct != null ? `${r.traffic_pct}%` : "–") }, { key: "acc", header: "Accuracy", render: (r: any) => metric(r.metrics?.accuracy) },
                  { key: "on", header: "Released On", render: (r: any) => dateTime(r.released_at) }]} />
              </Card>
              <Card title="Version Comparison" action={d.comparison && <span className="text-[12.5px] text-ink-700">v{d.comparison.current} (Current) vs v{d.comparison.previous}</span>}>
                {d.comparison ? <DataTable dense rows={d.comparison.rows} rowKey={(r: any) => r.metric} columns={[{ key: "metric", header: "Metric", render: (r: any) => r.metric === "auc" ? "AUC" : r.metric === "f1" ? "F1 Score" : tt(r.metric) },
                  { key: "c", header: `v${d.comparison.current}`, render: (r: any) => <b className="text-green-700">{metric(r.current)}</b> }, { key: "p", header: `v${d.comparison.previous}`, render: (r: any) => metric(r.previous) },
                  { key: "ch", header: "Change", render: (r: any) => r.change == null ? "–" : <span className={r.change >= 0 ? "text-green-600" : "text-red-600"}>{r.change >= 0 ? "↑ +" : "↓ "}{Math.abs(r.change)}%</span> }]} /> : <Empty>Only one version released.</Empty>}
              </Card>
              <Card title="Performance Trend" action={d.trend && <InlineLegend items={Object.keys(d.trend.series).map((v, i) => ({ label: v, color: i ? C.blue : C.violet }))} />}>
                {d.trend && Object.keys(d.trend.series).length ? <AreaLines labels={d.trend.days.map(dayLabel)} height={170} yDomain={["auto", "auto"]} yFormat={(v) => v.toFixed(2)}
                  series={Object.keys(d.trend.series).map((v, i) => ({ key: v, label: v, color: i ? C.blue : C.violet }))} data={d.trend.series} /> : <Empty>No live accuracy reported yet.</Empty>}
              </Card>
            </div>
            <div className="grid gap-4 lg:grid-cols-[1.25fr_1fr_0.9fr]">
              <section className="rounded-xl border border-red-200 bg-red-50/50 p-4">
                <div className="flex items-start gap-3"><RotateCcw className="h-8 w-8 text-red-500" /><div><h3 className="text-[16px] font-semibold">Rollback</h3><p className="text-[13px] text-ink-700">Revert the production deployment to a previous stable version.</p></div></div>
                <div className="mt-4 flex flex-wrap items-center gap-3">
                  <span className="text-[13.5px] font-medium">Rollback to version</span>
                  <select value={tgt} onChange={(e) => setTarget(e.target.value)} className="min-w-[200px] rounded-lg border border-line bg-white px-3 py-2 text-[14px]">
                    {d.rollback_targets.map((t: any) => <option key={t.id} value={t.id}>v{t.version} ({tt(t.stage || t.environment)})</option>)}
                    {d.rollback_targets.length === 0 && <option value="">No earlier version</option>}
                  </select>
                  <Button variant="danger-solid" icon={RotateCcw} disabled={!tgt} loading={rollback.isPending}
                    onClick={() => confirm("Roll back production now?") && rollback.mutate({ id: cur.id, target_id: tgt }, { onSuccess: (r: any) => setToast(`Rolled back to v${r.version}`), onError: (e) => setToast(e.message) })}>Rollback Now</Button>
                </div>
              </section>
              <Card title="Recent Releases & Activities">
                <ul className="space-y-2.5 text-[13px]">
                  {d.activities.map((a: any, i: number) => (
                    <li key={i} className="flex items-start gap-2.5">{a.action.includes("rolled_back") ? <RotateCcw className="mt-0.5 h-4 w-4 shrink-0 text-red-500" /> : a.action.includes("created") || a.action.includes("updated") ? <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-green-500" /> : <Info className="mt-0.5 h-4 w-4 shrink-0 text-blue-500" />}
                      <span className="min-w-0 flex-1">{tt(a.action.replace("deployment.", ""))}: {a.target}</span><span className="shrink-0 text-ink-500">{dateTime(a.at)}</span></li>
                  ))}
                </ul>
              </Card>
              <Card title="Release Insights">
                <ul className="space-y-2.5 text-[13px]">
                  {[`Last 5 releases success rate: ${d.insights.last5_success ?? "–"}%`, `Average deployment checks: ${d.insights.avg_release_s == null ? "–" : `${d.insights.avg_release_s}s`}`,
                    `Total rollbacks: ${d.insights.rollbacks}`, d.insights.open_approvals ? `${d.insights.open_approvals} release approval(s) pending` : "No open release approvals"].map((t) => (
                    <li key={t} className="flex gap-2"><CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-green-500" />{t}</li>))}
                </ul>
              </Card>
            </div>
          </div>
        ) : <Empty>Select a deployment with an active release.</Empty>}
      </div>
      <Toast message={toast} onClose={() => setToast(null)} />
    </>
  );
}
