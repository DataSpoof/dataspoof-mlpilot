import { useState } from "react";
import { AlertTriangle, BarChart3, CheckCircle2, Clock, Copy, Database, FileText, Gauge, GitBranch, Info, Layers, Plus, Settings2, ShieldCheck,
  XCircle } from "lucide-react";
import { useNavigate } from "react-router-dom";
import { useConsole } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { ago, compact, dayLabel, duration, num, title as tt } from "../lib/format";
import { AreaLines, StackedBars } from "../components/charts";
import { Badge, Button, C, Card, DataTable, Delta, ErrorBox, KpiCard, KpiRow, Level, Loading, PageHeader, Progress, Ring, Select,
  StatusBadge, Tabs } from "../components/ui";
import { PeriodSelect, RefreshButton } from "../components/controls";
import { FeatureDistribution } from "./Drift";

const ISSUE: Record<string, [string, any, string]> = {
  missing_values: ["Missing Values", XCircle, "text-red-500"], invalid_format: ["Invalid Format", AlertTriangle, "text-amber-500"],
  out_of_range: ["Out of Range", Info, "text-blue-500"], duplicate_rows: ["Duplicate Records", Copy, "text-violet-500"],
  schema_mismatch: ["Schema Mismatch", GitBranch, "text-violet-500"], outliers: ["Outliers", AlertTriangle, "text-amber-500"],
  skewed: ["Skewed Columns", BarChart3, "text-sky-500"], possible_identifier: ["Identifier Columns", Info, "text-slate-500"],
};

export default function DataMonitoring() {
  const { days } = useWorkspace();
  const nav = useNavigate();
  const [tab, setTab] = useState("overview");
  const [feature, setFeature] = useState<string | undefined>();
  const [filters, setFilters] = useState({ status: "", drift: "", environment: "", q: "" });
  const q = useConsole<any>("data-monitoring", { days, feature });
  if (q.isLoading) return <Loading />;
  if (q.error) return <ErrorBox error={q.error} />;
  const d = q.data;
  const k = d.kpis;
  const dims = d.quality.dimensions;
  const rows = d.datasets.filter((r: any) => (!filters.status || r.status === filters.status) && (!filters.environment || r.environment === filters.environment)
    && (!filters.drift || (filters.drift === "drift" ? (r.psi ?? 0) >= 0.1 : (r.psi ?? 0) < 0.1)) && (!filters.q || r.name.includes(filters.q)));
  const setF = (k2: string, v: string) => setFilters((f) => ({ ...f, [k2]: v }));

  return (
    <>
      <PageHeader crumbs={[{ label: "Monitoring", to: "/monitoring/models" }, { label: "Data Monitoring" }]} title="Data Monitoring"
        subtitle="Monitor the quality, freshness, volume, and distribution of input data in production."
        actions={<><PeriodSelect /><RefreshButton /><Button variant="primary" icon={Plus} onClick={() => nav("/monitoring/drift")}>Add Data Monitor</Button></>} />
      <KpiRow cols={7}>
        <KpiCard icon={Database} label="Monitored Datasets" value={num(k.monitored)} delta={k.monitored_change} />
        <KpiCard icon={CheckCircle2} label="Healthy" value={num(k.healthy)} />
        <KpiCard icon={AlertTriangle} label="At Risk" value={num(k.at_risk)} tone="amber" />
        <KpiCard icon={XCircle} label="Anomalies" value={num(k.anomalies)} tone="red" />
        <KpiCard icon={BarChart3} label="Data Drift (Detected)" value={num(k.drift_detected)} delta={k.drift_change} invert />
        <KpiCard icon={Clock} label="Freshness (Avg)" value={duration(k.freshness_s)} delta={k.freshness_change} invert />
        <KpiCard icon={Layers} label="Total Records" value={compact(k.records, 2)} delta={k.records_change} />
      </KpiRow>
      <Tabs active={tab} onChange={setTab} tabs={[{ key: "overview", label: "Overview", icon: Gauge }, { key: "quality", label: "Data Quality", icon: ShieldCheck },
        { key: "drift", label: "Data Drift", icon: BarChart3 }, { key: "schema", label: "Schema Monitoring", icon: FileText },
        { key: "freshness", label: "Freshness & Volume", icon: Clock }, { key: "lineage", label: "Data Lineage", icon: GitBranch },
        { key: "alerts", label: "Alerts & Incidents", icon: AlertTriangle }, { key: "reports", label: "Reports", icon: FileText }, { key: "config", label: "Configuration", icon: Settings2 }]} />
      {tab !== "overview" && tab !== "quality" && tab !== "drift" && tab !== "freshness" && (
        <Card title={tt(tab)} className="mb-4"><p className="max-w-3xl text-[14px] leading-relaxed text-ink-700">{{
          schema: "Schema checks compare each new dataset version's columns and types with the previous one; changes raise a low-severity alert and appear in the version diff (Datasets → compare).",
          lineage: "Each dataset version records the version it was derived from and the transformation steps; models record their training dataset.",
          alerts: "Data quality, drift and pipeline alerts are listed below and on Alerts & Incidents.",
          reports: "Quality reports (score, dimensions, issues) are stored with every dataset version; drift reports per comparison.",
          config: "Pipelines report records and freshness per dataset to POST /api/workspaces/{ws}/lake/metrics (entity dataset:<name>, names records / freshness_s).",
        }[tab]}</p></Card>
      )}
      <div className="mb-4 grid gap-4 xl:grid-cols-[1.2fr_1.1fr_1.1fr]">
        <Card title="Data Quality Score">
          <div className="flex items-center gap-5">
            <Ring value={d.quality.overall} color={C.green} size={140} thickness={14}>
              <div><div className="text-[24px] font-bold leading-none">{d.quality.overall == null ? "–" : `${d.quality.overall}%`}</div><div className="mt-1 text-[12px] text-ink-700">Overall Quality</div>
                {d.quality.change_pp != null && <Delta value={d.quality.change_pp} suffix=" pp" className="mt-1" />}</div>
            </Ring>
            <div className="flex-1 space-y-3">
              {["completeness", "validity", "uniqueness", "consistency", "timeliness"].map((m) => (
                <div key={m} className="grid grid-cols-[92px_1fr_46px] items-center gap-2 text-[13px]"><span>{tt(m)}</span>
                  <Progress value={dims[m]} tone={(dims[m] ?? 0) >= 95 ? "green" : "amber"} /><span className="text-right font-medium">{dims[m] == null ? "–" : `${dims[m]}%`}</span></div>
              ))}
            </div>
          </div>
        </Card>
        <Card title="Data Drift Overview">
          <StackedBars labels={d.drift_overview.days.map(dayLabel)} height={170} barSize={20} series={[{ key: "none", label: "No Drift", color: C.blue },
            { key: "moderate", label: "Moderate Drift", color: "#facc15" }, { key: "high", label: "High Drift", color: C.red }]} data={d.drift_overview} />
        </Card>
        <Card title="Freshness & Volume">
          <div className="grid grid-cols-[130px_1fr] gap-3">
            <div className="space-y-3 text-[12.5px]">
              <div><div className="text-ink-700">Avg. Freshness</div><div className="flex items-center gap-1.5"><span className="text-[17px] font-bold">{duration(d.freshness_volume.freshness_s)}</span><Delta value={k.freshness_change} invert /></div></div>
              <div><div className="text-ink-700">Today's Records</div><div className="text-[17px] font-bold">{compact(d.freshness_volume.today_records)}</div></div>
              <div><div className="text-ink-700">{days}-Day Volume</div><div className="flex items-center gap-1.5"><span className="text-[17px] font-bold">{compact(d.freshness_volume.volume_records, 2)}</span><Delta value={d.freshness_volume.volume_change} /></div></div>
            </div>
            <AreaLines labels={d.freshness_volume.days.map(dayLabel)} height={170} yFormat={(v) => compact(v, 0)} series={[{ key: "v", label: "Records", color: C.purple }]} data={{ v: d.freshness_volume.series }} />
          </div>
        </Card>
      </div>
      <div className="mb-4 grid gap-4 xl:grid-cols-[1.2fr_1.1fr_1.1fr]">
        <Card title="Feature Distribution Monitoring" action={d.distribution && <Select label="Feature:" value={d.distribution.feature} onChange={setFeature}
          options={d.top_features.filter((f: any) => f.dataset === d.distribution.dataset).map((f: any) => ({ value: f.feature, label: f.feature }))} />}>
          <FeatureDistribution dist={d.distribution} height={180} />
        </Card>
        <Card title="Top Drifting Features" subtitle="(PSI)">
          <DataTable dense rows={d.top_features} rowKey={(r: any) => `${r.dataset}-${r.feature}`} onRowClick={(r: any) => setFeature(r.feature)} columns={[
            { key: "feature", header: "Feature" }, { key: "psi", header: "PSI Score", render: (r: any) => r.psi.toFixed(2) },
            { key: "level", header: "Drift Level", render: (r: any) => <Level level={r.level} /> },
            { key: "change", header: "Change", render: (r: any) => r.change == null ? "–" : <span className={r.change > 0 ? "text-red-600" : "text-green-600"}>{r.change > 0 ? "↑" : "↓"} {Math.abs(r.change)}%</span> }]} />
        </Card>
        <Card title={`Data Quality Issues (Last ${days} Days)`}>
          <DataTable dense rows={d.issues} rowKey={(r: any) => r.check} empty="No quality issues." columns={[
            { key: "check", header: "Issue Type", render: (r: any) => { const [l, I, c] = ISSUE[r.check] || [tt(r.check), Info, "text-slate-500"]; return <span className="flex items-center gap-2"><I className={`h-4 w-4 ${c}`} />{l}</span>; } },
            { key: "count", header: "Count", align: "right" as const }, { key: "affected", header: "Affected Records", align: "right" as const, render: (r: any) => compact(r.affected, 2) },
            { key: "pct", header: "% of Total", align: "right" as const, render: (r: any) => `${r.pct}%` }]} />
        </Card>
      </div>
      <div className="grid gap-4 xl:grid-cols-[2fr_1fr]">
        <Card title={`Monitored Datasets (${d.datasets.length})`} action={<div className="flex flex-wrap gap-2">
          <input value={filters.q} onChange={(e) => setF("q", e.target.value)} placeholder="Search datasets..." className="h-9 w-40 rounded-lg border border-line px-2.5 text-[13px] outline-none" />
          <Select label="Status:" value={filters.status} onChange={(v) => setF("status", v)} options={[{ value: "", label: "All" }, { value: "healthy", label: "Healthy" }, { value: "at_risk", label: "At Risk" }]} />
          <Select label="Drift:" value={filters.drift} onChange={(v) => setF("drift", v)} options={[{ value: "", label: "All" }, { value: "drift", label: "Drifting" }, { value: "ok", label: "Stable" }]} />
          <Select label="Environment:" value={filters.environment} onChange={(v) => setF("environment", v)} options={[{ value: "", label: "All" }, { value: "production", label: "Production" }, { value: "staging", label: "Staging" }, { value: "dev", label: "Dev" }]} />
        </div>}>
          <DataTable checkbox dense rows={rows} rowKey={(r: any) => r.id} columns={[
            { key: "name", header: "Dataset", render: (r: any) => <span className="flex items-center gap-2"><Database className="h-4 w-4 text-brand-600" />{r.name}</span> },
            { key: "environment", header: "Environment", render: (r: any) => <StatusBadge status={r.environment === "dev" ? "development" : r.environment} /> },
            { key: "records", header: `Records (${days}d)`, align: "right" as const, render: (r: any) => compact(r.records) },
            { key: "quality", header: "Quality Score", render: (r: any) => r.quality == null ? "–" : <Badge tone={r.quality >= 95 ? "green" : r.quality >= 90 ? "amber" : "red"}>{r.quality.toFixed(1)}%</Badge> },
            { key: "psi", header: "Drift (PSI)", render: (r: any) => r.psi == null ? "–" : <Badge tone={r.psi >= 0.25 ? "red" : r.psi >= 0.1 ? "amber" : "gray"}>{r.psi.toFixed(2)}</Badge> },
            { key: "fresh", header: "Freshness", render: (r: any) => duration(r.freshness_s) },
            { key: "status", header: "Status", render: (r: any) => <StatusBadge status={r.status} /> }]} />
        </Card>
        <Card title="Alerts & Incidents" action={<button onClick={() => nav("/monitoring/incidents")} className="text-[13.5px] font-semibold text-brand-600 hover:underline">View All ({d.alerts.length})</button>}>
          <ul className="space-y-3 text-[13px]">
            {d.alerts.map((a: any) => (
              <li key={a.id} className="flex items-start gap-2.5">
                {a.severity === "high" || a.severity === "critical" ? <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-500" /> : a.severity === "medium" ? <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-500" /> : <Info className="mt-0.5 h-4 w-4 shrink-0 text-blue-500" />}
                <span className="min-w-0 flex-1">{a.title}</span><span className="shrink-0 text-ink-500">{ago(a.at)}</span>
              </li>
            ))}
            {d.alerts.length === 0 && <li className="text-ink-500">No data alerts.</li>}
          </ul>
        </Card>
      </div>
    </>
  );
}
