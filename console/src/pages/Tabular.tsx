import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { ArrowRight, BarChart3, CheckCircle2, Clock, Database, Eye, FileSearch, GitBranch, Lock, Percent, PieChart, Play, Plus, Search,
  ShieldCheck, Sigma, Table2, TriangleAlert, Upload } from "lucide-react";
import { useConsole, useHub } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { ago, bytes, compact, dateTime, dayLabel, num, title as tt } from "../lib/format";
import { AreaLines } from "../components/charts";
import { Badge, Button, C, Card, DataTable, Donut, Empty, ErrorBox, Gauge, InlineLegend, KpiCard, KpiRow, Legend, Loading, PageHeader,
  Sparkline, StatusBadge, Tabs, cx } from "../components/ui";
import { PeriodSelect, RefreshButton } from "../components/controls";

const DIST: Record<string, [string, string]> = { production: ["Production", C.purple], staging: ["Staging", C.amber], dev: ["Development", C.blue],
  development: ["Development", C.blue], archived: ["Archive", C.green], unassigned: ["Unassigned", C.gray] };
const ZONE: Record<string, string> = { bronze: "Bronze (raw)", silver: "Silver (clean)", gold: "Gold (curated)", unassigned: "Unassigned" };

function qualityTone(v: number | null | undefined) { return v == null ? "gray" : v >= 95 ? "green" : v >= 85 ? "blue" : v >= 75 ? "amber" : "red"; }
function grade(v: number | null | undefined) { return v == null ? "–" : v >= 90 ? "Excellent" : v >= 75 ? "Good" : v >= 60 ? "Fair" : "Poor"; }

export default function Tabular() {
  const { days } = useWorkspace();
  const nav = useNavigate();
  const [tab, setTab] = useState("overview");
  const [profileId, setProfileId] = useState<string>("");
  const q = useConsole<any>("tabular", { days });
  const ds = useHub<any>(tab === "profiling" && (profileId || q.data?.recent?.[0]?.id) ? `/api/datasets/${profileId || q.data.recent[0].id}` : null);
  if (q.isLoading) return <Loading />;
  if (q.error) return <ErrorBox error={q.error} />;
  const d = q.data;
  const k = d.kpis;
  const distTotal = d.distribution.reduce((a: number, x: any) => a + x.count, 0);
  const labels = d.storage.days.map(dayLabel);
  const ps = d.profiling.series;

  const issuesList = (rows: any[]) => rows.length ? (
    <ul className="divide-y divide-line">{rows.map((r: any, i: number) => (
      <li key={i} className="grid grid-cols-[72px_minmax(0,1fr)_auto] items-start gap-3 py-2 text-[13px]">
        <StatusBadge status={r.severity} />
        <span className="min-w-0"><span className="font-medium">{r.title}</span> <span className="text-ink-700">in {r.dataset}</span>
          {r.message && <span className="block truncate text-[12px] text-ink-500" title={r.message}>{r.message}</span>}</span>
        <span className="whitespace-nowrap text-[12px] text-ink-500">{ago(r.at)}</span></li>))}</ul>) : <Empty>No quality issues found.</Empty>;

  const lineage = (
    <div className="flex flex-wrap items-stretch gap-2">
      {(["bronze", "silver", "gold"] as const).map((z, i) => (
        <div key={z} className="flex items-center gap-2">
          {i > 0 && <ArrowRight className="h-4 w-4 text-ink-400" />}
          <div className={cx("w-[150px] rounded-xl border px-3 py-2", z === "bronze" ? "border-amber-200 bg-amber-50/60" : z === "silver" ? "border-slate-200 bg-slate-50" : "border-yellow-200 bg-yellow-50/60")}>
            <div className="text-[12px] font-semibold text-ink-700">{ZONE[z]} · {d.lineage.zones[z].length}</div>
            {d.lineage.zones[z].slice(0, 3).map((n: string) => <div key={n} className="truncate text-[12.5px] font-medium">{n}</div>)}
            {d.lineage.zones[z].length > 3 && <div className="text-[11.5px] text-ink-500">+{d.lineage.zones[z].length - 3} more</div>}
          </div>
        </div>))}
      {d.lineage.models.length > 0 && <div className="flex items-center gap-2"><ArrowRight className="h-4 w-4 text-ink-400" />
        <div className="w-[150px] rounded-xl border border-violet-200 bg-violet-50/60 px-3 py-2"><div className="text-[12px] font-semibold text-ink-700">Models trained</div>
          {Array.from(new Set(d.lineage.models.flatMap((m: any) => m.models))).slice(0, 3).map((n: any) => <div key={n} className="truncate text-[12.5px] font-medium">{n}</div>)}</div></div>}
    </div>
  );

  const overview = (
    <>
      <div className="mb-4 grid gap-4 md:grid-cols-2 2xl:grid-cols-[1fr_1.3fr_0.9fr_1.1fr]">
        <Card title="Dataset Distribution">
          <div className="flex flex-wrap items-center gap-4">
            <Donut size={132} thickness={18} data={d.distribution.map((x: any) => ({ name: x.key, value: x.count, color: (DIST[x.key] || ["", C.slate])[1] }))}
              center={<div><div className="text-[24px] font-bold leading-none">{num(distTotal)}</div><div className="text-[12px] text-ink-700">Datasets</div></div>} />
            <Legend className="min-w-[160px] flex-1" items={d.distribution.map((x: any) => ({ label: (DIST[x.key] || [tt(x.key)])[0], color: (DIST[x.key] || ["", C.slate])[1],
              value: `${distTotal ? ((x.count / distTotal) * 100).toFixed(1) : 0}%` }))} />
          </div>
          <p className="mt-2 text-[11.5px] text-ink-500">Newest version of each dataset, by environment.</p>
        </Card>
        <Card title="Storage Trend" action={<InlineLegend items={[{ label: "Total Storage", color: C.blue }, { label: "Active Data", color: C.purple }]} />}>
          <AreaLines height={170} labels={labels} yWidth={60} yFormat={(v) => bytes(v, 0)} series={[{ key: "total", label: "Total Storage", color: C.blue }, { key: "active", label: "Active Data", color: C.purple }]} data={d.storage} />
        </Card>
        <Card title="Data Quality Score">
          <div className="grid place-items-center"><Gauge value={d.quality_score} size={170} color={d.quality_score >= 90 ? C.green : d.quality_score >= 75 ? C.amber : C.red}>
            <div><div className="text-[26px] font-bold">{d.quality_score == null ? "–" : `${d.quality_score}%`}</div>
              <div className="flex items-center justify-center gap-1 text-[14px] font-semibold"><CheckCircle2 className="h-4 w-4 text-green-500" />{grade(d.quality_score)}</div></div></Gauge></div>
          <p className="text-center text-[11.5px] text-ink-500">Mean MLPilot quality score of the newest versions.</p>
        </Card>
        <Card title="Top Tables by Usage" action={<button className="text-[13px] font-semibold text-brand-600 hover:underline" onClick={() => setTab("datasets")}>View All →</button>}>
          {d.top_usage.length ? <ol className="space-y-2.5">{d.top_usage.map((t: any, i: number) => (
            <li key={t.name} className="grid grid-cols-[18px_minmax(0,1fr)_48px] items-center gap-2 text-[13px]"><span className="text-ink-500">{i + 1}</span>
              <div className="min-w-0"><div className="truncate font-medium">{t.name}</div><div className="mt-1 h-1.5 rounded-full bg-slate-100"><div className="h-full rounded-full bg-brand-600" style={{ width: `${t.pct}%` }} /></div></div>
              <span className="text-right">{t.pct}%</span></li>))}</ol> : <Empty>Nothing references a dataset yet.</Empty>}
          <p className="mt-2 text-[11.5px] text-ink-500">Share of references from jobs, models, drift reports and derived versions.</p>
        </Card>
      </div>
      <div className="mb-4 grid gap-4 xl:grid-cols-2 2xl:grid-cols-[1.35fr_1fr_1fr]">
        <Card title="Recent Datasets" className="min-w-0 xl:col-span-2 2xl:col-span-1">
          <DataTable dense rows={d.recent.slice(0, 6)} rowKey={(r: any) => r.id} columns={[
            { key: "n", header: "Dataset Name", render: (r: any) => <span className="flex items-center gap-2 font-medium"><Database className="h-4 w-4 text-brand-600" />{r.name}</span> },
            { key: "f", header: "Type", render: (r: any) => tt(r.format) }, { key: "s", header: "Size", align: "right", render: (r: any) => bytes(r.size_bytes) },
            { key: "u", header: "Last Updated", render: (r: any) => dateTime(r.created_at) },
            { key: "q", header: "Quality", render: (r: any) => <Badge tone={qualityTone(r.quality_score)}>{r.quality_score == null ? "–" : `${r.quality_score.toFixed(1)}%`}</Badge> },
            { key: "a", header: "", render: () => <Button className="!px-2 !py-1" variant="ghost" onClick={() => nav("/datasets")}>Open</Button> }]} />
        </Card>
        <Card title="Quality Issues" subtitle={`(${d.issues_total})`} action={<button className="text-[13px] font-semibold text-brand-600 hover:underline" onClick={() => setTab("quality")}>View All →</button>}>
          {issuesList(d.issues.slice(0, 4))}
        </Card>
        <Card title="Data Lineage" action={<button className="text-[13px] font-semibold text-brand-600 hover:underline" onClick={() => setTab("lineage")}>View Lineage →</button>}>{lineage}</Card>
      </div>
      <div className="grid gap-4 xl:grid-cols-[2fr_1fr]">
        <Card title={<span className="flex items-center gap-2"><BarChart3 className="h-4 w-4 text-brand-600" />Data Profiling Insights</span>}>
          <div className="grid gap-3 sm:grid-cols-2 2xl:grid-cols-4">
            {([["Column Completeness", d.profiling.completeness == null ? "–" : `${d.profiling.completeness.toFixed(1)}%`, ps.completeness, BarChart3],
               ["Data Skewness", d.profiling.skewness == null ? "–" : d.profiling.skewness.toFixed(2), ps.skewness, PieChart],
               ["Distinct Values", d.profiling.distinct == null ? "–" : compact(d.profiling.distinct), ps.distinct, Sigma],
               ["Outlier Rate", d.profiling.outlier_rate == null ? "–" : `${d.profiling.outlier_rate.toFixed(1)}%`, ps.outlier_rate, Percent]] as const).map(([l, v, ser, I]) => (
              <div key={l} className="rounded-xl border border-line p-3">
                <div className="flex items-center gap-2 text-[13px] text-ink-700"><I className="h-4 w-4 text-brand-600" />{l}</div>
                <div className="mt-1 text-[20px] font-bold">{v}</div>
                <Sparkline a={(ser as any[]).map((x) => x ?? null) as any} width={170} height={30} />
              </div>))}
          </div>
          <p className="mt-2 text-[11.5px] text-ink-500">Averages over the newest versions; the lines are the daily average of versions uploaded each day.</p>
        </Card>
        <Card title="Quick Actions">
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
            {([["Profile Dataset", BarChart3, () => setTab("profiling")], ["Check Quality", ShieldCheck, () => setTab("quality")], ["View Sample", Eye, () => nav("/datasets")],
               ["Run Data Validation", Play, () => nav("/datasets")], ["Manage Access", Lock, () => nav("/governance")], ["Explore Data", Search, () => nav("/data-lake")]] as const).map(([l, I, fn]) => (
              <button key={l} onClick={fn} className="flex items-center gap-2 rounded-lg border border-line px-2.5 py-2 text-left text-[12.5px] font-medium hover:bg-slate-50"><I className="h-4 w-4 shrink-0 text-brand-600" />{l}</button>))}
          </div>
        </Card>
      </div>
    </>
  );

  const prof = ds.data;
  return (
    <>
      <PageHeader crumbs={[{ label: "Tabular", to: "/engines/tabular" }, { label: tab === "overview" ? "Overview" : TABS.find((t) => t.key === tab)?.label || "" }]} title="Tabular"
        subtitle="Explore, analyze and manage tabular data at scale with powerful analytics and insights."
        actions={<><PeriodSelect /><RefreshButton /><Button variant="primary" icon={Plus} onClick={() => nav("/datasets")}>New Dataset</Button></>} />
      <KpiRow cols={5}>
        <KpiCard icon={Database} label="Total Datasets" value={num(k.datasets)} delta={k.datasets_change} extra={<span className="text-[12px] text-ink-500">{num(k.versions)} versions</span>} />
        <KpiCard icon={Table2} label="Total Storage" value={bytes(k.storage_bytes)} delta={k.storage_change} tone="sky" />
        <KpiCard icon={CheckCircle2} label="Healthy Datasets" value={k.healthy_pct == null ? "–" : `${k.healthy_pct}%`} delta={k.healthy_change_pp} tone="green" />
        <KpiCard icon={TriangleAlert} label="Data Quality Issues" value={num(k.issues)} delta={k.issues_change} invert tone="amber" />
        <KpiCard icon={Clock} label="Last Ingestion" value={ago(k.last_ingestion)} />
      </KpiRow>
      <Tabs active={tab} onChange={setTab} tabs={TABS} />
      {tab === "overview" && overview}
      {tab === "datasets" && (
        <Card title={`Datasets (${d.recent.length})`} action={<Button icon={Upload} onClick={() => nav("/datasets")}>Upload</Button>}>
          <DataTable rows={d.recent} rowKey={(r: any) => r.id} columns={[{ key: "n", header: "Dataset", render: (r: any) => <b>{r.name}</b> }, { key: "v", header: "Version", render: (r: any) => `v${r.version}` },
            { key: "z", header: "Zone", render: (r: any) => (r.zone ? tt(r.zone) : "–") }, { key: "e", header: "Environment", render: (r: any) => (r.environment ? <StatusBadge status={r.environment} /> : "–") },
            { key: "f", header: "Format", render: (r: any) => tt(r.format) }, { key: "r", header: "Rows", align: "right", render: (r: any) => num(r.rows) },
            { key: "c", header: "Columns", align: "right", render: (r: any) => num(r.columns) }, { key: "s", header: "Size", align: "right", render: (r: any) => bytes(r.size_bytes) },
            { key: "q", header: "Quality", render: (r: any) => <Badge tone={qualityTone(r.quality_score)}>{r.quality_score == null ? "–" : `${r.quality_score.toFixed(1)}%`}</Badge> },
            { key: "u", header: "Updated", render: (r: any) => dateTime(r.created_at) },
            { key: "p", header: "", render: (r: any) => <Button className="!py-1" icon={FileSearch} onClick={() => { setProfileId(r.id); setTab("profiling"); }}>Profile</Button> }]} />
        </Card>
      )}
      {tab === "profiling" && (
        <Card title="Column profile" action={<select aria-label="Dataset" value={profileId || d.recent[0]?.id || ""} onChange={(e) => setProfileId(e.target.value)}
          className="h-9 rounded-lg border border-line bg-white px-2 text-[13px]">{d.recent.map((r: any) => <option key={r.id} value={r.id}>{r.name} v{r.version}</option>)}</select>}>
          {ds.isLoading || !prof ? <Loading /> : (
            <>
              <p className="mb-3 text-[13px] text-ink-700">{num(prof.rows)} rows · {num(prof.columns)} columns · {prof.profile?.missing_pct?.toFixed?.(2) ?? "–"}% missing ·
                {" "}{num(prof.profile?.duplicate_rows)} duplicate rows · quality {prof.quality_score?.toFixed?.(1) ?? "–"}</p>
              <DataTable dense rows={prof.profile?.columns || []} rowKey={(r: any) => r.name} columns={[
                { key: "n", header: "Column", render: (r: any) => <b>{r.name}</b> }, { key: "t", header: "Type", render: (r: any) => <span className="font-mono text-[12px]">{r.dtype}</span> },
                { key: "s", header: "Semantic", render: (r: any) => r.semantic_type || "–" }, { key: "nl", header: "Null %", align: "right", render: (r: any) => (r.null_pct == null ? "–" : `${Number(r.null_pct).toFixed(2)}%`) },
                { key: "u", header: "Unique", align: "right", render: (r: any) => num(r.unique) },
                { key: "m", header: "Mean", align: "right", render: (r: any) => (typeof r.stats?.mean === "number" ? r.stats.mean.toFixed(3) : "–") },
                { key: "sd", header: "Std", align: "right", render: (r: any) => (typeof r.stats?.std === "number" ? r.stats.std.toFixed(3) : "–") },
                { key: "mn", header: "Min", align: "right", render: (r: any) => (typeof r.stats?.min === "number" ? r.stats.min.toFixed(2) : "–") },
                { key: "mx", header: "Max", align: "right", render: (r: any) => (typeof r.stats?.max === "number" ? r.stats.max.toFixed(2) : "–") },
                { key: "sk", header: "Skew", align: "right", render: (r: any) => (typeof r.stats?.skew === "number" ? r.stats.skew.toFixed(2) : "–") },
                { key: "o", header: "Outliers", align: "right", render: (r: any) => (r.stats?.outliers != null ? num(r.stats.outliers) : "–") },
                { key: "tv", header: "Top values", render: (r: any) => <span className="block max-w-[220px] truncate text-[12px] text-ink-700">{(r.top_values || []).map((t: any) => (Array.isArray(t) ? t[0] : t?.value ?? t)).join(", ")}</span> }]} />
            </>
          )}
        </Card>
      )}
      {tab === "quality" && <Card title={`Quality issues (${d.issues_total})`} subtitle="(newest version of each dataset)">{issuesList(d.issues)}</Card>}
      {tab === "lineage" && (
        <div className="space-y-4">
          <Card title="Lake zones">{lineage}</Card>
          <div className="grid gap-4 xl:grid-cols-2">
            <Card title="Derived datasets" subtitle="(parent → child versions)">
              {d.lineage.edges.length ? <ul className="space-y-1.5 text-[13px]">{d.lineage.edges.map((e: any) => <li key={`${e.from}${e.to}`} className="flex items-center gap-2">
                <GitBranch className="h-4 w-4 text-brand-600" />{e.from}<ArrowRight className="h-3.5 w-3.5 text-ink-400" /><b>{e.to}</b></li>)}</ul> : <Empty>No derived versions yet.</Empty>}
            </Card>
            <Card title="Models trained on these datasets">
              {d.lineage.models.length ? <ul className="space-y-1.5 text-[13px]">{d.lineage.models.map((m: any) => <li key={m.dataset}><b>{m.dataset}</b> → {m.models.join(", ")}</li>)}</ul>
                : <Empty>No model records its training dataset yet.</Empty>}
            </Card>
          </div>
        </div>
      )}
    </>
  );
}

const TABS = [{ key: "overview", label: "Overview", icon: Table2 }, { key: "datasets", label: "Datasets", icon: Database }, { key: "profiling", label: "Data Profiling", icon: BarChart3 },
  { key: "quality", label: "Data Quality", icon: ShieldCheck }, { key: "lineage", label: "Data Lineage", icon: GitBranch }];
