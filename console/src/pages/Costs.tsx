import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { CalendarClock, CircleDollarSign, PiggyBank, Server, TriangleAlert } from "lucide-react";
import { useConsole } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { num, usd } from "../lib/format";
import { Badge, Card, DataTable, Empty, ErrorBox, KpiCard, KpiRow, Loading, Progress, Select } from "../components/ui";

const GROUPS = [{ key: "project", label: "Project" }, { key: "user", label: "User" }, { key: "experiment", label: "Experiment" },
  { key: "cluster", label: "Cluster" }, { key: "kind", label: "Job type" }];

/** Who and what the compute money went to, and where it's being wasted (Compute → Cost & Usage). */
export function CostInsights() {
  const { days } = useWorkspace();
  const nav = useNavigate();
  const [group, setGroup] = useState("project");
  const q = useConsole<any>("costs", { days }, { placeholderData: (p: any) => p } as any);
  if (q.isLoading) return <Loading />;
  if (q.error) return <ErrorBox error={q.error} />;
  const d = q.data;
  const rows = d.groups[group] || [];
  return (
    <div className="mt-4 space-y-4">
      <KpiRow cols={4}>
        <KpiCard icon={CircleDollarSign} label={`Spend (${d.days}d)`} value={usd(d.total_usd, 2)} extra={<span className="text-[12px] text-ink-500">{num(d.jobs)} jobs</span>} />
        <KpiCard icon={CalendarClock} label="Projected this month" value={usd(d.projected_month_usd, 0)} tone="purple" extra={<span className="text-[12px] text-ink-500">at {usd(d.per_day_usd, 2)}/day</span>} />
        <KpiCard icon={PiggyBank} label="Waste per day" value={usd(d.waste_per_day_usd, 2)} tone={d.waste_per_day_usd > 0 ? "red" : "green"}
          extra={<span className="text-[12px] text-ink-500">idle + over-sized clusters</span>} />
        <KpiCard icon={TriangleAlert} label="Spend with no project" value={`${d.unattributed_share}%`} tone={d.unattributed_share > 20 ? "amber" : "blue"}
          extra={<span className="text-[12px] text-ink-500">tag jobs with a project</span>} />
      </KpiRow>
      <div className="grid gap-4 xl:grid-cols-[3fr_2fr]">
        <Card title="Where the money went" className="min-w-0" action={<Select label="By" value={group} onChange={setGroup} options={GROUPS.map((g) => ({ value: g.key, label: g.label }))} />}>
          <DataTable dense rows={rows} rowKey={(r: any) => r.key} empty="No jobs in this period." columns={[
            { key: "k", header: GROUPS.find((g) => g.key === group)!.label, render: (r: any) => <span className="font-medium">{r.key}</span> },
            { key: "c", header: "Cost", align: "right", render: (r: any) => usd(r.cost, 2) },
            { key: "s", header: "Share", render: (r: any) => <div className="flex w-36 items-center gap-2"><Progress value={r.share} /><span className="w-11 text-right">{r.share}%</span></div> },
            { key: "j", header: "Jobs", align: "right", render: (r: any) => num(r.jobs) },
            { key: "g", header: "GPU h", align: "right", render: (r: any) => num(r.gpu_hours, 1) },
            { key: "h", header: "Core h", align: "right", render: (r: any) => num(r.core_hours, 1) },
          ]} />
        </Card>
        <Card title="Waste" subtitle="Clusters that cost money without doing work, and clusters bigger than their load.">
          {d.idle.length === 0 && d.oversized.length === 0 ? <Empty>No idle or over-sized clusters.</Empty> : (
            <ul className="space-y-2.5">
              {d.idle.map((i: any) => (
                <li key={`i${i.id}`} className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-[13px]">
                  <div className="flex items-center justify-between gap-2"><button className="flex items-center gap-1.5 font-semibold hover:underline" onClick={() => nav("/compute/clusters")}>
                    <Server className="h-4 w-4" />{i.cluster}</button><Badge tone="red">idle · {usd(i.waste_per_day_usd, 2)}/day</Badge></div>
                  <div className="text-ink-600">{i.cpu_avg_24h}% CPU over 24 h and no jobs: {i.advice}.</div>
                </li>))}
              {d.oversized.map((o: any) => (
                <li key={`o${o.id}`} className="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-[13px]">
                  <div className="flex items-center justify-between gap-2"><span className="flex items-center gap-1.5 font-semibold"><Server className="h-4 w-4" />{o.cluster}</span>
                    <Badge tone="amber">save {usd(o.saving_per_day_usd, 2)}/day</Badge></div>
                  <div className="text-ink-600">95th-percentile CPU {o.cpu_p95_7d}% over 7 days: {o.suggested_nodes} node{o.suggested_nodes === 1 ? "" : "s"} instead of {o.nodes} would keep it near 65% busy.</div>
                </li>))}
            </ul>)}
        </Card>
      </div>
    </div>
  );
}
