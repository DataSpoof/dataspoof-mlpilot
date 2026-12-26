import { useEffect, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { BarChart3, CalendarClock, FileSpreadsheet, FileText, Gauge, LineChart, Package, Play, ShieldCheck, Sparkles, Users, Wand2 } from "lucide-react";
import { Badge, Button, Card, cx, DataTable, Empty, ErrorBox, KpiCard, KpiRow, Loading } from "../../components/ui";
import { RowMenu, Toast, Toggle } from "../../components/controls";
import { BiChart, InsightList } from "../../components/bi";
import { api, useHub } from "../../lib/api";
import { useWorkspace } from "../../lib/workspace";
import { ago, dateTime } from "../../lib/format";
import { biPath, download, type Insight, useBiDataset } from "../../lib/bi";
import { BiPage, DatasetPicker, NoData } from "./common";

type Report = { id: string; name: string; kind: string; source: "ai" | "template" | "dashboard"; template?: string | null; prompt?: string | null;
  dataset: { id: string; name: string; version: number } | null; generated_by: string; cron?: string | null; schedule: string; enabled: boolean;
  status: string; error?: string | null; runs: number; last_run_at?: string | null; next_run_at?: string | null; created_at: string;
  sections: number; insights: number; recipients: string[]; deliveries?: { to: string; channel: string | null; ok: boolean; at: string; error?: string }[] };
type Template = { id: string; name: string; description: string };
const T_ICON: Record<string, any> = { executive: Gauge, sales: BarChart3, customer: Users, product: Package, forecast: LineChart, quality: ShieldCheck, model: Sparkles };
const EXAMPLES = ["Monthly sales report with top products, regional performance and anomalies", "Customer analysis by segment and channel",
  "Forecast next 3 months revenue with weekly orders"];

export default function BiReports() {
  const { workspace } = useWorkspace();
  const qc = useQueryClient();
  const ds = useBiDataset();
  const reports = useHub<{ reports: Report[]; stats: Record<string, number> }>("/api/workspaces/{ws}/autobi/reports");
  const templates = useHub<Template[]>("/api/workspaces/{ws}/autobi/templates");
  const [sel, setSel] = useState<string | null>(null);
  const [prompt, setPrompt] = useState("");
  const [cron, setCron] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [toast, setToast] = useState<{ text: string; tone: "green" | "red" } | null>(null);
  const list = reports.data?.reports || [];
  useEffect(() => { if (!sel && list.length) setSel(list[0].id); }, [list.length]);
  const refresh = () => qc.invalidateQueries({ queryKey: ["hub"] });

  const create = async (body: Record<string, any>, key: string) => {
    setBusy(key);
    try {
      const r = await api<Report>("POST", biPath(workspace, "/reports"), { dataset_id: ds.id, ...(cron ? { cron } : {}), ...body });
      setSel(r.id); refresh();
      setToast(r.status === "ready" ? { text: `${r.name}: ${r.sections} sections${r.cron ? `, ${r.schedule.toLowerCase()}` : ""}`, tone: "green" } : { text: r.error || "The report failed", tone: "red" });
      if (body.prompt) setPrompt("");
    } catch (e: any) { setToast({ text: e.message, tone: "red" }); }
    setBusy(null);
  };
  const act = async (fn: () => Promise<any>, ok: string) => {
    try { await fn(); refresh(); setToast({ text: ok, tone: "green" }); } catch (e: any) { setToast({ text: e.message, tone: "red" }); }
  };
  const exp = (r: Report, f: string) => act(() => download(`/api/autobi/reports/${r.id}/export?format=${f}`, `${r.name}.${f}`), `Downloaded ${r.name}`);

  if (!ds.loading && !ds.datasets.length) return <BiPage><NoData /></BiPage>;
  const st = reports.data?.stats || {};
  const scheduled = list.filter((r) => r.cron);
  return (
    <BiPage actions={<DatasetPicker ds={ds} />}>
      <KpiRow cols={5}>
        <KpiCard icon={FileText} label="Total Reports" value={st.total ?? "–"} tone="blue" />
        <KpiCard icon={Sparkles} label="AI Generated" value={st.ai ?? "–"} tone="purple" />
        <KpiCard icon={CalendarClock} label="Scheduled" value={st.scheduled ?? "–"} tone="green" />
        <KpiCard icon={FileSpreadsheet} label="Generated This Week" value={st.this_week ?? "–"} tone="sky" />
        <KpiCard icon={ShieldCheck} label="Failed" value={st.failed ?? "–"} tone={st.failed ? "red" : "gray"} highlight={st.failed ? "red" : undefined} />
      </KpiRow>
      <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_400px]">
        <div className="min-w-0 space-y-4">
          <Card title={<span className="inline-flex items-center gap-2"><Wand2 className="h-4 w-4 text-violet-500" />AI Report Builder</span>}
            action={<span className="text-[12px] text-ink-500">Each part of the request becomes a section; parts it can't answer are listed, not invented.</span>}>
            <textarea value={prompt} onChange={(e) => setPrompt(e.target.value)} maxLength={2000} rows={3} aria-label="Describe the report"
              placeholder="Describe the report you need, e.g. 'Monthly sales report with top products, regional performance and anomalies'"
              className="w-full resize-y rounded-lg border border-line px-3 py-2 text-[14px] outline-none focus:border-brand-500" />
            <div className="mt-2 flex flex-wrap items-center gap-2">
              <label className="inline-flex h-9 items-center gap-2 rounded-lg border border-line bg-white px-2.5 text-[13px] shadow-sm">Schedule
                <select aria-label="Schedule" value={cron} onChange={(e) => setCron(e.target.value)} className="cursor-pointer bg-transparent font-medium outline-none">
                  <option value="">Run once</option><option value="daily">Daily 09:00</option><option value="weekly">Weekly, Monday 09:00</option><option value="monthly">Monthly, 1st 09:00</option>
                </select></label>
              <Button variant="primary" icon={Sparkles} loading={busy === "ai"} disabled={!prompt.trim() || !ds.id} onClick={() => create({ prompt: prompt.trim() }, "ai")}>Generate report</Button>
              <div className="flex flex-wrap gap-1.5">{EXAMPLES.map((x) => <button key={x} onClick={() => setPrompt(x)} className="press rounded-full border border-line px-2.5 py-0.5 text-[12px] text-ink-700 hover:bg-brand-50">{x}</button>)}</div>
            </div>
          </Card>

          <Card title="Templates">
            {templates.isLoading ? <Loading /> : (
              <div className="grid gap-3 sm:grid-cols-2 2xl:grid-cols-3">
                {(templates.data || []).filter((t) => t.id !== "model").map((t) => {
                  const Icon = T_ICON[t.id] || FileText;
                  return (
                    <div key={t.id} className="flex flex-col rounded-xl border border-line p-3">
                      <div className="flex items-center gap-2"><span className="grid h-8 w-8 place-items-center rounded-lg bg-brand-50 text-brand-600"><Icon className="h-4 w-4" /></span>
                        <span className="font-semibold text-ink-900">{t.name}</span></div>
                      <p className="mt-1.5 flex-1 text-[12.5px] leading-snug text-ink-500">{t.description}</p>
                      <Button className="mt-2 self-start" icon={Play} loading={busy === t.id} disabled={!ds.id} onClick={() => create({ template: t.id }, t.id)}>Use template</Button>
                    </div>
                  );
                })}
              </div>
            )}
          </Card>

          <Card title="Recent Reports" subtitle={list.length ? `(${list.length})` : undefined}>
            {reports.error ? <ErrorBox error={reports.error} /> : reports.isLoading ? <Loading /> : (
              <DataTable rows={list} rowKey={(r) => r.id} selected={sel} onRowClick={(r) => setSel(r.id)} empty="No reports yet: generate one above."
                columns={[
                  { key: "name", header: "Report", render: (r) => <div className="max-w-[260px]"><div className="truncate font-semibold">{r.name}</div><div className="truncate text-[12px] text-ink-500">{r.dataset?.name}</div></div> },
                  { key: "source", header: "Type", render: (r) => <Badge tone={r.source === "ai" ? "purple" : r.source === "dashboard" ? "sky" : "blue"}>{r.source === "ai" ? "AI" : r.source === "dashboard" ? "Dashboard" : "Template"}</Badge> },
                  { key: "generated_by", header: "Generated by" },
                  { key: "schedule", header: "Schedule", render: (r) => <span className={cx(!r.enabled && r.cron && "text-ink-400 line-through")}>{r.schedule}</span> },
                  { key: "status", header: "Status", render: (r) => <Badge tone={r.status === "ready" ? "green" : r.status === "failed" ? "red" : "amber"} dot>{r.status === "ready" ? "Ready" : r.status === "failed" ? "Failed" : "Running"}</Badge> },
                  { key: "last", header: "Last run", render: (r) => <span title={dateTime(r.last_run_at)}>{ago(r.last_run_at)}</span> },
                  { key: "act", header: "", align: "right", render: (r) => <RowMenu items={[
                    { label: "Download PDF", onClick: () => exp(r, "pdf") }, { label: "Download Excel", onClick: () => exp(r, "xlsx") },
                    { label: "Download HTML", onClick: () => exp(r, "html") },
                    { label: "Run now", onClick: () => act(() => api("POST", `/api/autobi/reports/${r.id}/run`), `${r.name} regenerated`) },
                    { label: "Delete", danger: true, onClick: () => { if (window.confirm(`Delete the report "${r.name}"?`)) act(() => api("DELETE", `/api/autobi/reports/${r.id}`), "Report deleted"); } },
                  ]} /> },
                ]} />
            )}
          </Card>
        </div>

        <div className="min-w-0 space-y-4">
          <Preview id={sel} onExport={(r, f) => exp(r, f)} />
          {sel && <Delivery report={list.find((r) => r.id === sel) || null} onDone={(t, tone) => { refresh(); setToast({ text: t, tone }); }} />}
          <Card title="Scheduled Reports" subtitle={`(${scheduled.length})`}>
            {!scheduled.length ? <Empty>Pick a schedule in the builder to run a report automatically.</Empty> : (
              <ul className="divide-y divide-line/70">
                {scheduled.map((r) => (
                  <li key={r.id} className="flex items-center gap-3 py-2">
                    <div className="min-w-0 flex-1"><div className="truncate text-[13.5px] font-semibold text-ink-900">{r.name}</div>
                      <div className="text-[12px] text-ink-500">{r.schedule}{r.enabled && r.next_run_at ? ` · next ${dateTime(r.next_run_at)}` : r.enabled ? "" : " · paused"}</div></div>
                    <Toggle on={r.enabled} label={`Schedule for ${r.name}`} onChange={(on) => act(() => api("PATCH", `/api/autobi/reports/${r.id}`, { enabled: on }), on ? "Schedule resumed" : "Schedule paused")} />
                  </li>
                ))}
              </ul>
            )}
            <p className="mt-2 text-[11.5px] leading-snug text-ink-500">The Hub's scheduler runs due reports every minute, keeps each run's result here and sends it to the report's recipients.</p>
          </Card>
        </div>
      </div>
      <Toast message={toast?.text || null} tone={toast?.tone} onClose={() => setToast(null)} />
    </BiPage>
  );
}

function Preview({ id, onExport }: { id: string | null; onExport: (r: Report, f: string) => void }) {
  const r = useHub<Report & { content: any }>(id ? `/api/autobi/reports/${id}` : null);
  const c = r.data?.content;
  return (
    <Card title="Report Preview" action={r.data && <div className="flex gap-1">
      {(["pdf", "xlsx", "html"] as const).map((f) => <button key={f} onClick={() => onExport(r.data!, f)} className="press rounded-md border border-line px-2 py-0.5 text-[12px] font-semibold uppercase text-ink-700 hover:bg-slate-50">{f === "xlsx" ? "Excel" : f}</button>)}</div>}>
      {!id ? <Empty>Select a report.</Empty> : r.isLoading ? <Loading /> : !c ? <Empty>{r.data?.error || "This report has no content yet."}</Empty> : (
        <div className="space-y-3">
          <div><div className="text-[16px] font-bold text-ink-900">{c.title}</div>
            <div className="text-[12px] text-ink-500">{c.period?.label}{c.period?.compare_label ? ` · ${c.period.compare_label}` : ""} · {dateTime(c.generated_at)}</div></div>
          <div className="grid grid-cols-2 gap-2">
            {(c.kpis || []).slice(0, 4).map((k: any) => (
              <div key={k.id} className="rounded-lg border border-line px-2.5 py-2"><div className="truncate text-[11.5px] text-ink-500">{k.label}</div>
                <div className="text-[17px] font-bold text-ink-900">{k.display}</div>
                {k.change != null && <div className={cx("text-[11.5px] font-semibold", k.good === false ? "text-red-600" : "text-green-600")}>{k.change >= 0 ? "▲" : "▼"} {Math.abs(k.change * 100).toFixed(1)}%</div>}</div>
            ))}
          </div>
          {c.summary?.text && <div className="whitespace-pre-line rounded-lg bg-slate-50 p-2.5 text-[12.5px] leading-relaxed text-ink-700">{c.summary.text}</div>}
          {(c.sections || []).slice(0, 6).map((s: any, i: number) => (
            <div key={i}><div className="mb-1 text-[13.5px] font-semibold text-ink-900">{s.heading}</div>
              {s.answer && <p className="mb-1 text-[12.5px] text-ink-700">{s.answer}</p>}
              <BiChart chart={{ type: s.chart || "table", title: s.heading, kind: s.kind }} data={{ rows: s.rows || [], columns: s.columns || [], meta: s.meta }} currency={c.currency} height={170} compact /></div>
          ))}
          {c.skipped?.length > 0 && <div className="rounded-lg bg-amber-50 px-2.5 py-2 text-[12px] text-amber-800">Not included (couldn't answer from this data): {c.skipped.map((x: any) => (typeof x === "string" ? x : x.part)).join("; ")}</div>}
          {(c.insights || []).length > 0 && <div><div className="mb-1.5 text-[13.5px] font-semibold text-ink-900">Report Insights</div><InsightList insights={c.insights as Insight[]} max={5} /></div>}
        </div>
      )}
    </Card>
  );
}

const RECIPIENT = /^([^@\s]+@[^@\s]+\.[^@\s]+|whatsapp:\+?[1-9]\d{7,14})$/;

function Delivery({ report, onDone }: { report: Report | null; onDone: (text: string, tone: "green" | "red") => void }) {
  const [text, setText] = useState("");
  const [busy, setBusy] = useState<"save" | "send" | null>(null);
  useEffect(() => { setText((report?.recipients || []).join(", ")); }, [report?.id, (report?.recipients || []).join(",")]);
  if (!report) return null;
  const list = text.split(/[,\n;]+/).map((x) => x.trim()).filter(Boolean);
  const bad = list.filter((x) => !RECIPIENT.test(x));
  const run = async (kind: "save" | "send") => {
    setBusy(kind);
    try {
      if (kind === "save" || list.join(",") !== (report.recipients || []).join(",")) await api("PATCH", `/api/autobi/reports/${report.id}`, { recipients: list });
      if (kind === "send") {
        const r = await api<{ deliveries: { ok: boolean; to: string; error?: string }[] }>("POST", `/api/autobi/reports/${report.id}/deliver`);
        const failed = r.deliveries.filter((d) => !d.ok);
        onDone(failed.length ? `Sent ${r.deliveries.length - failed.length} of ${r.deliveries.length}. ${failed[0].to}: ${failed[0].error}` : `Sent to ${r.deliveries.length} recipient${r.deliveries.length === 1 ? "" : "s"}`, failed.length ? "red" : "green");
      } else onDone("Recipients saved", "green");
    } catch (e: any) { onDone(e.message, "red"); }
    setBusy(null);
  };
  return (
    <Card title="Delivery" subtitle="Email with the PDF attached, or a WhatsApp summary">
      <textarea aria-label="Recipients" className="h-16 w-full rounded-xl border border-line px-3 py-2 text-[13px] outline-none focus:border-brand-400"
        placeholder="cfo@company.in, whatsapp:+919876543210" value={text} onChange={(e) => setText(e.target.value)} />
      {bad.length > 0 && <p className="mt-1 text-[12px] text-red-700">Not an email or whatsapp:+&lt;number&gt;: {bad.join(", ")}</p>}
      <div className="mt-2 flex gap-2">
        <Button disabled={!!bad.length} loading={busy === "save"} onClick={() => run("save")}>Save</Button>
        <Button variant="primary" icon={Play} disabled={!!bad.length || !list.length} loading={busy === "send"} onClick={() => run("send")}>Send now</Button>
      </div>
      {(report.deliveries || []).length > 0 && <ul className="mt-3 space-y-1 text-[12.5px]">
        {report.deliveries!.map((d, i) => <li key={i} className="flex items-start gap-2"><Badge tone={d.ok ? "green" : "red"} dot>{d.ok ? "sent" : "failed"}</Badge>
          <span className="min-w-0"><b>{d.to}</b> · {dateTime(d.at)}{d.error && <span className="block text-ink-500">{d.error}</span>}</span></li>)}</ul>}
      <p className="mt-2 text-[11.5px] text-ink-500">The Hub admin sets up email (AC_HUB_SMTP_URL) and WhatsApp (AC_HUB_WHATSAPP_TOKEN, an approved template).</p>
    </Card>
  );
}
