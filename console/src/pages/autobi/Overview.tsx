import { useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { Download, LayoutDashboard, ShieldCheck, Sparkles } from "lucide-react";
import { Button, Card, cx, ErrorBox, Loading } from "../../components/ui";
import { AiBadge, AskBox, BiChart, FilterBar, InsightList, KpiCards } from "../../components/bi";
import { RowMenu, Toast } from "../../components/controls";
import { api } from "../../lib/api";
import { useWorkspace } from "../../lib/workspace";
import { biPath, download, fmtValue, type Field, type Filters, type Insight, type KpiCard, type Tile, type TileData, useBiDataset, type View } from "../../lib/bi";
import { BiPage, DatasetPicker, NoData } from "./common";

type Overview = { dashboard: any; view: View; dataset: { id: string; name: string; version: number; rows: number }; fields: Field[];
  kpis: { id: string; label: string }[]; suggestions: string[]; ai: boolean; currency?: string | null;
  quality: { score: number; completeness: number; duplicate_rows: number; rows: number; columns: number } };

export default function BiOverview() {
  const { workspace } = useWorkspace();
  const ds = useBiDataset();
  const nav = useNavigate();
  const [filters, setFilters] = useState<Filters>({});
  const [toast, setToast] = useState<{ text: string; tone: "green" | "red" } | null>(null);
  const askRef = useRef<HTMLInputElement>(null);
  const askCard = useRef<HTMLDivElement>(null);
  const ov = useQuery<Overview>({
    queryKey: ["bi-overview", workspace, ds.id, filters],
    queryFn: () => api("POST", biPath(workspace, "/overview"), { dataset_id: ds.id, filters }),
    enabled: !!ds.id, placeholderData: keepPreviousData, staleTime: 60_000,
  });
  const d = ov.data;
  const v = d?.view;
  const focusAsk = () => { askCard.current?.scrollIntoView({ block: "center" }); askRef.current?.focus({ preventScroll: true }); };
  const askAbout = (q: string) => { focusAsk(); window.dispatchEvent(new CustomEvent("mlp:bi-ask", { detail: q })); };

  const save = async () => {
    const name = window.prompt("Save this overview as a dashboard named", `${d?.dataset.name || "Sales"} overview`);
    if (!name || !d) return;
    try {
      const spec = { ...d.dashboard, name, filters: v?.filters || {} };
      const r = await api<any>("POST", biPath(workspace, "/dashboards"), { dataset_id: ds.id, name, spec });
      nav(`/autobi/dashboards/${r.id}`);
    } catch (e: any) { setToast({ text: e.message, tone: "red" }); }
  };
  const exportAs = async (fmt: "pdf" | "xlsx" | "html") => {
    try {
      setToast({ text: "Building the report…", tone: "green" });
      const r = await api<any>("POST", biPath(workspace, "/reports"), { dataset_id: ds.id, template: "executive", filters, name: `${d?.dataset.name} executive summary` });
      if (r.status !== "ready") throw new Error(r.error || "The report failed");
      await download(`/api/autobi/reports/${r.id}/export?format=${fmt}`, `report.${fmt}`);
      setToast({ text: "Report downloaded; it's also under Reports.", tone: "green" });
    } catch (e: any) { setToast({ text: e.message, tone: "red" }); }
  };

  const actions = (
    <>
      <DatasetPicker ds={ds} />
      <Button icon={Sparkles} onClick={focusAsk}>Ask MLPilot AI</Button>
      <Button icon={LayoutDashboard} onClick={save} disabled={!d}>Save as Dashboard</Button>
      <ExportMenu onPick={exportAs} disabled={!d} />
    </>
  );
  if (!ds.loading && !ds.datasets.length) return <BiPage actions={actions}><NoData /></BiPage>;
  if (ov.error) return <BiPage actions={actions}><ErrorBox error={ov.error} /></BiPage>;
  if (!d || !v) return <BiPage actions={actions}><Loading text="Building the dashboard" /></BiPage>;

  const tiles = v.tiles;
  const used = new Set<string>();
  const take = (pred: (t: Tile) => boolean) => { const t = tiles.find((x) => !used.has(x.id!) && pred(x)); if (t) used.add(t.id!); return t; };
  const trend = take((t) => t.kind === "query" && (t.query?.dimensions || []).some((x: any) => x.grain));
  const donut = take((t) => t.type === "donut");
  const geo = take((t) => t.type === "geo");
  const top = take((t) => t.type === "hbar");
  const rest = tiles.filter((t) => !used.has(t.id!));
  const fetching = ov.isFetching;

  return (
    <BiPage actions={actions}>
      <FilterBar fields={d.fields} filters={v.filters} onChange={setFilters} right={
        <div className="flex items-center gap-2 text-[12.5px] text-ink-500">
          <span>{v.period.label}{v.period.start ? ` · ${v.period.start} → ${v.period.end}` : ""}</span>
          <span title={`Completeness ${d.quality.completeness}%, ${d.quality.duplicate_rows} duplicate rows`} className="inline-flex items-center gap-1 rounded-md bg-green-50 px-2 py-0.5 font-semibold text-green-700"><ShieldCheck className="h-3.5 w-3.5" />Data quality {d.quality.score}%</span>
          <AiBadge on={d.ai} />
        </div>} />
      {v.alerts.length > 0 && <div className="mb-3 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-[13px] text-amber-800">{v.alerts.map((a: any) => a.message).join(" · ")}</div>}
      <KpiCards cards={v.kpis} compare={v.period.compare_label} loading={fetching} />

      <div className={cx("grid gap-4 transition-opacity xl:grid-cols-3", fetching && "opacity-70")}>
        {trend && <TrendCard tile={trend} kpis={v.kpis} fields={d.fields} filters={v.filters} datasetId={ds.id} currency={d.currency} className="xl:col-span-2" />}
        {donut && <Card title={donut.title}><BiChart chart={donut} data={donut.data} currency={d.currency} compact /></Card>}
        {geo && <Card title={geo.title}><BiChart chart={geo} data={geo.data} currency={d.currency} /></Card>}
        <Card title="AI Insights" action={<span className="text-[12px] text-ink-500">computed from the data</span>}>
          <InsightList insights={(v.insights || []) as Insight[]} onAsk={askAbout} max={5} />
        </Card>
        {top && <TopTable tile={top} total={v.kpis.find((k) => k.id === "revenue")?.value ?? null} currency={d.currency} />}
      </div>

      <div ref={askCard} className="mt-4">
        <Card title={<span className="inline-flex items-center gap-2"><Sparkles className="h-4 w-4 text-violet-500" />Ask MLPilot AI</span>}
          action={<span className="text-[12px] text-ink-500">Answers use the filters above</span>}>
          <AskBox datasetId={ds.id} filters={v.filters} currency={d.currency} suggestions={d.suggestions} inputRef={askRef} />
        </Card>
      </div>

      {rest.length > 0 && (
        <>
          <h2 className="mb-2 mt-6 text-[16px] font-semibold text-ink-900">More from this data</h2>
          <div className="grid gap-4 xl:grid-cols-2">
            {rest.map((t) => (
              <Card key={t.id} title={t.title} className={t.w === 2 ? "xl:col-span-2" : ""} action={t.reason && <span className="hidden max-w-[50%] truncate text-[12px] text-ink-500 md:inline" title={t.reason}>{t.reason}</span>}>
                <BiChart chart={t} data={t.data} currency={d.currency} height={220} />
              </Card>
            ))}
          </div>
        </>
      )}
      <Toast message={toast?.text || null} tone={toast?.tone} onClose={() => setToast(null)} />
    </BiPage>
  );
}

function ExportMenu({ onPick, disabled }: { onPick: (f: "pdf" | "xlsx" | "html") => void; disabled?: boolean }) {
  return (
    <div className={cx("inline-flex items-center rounded-lg border border-line bg-white pl-3 shadow-sm", disabled && "pointer-events-none opacity-60")}>
      <Download className="h-4 w-4 text-ink-700" /><span className="ml-2 text-[14px] font-semibold">Export</span>
      <RowMenu label="Export format" items={[{ label: "PDF report", onClick: () => onPick("pdf") }, { label: "Excel workbook", onClick: () => onPick("xlsx") }, { label: "HTML page", onClick: () => onPick("html") }]} />
    </div>
  );
}

/** The trend with a Revenue / Orders / Customers switch (the other KPIs are queried on demand). */
function TrendCard({ tile, kpis, fields, filters, datasetId, currency, className }: { tile: Tile; kpis: KpiCard[]; fields: Field[]; filters: Filters;
  datasetId: string; currency?: string | null; className?: string }) {
  const { workspace } = useWorkspace();
  const opts = kpis.slice(0, 3);
  const base = tile.query?.measures?.[0]?.kpi || opts[0]?.id;
  const [kpi, setKpi] = useState<string>(base);
  const time = tile.query?.dimensions?.find((x: any) => x.grain)?.column || fields.find((f) => f.role === "time")?.name;
  const other = useQuery<TileData>({
    queryKey: ["bi-trend", workspace, datasetId, kpi, filters],
    queryFn: () => api("POST", biPath(workspace, "/query"), { dataset_id: datasetId, spec: { measures: [{ kpi }], dimensions: [{ column: time, grain: "auto" }],
      filters: filters.filters || [], ...(filters.time_range ? { time_range: filters.time_range } : {}) } }),
    enabled: kpi !== base && !!time, placeholderData: keepPreviousData,
  });
  const data = kpi === base ? tile.data : other.data || tile.data;
  return (
    <Card className={className} title={`${opts.find((k) => k.id === kpi)?.label.replace("Total ", "") || ""} Trend`}
      action={
        <div role="radiogroup" aria-label="Measure" className="flex rounded-lg border border-line p-0.5 text-[12.5px]">
          {opts.map((k) => (
            <button key={k.id} role="radio" aria-checked={kpi === k.id} onClick={() => setKpi(k.id)}
              className={cx("press rounded-md px-2.5 py-1 font-medium", kpi === k.id ? "bg-brand-600 text-white" : "text-ink-700 hover:bg-slate-50")}>{k.label.replace("Total ", "")}</button>
          ))}
        </div>}>
      <div className={cx("transition-opacity", other.isFetching && "opacity-60")}>
        <BiChart chart={{ ...tile, type: "area" }} data={data} currency={currency} height={250} />
      </div>
    </Card>
  );
}

function TopTable({ tile, total, currency }: { tile: Tile; total: number | null; currency?: string | null }) {
  const cols = tile.data.columns || [];
  const dim = cols.find((c) => c.role === "dimension");
  const m = cols.find((c) => c.role === "measure");
  const rows = tile.data.rows || [];
  const max = Math.max(...rows.map((r) => Number(r[m?.name || ""]) || 0), 1);
  const isRevenue = m?.source === "revenue";
  return (
    <Card title={tile.title}>
      {!dim || !m ? <BiChart chart={tile} data={tile.data} currency={currency} /> : (
        <table className="w-full text-[13px]">
          <thead><tr className="text-left text-[12px] text-ink-500"><th className="pb-1.5 font-medium">#</th><th className="pb-1.5 font-medium">{dim.name}</th><th className="pb-1.5 text-right font-medium">{m.name.replace("Total ", "")}</th>{isRevenue && total ? <th className="pb-1.5 pl-3 text-right font-medium">Share</th> : null}</tr></thead>
          <tbody>
            {rows.map((r, i) => {
              const val = Number(r[m.name]) || 0;
              return (
                <tr key={i} className="border-t border-line/70">
                  <td className="py-2 pr-2 text-ink-500">{i + 1}</td>
                  <td className="py-2 pr-2"><div className="truncate font-medium text-ink-900" title={String(r[dim.name])}>{String(r[dim.name])}</div>
                    <div className="mt-1 h-1.5 rounded-full bg-slate-100"><div className="h-full rounded-full bg-blue-500" style={{ width: `${(val / max) * 100}%` }} /></div></td>
                  <td className="py-2 text-right font-semibold tabular-nums text-ink-900">{fmtValue(val, m.format, currency)}</td>
                  {isRevenue && total ? <td className="py-2 pl-3 text-right tabular-nums text-ink-700">{((val / total) * 100).toFixed(1)}%</td> : null}
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
    </Card>
  );
}
