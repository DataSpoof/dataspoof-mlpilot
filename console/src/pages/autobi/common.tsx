import { type ReactNode } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { Database } from "lucide-react";
import { PageHeader, Tabs } from "../../components/ui";
import { useBiDataset } from "../../lib/bi";

export const BI_TABS = [
  { key: "/autobi", label: "Overview" }, { key: "/autobi/analysis", label: "Interactive Analysis" },
  { key: "/autobi/reports", label: "Reports" }, { key: "/autobi/dashboards", label: "Saved Dashboards" },
  { key: "/autobi/models", label: "Model Performance" },
];

/** The AutoBI frame: title, actions, the five views as tabs. */
export function BiPage({ actions, children, subtitle }: { actions?: ReactNode; children: ReactNode; subtitle?: string }) {
  const loc = useLocation();
  const nav = useNavigate();
  const active = BI_TABS.slice().reverse().find((t) => loc.pathname === t.key || loc.pathname.startsWith(t.key + "/"))?.key || "/autobi";
  return (
    <div>
      <PageHeader title="AutoBI" subtitle={subtitle || "AI-powered business intelligence and automated dashboards"} actions={actions} />
      <Tabs tabs={BI_TABS} active={active} onChange={(k) => nav(k)} />
      {children}
    </div>
  );
}

export function DatasetPicker({ ds }: { ds: ReturnType<typeof useBiDataset> }) {
  if (!ds.datasets.length) return null;
  return (
    <label className="inline-flex h-10 items-center gap-2 rounded-lg border border-line bg-white px-3 text-[14px] font-medium text-ink-900 shadow-sm">
      <Database className="h-4 w-4 text-ink-700" />
      <select aria-label="Dataset" value={ds.id} onChange={(e) => ds.setId(e.target.value)} className="max-w-[220px] cursor-pointer truncate bg-transparent outline-none">
        {ds.datasets.map((d) => <option key={d.id} value={d.id}>{d.name} (v{d.version})</option>)}
      </select>
    </label>
  );
}

export function NoData() {
  return (
    <div className="rounded-xl border border-dashed border-line bg-white p-10 text-center">
      <Database className="mx-auto mb-2 h-8 w-8 text-ink-400" />
      <div className="text-[15px] font-semibold text-ink-900">No datasets in this workspace yet</div>
      <p className="mt-1 text-[13px] text-ink-500">Upload a table on the Datasets page (CSV, Parquet or JSON); AutoBI builds a dashboard from it automatically.</p>
    </div>
  );
}
