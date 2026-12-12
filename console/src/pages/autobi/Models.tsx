import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Boxes } from "lucide-react";
import { Badge, Card, Empty, ErrorBox, Loading } from "../../components/ui";
import { RocChart } from "../../components/charts";
import { BiChart, KpiCards } from "../../components/bi";
import { useHub } from "../../lib/api";
import { dateTime } from "../../lib/format";
import { BiPage } from "./common";

type ModelDash = { name: string; kpis: any[]; tiles: any[]; missing: string[]; stage?: string; task?: string; versions: number[]; drift_report_at?: string | null };

export default function BiModels() {
  const models = useHub<{ name: string; version: number; stage?: string; task?: string; has_details?: boolean }[]>("/api/workspaces/{ws}/autobi/models");
  const [name, setName] = useState("");
  const [version, setVersion] = useState<number | "">("");
  // open a model that has charts to show (confusion matrix, ROC, importance) before one with metrics only
  useEffect(() => { if (!name && models.data?.length) setName((models.data.find((m) => m.has_details) || models.data[0]).name); }, [models.data]);
  const md = useHub<ModelDash>(name ? `/api/workspaces/{ws}/autobi/models/${encodeURIComponent(name)}` : null, { version: version || undefined });
  const d = md.data;
  const sel = "h-10 cursor-pointer rounded-lg border border-line bg-white px-3 text-[14px] font-medium shadow-sm outline-none";
  return (
    <BiPage subtitle="Model performance dashboards from the registry" actions={models.data?.length ? <>
      <select aria-label="Model" className={sel} value={name} onChange={(e) => { setName(e.target.value); setVersion(""); }}>{models.data.map((m) => <option key={m.name} value={m.name}>{m.name}</option>)}</select>
      {d && <select aria-label="Version" className={sel} value={version} onChange={(e) => setVersion(e.target.value ? Number(e.target.value) : "")}>
        <option value="">Latest</option>{d.versions.slice().reverse().map((v) => <option key={v} value={v}>v{v}</option>)}</select>}
    </> : undefined}>
      {models.isLoading ? <Loading /> : !models.data?.length ? <Empty><Boxes className="mx-auto mb-1 h-6 w-6" />No registered models in this workspace yet.</Empty>
        : md.error ? <ErrorBox error={md.error} /> : !d ? <Loading /> : (
          <>
            <div className="mb-3 flex flex-wrap items-center gap-2 text-[13px] text-ink-700">
              <span className="text-[17px] font-bold text-ink-900">{d.name}</span>
              {d.stage && <Badge tone={d.stage === "production" ? "green" : "blue"}>{d.stage}</Badge>}{d.task && <Badge tone="gray">{d.task}</Badge>}
              {d.drift_report_at && <span className="text-ink-500">drift report {dateTime(d.drift_report_at)}</span>}
              <Link to="/models" className="ml-auto font-semibold text-brand-600 hover:underline">Open in Model Registry</Link>
            </div>
            {d.kpis.length > 0 && <KpiCards cards={d.kpis.slice(0, 8)} compare="holdout evaluation" />}
            <div className="grid gap-4 xl:grid-cols-2">
              {d.tiles.map((t) => (
                <Card key={t.id} title={t.title}>
                  {t.id === "roc"
                    ? <RocChart curves={[{ label: d.name, color: "#2563eb", fpr: t.data.rows.map((r: any) => r.fpr), tpr: t.data.rows.map((r: any) => r.tpr) }]} height={240} />
                    : <BiChart chart={t} data={t.data} height={240} />}
                </Card>
              ))}
            </div>
            {d.missing.length > 0 && <p className="mt-3 text-[12.5px] text-ink-500">Not recorded for this version: {d.missing.join(", ")}. Publish them with the model (MLPilot AutoML does this automatically) to see them here.</p>}
          </>
        )}
    </BiPage>
  );
}
