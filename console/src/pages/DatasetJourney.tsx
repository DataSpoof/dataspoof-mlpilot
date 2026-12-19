// A dataset's journey: its project, and everything that happened after it arrived, stage by stage and in
// time order (GET /api/datasets/{id}/journey).
import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { AlertTriangle, ArrowRight, BarChart3, Boxes, CheckCircle2, CircleDashed, Database, FolderOpen, Loader2,
  Radar, Rocket, ShieldCheck, XCircle, Zap } from "lucide-react";
import { api, useHub } from "../lib/api";
import { useQueryClient } from "@tanstack/react-query";
import { dateTime } from "../lib/format";
import { Badge, Button, Card, Empty, ErrorBox, Loading, cx } from "../components/ui";
import { inputCls, Toast } from "../components/controls";

const STAGE_ICON: Record<string, any> = { data: Database, quality: ShieldCheck, analysis: BarChart3, training: Zap, models: Boxes,
  deployment: Rocket, monitoring: Radar };
const TONE: Record<string, string> = {
  done: "border-green-200 bg-green-50 text-green-800", running: "border-blue-200 bg-blue-50 text-blue-800",
  waiting: "border-amber-200 bg-amber-50 text-amber-800", warning: "border-amber-200 bg-amber-50 text-amber-800",
  failed: "border-red-200 bg-red-50 text-red-700", none: "border-dashed border-line bg-white text-ink-500",
  inactive: "border-line bg-ink-50 text-ink-600",
};
const STATUS_LABEL: Record<string, string> = { done: "done", running: "in progress", waiting: "waiting for approval", warning: "needs a look",
  failed: "failed", none: "not yet", inactive: "inactive" };

function StatusIcon({ status, className }: { status: string; className?: string }) {
  const c = cx("h-4 w-4 shrink-0", className);
  if (status === "done") return <CheckCircle2 className={cx(c, "text-green-600")} />;
  if (status === "failed") return <XCircle className={cx(c, "text-red-600")} />;
  if (status === "running") return <Loader2 className={cx(c, "animate-spin text-blue-600")} />;
  if (status === "warning" || status === "waiting") return <AlertTriangle className={cx(c, "text-amber-600")} />;
  return <CircleDashed className={cx(c, "text-ink-400")} />;
}

function linkTo(link: any): string | null {
  if (!link) return null;
  switch (link.page) {
    case "dashboard": return `/autobi/dashboards/${link.id}`;
    case "report": return "/autobi/reports";
    case "autopilot": return "/automl";
    case "job": return link.kind === "allocate" ? "/goals?mode=allocate" : link.kind === "plan" ? "/goals" : `/compute/jobs?job=${link.id}`;
    case "model": return `/models?model=${encodeURIComponent(link.id)}`;
    case "deployment": return "/deployments";
    case "incident": return "/monitoring/incidents";
    default: return null;
  }
}

function ProjectCard({ datasetId, project, canChange, onChanged }: { datasetId: string; project: any; canChange: boolean; onChanged: (msg: string) => void }) {
  const projects = useHub<any[]>("/api/workspaces/{ws}/projects");
  const [pick, setPick] = useState("");
  const [busy, setBusy] = useState(false);
  const assign = async (id: string | null) => {
    setBusy(true);
    try {
      const r = await api<any>("PUT", `/api/datasets/${datasetId}/project`, { project_id: id });
      onChanged(r.project ? `${r.dataset} is now in ${r.project.name}` : `${r.dataset} is no longer in a project`);
      setPick("");
    } catch (e: any) { onChanged(e.message); } finally { setBusy(false); }
  };
  const list = projects.data || [];
  return (
    <div className={cx("flex flex-wrap items-center gap-3 rounded-xl border px-4 py-3", project ? "border-line bg-white" : "border-amber-200 bg-amber-50")}>
      <FolderOpen className={cx("h-5 w-5", project ? "text-brand-600" : "text-amber-600")} />
      <div className="min-w-0 flex-1 text-[13.5px]">
        {project ? <><span className="text-ink-500">Project</span> <b className="text-ink-900">{project.name}</b>
          {project.domain && <Badge tone="blue" className="ml-2">{project.domain}</Badge>}
          <span className="ml-2 text-ink-500">{project.owner ? `owner ${project.owner}` : ""}{project.status !== "active" ? ` · ${project.status}` : ""}</span></>
          : <><b className="text-amber-800">Not in a project.</b> <span className="text-amber-800">Put it in one so its models, runs and costs are grouped with the rest of the work.</span></>}
      </div>
      {canChange && list.length > 0 && (
        <div className="flex items-center gap-2">
          <select aria-label="Project" className={cx(inputCls, "h-9 w-48")} value={pick} onChange={(e) => setPick(e.target.value)}>
            <option value="">{project ? "Move to…" : "Choose a project…"}</option>
            {list.filter((p: any) => p.id !== project?.id).map((p: any) => <option key={p.id} value={p.id}>{p.name}</option>)}
          </select>
          <Button variant="primary" loading={busy} disabled={!pick} onClick={() => assign(pick)}>{project ? "Move" : "Add to project"}</Button>
          {project && <Button loading={busy} onClick={() => assign(null)}>Remove</Button>}
        </div>
      )}
      {canChange && !list.length && !projects.isLoading && <span className="text-[12.5px] text-ink-500">Create a project under Projects first.</span>}
    </div>
  );
}

export default function DatasetJourney({ datasets, datasetId, onPick }: { datasets: any[]; datasetId: string | null; onPick: (id: string) => void }) {
  const nav = useNavigate();
  const qc = useQueryClient();
  const id = datasetId || datasets[0]?.id || null;
  const j = useHub<any>(id ? `/api/datasets/${id}/journey` : null);
  const [stage, setStage] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  if (!datasets.length) return <Card><Empty>No datasets yet. Upload one to follow its journey.</Empty></Card>;
  const data = j.data;
  const events = (data?.events || []).filter((e: any) => !stage || e.stage === stage);
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-3">
        <label className="text-[13px] font-medium text-ink-700" htmlFor="journey-ds">Dataset</label>
        <select id="journey-ds" className={cx(inputCls, "h-9 w-72")} value={id || ""} onChange={(e) => { setStage(null); onPick(e.target.value); }}>
          {datasets.map((d: any) => <option key={d.id} value={d.id}>{d.name} ({d.versions} version{d.versions === 1 ? "" : "s"})</option>)}
        </select>
        {data && <span className="text-[13px] text-ink-500">latest v{data.dataset.latest}: {data.dataset.rows.toLocaleString()} rows × {data.dataset.columns} columns</span>}
      </div>
      {j.error ? <ErrorBox error={j.error} /> : !data ? <Loading /> : (
        <>
          <ProjectCard datasetId={data.dataset.id} project={data.project} canChange onChanged={(m) => { setToast(m); qc.invalidateQueries(); }} />
          <Card title="End to end" subtitle="Every stage the data has been through. Click a stage to see only its events.">
            <ol className="grid grid-cols-2 gap-1.5 sm:grid-cols-4 xl:grid-cols-7" aria-label="Stages">
              {data.stages.map((s: any) => {
                const Icon = STAGE_ICON[s.key] || Database;
                const on = stage === s.key;
                return (
                  <li key={s.key}>
                    <button type="button" aria-pressed={on} onClick={() => setStage(on ? null : s.key)} disabled={!s.count}
                      className={cx("flex h-full w-full flex-col gap-1 rounded-lg border px-2 py-2 text-left transition-shadow", TONE[s.status] || TONE.none,
                        on && "ring-2 ring-brand-500", s.count ? "hover:shadow-sm" : "cursor-default")}>
                      <span className="flex items-center gap-1.5 text-[12.5px] font-semibold"><Icon className="h-4 w-4 shrink-0" />{s.title}</span>
                      <span className="flex items-center gap-1 text-[11.5px]"><StatusIcon status={s.status} className="h-3.5 w-3.5" />
                        {STATUS_LABEL[s.status] || s.status}{s.count ? ` · ${s.count}` : ""}</span>
                    </button>
                  </li>
                );
              })}
            </ol>
            {(() => {   // one suggestion: the first empty stage on the main path, else analysis
              const main = ["training", "models", "deployment", "monitoring", "analysis"];
              const n = main.map((k) => data.stages.find((s: any) => s.key === k)).find((s: any) => s && s.next);
              return n ? <p className="mt-3 flex items-center gap-1.5 text-[13px] text-ink-600"><ArrowRight className="h-4 w-4 text-brand-600" />
                <b>Next step:</b> {n.next}</p> : null;
            })()}
          </Card>
          <Card title={stage ? `What happened: ${data.stages.find((s: any) => s.key === stage)?.title}` : "What happened, in order"}
            action={stage ? <Button onClick={() => setStage(null)}>Show everything</Button> : undefined}>
            {!events.length ? <Empty>Nothing yet.</Empty> : (
              <ol className="relative space-y-3 border-l border-line pl-5">
                {events.map((e: any, n: number) => {
                  const Icon = STAGE_ICON[e.stage] || Database;
                  const to = linkTo(e.link);
                  return (
                    <li key={n} className="relative">
                      <span className="absolute -left-[29px] top-0.5 grid h-[18px] w-[18px] place-items-center rounded-full border border-line bg-white">
                        <Icon className="h-3 w-3 text-ink-500" /></span>
                      <div className="flex flex-wrap items-start gap-x-2 gap-y-0.5">
                        <StatusIcon status={e.status} className="mt-0.5" />
                        <span className="text-[13.5px] font-medium text-ink-900">{e.title}</span>
                        {e.status !== "done" && <Badge tone={e.status === "failed" ? "red" : e.status === "running" ? "blue" : e.status === "inactive" ? "gray" : "amber"}>{STATUS_LABEL[e.status] || e.status}</Badge>}
                        <span className="ml-auto text-[12px] text-ink-500">{dateTime(e.at)}{e.by ? ` · ${e.by}` : ""}</span>
                      </div>
                      {e.detail && <p className={cx("ml-6 text-[12.5px]", e.status === "failed" ? "text-red-700" : "text-ink-600")}>{e.detail}</p>}
                      {(to || e.link?.page === "dataset") && (
                        <button className="ml-6 text-[12.5px] font-medium text-brand-700 hover:underline"
                          onClick={() => (e.link.page === "dataset" ? onPick(e.link.id) : nav(to!))}>Open</button>
                      )}
                    </li>
                  );
                })}
              </ol>
            )}
          </Card>
        </>
      )}
      <Toast message={toast} onClose={() => setToast(null)} />
    </div>
  );
}
