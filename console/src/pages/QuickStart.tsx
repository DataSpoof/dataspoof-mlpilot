// Quick Start: upload a file, say what to predict, and get the three things a business asks for in one go:
// a cleaned dataset, a management dashboard (raw and cleaned), and a prediction model. It only joins up existing
// Hub APIs: dataset upload, AutoBI raw-and-cleaned dashboards, and AutoPilot plan + run.
import { useEffect, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  ArrowRight, BrainCircuit, CheckCircle2, CircleDashed, Database, FileUp, LayoutDashboard, Loader2, Rocket, Sparkles, Wand2, XCircle,
} from "lucide-react";
import { api, auth, useHub, wsPath } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { useT } from "../lib/i18n";
import { metric, num } from "../lib/format";
import { Button, Card, cx } from "../components/ui";
import { inputCls } from "../components/controls";

type Phase = "idle" | "working" | "done";
type StepState = "todo" | "running" | "done" | "failed" | "skipped" | "waiting";

const LIKELY_TARGET = /(churn|target|label|default|fraud|status|outcome|result|price|sales|revenue|amount|score|class|y$)/i;

export default function QuickStart() {
  const { workspace } = useWorkspace();
  const t = useT();
  const tr = t;                                           // the hero cards' map shadows t
  const [params] = useSearchParams();
  const wantTarget = params.get("target") || "";          // from a Solution: the column to predict
  const datasets = useHub<any[]>("/api/workspaces/{ws}/datasets");
  const fileRef = useRef<HTMLInputElement>(null);
  const [drag, setDrag] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [dsId, setDsId] = useState(params.get("dataset") || "");
  const detail = useHub<any>(dsId ? `/api/datasets/${dsId}` : null);
  const [target, setTarget] = useState<string>("");
  const [phase, setPhase] = useState<Phase>("idle");
  const [err, setErr] = useState<string | null>(null);
  const [steps, setSteps] = useState<Record<string, StepState>>({ clean: "todo", dash: "todo", model: "todo" });
  const [pair, setPair] = useState<any>(null);
  const [runId, setRunId] = useState<string | null>(null);
  const run = useHub<any>(runId ? `/api/autopilot/runs/${runId}` : null, undefined, {
    refetchInterval: (q: any) => (["succeeded", "failed", "cancelled", "waiting_approval"].includes(q?.state?.data?.status) ? false : 4000),
  } as any);

  // suggest what to predict: the domain's first use case, else a column that looks like an outcome
  const d = detail.data;
  const columns: string[] = Object.keys(d?.schema || {});
  useEffect(() => {
    if (!d) return;
    const uc = (d.domain?.use_cases || []).find((u: any) => u.target_column && columns.includes(u.target_column));
    const asked = wantTarget && columns.find((c) => c.toLowerCase() === wantTarget.toLowerCase());
    const guess = asked || uc?.target_column || [...columns].reverse().find((c) => LIKELY_TARGET.test(c)) || "";
    setTarget(guess);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [d?.id]);

  // the model step follows the AutoPilot run
  useEffect(() => {
    const s = run.data?.status;
    if (!s) return;
    setSteps((x) => ({ ...x, model: s === "succeeded" ? "done" : s === "failed" || s === "cancelled" ? "failed" : s === "waiting_approval" ? "waiting" : "running" }));
  }, [run.data?.status]);

  const upload = async (file: File) => {
    setErr(null); setUploading(true);
    try {
      const fd = new FormData(); fd.append("file", file);
      const r = await fetch(wsPath(workspace, "/datasets"), { method: "POST", headers: auth.headers(), body: fd });
      const j = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(typeof j.detail === "string" ? j.detail : "Upload failed");
      setDsId(j.id); datasets.refetch();
    } catch (e: any) { setErr(e.message); }
    setUploading(false);
  };

  const build = async () => {
    setErr(null); setPhase("working"); setPair(null); setRunId(null);
    setSteps({ clean: "running", dash: "running", model: target ? "todo" : "skipped" });
    try {
      const p = await api("POST", wsPath(workspace, "/autobi/dashboards/raw-and-cleaned"), { dataset_id: dsId });
      setPair(p); setSteps((x) => ({ ...x, clean: "done", dash: "done" }));
    } catch (e: any) {
      setSteps((x) => ({ ...x, clean: "failed", dash: "failed" })); setErr(`Cleaning and dashboards: ${e.message}`);
    }
    if (target) {
      setSteps((x) => ({ ...x, model: "running" }));
      try {
        const plan = await api("POST", wsPath(workspace, "/autopilot/plan"), { text: `predict ${target}`, dataset_id: dsId });
        const r = await api("POST", wsPath(workspace, "/autopilot/runs"), { goal: plan.goal, dataset_id: dsId });
        setRunId(r.id);
      } catch (e: any) {
        setSteps((x) => ({ ...x, model: "failed" })); setErr((m) => (m ? m + " · " : "") + `Prediction model: ${e.message}`);
      }
    }
    setPhase("done");
  };

  const latest = datasets.data || [];
  const r = run.data;
  const ready = !!dsId && !!d && phase !== "working";
  return (
    <div className="mx-auto max-w-6xl">
      <section className="relative mb-5 overflow-hidden rounded-3xl bg-hero-gradient px-6 py-7 text-white shadow-card sm:px-8">
        <div className="mb-2 inline-flex items-center gap-1.5 rounded-full bg-white/10 px-2.5 py-0.5 text-[12px] font-semibold ring-1 ring-inset ring-white/20"><Rocket className="h-3.5 w-3.5" />Quick Start</div>
        <h1 className="text-[28px] font-bold leading-tight tracking-[-0.025em] sm:text-[32px]">{t("From a raw file to answers, in one go")}</h1>
        <p className="mt-2 max-w-2xl text-[14.5px] leading-relaxed text-white/80">{t("Upload your data and MLPilot gives you a cleaned dataset, a management dashboard and a working prediction model, all on your own server.")}</p>
        <div className="mt-5 grid gap-3 sm:grid-cols-3">
          {[[Database, "Cleaned data", "Missing values, duplicates, typos and outliers fixed"], [LayoutDashboard, "Management dashboard", "KPIs and charts, before and after cleaning"], [BrainCircuit, "Prediction model", "Trained, tested and saved in the registry"]].map(([I, t, s]: any) => (
            <div key={t} className="flex items-start gap-3 rounded-2xl bg-white/10 px-4 py-3 ring-1 ring-inset ring-white/15">
              <I className="mt-0.5 h-5 w-5 shrink-0 text-white/90" /><div><div className="text-[14px] font-semibold">{tr(t)}</div><div className="text-[12.5px] text-white/70">{tr(s)}</div></div></div>))}
        </div>
      </section>

      <div className="grid gap-4 lg:grid-cols-2">
        {/* 1. data */}
        <Card title={<Num n={1} text={t("Your data")} />}>
          <div onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
            onDrop={(e) => { e.preventDefault(); setDrag(false); const f = e.dataTransfer.files?.[0]; if (f) upload(f); }}
            className={cx("grid place-items-center rounded-2xl border-2 border-dashed px-4 py-7 text-center transition-colors", drag ? "border-brand-400 bg-brand-50" : "border-line bg-slate-50/60")}>
            {uploading ? <Loader2 className="h-7 w-7 animate-spin text-brand-600" /> : <FileUp className="h-7 w-7 text-brand-600" />}
            <p className="mt-2 text-[14px] font-semibold text-ink-900">{uploading ? t("Uploading…") : t("Drop a CSV, Excel or Parquet file here")}</p>
            <p className="text-[12.5px] text-ink-500">{t("or")}</p>
            <Button className="mt-1.5" icon={FileUp} onClick={() => fileRef.current?.click()} disabled={uploading}>{t("Choose a file")}</Button>
            <input ref={fileRef} type="file" accept=".csv,.tsv,.xlsx,.xls,.parquet,.json" className="hidden" onChange={(e) => { const f = e.target.files?.[0]; if (f) upload(f); e.target.value = ""; }} />
          </div>
          <div className="mt-3 flex items-center gap-2 text-[13px] text-ink-500"><span className="h-px flex-1 bg-line" />{t("or use data you already uploaded")}<span className="h-px flex-1 bg-line" /></div>
          <select aria-label="Dataset" className={cx(inputCls, "mt-2")} value={dsId} onChange={(e) => setDsId(e.target.value)}>
            <option value="">{t("Pick a dataset…")}</option>
            {latest.map((x) => <option key={x.id} value={x.id}>{x.name} v{x.version} · {num(x.rows)} rows</option>)}
          </select>
          {d && <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 rounded-xl bg-slate-50 px-3.5 py-2.5 text-[13px] text-ink-700">
            <span><b className="text-ink-900">{d.name}</b> v{d.version}</span><span>{num(d.rows)} rows</span><span>{d.columns} columns</span>
            {d.quality_score != null && <span>Quality {Math.round(d.quality_score)}/100</span>}{d.domain?.title && <span>Looks like: {d.domain.title}</span>}</div>}
        </Card>

        {/* 2. what to predict */}
        <Card title={<Num n={2} text={t("What should the model predict?")} />}>
          <p className="mb-2 text-[13px] text-ink-500">Pick the column you want to forecast or classify, such as sales, churn, default or price. MLPilot picks the model type and checks it on data it hasn't seen.</p>
          <select aria-label="Column to predict" className={inputCls} value={target} onChange={(e) => setTarget(e.target.value)} disabled={!d}>
            <option value="">{t("Don't build a model (data and dashboard only)")}</option>
            {columns.map((c) => <option key={c} value={c}>{c}</option>)}
          </select>
          {target && d && <p className="mt-2 text-[12.5px] text-ink-500">Suggested from your data; change it if another column matters more.</p>}
          <Button variant="primary" className="mt-5 w-full justify-center !py-3 text-[15px]" icon={Wand2} disabled={!ready} loading={phase === "working"} onClick={build}>
            {target ? t("Clean, build the dashboard and train the model") : t("Clean and build the dashboard")}</Button>
          {!dsId && <p className="mt-2 text-center text-[12.5px] text-ink-500">{t("Upload or pick a dataset first.")}</p>}
          {err && <p role="alert" className="mt-3 rounded-lg bg-red-50 px-3 py-2 text-[13px] text-red-700">{err}</p>}
        </Card>
      </div>

      {/* 3. results */}
      {phase !== "idle" && (
        <section className="mt-5">
          <h2 className="mb-3 flex items-center gap-2 text-[17px] font-bold text-ink-900"><Sparkles className="h-5 w-5 text-brand-600" />Your results</h2>
          <div className="grid gap-4 lg:grid-cols-3">
            <Result icon={Database} title="Cleaned dataset" state={steps.clean}>
              {pair && <>
                <Facts rows={[["Rows", pair.before?.rows, pair.after?.rows], ["Missing cells", pct(pair.before?.missing_pct), pct(pair.after?.missing_pct)],
                  ["Duplicate rows", pair.before?.duplicates, pair.after?.duplicates], ["Quality score", score(pair.before?.quality), score(pair.after?.quality)]]} />
                <Link to="/datasets" className="mt-3 inline-flex items-center gap-1 text-[13px] font-semibold text-brand-600 hover:underline">{pair.after?.name} v{pair.after?.version} in Datasets<ArrowRight className="h-3.5 w-3.5" /></Link>
              </>}
            </Result>
            <Result icon={LayoutDashboard} title="Management dashboard" state={steps.dash}>
              {pair && <div className="space-y-2">
                <Link to={`/autobi/dashboards/${pair.cleaned?.id}`} className="press flex items-center justify-between rounded-xl bg-brand-50 px-3.5 py-2.5 text-[13.5px] font-semibold text-brand-700 ring-1 ring-inset ring-brand-200 hover:bg-brand-100">{pair.cleaned?.name}<ArrowRight className="h-4 w-4" /></Link>
                <Link to={`/autobi/dashboards/${pair.raw?.id}`} className="press flex items-center justify-between rounded-xl px-3.5 py-2.5 text-[13.5px] font-medium text-ink-700 ring-1 ring-inset ring-line hover:bg-slate-50">{pair.raw?.name}<ArrowRight className="h-4 w-4" /></Link>
                <p className="text-[12.5px] text-ink-500">KPIs, charts and filters, built from your columns. Export to PDF from the dashboard.</p>
              </div>}
            </Result>
            <Result icon={BrainCircuit} title="Prediction model" state={steps.model}>
              {steps.model === "skipped" && <p className="text-[13px] text-ink-500">Skipped: pick a column to predict and run again.</p>}
              {r && <div className="space-y-2 text-[13px]">
                <div className="text-ink-700">Predicts <b className="text-ink-900">{r.goal?.target}</b>{r.goal?.task ? ` (${r.goal.task})` : ""}</div>
                {headline(r.metrics).length > 0 && <div className="grid grid-cols-2 gap-2">{headline(r.metrics).map(([k, label, v, hint]) => (
                  <div key={k} className="rounded-lg bg-slate-50 px-2.5 py-1.5" title={hint}><div className="text-[11.5px] font-semibold text-ink-500">{label}</div><div className="text-[17px] font-bold text-ink-900">{v}</div></div>))}</div>}
                {(r.steps || []).length > 0 && steps.model === "running" && <div className="text-ink-500">Step {(r.steps || []).filter((s: any) => s.status === "succeeded").length + 1} of {(r.steps || []).length}: {(r.steps || []).find((s: any) => s.status === "running")?.id || "starting"}</div>}
                {typeof r.metrics?.recall === "number" && r.metrics.recall < 0.3 && steps.model === "done" && (
                  <p className="rounded-lg bg-amber-50 px-3 py-2 text-amber-800">It rarely flags the real cases ({Math.round(r.metrics.recall * 100)}% caught), so the high "correct" figure mostly comes from the common answer. Add more history or columns that explain {r.goal?.target}, or train again from AutoML with a goal such as "catch most churners".</p>)}
                {steps.model === "waiting" && <p className="rounded-lg bg-amber-50 px-3 py-2 text-amber-800">Trained: an approver needs to sign it off before it's promoted.</p>}
                {r.error && <p className="rounded-lg bg-red-50 px-3 py-2 text-red-700">{String(r.error).split("\n").slice(-1)[0]}</p>}
                <Link to={steps.model === "done" ? "/models" : "/automl"} className="inline-flex items-center gap-1 font-semibold text-brand-600 hover:underline">{steps.model === "done" ? "Open in the Model Registry" : "Follow it in AutoML"}<ArrowRight className="h-3.5 w-3.5" /></Link>
              </div>}
            </Result>
          </div>
        </section>
      )}
    </div>
  );
}

// the numbers a manager reads, in words; the full list stays in the Model Registry
const HEADLINE: [string, string, (v: number) => string, string][] = [
  ["accuracy", "Correct predictions", (v) => `${(v * 100).toFixed(0)}%`, "Share of test rows the model got right"],
  ["roc_auc", "Ranking quality (AUC)", (v) => metric(v), "0.5 is a coin toss, 1.0 is perfect"],
  ["recall", "Cases caught", (v) => `${(v * 100).toFixed(0)}%`, "Of the real positive cases (e.g. churners), how many it flags"],
  ["precision", "Flags that are right", (v) => `${(v * 100).toFixed(0)}%`, "Of the rows it flags, how many are real cases"],
  ["r2", "Variation explained (R²)", (v) => metric(v), "1.0 explains everything, 0 explains nothing"],
  ["mape", "Typical error", (v) => `${(v * 100).toFixed(1)}%`, "Average error as a share of the true value"],
  ["mae", "Average error", (v) => metric(v), "Average distance from the true value, in the column's units"],
  ["rmse", "Typical error (RMSE)", (v) => metric(v), "Like the average error, but large misses count more"],
];
function headline(m?: Record<string, number> | null): [string, string, string, string][] {
  if (!m) return [];
  return HEADLINE.filter(([k]) => typeof m[k] === "number").slice(0, 4).map(([k, label, f, hint]) => [k, label, f(m[k]), hint]);
}

const pct = (v?: number | null) => (v == null ? null : `${v.toFixed(v < 10 ? 1 : 0)}%`);
const score = (v?: number | null) => (v == null ? null : Math.round(v));

function Num({ n, text }: { n: number; text: string }) {
  return <span className="inline-flex items-center gap-2.5"><span className="grid h-6 w-6 place-items-center rounded-full bg-brand-600 text-[12px] font-bold text-white">{n}</span>{text}</span>;
}

function Result({ icon: Icon, title, state, children }: { icon: typeof Database; title: string; state: StepState; children?: React.ReactNode }) {
  const S = {
    todo: [CircleDashed, "Waiting", "text-ink-400"], running: [Loader2, "Working…", "text-brand-600"], done: [CheckCircle2, "Ready", "text-emerald-600"],
    failed: [XCircle, "Failed", "text-red-600"], skipped: [CircleDashed, "Skipped", "text-ink-400"], waiting: [CheckCircle2, "Needs approval", "text-amber-600"],
  }[state] as [typeof Database, string, string];
  const [SI, label, tone] = S;
  return (
    <Card>
      <div className="mb-3 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2.5"><span className="grid h-9 w-9 place-items-center rounded-xl bg-brand-50 text-brand-600"><Icon className="h-[18px] w-[18px]" /></span><h3 className="text-[15px] font-bold text-ink-900">{title}</h3></div>
        <span className={cx("inline-flex items-center gap-1 text-[12.5px] font-semibold", tone)}><SI className={cx("h-4 w-4", state === "running" && "animate-spin")} />{label}</span>
      </div>
      {children}
    </Card>
  );
}

function Facts({ rows }: { rows: [string, any, any][] }) {
  return (
    <table className="w-full text-[13px]">
      <thead><tr className="text-left text-[11.5px] uppercase tracking-wide text-ink-500"><th className="pb-1 font-semibold" /><th className="pb-1 font-semibold">Before</th><th className="pb-1 font-semibold">After</th></tr></thead>
      <tbody>{rows.map(([k, a, b]) => (
        <tr key={k} className="border-t border-line"><td className="py-1.5 text-ink-700">{k}</td><td className="py-1.5 tabular-nums text-ink-500">{typeof a === "number" ? num(a) : a ?? "–"}</td>
          <td className={cx("py-1.5 font-semibold tabular-nums", String(a) !== String(b) ? "text-emerald-700" : "text-ink-900")}>{typeof b === "number" ? num(b) : b ?? "–"}</td></tr>))}</tbody>
    </table>
  );
}
