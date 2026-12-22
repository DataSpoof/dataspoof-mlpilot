import { useState, type ReactNode } from "react";
import { Link, useNavigate } from "react-router-dom";
import { useQueryClient } from "@tanstack/react-query";
import { ArrowRight, Check, Database, Layers, Sparkles, Wand2 } from "lucide-react";
import { Button, cx } from "../../components/ui";
import { Modal } from "../../components/controls";
import { api } from "../../lib/api";
import { useWorkspace } from "../../lib/workspace";
import { biPath, type DashCard } from "../../lib/bi";

export type Stage = "raw" | "cleaned" | "transformed";
export type Facts = { id: string; name: string; version: number; rows: number; columns: number; quality?: number | null; grade?: string | null;
  missing_pct?: number | null; duplicates?: number | null };
export type DataStage = { kind: Stage; data: Facts; before?: Facts; after?: Facts; steps?: string[]; removed_columns?: string[]; added_columns?: string[];
  counterpart?: { id: string; name: string; stage: Stage } };

const STAGE: Record<Stage, { label: string; cls: string; dark: string; icon: typeof Database }> = {
  raw: { label: "Raw data", cls: "bg-amber-50 text-amber-800 ring-amber-200", dark: "bg-amber-400/15 text-amber-100 ring-amber-300/30", icon: Database },
  cleaned: { label: "Cleaned data", cls: "bg-emerald-50 text-emerald-700 ring-emerald-200", dark: "bg-emerald-400/15 text-emerald-100 ring-emerald-300/30", icon: Sparkles },
  transformed: { label: "Transformed data", cls: "bg-sky-50 text-sky-700 ring-sky-200", dark: "bg-sky-400/15 text-sky-100 ring-sky-300/30", icon: Layers },
};

export function StagePill({ stage, dark, className }: { stage?: Stage | null; dark?: boolean; className?: string }) {
  if (!stage) return null;
  const s = STAGE[stage];
  const Icon = s.icon;
  return (
    <span className={cx("inline-flex items-center gap-1 whitespace-nowrap rounded-full px-2 py-0.5 text-[11.5px] font-semibold ring-1 ring-inset", dark ? s.dark : s.cls, className)}>
      <Icon className="h-3 w-3" />{s.label}
    </span>
  );
}

const STEP_LABEL: Record<string, string> = {
  replace_disguised_missing: "Placeholder values (\"N/A\", \"-\", \"?\") marked as missing",
  normalize_whitespace: "Stray spaces trimmed", normalize_unicode: "Text characters normalised",
  convert_numeric_text: "Numbers stored as text repaired", parse_dates: "Dates parsed",
  drop_duplicates: "Duplicate rows removed", drop_columns: "Mostly-empty columns dropped",
  impute: "Missing values filled (median / most common)", fix_category_typos: "Misspelt categories corrected (\"Ba\" → \"Bad\")",
  group_rare_categories: "Rare categories grouped as \"Other\"",
  clip_outliers: "Extreme outliers capped", drop_collinear: "Near-duplicate columns dropped",
};
export const stepLabel = (s: string) => STEP_LABEL[s] || s.replace(/_/g, " ");

const num = (n?: number | null) => (n == null ? "–" : n.toLocaleString());
const pct = (n?: number | null) => (n == null ? "–" : `${n.toFixed(n < 10 ? 1 : 0)}%`);
const score = (n?: number | null) => (n == null ? "–" : `${Math.round(n)}`);

/** One before → after figure. `better` says which direction is an improvement. */
function Delta({ label, before, after, fmt, better }: { label: string; before?: number | null; after?: number | null; fmt: (n?: number | null) => string; better: "up" | "down" | "none" }) {
  const changed = before != null && after != null && fmt(before) !== fmt(after);
  const good = !changed || better === "none" ? null : better === "up" ? after! > before! : after! < before!;
  return (
    <div className="kpi min-w-0 rounded-xl border border-line bg-white px-3.5 py-3">
      <div className="truncate text-[12px] font-medium text-ink-500">{label}</div>
      <div className="mt-1 flex items-baseline gap-2">
        <span className="tabular whitespace-nowrap text-[21px] font-bold tracking-[-0.02em] text-ink-900">{fmt(after)}</span>
        {changed && <span className={cx("tabular truncate text-[12px] font-semibold", good === null ? "text-ink-500" : good ? "text-emerald-600" : "text-amber-600")}>from {fmt(before)}</span>}
      </div>
      {!changed && before != null && <div className="mt-0.5 text-[11.5px] text-ink-400">unchanged</div>}
    </div>
  );
}

/** What the dashboard shows: the raw data (with a way to the cleaned one), or the cleaned data and what cleaning changed. */
export function DataStagePanel({ stage, datasetId, canBuild }: { stage: DataStage; datasetId: string; canBuild: boolean }) {
  const [open, setOpen] = useState(false);
  const d = stage.data;
  const other = stage.counterpart;
  const link = other && (
    <Link to={`/autobi/dashboards/${other.id}`} className="press inline-flex h-9 items-center gap-1.5 whitespace-nowrap rounded-xl border border-line bg-white px-3 text-[13px] font-semibold text-brand-700 shadow-sm hover:border-brand-300 hover:bg-brand-50">
      Open the {other.stage === "raw" ? "raw-data" : "cleaned-data"} dashboard<ArrowRight className="h-4 w-4" />
    </Link>
  );
  if (stage.kind === "raw") {
    return (
      <section aria-label="About this data" className="mb-5 rounded-2xl border border-line bg-white p-4 shadow-card">
        <PanelHead title="About this data" stage="raw" text={stage.after
            ? `${d.name} v${d.version}, exactly as uploaded. Gaps and duplicates show up in the figures; the cleaned version is v${stage.after.version}.`
            : `${d.name} v${d.version}, as uploaded. MLPilot hasn't cleaned it yet, so any gaps and duplicates are in the figures.`}
          action={link || (canBuild ? <Button variant="primary" icon={Wand2} onClick={() => setOpen(true)}>Clean it and build the cleaned dashboard</Button> : null)} />
        <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 xl:grid-cols-5">
          <Delta label="Rows" after={d.rows} fmt={num} better="none" />
          <Delta label="Columns" after={d.columns} fmt={num} better="none" />
          <Delta label="Missing cells" after={d.missing_pct} fmt={pct} better="down" />
          <Delta label="Duplicate rows" after={d.duplicates} fmt={num} better="down" />
          <Delta label={`Quality score${d.grade ? ` (grade ${d.grade})` : ""}`} after={d.quality} fmt={score} better="up" />
        </div>
        <RawAndCleanedModal open={open} onClose={() => setOpen(false)} datasetId={datasetId} goTo="cleaned" />
      </section>
    );
  }
  const b = stage.before;
  return (
    <section aria-label="What cleaning changed" className="mb-5 rounded-2xl border border-line bg-white p-4 shadow-card">
      <PanelHead title={stage.kind === "cleaned" ? "What cleaning changed" : "What the transformation changed"} stage={stage.kind}
        text={b ? `${d.name} v${d.version}, made from the raw v${b.version}. Figures compare the two versions.` : `${d.name} v${d.version}.`} action={link} />
      <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 xl:grid-cols-5">
        <Delta label="Rows" before={b?.rows} after={d.rows} fmt={num} better="none" />
        <Delta label="Columns" before={b?.columns} after={d.columns} fmt={num} better="none" />
        <Delta label="Missing cells" before={b?.missing_pct} after={d.missing_pct} fmt={pct} better="down" />
        <Delta label="Duplicate rows" before={b?.duplicates} after={d.duplicates} fmt={num} better="down" />
        <Delta label={`Quality score${d.grade ? ` (grade ${d.grade})` : ""}`} before={b?.quality} after={d.quality} fmt={score} better="up" />
      </div>
      {!!stage.steps?.length && (
        <div className="mt-3 flex flex-wrap gap-1.5">
          {stage.steps.map((s) => <span key={s} className="inline-flex items-center gap-1 rounded-full bg-slate-50 px-2.5 py-1 text-[12px] font-medium text-ink-700 ring-1 ring-inset ring-line"><Check className="h-3 w-3 text-emerald-600" />{stepLabel(s)}</span>)}
        </div>
      )}
      {!!stage.removed_columns?.length && <p className="mt-2 text-[12.5px] text-ink-500">Columns dropped: <span className="font-medium text-ink-700">{stage.removed_columns.join(", ")}</span></p>}
    </section>
  );
}

function PanelHead({ title, stage, text, action }: { title: string; stage: Stage; text: string; action?: ReactNode }) {
  return (
    <div className="mb-3 flex flex-wrap items-start justify-between gap-3">
      <div className="min-w-0">
        <div className="flex flex-wrap items-center gap-2"><h2 className="text-[15.5px] font-bold text-ink-900">{title}</h2><StagePill stage={stage} /></div>
        <p className="mt-0.5 text-[13px] text-ink-500">{text}</p>
      </div>
      {action}
    </div>
  );
}

type Result = { raw: DashCard; cleaned: DashCard; created: string[]; before: Facts; after: Facts; report: { step: string; rows_in?: number; rows_out?: number; nulls_in?: number; nulls_out?: number }[] | null };

/** Clean a dataset and build two dashboards from it: one on the raw data, one on the cleaned data. */
export function RawAndCleanedModal({ open, onClose, datasetId, datasetLabel, goTo }: { open: boolean; onClose: () => void; datasetId: string; datasetLabel?: string; goTo?: "raw" | "cleaned" }) {
  const { workspace } = useWorkspace();
  const qc = useQueryClient();
  const nav = useNavigate();
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [res, setRes] = useState<Result | null>(null);
  const close = () => { setRes(null); setErr(null); onClose(); };
  const go = async () => {
    setBusy(true); setErr(null);
    try {
      const r = await api<Result>("POST", biPath(workspace, "/dashboards/raw-and-cleaned"), { dataset_id: datasetId });
      await qc.invalidateQueries({ queryKey: ["hub"] });
      if (goTo) { close(); nav(`/autobi/dashboards/${r[goTo].id}`); } else setRes(r);
    } catch (e: any) { setErr(e.message); }
    setBusy(false);
  };
  return (
    <Modal title="Raw and cleaned dashboards" open={open} onClose={close} width={620}
      footer={res ? <Button onClick={close}>Close</Button> : <><Button onClick={close}>Cancel</Button><Button variant="primary" icon={Wand2} loading={busy} disabled={!datasetId} onClick={go}>{busy ? "Cleaning and building…" : "Clean and build both"}</Button></>}>
      {!res ? (
        <div className="space-y-3 text-[13.5px]">
          <p className="text-ink-700">MLPilot cleans {datasetLabel ? <b>{datasetLabel}</b> : "the dataset"} with its standard pipeline, saves the result as a new version, and builds two dashboards side by side:</p>
          <div className="grid gap-2.5 sm:grid-cols-2">
            <div className="rounded-xl border border-line bg-amber-50/40 p-3"><StagePill stage="raw" /><p className="mt-1.5 text-[12.5px] text-ink-700">The data exactly as uploaded, gaps and duplicates included.</p></div>
            <div className="rounded-xl border border-line bg-emerald-50/40 p-3"><StagePill stage="cleaned" /><p className="mt-1.5 text-[12.5px] text-ink-700">After cleaning, with a panel showing what changed.</p></div>
          </div>
          <div>
            <div className="mb-1 text-[12px] font-semibold uppercase tracking-wide text-ink-500">Cleaning steps</div>
            <ul className="grid gap-x-4 gap-y-1 text-[12.5px] text-ink-700 sm:grid-cols-2">
              {["replace_disguised_missing", "convert_numeric_text", "parse_dates", "drop_duplicates", "drop_columns", "impute", "group_rare_categories", "clip_outliers"].map((s) =>
                <li key={s} className="flex items-start gap-1.5"><Check className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-600" />{stepLabel(s)}</li>)}
            </ul>
          </div>
          <p className="text-[12.5px] text-ink-500">The raw version stays as it is. If it was already cleaned, the saved cleaned version and its dashboards are reused.</p>
          {err && <div role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-[13px] text-red-700">{err}</div>}
        </div>
      ) : (
        <div className="space-y-3 text-[13.5px]">
          <p className="text-ink-700">{res.created.length ? "Both dashboards are ready." : "These dashboards already existed, so nothing new was made."}</p>
          <div className="grid gap-2.5 sm:grid-cols-2">
            {(["raw", "cleaned"] as const).map((k) => {
              const c = res[k], f = k === "raw" ? res.before : res.after;
              return (
                <Link key={k} to={`/autobi/dashboards/${c.id}`} onClick={close} className="lift group block rounded-xl border border-line bg-white p-3 hover:border-brand-300">
                  <StagePill stage={k} />
                  <div className="mt-1.5 truncate font-semibold text-ink-900 group-hover:text-brand-700">{c.name}</div>
                  <div className="mt-0.5 text-[12px] text-ink-500">{f.rows.toLocaleString()} rows · {f.columns} columns · {pct(f.missing_pct)} missing</div>
                  <div className="mt-2 inline-flex items-center gap-1 text-[12.5px] font-semibold text-brand-600">Open<ArrowRight className="h-3.5 w-3.5" /></div>
                </Link>
              );
            })}
          </div>
        </div>
      )}
    </Modal>
  );
}
