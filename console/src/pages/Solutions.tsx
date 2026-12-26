// Ready-made solutions: the business problems mid-size companies bring most often, each with the columns it needs,
// how the model is judged and what to do with its predictions. "Try it" makes a synthetic sample in the workspace
// and opens Quick Start with the right column to predict; "Use my data" opens Quick Start with the target chosen.
import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { Banknote, Factory, HeartPulse, Play, ShoppingBag, Sparkles, Upload } from "lucide-react";
import { api, useHub, wsPath } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { useT } from "../lib/i18n";
import { Badge, Button, Card, ErrorBox, Loading, PageHeader, Tabs, cx } from "../components/ui";

const ICON: Record<string, any> = { Finance: Banknote, Retail: ShoppingBag, Healthcare: HeartPulse, Manufacturing: Factory };
const TONE: Record<string, string> = { Finance: "from-sky-500 to-blue-700", Retail: "from-amber-400 to-orange-600",
  Healthcare: "from-emerald-400 to-teal-700", Manufacturing: "from-slate-500 to-slate-800" };

export default function Solutions() {
  const { workspace } = useWorkspace();
  const t = useT();
  const nav = useNavigate();
  const q = useHub<any[]>("/api/solutions");
  const [tab, setTab] = useState("All");
  const [busy, setBusy] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  if (q.isLoading) return <Loading />;
  if (q.error) return <ErrorBox error={q.error} />;
  const all = q.data || [];
  const industries = ["All", ...Array.from(new Set(all.map((s) => s.industry)))];
  const shown = tab === "All" ? all : all.filter((s) => s.industry === tab);
  const tryIt = async (s: any) => {
    setErr(null); setBusy(s.id);
    try {
      const r = await api("POST", wsPath(workspace, `/solutions/${s.id}/install`), { rows: 5000 });
      nav(`/start?dataset=${r.dataset_id}&target=${encodeURIComponent(r.target)}&solution=${s.id}`);
    } catch (e: any) { setErr(`${s.title}: ${e.message}`); }
    setBusy(null);
  };
  return (
    <>
      <PageHeader title={t("Solutions")} subtitle={t("Ready-made answers to the questions finance, retail, healthcare and manufacturing teams ask most. Try one on sample data, then bring your own file.")} />
      <Tabs tabs={industries.map((i) => ({ key: i, label: t(i), count: i === "All" ? all.length : all.filter((s) => s.industry === i).length }))} active={tab} onChange={setTab} />
      {err && <p role="alert" className="mb-3 rounded-lg bg-red-50 px-3 py-2 text-[13px] text-red-700">{err}</p>}
      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
        {shown.map((s) => {
          const I = ICON[s.industry] || Sparkles;
          return (
            <Card key={s.id} bodyClass="!p-0" className="overflow-hidden">
              <div className={cx("flex items-start gap-3 bg-gradient-to-br px-5 py-4 text-white", TONE[s.industry] || "from-brand-500 to-brand-700")}>
                <I className="mt-0.5 h-6 w-6 shrink-0" />
                <div><div className="text-[12px] font-semibold uppercase tracking-wide text-white/75">{t(s.industry)}</div>
                  <h3 className="text-[17px] font-bold leading-snug">{s.title}</h3></div>
              </div>
              <div className="space-y-3 px-5 py-4 text-[13px]">
                <p className="text-[14px] font-medium text-ink-900">“{s.question}”</p>
                <div className="flex flex-wrap gap-1.5"><Badge tone="blue">predicts {s.target}</Badge><Badge tone="gray">{s.task}</Badge></div>
                <div><div className="mb-1 font-semibold text-ink-700">{t("Columns it needs")}</div>
                  <ul className="space-y-0.5 text-ink-600">{Object.entries(s.columns).slice(0, 5).map(([c, m]: any) => <li key={c}><code className="text-[12px]">{c}</code> · {m}</li>)}</ul></div>
                <div><div className="mb-1 font-semibold text-ink-700">{t("What you do with it")}</div>
                  <ul className="list-disc space-y-0.5 pl-4 text-ink-600">{s.actions.map((a: string) => <li key={a}>{a}</li>)}</ul></div>
                <p className="text-[12px] text-ink-500">Judged by: {s.metric}. Track: {s.kpis.join(", ")}.</p>
                <div className="flex flex-wrap gap-2 pt-1">
                  <Button variant="primary" icon={Play} loading={busy === s.id} disabled={!!busy} onClick={() => tryIt(s)}>{t("Try it on sample data")}</Button>
                  <Button icon={Upload} onClick={() => nav(`/start?target=${encodeURIComponent(s.target)}&solution=${s.id}`)}>{t("Use my data")}</Button>
                </div>
              </div>
            </Card>);
        })}
      </div>
      <p className="mt-4 text-[12.5px] text-ink-500">Sample data is synthetic, made to look like Indian business data. It is for trying the flow, not for training a model you will use.</p>
    </>
  );
}
