// The public landing page of MLPilot (shown at / to visitors who aren't signed in).
// Every claim on it is a fact about this project: real integrations, counts from the code base, real releases.
import { useEffect, useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, ArrowUpRight, Check, Copy, Menu, X } from "lucide-react";
import "@fontsource/newsreader/400.css";
import "@fontsource/newsreader/500.css";
import "@fontsource/ibm-plex-mono/400.css";
import "@fontsource/ibm-plex-mono/500.css";
import { Logo } from "../components/Layout";
import { cx } from "../components/ui";

const DOCS = "https://dataspoof.github.io/dataspoof-mlpilot/";
const GITHUB = "https://github.com/DataSpoof/dataspoof-mlpilot";
const CHANGELOG = `${GITHUB}/blob/main/CHANGELOG.md`;
export const SUPPORT_EMAIL = "support@dataspoof.in";
const mailto = (subject: string) => `mailto:${SUPPORT_EMAIL}?subject=${encodeURIComponent(subject)}`;

const serif = "font-['Newsreader',Georgia,serif] font-normal tracking-[-0.02em]";
const mono = "font-['IBM_Plex_Mono',ui-monospace,monospace]";

function Eyebrow({ children, bracket = true, className }: { children: ReactNode; bracket?: boolean; className?: string }) {
  return (
    <div className={cx(mono, "text-[11.5px] uppercase tracking-[0.14em] text-brand-600", className)}>
      {bracket ? <>[ · {children} · ]</> : children}
    </div>
  );
}

function Pill({ children, href, to, tone = "dark", onClick }: { children: ReactNode; href?: string; to?: string; tone?: "dark" | "gray" | "accent" | "light"; onClick?: () => void }) {
  const cls = cx("inline-flex items-center gap-1.5 whitespace-nowrap rounded-full px-4 py-2 text-[14px] font-medium transition-colors",
    tone === "dark" && "bg-[#1c1b19] text-white hover:bg-black", tone === "gray" && "bg-[#ecebe7] text-[#1c1b19] hover:bg-[#e2e0da]",
    tone === "accent" && "bg-brand-600 text-white hover:bg-brand-700", tone === "light" && "bg-white text-[#1c1b19] hover:bg-[#f1f0ec]");
  if (to) return <Link to={to} className={cls}>{children}</Link>;
  if (href) return <a href={href} target="_blank" rel="noreferrer" className={cls}>{children}</a>;
  return <button onClick={onClick} className={cls}>{children}</button>;
}

function Corner() {
  return <ArrowUpRight className="absolute right-2 top-2 h-3.5 w-3.5 text-brand-600 opacity-0 transition-opacity group-hover:opacity-100" />;
}

// ── content (facts from this repository) ───────────────────────────────────
const STACK = ["Polars", "scikit-learn", "PyTorch", "XGBoost", "LightGBM", "Hugging Face", "MLflow", "Apache Airflow", "Kafka", "Ray", "Dask", "Kubernetes"];
const STATS = [["29", "modules, one pipeline core"], ["79", "registered cleaning steps"], ["6", "modality engines"], ["25", "industry domain packs"], ["860+", "automated tests"]];

const SECTIONS = [
  { eyebrow: "Prepare", title: "Clean, profile and validate data at any size.", cta: ["Read the data guide", `${DOCS}guide/cleaning/`],
    visual: "logo",
    items: [["Cleaning pipelines that fit once and replay anywhere.", "Learn the rules on training data, apply exactly those rules in production, and save the whole pipeline as reviewable JSON."],
      ["Quality scores, contracts and observability.", "A 0–100 quality score with its weakest columns, data contracts on every batch, and freshness, volume and schema SLAs."],
      ["From a laptop to terabytes.", "Stream partitioned Parquet, Delta and Iceberg through local, Dask, Ray or Spark executors with checkpointed, resumable jobs."]] },
  { eyebrow: "Build", title: "Models that ship with their evidence.", cta: ["Explore AutoML", `${DOCS}guide/automl/`],
    visual: "code",
    items: [["AutoML with honest uncertainty.", "Leakage checks, time-aware cross-validation, conformal intervals and ensembles, inside a time budget you set."],
      ["Explain, stress-test and certify.", "Built-in SHAP, error analysis, fairness across groups, robustness and privacy attacks, and an auto-written model card."],
      ["Every modality.", "Tabular, multilingual text, vision, audio, video and multimodal data, through one engine contract."]] },
  { eyebrow: "Operate", title: "Deploy, monitor and improve with confidence.", cta: ["Open the console", "/login"],
    visual: "ops",
    items: [["Releases you can undo.", "Canary, shadow, blue/green and A/B tests with a significance test, and one-click rollback to any earlier version."],
      ["Drift and incidents, explained.", "PSI drift per feature and segment, performance estimated before labels arrive, and incidents with evidence-based root cause."],
      ["Batch and real-time serving.", "A REST server, Docker images, SageMaker, Vertex AI and Azure ML routes, and checkpointed batch scoring of any dataset."]] },
];

const RELEASES = [["Release", "MLPilot 2.4.1: Colab fixes and a real-data tabular notebook", "November 30, 2026"],
  ["Release", "MLPilot 2.4.0: modality engines, domain intelligence and the Command Center", "November 28, 2026"],
  ["Release", "MLPilot 2.3.0: the autonomous execution engine and enterprise operations", "November 22, 2026"]];

const CODE = [["import", " mlpilot ", "as", " ac"], [""], ["df ", "=", " ac.read(", "\"churn.csv\"", ")"],
  ["print", "(ac.check_quality(df).grade)", "", "", "", "# data-quality score"],
  ["model ", "=", " ac.AutoML(", "\"churn\"", ", time_budget=60).fit(df)"],
  ["model.model_card(df, sensitive=[", "\"gender\"", "]).save(", "\"card.html\"", ")"],
  ["ac.serve(model)", "", "", "", "", "# REST API with /health, /predict"]];

// ── visuals ───────────────────────────────────────────────────────────────
function LogoOutline() {
  return (
    <svg viewBox="0 0 32 32" className="h-56 w-56" aria-hidden>
      <path d="M16 2 4 9v14l12 7 12-7V9z" fill="none" stroke="#2563eb" strokeWidth="0.35" />
      <path d="M16 8 9 12v8l7 4 7-4v-8z" fill="#dbe7ff" fillOpacity="0.55" stroke="#2563eb" strokeWidth="0.35" />
      <path d="M16 13l-3 2v3l3 2 3-2v-3z" fill="none" stroke="#2563eb" strokeWidth="0.35" />
    </svg>
  );
}

function CodeCard() {
  const color = (i: number, s: string) => (s.startsWith("\"") ? "text-[#b45309]" : s.startsWith("#") ? "text-[#8a877f]" : i === 0 && ["import", "print"].includes(s) ? "text-brand-600" : "text-[#1c1b19]");
  return (
    <div className="w-full max-w-[460px] rounded-xl border border-[#e6e3dc] bg-white shadow-[0_1px_2px_rgba(0,0,0,.04)]">
      <div className="flex items-center gap-1.5 border-b border-[#eeece6] px-4 py-2.5"><span className="h-2.5 w-2.5 rounded-full bg-[#e6e3dc]" /><span className="h-2.5 w-2.5 rounded-full bg-[#e6e3dc]" /><span className="h-2.5 w-2.5 rounded-full bg-[#e6e3dc]" />
        <span className={cx(mono, "ml-2 text-[11.5px] text-[#8a877f]")}>train.py</span></div>
      <pre className={cx(mono, "overflow-x-auto px-4 py-4 text-[12.5px] leading-[1.8]")}>
        {CODE.map((line, i) => <div key={i}>{line.map((s, j) => <span key={j} className={color(j, s)}>{s.startsWith("#") ? `   ${s}` : s}</span>)}{line.length === 1 && line[0] === "" && " "}</div>)}
      </pre>
    </div>
  );
}

function OpsCard() {
  const rows = [["customer-churn-v1", "v3", "Production", "100%"], ["churn-lgbm", "v1", "Canary", "10%"], ["claim-risk-scoring", "v1", "Production", "100%"]];
  return (
    <div className="w-full max-w-[460px] space-y-3">
      <div className="rounded-xl border border-[#e6e3dc] bg-white p-4">
        <div className="mb-3 flex items-center justify-between"><span className="text-[13.5px] font-semibold">Releases</span><span className={cx(mono, "text-[11px] text-[#8a877f]")}>A/B · CANARY · ROLLBACK</span></div>
        {rows.map((r) => (
          <div key={r[0]} className="flex items-center justify-between border-t border-[#f0eee9] py-2 text-[12.5px]">
            <span className="font-medium">{r[0]}</span><span className={cx(mono, "text-[#8a877f]")}>{r[1]}</span>
            <span className={cx(mono, "rounded-full px-2 py-0.5 text-[10.5px] uppercase", r[2] === "Canary" ? "bg-[#fff4e5] text-[#b45309]" : "bg-[#e9f6ee] text-[#1f7a46]")}>{r[2]}</span>
            <span className="w-10 text-right">{r[3]}</span>
          </div>
        ))}
      </div>
      <div className="rounded-xl border border-[#e6e3dc] bg-white p-4">
        <div className="mb-2 flex items-center justify-between text-[13.5px] font-semibold">Drift · transaction_amount<span className={cx(mono, "rounded-full bg-[#fdecec] px-2 py-0.5 text-[10.5px] text-[#b42318]")}>PSI 0.38 · HIGH</span></div>
        <svg viewBox="0 0 300 70" className="h-20 w-full" aria-hidden>
          <path d="M0,68 C40,66 60,10 90,12 C120,14 140,60 190,64 C230,67 270,68 300,68" fill="#2563eb" fillOpacity="0.12" stroke="#2563eb" strokeWidth="1.4" />
          <path d="M0,68 C50,67 75,28 110,26 C150,24 170,52 220,60 C255,65 280,67 300,68" fill="#8b5cf6" fillOpacity="0.12" stroke="#8b5cf6" strokeWidth="1.4" />
        </svg>
        <div className={cx(mono, "flex gap-4 text-[11px] text-[#8a877f]")}><span className="text-brand-600">■ training</span><span className="text-[#8b5cf6]">■ production</span></div>
      </div>
    </div>
  );
}

function ConsoleShot() {
  const kpis = [["Total Deployments", "24"], ["Requests (24h)", "2.84M"], ["Avg. Latency", "86 ms"], ["Open Incidents", "5"]];
  const bars = [38, 52, 47, 61, 58, 72, 69];
  return (
    <div className="overflow-hidden rounded-xl border border-[#e6e3dc] bg-white text-left shadow-[0_20px_60px_-30px_rgba(28,27,25,.25)]" aria-label="The MLPilot Console">
      <div className="flex items-center gap-3 bg-[#0b1634] px-4 py-2.5 text-white"><Logo /><span className="text-[15px] font-bold">MLPilot</span>
        <span className="ml-4 hidden rounded-md bg-white/10 px-3 py-1 text-[12px] text-slate-300 sm:block">Search datasets, projects, models…</span></div>
      <div className="flex">
        <div className="hidden w-[170px] shrink-0 space-y-1 bg-[#0b1634] px-3 py-3 text-[12.5px] text-slate-300 md:block">
          {["Home", "Datasets", "AutoML", "Models", "Deployments", "Monitoring", "Data Lake", "Compute", "Governance"].map((x) => (
            <div key={x} className={cx("rounded-md px-2.5 py-1.5", x === "Deployments" && "bg-brand-600 text-white")}>{x}</div>))}
        </div>
        <div className="min-w-0 flex-1 bg-[#f4f6fb] p-4">
          <div className="mb-3 text-[17px] font-bold text-[#0f172a]">Deployments</div>
          <div className="mb-3 grid grid-cols-2 gap-2.5 lg:grid-cols-4">
            {kpis.map(([l, v]) => <div key={l} className="rounded-lg border border-[#e6eaf2] bg-white px-3 py-2"><div className="text-[11px] text-[#64748b]">{l}</div><div className="text-[18px] font-bold text-[#0f172a]">{v}</div></div>)}
          </div>
          <div className="grid gap-2.5 lg:grid-cols-[1.6fr_1fr]">
            <div className="rounded-lg border border-[#e6eaf2] bg-white p-3"><div className="mb-2 text-[12px] font-semibold text-[#0f172a]">Live traffic</div>
              <svg viewBox="0 0 300 90" className="h-24 w-full" aria-hidden><path d="M0,70 C30,60 50,40 80,45 C110,50 130,25 160,22 C190,19 210,35 240,28 C265,22 285,15 300,12 L300,90 L0,90Z" fill="#2563eb" fillOpacity="0.14" />
                <path d="M0,70 C30,60 50,40 80,45 C110,50 130,25 160,22 C190,19 210,35 240,28 C265,22 285,15 300,12" fill="none" stroke="#2563eb" strokeWidth="1.6" /></svg></div>
            <div className="rounded-lg border border-[#e6eaf2] bg-white p-3"><div className="mb-2 text-[12px] font-semibold text-[#0f172a]">Batch jobs</div>
              <div className="flex h-24 items-end gap-1.5">{bars.map((b, i) => <div key={i} className="flex-1 rounded-t bg-brand-600" style={{ height: `${b}%` }} />)}</div></div>
          </div>
        </div>
      </div>
    </div>
  );
}

function Ticks() {
  return <div className="h-3 w-full" style={{ backgroundImage: "repeating-linear-gradient(90deg, rgba(255,255,255,.28) 0 1px, transparent 1px 8px)" }} />;
}

function Install() {
  const [copied, setCopied] = useState(false);
  const cmd = "pip install dataspoof-mlpilot";
  return (
    <button onClick={() => { navigator.clipboard?.writeText(cmd); setCopied(true); setTimeout(() => setCopied(false), 1500); }}
      className={cx(mono, "inline-flex items-center gap-2 rounded-full border border-[#e2e0da] bg-white px-4 py-2 text-[13px] text-[#1c1b19] hover:border-[#cfccc4]")}>
      <span className="text-[#8a877f]">$</span>{cmd}{copied ? <Check className="h-3.5 w-3.5 text-green-600" /> : <Copy className="h-3.5 w-3.5 text-[#8a877f]" />}
    </button>
  );
}

// ── pricing ───────────────────────────────────────────────────────────────
// No prices are shown: each quote follows a conversation about the client's project.
// The library and Hub stay MIT open source; paid plans buy support, setup and response-time commitments.
const PLANS: { name: string; price: string; unit: string; blurb: string; items: string[]; cta: string; featured?: boolean }[] = [
  { name: "Community", price: "Free", unit: "MIT open source", blurb: "The full library, Hub and Console on your own server.",
    items: ["Cleaning, AutoML, dashboards, deployment and monitoring", "Unlimited users and models", "Community help on GitHub issues"], cta: "" },
  { name: "Pilot", price: "On request", unit: "one time, 4–6 weeks", blurb: "We deliver one use case on your data, end to end.",
    items: ["Cleaned dataset, management dashboard and a live model", "Set up on your server by our team", "Pilot fee counts towards your first year if you continue"], cta: "Start a pilot" },
  { name: "Starter", price: "On request", unit: "yearly plan", blurb: "For a small analytics team getting its first models live.",
    items: ["Up to 5 users and 3 live models", "Installation and upgrade help", "Email support, next business day"], cta: "Talk to us" },
  { name: "Business", price: "On request", unit: "yearly plan", blurb: "For companies running models in daily operations.", featured: true,
    items: ["Up to 25 users and 15 live models", "Single sign-on, two-step sign-in and approvals set up for you", "Priority support, 4 business hours", "Quarterly model health review"], cta: "Talk to us" },
  { name: "Enterprise", price: "On request", unit: "yearly plan, tailored", blurb: "For banks, NBFCs and large groups with audit needs.",
    items: ["Unlimited users and models", "Dedicated engineer and named account manager", "Security and compliance pack (DPDP, audit, encryption)", "Response-time commitments in your contract"], cta: "Contact sales" },
];
const ADDONS = ["Implementation of new use cases by our engineers", "Training for your team",
  "Industry solution packs for finance, retail, healthcare and manufacturing", "Discounts for annual and multi-year plans"];

function Pricing() {
  return (
    <section id="pricing" className="border-b border-[#ece9e3]">
      <div className="px-6 pb-10 pt-16 text-center">
        <Eyebrow>Pricing</Eyebrow>
        <h2 className={cx(serif, "mx-auto mt-4 max-w-[760px] text-[36px] leading-[1.08] sm:text-[48px]")}>Free to run. Paid when you want us beside you.</h2>
        <p className="mx-auto mt-5 max-w-[640px] text-[16px] leading-relaxed text-[#5f5c55]">
          MLPilot is open source. Paid plans add our team: setup on your server, support with response times, and help getting models into daily use.
          Tell us about your project and we'll send a quote that fits it.</p>
      </div>
      <div className="grid gap-px border-t border-[#ece9e3] bg-[#ece9e3] sm:grid-cols-2 lg:grid-cols-5">
        {PLANS.map((p) => (
          <div key={p.name} className={cx("relative flex flex-col p-6", p.featured ? "bg-white" : "bg-[#fbfaf7]")}>
            {p.featured && <div className="absolute inset-x-0 top-0 h-1 bg-brand-600" />}
            <div className="flex items-center gap-2">
              <div className="text-[16px] font-semibold">{p.name}</div>
              {p.featured && <span className={cx(mono, "rounded bg-brand-50 px-1.5 py-0.5 text-[10px] uppercase tracking-wider text-brand-700")}>Most chosen</span>}
            </div>
            <div className={cx(serif, "mt-4 text-[28px] leading-[1.05]")}>{p.price}</div>
            <div className={cx(mono, "mt-2 text-[11px] uppercase tracking-wider text-[#8a877f]")}>{p.unit}</div>
            <p className="mt-4 text-[14px] leading-relaxed text-[#5f5c55]">{p.blurb}</p>
            <ul className="mt-5 flex-1 space-y-2.5">
              {p.items.map((i) => <li key={i} className="flex gap-2 text-[14px] leading-snug"><Check className="mt-0.5 h-4 w-4 flex-none text-brand-600" />{i}</li>)}
            </ul>
            <div className="mt-6">
              {p.cta
                ? <a href={mailto(`MLPilot ${p.name} plan`)} className={cx("inline-flex w-full items-center justify-center gap-1.5 rounded-full px-4 py-2 text-[14px] font-medium transition-colors",
                    p.featured ? "bg-brand-600 text-white hover:bg-brand-700" : "bg-[#1c1b19] text-white hover:bg-black")}>{p.cta} <ArrowRight className="h-4 w-4" /></a>
                : <a href={`${DOCS}installation/`} target="_blank" rel="noreferrer" className="inline-flex w-full items-center justify-center gap-1.5 rounded-full bg-[#ecebe7] px-4 py-2 text-[14px] font-medium text-[#1c1b19] transition-colors hover:bg-[#e2e0da]">Get started <ArrowRight className="h-4 w-4" /></a>}
            </div>
          </div>
        ))}
      </div>
      <div className="grid gap-8 border-t border-[#ece9e3] px-6 py-10 sm:px-10 lg:grid-cols-[1fr_auto] lg:items-center">
        <div>
          <div className="text-[15.5px] font-semibold">Add-ons</div>
          <ul className="mt-3 grid gap-x-10 gap-y-2 text-[14px] text-[#5f5c55] sm:grid-cols-2">{ADDONS.map((a) => <li key={a}>· {a}</li>)}</ul>
          <p className={cx(mono, "mt-5 text-[11px] uppercase tracking-wider text-[#8a877f]")}>Every quote is based on your project · Confirmed in writing</p>
        </div>
        <div className="rounded-2xl border border-[#ece9e3] bg-white p-6">
          <div className="text-[15px] font-semibold">Get a quote for your project</div>
          <p className="mt-1 text-[13px] leading-relaxed text-[#5f5c55]">Tell us about your data, the problem and your team. We'll reply with a plan and the cost.</p>
          <a href={mailto("MLPilot quote request")} className="mt-3 block text-[18px] font-medium text-brand-600 hover:underline">{SUPPORT_EMAIL}</a>
          <p className="mt-1 text-[13px] text-[#8a877f]">We reply within one business day.</p>
        </div>
      </div>
    </section>
  );
}

// ── page ──────────────────────────────────────────────────────────────────
export default function Landing() {
  const [menu, setMenu] = useState(false);
  useEffect(() => {
    const prev = document.body.style.background;
    document.body.style.background = "#fbfaf7";
    document.title = "MLPilot · The open data science platform";
    return () => { document.body.style.background = prev; document.title = "MLPilot"; };
  }, []);
  const nav = [["Platform", "#platform"], ["Engines", "#engines"], ["Security", "#security"], ["Pricing", "#pricing"], ["Changelog", "#changelog"]];
  return (
    <div className="min-h-screen bg-[#fbfaf7] text-[#1c1b19] antialiased">
      <a href={CHANGELOG} target="_blank" rel="noreferrer" className="block bg-[#1c1b19] px-4 py-2.5 text-center text-[13.5px] text-white">
        New: multilingual text, vision, audio and big-data engines, and the MLPilot Console <span className="ml-1 text-[#b7b4ac]">Read the changelog →</span>
      </a>
      <header className="sticky top-0 z-30 border-b border-[#ece9e3] bg-[#fbfaf7]/90 backdrop-blur">
        <div className="mx-auto flex h-16 max-w-[1240px] items-center px-4 sm:px-6">
          <Link to="/" className="flex items-center gap-2"><Logo /><span className={cx(serif, "text-[25px]")}>MLPilot</span></Link>
          <nav className="mx-auto hidden items-center gap-8 text-[14px] md:flex">{nav.map(([l, h]) => <a key={l} href={h} className="hover:text-brand-600">{l}</a>)}</nav>
          <div className="ml-auto hidden items-center gap-2 md:ml-0 md:flex">
            <Pill tone="gray" href={DOCS}>Docs</Pill><Pill tone="gray" href={GITHUB}>GitHub</Pill><Pill to="/login">Sign in</Pill>
          </div>
          <button className="ml-auto md:hidden" aria-label="Menu" onClick={() => setMenu(!menu)}>{menu ? <X /> : <Menu />}</button>
        </div>
        {menu && <div className="space-y-3 border-t border-[#ece9e3] px-4 py-4 md:hidden">{nav.map(([l, h]) => <a key={l} href={h} onClick={() => setMenu(false)} className="block text-[15px]">{l}</a>)}
          <div className="flex gap-2 pt-2"><Pill tone="gray" href={DOCS}>Docs</Pill><Pill tone="gray" href={GITHUB}>GitHub</Pill><Pill to="/login">Sign in</Pill></div></div>}
      </header>

      <main className="mx-auto max-w-[1240px] border-x border-[#ece9e3]">
        {/* hero */}
        <section className="relative overflow-hidden px-4 pb-20 pt-20 text-center sm:px-6 sm:pt-28">
          <div className="pointer-events-none absolute inset-0 opacity-60" style={{ backgroundImage: "radial-gradient(ellipse 60% 50% at 50% 0%, rgba(37,99,235,.07), transparent 70%)" }} />
          <Eyebrow bracket={false} className="relative">The open data science platform</Eyebrow>
          <h1 className={cx(serif, "relative mx-auto mt-5 max-w-[900px] text-[44px] leading-[1.03] sm:text-[72px]")}>Raw Data In, Production Models Out</h1>
          <p className="relative mx-auto mt-6 max-w-[600px] text-[17px] leading-relaxed text-[#5f5c55]">Clean, train, deploy and continuously monitor any model (tabular, text, vision or audio) on your own infrastructure.</p>
          <div className="relative mt-9 flex flex-wrap items-center justify-center gap-3">
            <span className="hidden text-brand-600 sm:inline">ı</span>
            <Pill tone="accent" to="/login">Open the console <ArrowRight className="h-4 w-4" /></Pill>
            <Install />
            <span className="hidden text-brand-600 sm:inline">ı</span>
          </div>
        </section>

        {/* stack grid */}
        <section className="border-t border-[#ece9e3]">
          <div className={cx(mono, "border-b border-[#ece9e3] px-6 py-3 text-center text-[11px] uppercase tracking-[0.14em] text-[#8a877f]")}>Works with the stack you already run</div>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6">
            {STACK.map((s) => (
              <a key={s} href={`${DOCS}guide/integrations/`} target="_blank" rel="noreferrer"
                className="group relative flex h-24 items-center justify-center border-b border-r border-[#ece9e3] text-[17px] font-semibold tracking-tight text-[#3d3b36] transition-colors hover:bg-white">
                <Corner />{s}</a>
            ))}
          </div>
        </section>

        {/* stats */}
        <section className="grid grid-cols-2 border-b border-[#ece9e3] sm:grid-cols-5">
          {STATS.map(([n, l]) => (
            <div key={l} className="border-r border-[#ece9e3] px-6 py-8 last:border-r-0">
              <div className={cx(serif, "text-[44px] leading-none")}>{n}</div><div className="mt-2 text-[13.5px] text-[#5f5c55]">{l}</div>
            </div>
          ))}
        </section>

        {/* console */}
        <section id="platform" className="border-b border-[#ece9e3] px-4 py-20 text-center sm:px-10">
          <Eyebrow>The MLPilot Console</Eyebrow>
          <h2 className={cx(serif, "mx-auto mt-4 max-w-[760px] text-[36px] leading-[1.08] sm:text-[48px]")}>One console for the whole model lifecycle</h2>
          <p className="mx-auto mt-5 max-w-[620px] text-[16px] leading-relaxed text-[#5f5c55]">
            Data lake, compute, deployments, A/B tests, drift and incidents in one place, with approvals, policies and a tamper-evident audit log.</p>
          <div className="mt-12"><ConsoleShot /></div>
        </section>

        {/* feature sections */}
        <div id="engines">
          {SECTIONS.map((s, i) => (
            <section key={s.eyebrow} className="grid grid-cols-1 border-b border-[#ece9e3] lg:grid-cols-2">
              <div className={cx("flex min-h-[320px] min-w-0 items-center justify-center bg-[#f4f3ef] p-5 sm:p-8", i % 2 === 1 && "lg:order-2")}>
                {s.visual === "logo" ? <LogoOutline /> : s.visual === "code" ? <CodeCard /> : <OpsCard />}
              </div>
              <div className={cx("flex min-w-0 flex-col", i % 2 === 1 && "lg:border-r lg:border-[#ece9e3]")}>
                <div className="border-b border-[#ece9e3] px-6 py-10 sm:px-10">
                  <Eyebrow>{s.eyebrow}</Eyebrow>
                  <h3 className="mt-4 max-w-[440px] text-[24px] font-medium leading-snug tracking-tight">{s.title}</h3>
                  <div className="mt-5">{s.cta[1].startsWith("/") ? <Pill to={s.cta[1]}>{s.cta[0]}</Pill> : <Pill href={s.cta[1]}>{s.cta[0]}</Pill>}</div>
                </div>
                {s.items.map(([t, d]) => (
                  <div key={t} className="border-b border-[#ece9e3] px-6 py-6 last:border-b-0 sm:px-10">
                    <div className="text-[15.5px] font-semibold">{t}</div><p className="mt-1.5 max-w-[520px] text-[15px] leading-relaxed text-[#5f5c55]">{d}</p>
                  </div>
                ))}
              </div>
            </section>
          ))}
        </div>
      </main>

      {/* security */}
      <section id="security" className="bg-[#141412] text-white">
        <div className="mx-auto max-w-[1240px] border-x border-white/10">
          <Ticks />
          <div className="grid gap-12 px-6 py-20 sm:px-10 lg:grid-cols-2">
            <div>
              <h2 className={cx(serif, "text-[40px] leading-[1.06] sm:text-[52px]")}>Your data. Your models.<br />Your infrastructure.</h2>
              <p className="mt-5 max-w-[420px] text-[16px] leading-relaxed text-[#b7b4ac]">Self-hosted and open source, for teams that can't send their data or their models to someone else's cloud.</p>
              <div className="mt-6 flex flex-wrap gap-2.5">
                {["MIT licensed", "Self-hosted", "SSO · OIDC"].map((b) => <span key={b} className={cx(mono, "rounded-md border border-white/20 px-3 py-1.5 text-[11.5px] uppercase tracking-wider text-[#d8d5ce]")}>{b}</span>)}
              </div>
            </div>
            <div className="space-y-9">
              {[["Data never leaves your perimeter.", "Run the Hub in your VPC or on-premises; lake datasets are catalogued in place, never copied, and credentials are only ever secret references."],
                ["Full access control and audit.", "Workspace roles, single sign-on, policy as code with Open Policy Agent, two-person approval for production, and a hash-chained audit log of every action."],
                ["Signed, scanned, reproducible models.", "Ed25519 model signing, malicious-pickle scanning before load, a CycloneDX SBOM, and a reproducibility manifest for every run."]].map(([t, d]) => (
                <div key={t}><div className="text-[17px] font-semibold">{t}</div><p className="mt-2 text-[15px] leading-relaxed text-[#b7b4ac]">{d}</p></div>
              ))}
            </div>
          </div>
          <Ticks />
        </div>
      </section>

      <main className="mx-auto max-w-[1240px] border-x border-[#ece9e3]">
        <Pricing />

        {/* changelog */}
        <section id="changelog" className="border-b border-[#ece9e3]">
          <div className="px-6 pb-4 pt-16 text-center"><Eyebrow>From the changelog</Eyebrow></div>
          <div className="grid gap-px bg-[#ece9e3] sm:grid-cols-3">
            {RELEASES.map(([k, t, d]) => (
              <a key={t} href={CHANGELOG} target="_blank" rel="noreferrer" className="group bg-[#fbfaf7] p-6 transition-colors hover:bg-white">
                <div className="mb-5 h-32 rounded-lg border border-[#ece9e3] bg-[#f4f3ef]" style={{ backgroundImage: "radial-gradient(circle at 30% 40%, rgba(37,99,235,.12), transparent 55%)" }} />
                <div className={cx(mono, "text-[11px] uppercase tracking-[0.14em] text-brand-600")}>{k}</div>
                <div className="mt-2 text-[17px] font-medium leading-snug group-hover:underline">{t}</div>
                <div className={cx(mono, "mt-3 text-[11.5px] uppercase tracking-wider text-[#8a877f]")}>{d}</div>
              </a>
            ))}
          </div>
          <div className="flex justify-center py-8"><Pill tone="gray" href={CHANGELOG}>See all releases</Pill></div>
        </section>

        {/* cta */}
        <section className="px-4 py-20 text-center sm:px-6">
          <h2 className={cx(serif, "mx-auto max-w-[720px] text-[36px] leading-[1.08] sm:text-[52px]")}>Build your model factory on MLPilot</h2>
          <div className="mt-8 flex flex-wrap items-center justify-center gap-3"><Pill tone="accent" to="/login">Open the console <ArrowRight className="h-4 w-4" /></Pill><Pill tone="gray" href={mailto("MLPilot enquiry")}>Email {SUPPORT_EMAIL}</Pill></div>
        </section>
      </main>

      {/* footer */}
      <footer className="overflow-hidden border-t border-[#ece9e3]">
        <div className="mx-auto max-w-[1240px] px-6 sm:px-10">
          <div className="flex flex-col gap-10 py-14 sm:flex-row sm:justify-between">
            <div className="flex items-center gap-2"><Logo /><span className={cx(serif, "text-[24px]")}>MLPilot</span></div>
            <div className="grid grid-cols-2 gap-x-16 gap-y-2 text-[14px]">
              <div className={cx(mono, "text-[11px] uppercase tracking-[0.14em] text-brand-600")}>Product</div>
              <div className={cx(mono, "text-[11px] uppercase tracking-[0.14em] text-brand-600")}>Connect</div>
              <Link to="/login" className="hover:text-brand-600">Console</Link><a href={GITHUB} className="hover:text-brand-600" target="_blank" rel="noreferrer">GitHub</a>
              <a href={DOCS} className="hover:text-brand-600" target="_blank" rel="noreferrer">Documentation</a><a href="https://pypi.org/project/dataspoof-mlpilot/" className="hover:text-brand-600" target="_blank" rel="noreferrer">PyPI</a>
              <a href={CHANGELOG} className="hover:text-brand-600" target="_blank" rel="noreferrer">Changelog</a><a href={`${GITHUB}/issues`} className="hover:text-brand-600" target="_blank" rel="noreferrer">Issues</a>
              <a href="#pricing" className="hover:text-brand-600">Pricing</a><a href={mailto("MLPilot enquiry")} className="hover:text-brand-600">{SUPPORT_EMAIL}</a>
            </div>
          </div>
          <div className={cx(mono, "flex flex-wrap justify-between gap-3 border-t border-[#ece9e3] py-6 text-[11px] uppercase tracking-wider text-[#8a877f]")}>
            <span>© 2026 DataSpoof · MLPilot is open source under the MIT license</span><span>Self-hosted · Your data stays yours</span>
          </div>
        </div>
        <div aria-hidden className={cx(serif, "select-none text-center text-[22vw] leading-[0.8] text-[#f1efea]")}>MLPilot</div>
      </footer>
    </div>
  );
}
