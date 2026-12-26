import { useEffect, useState } from "react";
import { SecondFactorPrompt } from "./components/security";
import { Link, Navigate, Route, Routes, useLocation, useNavigate } from "react-router-dom";
import Landing from "./pages/Landing";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api, auth } from "./lib/api";
import { WorkspaceProvider } from "./lib/workspace";
import { Shell, Logo } from "./components/Layout";
import { Button, Loading } from "./components/ui";
import Compute from "./pages/Compute";
import Goals from "./pages/Goals";
import QuickStart from "./pages/QuickStart";
import Solutions from "./pages/Solutions";
import Performance from "./pages/Performance";
import ZeroGPU from "./pages/ZeroGPU";
import DataLake from "./pages/DataLake";
import Incidents from "./pages/Incidents";
import Drift from "./pages/Drift";
import DataMonitoring from "./pages/DataMonitoring";
import ModelMonitoring from "./pages/ModelMonitoring";
import BatchJobs from "./pages/BatchJobs";
import ABTesting from "./pages/ABTesting";
import Releases from "./pages/Releases";
import DeploymentRegistry from "./pages/DeploymentRegistry";
import DeployModel from "./pages/DeployModel";
import Deployments from "./pages/Deployments";
import ModelCompare from "./pages/ModelCompare";
import ModelServing from "./pages/ModelServing";
import Models from "./pages/Models";
import Clusters from "./pages/Clusters";
import Jobs from "./pages/Jobs";
import Scheduling from "./pages/Scheduling";
import Images from "./pages/Images";
import Governance from "./pages/Governance";
import Tabular from "./pages/Tabular";
import { NotebookEditor, NotebookList } from "./pages/Notebooks";
import { PythonConsole, SqlEditor } from "./pages/Workbench";
import Explorer from "./pages/Explorer";
import BiOverview from "./pages/autobi/Overview";
import BiAnalysis from "./pages/autobi/Analysis";
import BiReports from "./pages/autobi/Reports";
import BiDashboards from "./pages/autobi/Dashboards";
import BiDashboardView from "./pages/autobi/DashboardView";
import BiModels from "./pages/autobi/Models";
import Experiments from "./pages/Experiments";
import { Home, Projects, Datasets, Pipelines, AutoML, Audit, Settings, Engine, NotFound } from "./pages/Platform";
import { LanguagePicker, useT } from "./lib/i18n";

function Login({ onDone }: { onDone: () => void }) {
  const [token, setToken] = useState("");
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);
  const t = useT();
  const submit = async () => {
    setBusy(true); setErr("");
    try { await auth.signIn(token.trim()); setToken(""); await api("GET", "/api/me"); onDone(); }
    catch (e: any) { setErr(e.message || "Sign-in failed"); }
    setBusy(false);
  };
  return (
    <div className="relative grid min-h-screen place-items-center overflow-hidden bg-navy-950 px-4">
      {/* two soft glows behind the card */}
      <div aria-hidden className="pointer-events-none absolute -left-40 -top-40 h-[520px] w-[520px] rounded-full bg-brand-600/30 blur-[120px]" />
      <div aria-hidden className="pointer-events-none absolute -bottom-48 -right-32 h-[520px] w-[520px] rounded-full bg-fuchsia-600/20 blur-[130px]" />
      <div aria-hidden className="pointer-events-none absolute inset-0 opacity-[0.07] [background-image:linear-gradient(rgba(255,255,255,.5)_1px,transparent_1px),linear-gradient(90deg,rgba(255,255,255,.5)_1px,transparent_1px)] [background-size:44px_44px] [mask-image:radial-gradient(ellipse_at_center,black_20%,transparent_70%)]" />
      <div className="relative w-full max-w-[420px] rounded-3xl border border-white/10 bg-white p-8 shadow-[0_40px_100px_-20px_rgba(0,0,0,.6)]">
        <Link to="/" className="mb-6 flex items-center gap-2.5"><Logo /><div><div className="text-[22px] font-bold tracking-[-0.02em]">MLPilot</div><div className="text-[13px] text-ink-500">Enterprise Data Science Platform</div></div></Link>
        <div className="mb-1 flex items-center justify-between"><h1 className="text-[20px] font-semibold tracking-[-0.015em]">{t("Sign in")}</h1><LanguagePicker /></div>
        <p className="mb-5 text-[13.5px] text-ink-500">{t("Paste your API token to open the console.")}</p>
        <label className="mb-1.5 block text-[13px] font-medium text-ink-700" htmlFor="tok">{t("API token")}</label>
        <input id="tok" type="password" value={token} onChange={(e) => setToken(e.target.value)} onKeyDown={(e) => e.key === "Enter" && submit()}
          placeholder="ach_…" autoComplete="off" className="mb-3 w-full rounded-xl border border-line px-3 py-2.5 text-[14px] shadow-sm outline-none transition-[border-color,box-shadow] focus:border-brand-400 focus:ring-4 focus:ring-brand-500/10" />
        {err && <div role="alert" className="mb-3 rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-[13px] text-rose-700">{err}</div>}
        <Button variant="primary" className="w-full" onClick={submit} loading={busy} disabled={!token.trim()}>{t("Sign in")}</Button>
        <p className="mt-4 text-[12.5px] leading-relaxed text-ink-500">
          Use an API token (<code>mlpilot hub create-admin</code>, or Settings → tokens). With single sign-on, your identity provider's
          bearer token works too. You stay signed in through a secure cookie; the token itself is not kept in the browser.
          {t("Need help?")} <a href="mailto:support@dataspoof.in" className="text-brand-600 hover:underline">support@dataspoof.in</a>
        </p>
      </div>
    </div>
  );
}

export default function App() {
  const qc = useQueryClient();
  const [signedIn, setSignedIn] = useState(auth.signedIn);
  useEffect(() => {
    const h = () => { setSignedIn(false); qc.clear(); };
    window.addEventListener("mlp:signed-out", h);
    return () => window.removeEventListener("mlp:signed-out", h);
  }, [qc]);
  const me = useQuery({ queryKey: ["me", signedIn], queryFn: () => api("GET", "/api/me"), enabled: signedIn });
  const nav = useNavigate();
  const loc = useLocation();
  if (!signedIn) {
    if (loc.pathname === "/") return <Landing />;
    // any other page asks for sign-in, then comes back to it (/login itself goes to the console home)
    return <Login onDone={() => { setSignedIn(true); if (loc.pathname === "/login") nav("/", { replace: true }); }} />;
  }
  if (loc.pathname === "/login") return <Navigate to="/" replace />;
  if (me.isLoading) return <div className="canvas-bg min-h-screen"><Loading text="Signing in" /></div>;
  if (me.error || !me.data) return <Login onDone={() => { setSignedIn(true); me.refetch(); }} />;
  return (
    <WorkspaceProvider me={me.data}>
      <SecondFactorPrompt />
      <Shell>
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/projects" element={<Projects />} />
          <Route path="/datasets" element={<Datasets />} />
          <Route path="/pipelines" element={<Pipelines />} />
          <Route path="/notebooks" element={<NotebookList />} />
          <Route path="/notebooks/:id" element={<NotebookEditor />} />
          <Route path="/sql" element={<SqlEditor />} />
          <Route path="/console" element={<PythonConsole />} />
          <Route path="/explore" element={<Explorer />} />
          <Route path="/experiments" element={<Experiments />} />
          <Route path="/goals" element={<Goals />} />
          <Route path="/start" element={<QuickStart />} />
          <Route path="/solutions" element={<Solutions />} />
          <Route path="/performance" element={<Performance />} />
          <Route path="/compute/zerogpu" element={<ZeroGPU />} />
          <Route path="/automl" element={<AutoML />} />
          <Route path="/models" element={<Models />} />
          <Route path="/models/compare" element={<ModelCompare />} />
          <Route path="/models/serving" element={<ModelServing />} />
          <Route path="/deployments" element={<Deployments />} />
          <Route path="/deployments/new" element={<DeployModel />} />
          <Route path="/deployments/registry" element={<DeploymentRegistry />} />
          <Route path="/deployments/releases" element={<Releases />} />
          <Route path="/deployments/ab-testing" element={<ABTesting />} />
          <Route path="/deployments/batch-jobs" element={<BatchJobs />} />
          <Route path="/monitoring/models" element={<ModelMonitoring />} />
          <Route path="/monitoring/data" element={<DataMonitoring />} />
          <Route path="/monitoring/drift" element={<Drift />} />
          <Route path="/monitoring/incidents" element={<Incidents />} />
          <Route path="/data-lake" element={<DataLake />} />
          <Route path="/compute" element={<Compute />} />
          <Route path="/compute/costs" element={<Compute key="cost" initialTab="cost" />} />
          <Route path="/compute/clusters" element={<Clusters />} />
          <Route path="/compute/jobs" element={<Jobs />} />
          <Route path="/compute/scheduling" element={<Scheduling />} />
          <Route path="/compute/environments" element={<Images />} />
          <Route path="/governance" element={<Governance />} />
          <Route path="/governance/audit" element={<Audit />} />
          <Route path="/settings" element={<Settings />} />
          <Route path="/engines/tabular" element={<Tabular />} />
          <Route path="/engines/:modality" element={<Engine />} />
          <Route path="/autobi" element={<BiOverview />} />
          <Route path="/autobi/analysis" element={<BiAnalysis />} />
          <Route path="/autobi/reports" element={<BiReports />} />
          <Route path="/autobi/dashboards" element={<BiDashboards />} />
          <Route path="/autobi/dashboards/:id" element={<BiDashboardView />} />
          <Route path="/autobi/models" element={<BiModels />} />
          <Route path="*" element={<NotFound />} />
        </Routes>
      </Shell>
    </WorkspaceProvider>
  );
}
