import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Box, CheckCircle2, ChevronDown, Clock, Cloud, Code2, Cpu, Database, FlaskConical, Gauge, Globe, Info, KeyRound, Layers, LineChart, Loader2,
  MemoryStick, Network, Rocket, Search, Server, Settings2, ShieldCheck, Upload, XCircle, Zap, CircleDollarSign, Ship } from "lucide-react";
import { useConsole, useAction, api, wsPath } from "../lib/api";
import { useWorkspace } from "../lib/workspace";
import { algo, bytes, date, metric, num, usd, title as tt } from "../lib/format";
import { Badge, Button, Card, ErrorBox, KV, Loading, PageHeader, cx, Empty } from "../components/ui";
import { Toast, Toggle } from "../components/controls";
import { ModelIcon } from "../components/deploy";

const PLATFORMS = [["kubernetes", "Kubernetes", "(EKS/AKS/GKE)", Ship], ["sagemaker", "AWS SageMaker", "", Cloud], ["azureml", "Azure ML", "", Cloud], ["docker", "Self-Hosted", "(Docker)", Box]] as const;
const SERVING = [["realtime", "Real-time API", "(REST/gRPC)"], ["batch", "Batch Inference", "(Scheduled)"], ["serverless", "Serverless", "(On-demand)"]] as const;

export default function DeployModel() {
  const nav = useNavigate();
  const { workspace } = useWorkspace();
  const models = useConsole<any[]>("deploy/models");
  const [source, setSource] = useState("registry");
  const [search, setSearch] = useState("");
  const [sel, setSel] = useState<any>(null);
  const [f, setF] = useState({ name: "", environment: "production", serving_type: "realtime", framework: "docker", platform: "kubernetes", cpu: 2, memory_gb: 8, gpu: 0,
    autoscaling: true, min_instances: 2, max_instances: 10, scaling_metric: "cpu", target_threshold: 70, region: "ap-south-1", strategy: "direct", traffic_pct: 100 });
  const [adv, setAdv] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const set = (k: string, v: any) => setF((o) => ({ ...o, [k]: v }));
  useEffect(() => { if (!sel && models.data?.length) setSel(models.data.find((m) => m.best) || models.data[0]); }, [models.data, sel]);
  useEffect(() => { if (sel) set("name", sel.model_name.replace(/_/g, "-").replace(/-xgb$|-lgbm$/, "") + "-v" + sel.version); }, [sel?.model_name, sel?.version]);
  // start at the highest environment the model is cleared for (a dev model opens on Development, not on a failed check)
  useEffect(() => { if (sel) set("environment", sel.stage === "production" ? "production" : sel.stage === "staging" ? "staging" : "dev"); }, [sel?.model_name, sel?.version]);
  const body = useMemo(() => sel && { model_name: sel.model_name, version: sel.version, environment: f.environment, cpu: f.cpu, memory_gb: f.memory_gb, gpu: f.gpu,
    min_instances: f.min_instances, max_instances: f.max_instances, platform: f.platform }, [sel, f.environment, f.cpu, f.memory_gb, f.gpu, f.min_instances, f.max_instances, f.platform]);
  const checks = useAction((b: any) => api("POST", wsPath(workspace, "/console/deploy/checks"), b));
  useEffect(() => { if (body) { const t = setTimeout(() => checks.mutate(body), 400); return () => clearTimeout(t); } }, [JSON.stringify(body)]);
  const deploy = useAction(() => api("POST", wsPath(workspace, "/console/deployments"), { ...f, model_name: sel.model_name, version: sel.version, use_case: sel.task ? tt(sel.task) : null }));
  const step = !sel ? 1 : !f.name ? 2 : !checks.data ? 3 : 4;
  const res = checks.data as any;
  if (models.isLoading) return <Loading />;
  if (models.error) return <ErrorBox error={models.error} />;
  const list = (models.data || []).filter((m) => m.model_name.includes(search));

  return (
    <>
      <PageHeader crumbs={[{ label: "Deployments", to: "/deployments" }, { label: "Deploy Model" }]} title="Deploy Model" subtitle="Package, configure and deploy a trained model to a production-ready endpoint." />
      <ol className="mb-5 flex flex-wrap items-center gap-3">
        {["Select Model", "Configure Deployment", "Infrastructure & Scaling", "Review & Deploy"].map((l, i) => (
          <li key={l} className="flex flex-1 items-center gap-3">
            <span className={cx("grid h-9 w-9 shrink-0 place-items-center rounded-full text-[15px] font-bold", i + 1 <= step ? "bg-brand-600 text-white" : "border-2 border-slate-300 text-ink-700")}>{i + 1}</span>
            <span className={cx("whitespace-nowrap text-[15px] font-semibold", i + 1 <= step ? "text-brand-600" : "text-ink-900")}>{l}</span>
            {i < 3 && <span className={cx("h-0.5 flex-1", i + 1 < step ? "bg-brand-600" : "bg-slate-200")} />}
          </li>
        ))}
      </ol>
      <div className="grid gap-4 xl:grid-cols-[1fr_380px]">
        <div className="min-w-0 space-y-4">
          <div className="grid gap-4 lg:grid-cols-[1.4fr_1fr]">
            <Card title={<span className="flex items-center gap-2 text-[17px]"><Box className="h-6 w-6 text-brand-600" />1. Select Model</span>}>
              <div className="mb-3 grid grid-cols-3 gap-2">
                {[["registry", "Model Registry", Box], ["experiment", "From Experiment", FlaskConical], ["upload", "Upload Model", Upload]].map(([k, l, I]: any) => (
                  <button key={k} onClick={() => k === "upload" ? nav("/models") : setSource(k)} className={cx("flex items-center justify-center gap-2 rounded-lg border py-2 text-[13.5px] font-semibold", source === k ? "border-brand-200 bg-brand-50 text-brand-700" : "border-line")}><I className="h-4 w-4" />{l}</button>
                ))}
              </div>
              <div className="mb-2 flex gap-2"><label className="relative flex-1"><Search className="absolute left-2.5 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-500" />
                <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search models..." className="h-9 w-full rounded-lg border border-line pl-8 pr-2 text-[13px] outline-none" /></label></div>
              <ul className="space-y-1">
                {list.map((m) => (
                  <li key={m.model_name}><button onClick={() => setSel(m)} className={cx("flex w-full items-center gap-3 rounded-lg px-3 py-2 text-left", sel?.model_name === m.model_name ? "bg-brand-50" : "hover:bg-slate-50")}>
                    <input type="radio" readOnly checked={sel?.model_name === m.model_name} className="h-4 w-4 accent-brand-600" /><ModelIcon modality={m.modality} />
                    <span className="min-w-0 flex-1"><span className="flex items-center gap-2 font-semibold">{m.model_name}{m.best && <Badge tone="green" dot>Best</Badge>}</span><span className="text-[12px] text-ink-500">{algo(m.algorithm)} • v{m.version} • {m.stage}</span></span>
                    <span className="text-[14px] font-bold">{m.primary_metric ? `${m.primary_metric.name.toUpperCase()}: ${metric(m.primary_metric.value)}` : ""}</span></button></li>
                ))}
                {list.length === 0 && <Empty>No registered models.</Empty>}
              </ul>
            </Card>
            <Card title="Model Details">
              {sel ? <KV rows={[["Model Name", sel.model_name], ["Algorithm", algo(sel.algorithm)], ["Version", `v${sel.version}`], ["Task", sel.task ? tt(sel.task) : "–"],
                ["Input Features", num(sel.input_features)], ["Model Size", bytes(sel.size_bytes)],
                ["Metrics", Object.entries(sel.metrics).slice(0, 2).map(([k, v]: any) => `${k.toUpperCase()}: ${metric(v)}`).join(" | ") || "–"], ["Created", date(sel.created_at)]]} /> : <Empty>Select a model.</Empty>}
            </Card>
          </div>
          <div className="grid gap-4 lg:grid-cols-[1fr_1.05fr]">
            <Card title={<span className="flex items-center gap-2 text-[17px]"><Settings2 className="h-6 w-6 text-brand-600" />2. Configure Deployment</span>}>
              <label className="mb-1 block text-[13px] font-medium">Deployment Name <span className="text-red-500">*</span></label>
              <input value={f.name} onChange={(e) => set("name", e.target.value)} className="mb-3 w-full rounded-lg border border-line px-3 py-2 text-[14px] outline-none focus:border-brand-500" />
              <div className="mb-1 text-[13px] font-medium">Environment</div>
              <div className="mb-3 grid grid-cols-3 gap-2">{[["production", "Production", Rocket], ["staging", "Staging", Layers], ["dev", "Development", Code2]].map(([k, l, I]: any) => (
                <button key={k} onClick={() => set("environment", k)} className={cx("flex items-center justify-center gap-2 rounded-lg border py-2 text-[13.5px] font-semibold", f.environment === k ? "border-brand-600 bg-brand-600 text-white" : "border-line")}><I className="h-4 w-4" />{l}</button>))}</div>
              <div className="mb-1 text-[13px] font-medium">Serving Type</div>
              <div className="mb-3 grid grid-cols-3 gap-2">{SERVING.map(([k, l, sub]) => (
                <button key={k} onClick={() => set("serving_type", k)} className={cx("flex items-center gap-2 rounded-lg border px-2 py-2 text-left text-[12.5px]", f.serving_type === k ? "border-brand-500 bg-brand-50" : "border-line")}>
                  <input type="radio" readOnly checked={f.serving_type === k} className="accent-brand-600" /><span><b className="block text-[13px]">{l}</b>{sub}</span></button>))}</div>
              <div className="mb-1 text-[13px] font-medium">Framework/Runtime</div>
              <select value={f.framework} onChange={(e) => set("framework", e.target.value)} className="w-full rounded-lg border border-line px-3 py-2 text-[14px]"><option value="docker">Docker (Recommended)</option><option value="onnx">ONNX Runtime</option><option value="python">Python (gunicorn)</option></select>
            </Card>
            <Card title={<span className="flex items-center gap-2 text-[17px]"><Layers className="h-6 w-6 text-brand-600" />3. Infrastructure & Scaling</span>}>
              <div className="mb-1 text-[13px] font-medium">Platform</div>
              <div className="mb-3 grid grid-cols-4 gap-2">{PLATFORMS.map(([k, l, sub, I]) => (
                <button key={k} onClick={() => set("platform", k)} className={cx("rounded-lg border px-1 py-2 text-center text-[12px]", f.platform === k ? "border-brand-500 bg-brand-50" : "border-line")}><I className="mx-auto mb-1 h-6 w-6 text-brand-600" /><b className="block">{l}</b>{sub}</button>))}</div>
              <div className="mb-1 text-[13px] font-medium">Compute Resources per Instance</div>
              <div className="mb-3 grid grid-cols-3 gap-2">
                <label className="flex items-center gap-1.5 rounded-lg border border-line px-2 py-1.5"><Cpu className="h-4 w-4" /><select value={f.cpu} onChange={(e) => set("cpu", +e.target.value)} className="flex-1 bg-transparent text-[13px]">{[1, 2, 4, 8, 16].map((x) => <option key={x} value={x}>{x} vCPU</option>)}</select></label>
                <label className="flex items-center gap-1.5 rounded-lg border border-line px-2 py-1.5"><MemoryStick className="h-4 w-4" /><select value={f.memory_gb} onChange={(e) => set("memory_gb", +e.target.value)} className="flex-1 bg-transparent text-[13px]">{[2, 4, 8, 16, 32, 64].map((x) => <option key={x} value={x}>{x} GB RAM</option>)}</select></label>
                <label className="flex items-center gap-1.5 rounded-lg border border-line px-2 py-1.5"><Zap className="h-4 w-4" /><select value={f.gpu} onChange={(e) => set("gpu", +e.target.value)} className="flex-1 bg-transparent text-[13px]"><option value={0}>None</option>{[1, 2, 4].map((x) => <option key={x} value={x}>{x} GPU</option>)}</select></label>
              </div>
              <label className="mb-2 flex items-center gap-2 text-[13.5px] font-medium">Auto Scaling
                <Toggle label="Auto Scaling" on={f.autoscaling} onChange={(v) => set("autoscaling", v)} /></label>
              <div className="grid grid-cols-4 gap-2 text-[12.5px]">
                {[["Min Instances", "min_instances"], ["Max Instances", "max_instances"]].map(([l, k]) => <label key={k}>{l}<input type="number" min={k === "min_instances" ? 0 : 1} value={(f as any)[k]} onChange={(e) => set(k, +e.target.value)} className="mt-1 w-full rounded-lg border border-line px-2 py-1.5 text-[14px]" /></label>)}
                <label>Scaling Metric<select value={f.scaling_metric} onChange={(e) => set("scaling_metric", e.target.value)} className="mt-1 w-full rounded-lg border border-line px-2 py-1.5 text-[13px]"><option value="cpu">CPU Utilization</option><option value="memory">Memory</option><option value="requests">Requests</option><option value="latency">Latency</option></select></label>
                <label>Target Threshold<span className="mt-1 flex items-center gap-1"><input type="number" value={f.target_threshold} onChange={(e) => set("target_threshold", +e.target.value)} className="w-full rounded-lg border border-line px-2 py-1.5 text-[14px]" />%</span></label>
              </div>
            </Card>
          </div>
          <Card title={<span className="flex items-center gap-2 text-[16px]"><Settings2 className="h-5 w-5 text-brand-600" />4. Advanced Configuration <span className="font-normal text-ink-500">| Optional</span></span>}>
            <div className="grid gap-2 sm:grid-cols-3 lg:grid-cols-5">
              {[["api", "API & Security", "Auth, CORS, rate limit", ShieldCheck], ["mon", "Monitoring & Alerts", "Metrics, logs, alerts", LineChart], ["traffic", "Traffic & Release", "Canary, A/B testing", Network],
                ["env", "Environment Variables", "Config and secrets", Code2], ["net", "Network & Access", "VPC, ingress, domain", Globe]].map(([k, l, sub, I]: any) => (
                <button key={k} onClick={() => setAdv(adv === k ? null : k)} className={cx("flex items-center gap-2 rounded-lg border px-3 py-2 text-left text-[12.5px]", adv === k ? "border-brand-500 bg-brand-50" : "border-line")}>
                  <I className="h-5 w-5 shrink-0 text-brand-600" /><span className="flex-1"><b className="block text-[13px]">{l}</b>{sub}</span><ChevronDown className="h-4 w-4" /></button>))}
            </div>
            {adv === "traffic" && <div className="mt-3 flex flex-wrap items-center gap-3 text-[13.5px]">Strategy
              <select value={f.strategy} onChange={(e) => set("strategy", e.target.value)} className="rounded-lg border border-line px-2 py-1.5"><option value="direct">Direct (100%)</option><option value="canary">Canary</option><option value="shadow">Shadow</option><option value="blue_green">Blue / Green</option></select>
              {f.strategy === "canary" && <label className="flex items-center gap-1">Traffic <input type="number" min={1} max={99} value={f.traffic_pct} onChange={(e) => set("traffic_pct", +e.target.value)} className="w-16 rounded-lg border border-line px-2 py-1" />%</label>}</div>}
            {adv === "api" && <p className="mt-3 text-[13px] text-ink-700"><KeyRound className="mr-1 inline h-4 w-4" />The server requires an X-API-Key when AC_API_KEY is set (as a secret reference); per-client rate limits with AC_RATE_LIMIT; request validation against the model's input schema with AC_VALIDATE.</p>}
            {adv === "mon" && <p className="mt-3 text-[13px] text-ink-700">Model servers expose Prometheus metrics at /metrics and report telemetry to this console (POST /api/deployments/{"{id}"}/telemetry).</p>}
            {adv === "env" && <p className="mt-3 text-[13px] text-ink-700">Pass configuration as environment variables; secrets only as vault://, aws-sm:// or env:// references.</p>}
            {adv === "net" && <p className="mt-3 text-[13px] text-ink-700">Region <input value={f.region} onChange={(e) => set("region", e.target.value)} className="ml-1 rounded-lg border border-line px-2 py-1" />. Network policies and ingress come from the platform's Kubernetes manifests.</p>}
          </Card>
        </div>
        <div className="space-y-4 self-start">
          <Card title="Deployment Summary">
            <div className="mb-3 flex items-center gap-2.5"><ModelIcon modality={sel?.modality} className="h-7 w-7" /><span className="text-[17px] font-bold">{f.name || "–"}</span><Badge tone="green" dot>{f.environment === "dev" ? "Development" : tt(f.environment)}</Badge></div>
            <KV rows={[["Serving Type", ({ realtime: "Real-time (REST API)", batch: "Batch", serverless: "Serverless" } as any)[f.serving_type], Code2],
              ["Infrastructure", PLATFORMS.find((p) => p[0] === f.platform)?.[1], Server], ["Instances", `${f.min_instances} (Auto-scale: ${f.min_instances} – ${f.max_instances})`, Layers],
              ["Compute", `${f.cpu} × vCPU, ${f.memory_gb} GB RAM per instance`, Cpu], ["Region", f.region, Globe],
              ["Expected Cost", res?.estimate ? <span title="Estimated from the platform price list">~{usd(res.estimate.monthly, 2)} / month</span> : "–", CircleDollarSign]]} />
          </Card>
          <Card title="Estimated Performance">
            <div className="grid grid-cols-3 gap-2 text-center text-[12px]">
              {[[Clock, "Latency", "measured after deploy"], [Gauge, "Throughput", `${f.min_instances}–${f.max_instances} replicas`], [CheckCircle2, "Uptime (SLA)", f.min_instances >= 2 ? "99.95%" : "99.5%"]].map(([I, l, v]: any) => (
                <div key={l}><I className="mx-auto mb-1 h-5 w-5 text-brand-600" /><div className="text-ink-700">{l}</div><div className="font-semibold">{v}</div></div>))}
            </div>
          </Card>
          <Card title="Pre-deployment Checks" className="bg-green-50/40">
            {checks.isPending && !res ? <div className="flex items-center gap-2 text-[13px] text-ink-700"><Loader2 className="h-4 w-4 animate-spin" />Running checks…</div> : res ? (
              <ul className="space-y-2.5 text-[13.5px]">
                {res.checks.map((c: any) => (
                  <li key={c.key} className="flex items-start gap-2">{c.ok ? <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-green-500" /> : <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-500" />}
                    <span className="flex-1"><span className="font-medium">{c.label}</span><span className="block text-[12px] text-ink-500">{c.detail}</span></span></li>
                ))}
                <li className={cx("flex items-center gap-2 font-semibold", res.ready ? "text-green-700" : "text-red-600")}>{res.ready ? <CheckCircle2 className="h-4 w-4" /> : <Info className="h-4 w-4" />}{res.ready ? "Ready for deployment" : "Fix the failed checks first"}</li>
              </ul>
            ) : checks.error ? <p className="text-[13px] text-red-600">{checks.error.message}</p> : <Empty>Select a model.</Empty>}
            {checks.isPending && res && <div className="mt-2 flex items-center gap-1.5 text-[12px] text-ink-500"><Loader2 className="h-3.5 w-3.5 animate-spin" />re-checking…</div>}
          </Card>
          <Button variant="primary" icon={Rocket} className="w-full !py-3 text-[16px]" disabled={!res?.ready || !f.name} loading={deploy.isPending}
            onClick={() => deploy.mutate(undefined, { onSuccess: (r: any) => { setToast(`Deployed ${r.name}`); setTimeout(() => nav(`/deployments?selected=${r.id}`), 800); }, onError: (e) => setToast(e.message) })}>
            Deploy to {f.environment === "dev" ? "Development" : tt(f.environment)}</Button>
        </div>
      </div>
      <Toast message={toast} onClose={() => setToast(null)} />
    </>
  );
}

export { Database };
