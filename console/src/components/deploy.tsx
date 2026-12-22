import { useState } from "react";
import { AudioLines, Box, Copy, FileText, Image, LineChart, MessageSquareText } from "lucide-react";
import { useAction, api } from "../lib/api";
import { algo, compact, title as tt } from "../lib/format";
import { Badge, cx, StatusBadge } from "./ui";

const MOD_ICON: Record<string, any> = { vision: Image, image: Image, text: MessageSquareText, audio: AudioLines, timeseries: LineChart, document: FileText };
export function ModelIcon({ modality, className = "h-6 w-6" }: { modality?: string | null; className?: string }) {
  const I = (modality && MOD_ICON[modality]) || Box;
  const color = modality === "vision" || modality === "image" ? "text-sky-500" : modality === "text" ? "text-violet-500" : modality === "audio" ? "text-violet-600" : "text-brand-600";
  return <I className={cx(className, color)} />;
}

export function envBadge(env: string) { return <StatusBadge status={env === "dev" ? "development" : env} dot />; }

/** The left-hand list of deployments on the Deployments / Serving screens. */
export function DeploymentList({ items, selected, onSelect, page, setPage, perPage = 6 }: {
  items: any[]; selected?: string; onSelect: (id: string) => void; page: number; setPage: (p: number) => void; perPage?: number;
}) {
  const [q, setQ] = useState("");
  const rows = items.filter((r) => r.name.toLowerCase().includes(q.toLowerCase()));
  const pages = Math.max(1, Math.ceil(rows.length / perPage));
  return (
    <div>
      <input value={q} onChange={(e) => { setQ(e.target.value); setPage(1); }} placeholder="Search deployments..." className="mb-3 h-9 w-full rounded-lg border border-line px-3 text-[13px] outline-none" />
      <ul className="space-y-1">
        {rows.slice((page - 1) * perPage, page * perPage).map((r) => (
          <li key={r.id}>
            <button onClick={() => onSelect(r.id)} className={cx("flex w-full items-center gap-3 rounded-xl border px-3 py-2.5 text-left", selected === r.id ? "border-brand-200 bg-brand-50" : "border-transparent hover:bg-slate-50")}>
              <ModelIcon modality={r.modality} className="h-7 w-7 shrink-0" />
              <span className="min-w-0 flex-1"><span className="block truncate text-[14px] font-semibold">{r.name}</span>
                <span className="block text-[12.5px] text-ink-700">{algo(r.algorithm)} · v{r.version}</span>
                <span className="mt-1 inline-block">{r.environment === "staging" ? <Badge tone="blue" dot>Staging</Badge> : <StatusBadge status={r.status} dot />}</span></span>
            </button>
          </li>
        ))}
      </ul>
      <div className="mt-3 flex items-center justify-center gap-1.5 text-[13px]">
        {Array.from({ length: pages }, (_, i) => i + 1).map((p) => (
          <button key={p} onClick={() => setPage(p)} className={cx("h-8 min-w-8 rounded-lg px-2", p === page ? "bg-brand-600 text-white" : "hover:bg-slate-100")}>{p}</button>
        ))}
      </div>
    </div>
  );
}

export function EndpointBox({ endpoint, name }: { endpoint?: string | null; name: string }) {
  const [lang, setLang] = useState("curl");
  const base = typeof window !== "undefined" ? window.location.origin : "";
  const url = endpoint?.startsWith("http") ? endpoint : `${base}${endpoint || `/v1/predict/${name}`}`;
  const snippet = {
    curl: `curl -X POST ${url} \\\n  -H "Authorization: Bearer $MLPILOT_TOKEN" -H "Content-Type: application/json" \\\n  -d '{"records": [{...}]}'`,
    python: `import os, requests\nr = requests.post("${url}", headers={"Authorization": f"Bearer {os.environ['MLPILOT_TOKEN']}"},\n                  json={"records": [{...}]})\nprint(r.json()["predictions"])`,
    java: `HttpRequest req = HttpRequest.newBuilder(URI.create("${url}"))\n  .header("Authorization", "Bearer " + token).header("Content-Type", "application/json")\n  .POST(BodyPublishers.ofString("{\\"records\\": [...]}")).build();`,
    node: `const r = await fetch("${url}", { method: "POST",\n  headers: { Authorization: \`Bearer \${token}\`, "Content-Type": "application/json" },\n  body: JSON.stringify({ records: [/* ... */] }) });`,
  } as Record<string, string>;
  return (
    <div>
      <div className="flex items-center gap-2 rounded-lg border border-line bg-slate-50 px-3 py-2 text-[13px]">
        <span className="min-w-0 flex-1 truncate">{url}</span>
        <button aria-label="Copy endpoint" onClick={() => navigator.clipboard?.writeText(url)}><Copy className="h-4 w-4 text-ink-500" /></button>
      </div>
      <div className="mt-2.5 flex flex-wrap gap-2">
        {[["curl", "cURL"], ["python", "Python"], ["java", "Java"], ["node", "Node.js"]].map(([k, l]) => (
          <button key={k} onClick={() => setLang(k)} className={cx("rounded-lg border px-3 py-1.5 text-[12.5px] font-medium", lang === k ? "border-brand-500 bg-brand-50 text-brand-700" : "border-line")}>{l}</button>
        ))}
      </div>
      <pre className="mt-2 overflow-x-auto rounded-lg bg-navy-950 p-3 text-[11.5px] leading-relaxed text-slate-100">{snippet[lang]}</pre>
    </div>
  );
}

export function useDeploymentAction() {
  return useAction((v: { id: string; action: string; instances?: number; version?: number }) => api("POST", `/api/deployments/${v.id}/action`, v));
}

export const reqFmt = (v: number | null | undefined) => compact(v, 0);
export const envLabel = (e: string) => (e === "dev" ? "Development" : tt(e));
