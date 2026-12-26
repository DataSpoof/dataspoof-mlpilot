// Admin cards for enterprise installs: the licence and usage against it, custom roles, directory groups mapped to
// workspaces, and directory sync (SCIM) setup. All on /api/admin/* and /api/tokens; shown to platform admins only.
import { useState } from "react";
import { Download, FileKey2, KeyRound, Plus, ShieldCheck, Trash2, Users } from "lucide-react";
import { api, auth, useAction, useHub } from "../lib/api";
import { dateTime, num } from "../lib/format";
import { Badge, Button, Card, DataTable, Progress, cx } from "./ui";
import { Field, inputCls } from "./controls";

const STATUS_TONE: Record<string, any> = { active: "green", grace: "amber", expired: "red", community: "gray" };

function Meter({ label, used, limit }: { label: string; used: number; limit: number | null | undefined }) {
  const pct = limit ? Math.min(100, (used / limit) * 100) : 0;
  return (
    <div>
      <div className="mb-1 flex justify-between text-[13px]"><span className="text-ink-700">{label}</span>
        <span className="font-semibold text-ink-900">{num(used)}{limit != null ? ` / ${num(limit)}` : " · unlimited"}</span></div>
      {limit != null && <Progress value={pct} tone={used > limit ? "red" : pct > 85 ? "amber" : "blue"} />}
    </div>
  );
}

export function LicenseCard() {
  const q = useHub<any>("/api/admin/license", undefined, { retry: false });
  const [text, setText] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const install = useAction(() => api("PUT", "/api/admin/license", { text }));
  const remove = useAction(() => api("DELETE", "/api/admin/license"));
  if (q.error || !q.data) return null;
  const { license: l, usage: u, over, enforced } = q.data;
  const month = new Date().toISOString().slice(0, 7);
  return (
    <Card title="Licence & usage" subtitle={l.customer ? `${l.customer} · ${l.plan} plan` : "Community edition"}
      action={<Badge tone={STATUS_TONE[l.status] || "gray"} dot>{l.status === "grace" ? `grace period: ${Math.abs(l.days_left)} days over` : l.status}</Badge>}>
      <div className="space-y-3">
        <Meter label="Named users" used={u.users} limit={l.users} />
        <Meter label="Live models" used={u.models} limit={l.models} />
        <div className="flex justify-between text-[13px]"><span className="text-ink-700">Predictions this month</span><span className="font-semibold">{num(u.predictions_this_month)}</span></div>
      </div>
      {over?.length > 0 && <p role="alert" className="mt-3 rounded-lg bg-amber-50 px-3 py-2 text-[12.5px] text-amber-800">
        Over the licence: {over.map((o: any) => `${o.used} ${o.label} (limit ${o.limit})`).join(", ")}. {enforced ? "New ones are blocked until the licence is extended." : "Nothing is blocked; contact support@dataspoof.in to extend it."}</p>}
      <div className="mt-3 grid grid-cols-2 gap-x-4 gap-y-1 text-[12.5px] text-ink-600">
        {l.expires && <span>Expires <b className="text-ink-900">{l.expires}</b>{l.days_left >= 0 ? ` (${l.days_left} days)` : ""}</span>}
        {l.support && <span>Support: <b className="text-ink-900">{l.support}</b></span>}
        {l.id && <span className="col-span-2">Licence ID <code>{l.id}</code> · from the {q.data.license.source}</span>}
        {l.error && <span className="col-span-2 text-red-700">The installed licence is invalid: {l.error}</span>}
      </div>
      <div className="mt-3 flex flex-wrap gap-2">
        <a className="inline-flex items-center gap-1.5 rounded-lg border border-line px-3 py-1.5 text-[13px] font-medium hover:bg-slate-50" href={`/api/admin/usage-report?month=${month}&format=csv`}><Download className="h-4 w-4" />Usage report (CSV)</a>
        {l.source === "database" && <Button variant="danger" className="!py-1.5" onClick={() => remove.mutate(undefined, { onSuccess: () => q.refetch() })}>Remove licence</Button>}
      </div>
      {l.source !== "environment" && <details className="mt-3">
        <summary className="cursor-pointer text-[13px] font-medium text-brand-700">Install a licence</summary>
        <textarea aria-label="Licence text" className={cx(inputCls, "mt-2 h-28 font-mono text-[12px]")} placeholder="-----BEGIN MLPILOT LICENSE-----" value={text} onChange={(e) => setText(e.target.value)} />
        <Button className="mt-2" icon={FileKey2} disabled={text.length < 20} loading={install.isPending}
          onClick={() => { setErr(null); install.mutate(undefined, { onSuccess: () => { setText(""); q.refetch(); }, onError: (e: any) => setErr(e.message) }); }}>Install</Button>
        {err && <p role="alert" className="mt-2 text-[12.5px] text-red-700">{err}</p>}
      </details>}
    </Card>
  );
}

export function RolesCard() {
  const q = useHub<any>("/api/admin/roles", undefined, { retry: false });
  const [name, setName] = useState("");
  const [base, setBase] = useState("data_scientist");
  const [allow, setAllow] = useState<string[]>([]);
  const [deny, setDeny] = useState<string[]>([]);
  const [err, setErr] = useState<string | null>(null);
  const save = useAction(() => api("PUT", `/api/admin/roles/${name}`, { name, base, allow, deny }));
  const del = useAction((n: string) => api("DELETE", `/api/admin/roles/${n}`));
  if (q.error || !q.data) return null;
  // the API sends {permission: description}; older servers sent a plain list
  const catalog: Record<string, string> = Array.isArray(q.data.permissions)
    ? Object.fromEntries(q.data.permissions.map((p: string) => [p, ""])) : (q.data.permissions || {});
  const perms = Object.keys(catalog);
  const baseSet = new Set<string>((q.data.builtin.find((b: any) => b.name === base)?.permissions) || []);
  const toggle = (p: string) => {
    if (baseSet.has(p)) setDeny((d) => d.includes(p) ? d.filter((x) => x !== p) : [...d, p]);
    else setAllow((a) => a.includes(p) ? a.filter((x) => x !== p) : [...a, p]);
  };
  const on = (p: string) => (baseSet.has(p) && !deny.includes(p)) || allow.includes(p);
  return (
    <Card title="Custom roles" subtitle="A built-in role with permissions added or taken away">
      <DataTable dense rows={q.data.custom} rowKey={(r: any) => r.name} empty="No custom roles yet." columns={[
        { key: "name", header: "Role", render: (r: any) => <b>{r.name}</b> },
        { key: "base", header: "Based on", render: (r: any) => <Badge tone="blue">{r.base}</Badge> },
        { key: "c", header: "Changes", render: (r: any) => <span className="text-[12.5px]">{[...(r.allow || []).map((x: string) => `+${x}`), ...(r.deny || []).map((x: string) => `−${x}`)].join(", ") || "none"}</span> },
        { key: "x", header: "", render: (r: any) => <button aria-label={`Delete ${r.name}`} className="text-ink-400 hover:text-red-600" onClick={() => del.mutate(r.name, { onSuccess: () => q.refetch(), onError: (e: any) => setErr(e.message) })}><Trash2 className="h-4 w-4" /></button> }]} />
      <div className="mt-3 grid gap-2 sm:grid-cols-2">
        <Field label="Name"><input className={inputCls} placeholder="analyst" value={name} onChange={(e) => setName(e.target.value.toLowerCase())} /></Field>
        <Field label="Based on"><select className={inputCls} value={base} onChange={(e) => { setBase(e.target.value); setAllow([]); setDeny([]); }}>
          {q.data.builtin.map((b: any) => <option key={b.name} value={b.name}>{b.name}</option>)}</select></Field>
      </div>
      <div className="mt-2 flex flex-wrap gap-1.5">{perms.map((p) => (
        <button key={p} type="button" onClick={() => toggle(p)} aria-pressed={on(p)} title={catalog[p] || undefined}
          className={cx("rounded-full px-2.5 py-1 text-[12px] font-medium ring-1 ring-inset", on(p) ? "bg-brand-50 text-brand-700 ring-brand-200" : "bg-white text-ink-500 ring-line line-through")}>{p}</button>))}</div>
      <Button className="mt-3" icon={Plus} disabled={!/^[a-z][a-z0-9_-]{1,39}$/.test(name)} loading={save.isPending}
        onClick={() => { setErr(null); save.mutate(undefined, { onSuccess: () => { setName(""); setAllow([]); setDeny([]); q.refetch(); }, onError: (e: any) => setErr(e.message) }); }}>Save role</Button>
      {err && <p role="alert" className="mt-2 text-[12.5px] text-red-700">{err}</p>}
    </Card>
  );
}

export function DirectoryCard() {
  const maps = useHub<any[]>("/api/admin/group-mappings", undefined, { retry: false });
  const roles = useHub<any>("/api/admin/roles", undefined, { retry: false });
  const [group, setGroup] = useState("");
  const [ws, setWs] = useState("");
  const [role, setRole] = useState("viewer");
  const [token, setToken] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const add = useAction(() => api("PUT", "/api/admin/group-mappings", { group, workspace: ws, role }));
  const del = useAction((id: number) => api("DELETE", `/api/admin/group-mappings/${id}`));
  const mint = useAction(() => api("POST", "/api/tokens", { name: "directory-sync", days: 365, scopes: ["scim"] }));
  if (maps.error || !maps.data) return null;
  const roleNames = [...(roles.data?.builtin || []).map((b: any) => b.name), ...(roles.data?.custom || []).map((c: any) => c.name)];
  const base = `${window.location.origin}/scim/v2`;
  return (
    <Card title="Directory sync & groups" subtitle="Azure AD / Entra ID, Okta or Google groups decide who gets which workspace">
      <DataTable dense rows={maps.data} rowKey={(r: any) => r.id} empty="No group mappings yet." columns={[
        { key: "group", header: "Directory group", render: (r: any) => <span className="inline-flex items-center gap-1.5"><Users className="h-3.5 w-3.5 text-ink-400" />{r.group}</span> },
        { key: "workspace", header: "Workspace", render: (r: any) => r.workspace === "*" ? <i>all (platform)</i> : r.workspace },
        { key: "role", header: "Role", render: (r: any) => <Badge tone="blue">{r.role}</Badge> },
        { key: "x", header: "", render: (r: any) => <button aria-label={`Remove ${r.group}`} className="text-ink-400 hover:text-red-600" onClick={() => del.mutate(r.id, { onSuccess: () => maps.refetch() })}><Trash2 className="h-4 w-4" /></button> }]} />
      <div className="mt-3 grid gap-2 sm:grid-cols-3">
        <input aria-label="Group" className={inputCls} placeholder="Group name or ID" value={group} onChange={(e) => setGroup(e.target.value)} />
        <input aria-label="Workspace" className={inputCls} placeholder="Workspace (or *)" value={ws} onChange={(e) => setWs(e.target.value)} />
        <select aria-label="Role" className={inputCls} value={role} onChange={(e) => setRole(e.target.value)}>{roleNames.map((n: string) => <option key={n}>{n}</option>)}</select>
      </div>
      <Button className="mt-2" icon={Plus} disabled={!group || !ws} loading={add.isPending}
        onClick={() => { setErr(null); add.mutate(undefined, { onSuccess: () => { setGroup(""); maps.refetch(); }, onError: (e: any) => setErr(e.message) }); }}>Map group</Button>
      {err && <p role="alert" className="mt-2 text-[12.5px] text-red-700">{err}</p>}
      <div className="mt-4 rounded-xl bg-slate-50 p-3.5 text-[13px]">
        <div className="mb-1 flex items-center gap-1.5 font-semibold text-ink-900"><ShieldCheck className="h-4 w-4 text-brand-600" />Automatic provisioning (SCIM 2.0)</div>
        <p className="text-ink-600">In your identity provider's enterprise app, set the tenant URL to <code className="break-all">{base}</code> and paste a directory-sync token. People it removes are signed out and lose access at once.</p>
        <Button className="mt-2" icon={KeyRound} loading={mint.isPending} onClick={() => mint.mutate(undefined, { onSuccess: (r: any) => setToken(r.token), onError: (e: any) => setErr(e.message) })}>Create directory-sync token</Button>
        {token && <div className="mt-2 break-all rounded-lg bg-amber-50 p-2.5 text-[12.5px] text-amber-800">Copy it now, it won't be shown again (valid 1 year, SCIM only):<br /><code>{token}</code></div>}
      </div>
    </Card>
  );
}

export function PowerBICard({ workspace }: { workspace: string }) {
  const url = `${window.location.origin}/odata/${encodeURIComponent(workspace)}/`;
  return (
    <Card title="Power BI & Excel" subtitle="Read this workspace's datasets live, refreshed on your schedule">
      <ol className="list-decimal space-y-1.5 pl-5 text-[13px] text-ink-700">
        <li>Create an API token with the <b>read</b> scope (Your API tokens).</li>
        <li>Power BI Desktop: <b>Get data → OData feed</b>; Excel: <b>Data → Get Data → From OData Feed</b>.</li>
        <li>URL <code className="break-all">{url}</code>, then <b>Basic</b>: any user name, the token as the password.</li>
      </ol>
      <div className="mt-3 flex flex-wrap gap-2">
        <a className="inline-flex items-center gap-1.5 rounded-lg border border-line px-3 py-1.5 text-[13px] font-medium hover:bg-slate-50"
          href={`/api/workspaces/${encodeURIComponent(workspace)}/powerbi.pbids`} onClick={(e) => { if (!auth.signedIn) e.preventDefault(); }}><Download className="h-4 w-4" />Power BI connection file (.pbids)</a>
      </div>
      <p className="mt-2 text-[12px] text-ink-500">Personal-data columns stay masked for people who may not see them. Every refresh is in the audit log.</p>
    </Card>
  );
}

export { dateTime };
