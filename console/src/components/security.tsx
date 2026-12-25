// Security screens: deployment keys, the second-factor prompt and setup, the posture card for admins.
import { useEffect, useState } from "react";
import { KeyRound, ShieldAlert, ShieldCheck, Trash2 } from "lucide-react";
import { api, useAction, useHub, wsPath } from "../lib/api";
import { dateTime, num } from "../lib/format";
import { Badge, Button, Card, DataTable, Empty } from "./ui";
import { Field, Modal, inputCls } from "./controls";

/** Keys that can only call this deployment's endpoint. */
export function DeploymentKeys({ name }: { name: string }) {
  const keys = useHub<any[]>(`/api/workspaces/{ws}/console/deployments/${encodeURIComponent(name)}/keys`);
  const [open, setOpen] = useState(false);
  const [made, setMade] = useState<any>(null);
  const [f, setF] = useState({ name: "", days: 90, allowed_ips: "", daily_quota: "" });
  const create = useAction((_: void, ws: string) => api("POST", wsPath(ws, `/console/deployments/${encodeURIComponent(name)}/keys`), {
    name: f.name.trim(), days: Number(f.days) || 90,
    allowed_ips: f.allowed_ips.split(/[\s,]+/).filter(Boolean),
    daily_quota: f.daily_quota ? Number(f.daily_quota) : null,
  }));
  const revoke = useAction((id: string, ws: string) => api("DELETE", wsPath(ws, `/console/deployments/${encodeURIComponent(name)}/keys/${id}`)));
  const rows = keys.data || [];
  return (
    <Card title="Deployment keys" subtitle="A key calls only this endpoint, and nothing else on the Hub. Give one to each app that scores records."
      action={<Button icon={KeyRound} variant="primary" onClick={() => { setMade(null); setOpen(true); }}>New key</Button>}>
      {rows.length === 0 ? <Empty>No keys yet. Apps can use a Hub token too, but a key can't do anything else if it leaks.</Empty> : (
        <DataTable dense rows={rows} rowKey={(r: any) => r.id} columns={[
          { key: "name", header: "Name", render: (r: any) => <b>{r.name}</b> },
          { key: "prefix", header: "Key", render: (r: any) => <code className="text-[12px]">{r.prefix}…</code> },
          { key: "allowed_ips", header: "From", render: (r: any) => r.allowed_ips?.length ? r.allowed_ips.join(", ") : "anywhere" },
          { key: "used_today", header: "Today", render: (r: any) => r.daily_quota ? `${num(r.used_today)} / ${num(r.daily_quota)}` : num(r.used_today) },
          { key: "expires_at", header: "Expires", render: (r: any) => dateTime(r.expires_at) },
          { key: "last_used_at", header: "Last used", render: (r: any) => r.last_used_at ? dateTime(r.last_used_at) : "never" },
          { key: "revoked", header: "", render: (r: any) => r.revoked ? <Badge tone="gray">Revoked</Badge>
            : <Button variant="danger" icon={Trash2} loading={revoke.isPending && revoke.variables === r.id} onClick={() => revoke.mutate(r.id)}>Revoke</Button> },
        ]} />)}
      <Modal title={made ? "Copy the key now" : "New deployment key"} open={open} onClose={() => setOpen(false)}
        footer={made ? <Button variant="primary" onClick={() => setOpen(false)}>Done</Button> : <>
          <Button onClick={() => setOpen(false)}>Cancel</Button>
          <Button variant="primary" loading={create.isPending} disabled={!f.name.trim()}
            onClick={() => create.mutate(undefined, { onSuccess: (r: any) => setMade(r) })}>Create key</Button></>}>
        {made ? (
          <div className="space-y-3 text-[13px]">
            <p>It is shown only this once. Send it as <code>X-API-Key</code> (or <code>Authorization: Bearer</code>).</p>
            <code className="block select-all break-all rounded-xl bg-ink-50 p-3 text-[12px]">{made.key}</code>
          </div>
        ) : (
          <div className="space-y-3">
            <Field label="Name" required hint="Who uses it, e.g. loan-website."><input className={inputCls} value={f.name} onChange={(e) => setF({ ...f, name: e.target.value })} /></Field>
            <Field label="Valid for (days)"><input type="number" min={1} max={365} className={inputCls} value={f.days} onChange={(e) => setF({ ...f, days: Number(e.target.value) })} /></Field>
            <Field label="Allowed addresses" hint="IP addresses or ranges, e.g. 203.0.113.0/24. Empty: anywhere."><input className={inputCls} value={f.allowed_ips} onChange={(e) => setF({ ...f, allowed_ips: e.target.value })} /></Field>
            <Field label="Daily limit (records)" hint="Empty: no limit."><input type="number" min={1} className={inputCls} value={f.daily_quota} onChange={(e) => setF({ ...f, daily_quota: e.target.value })} /></Field>
            {create.error && <p className="text-[13px] text-rose-600">{create.error.message}</p>}
          </div>)}
      </Modal>
    </Card>
  );
}

/** Asks for an authenticator code when the Hub says an action needs a second factor, then confirms the session. */
export function SecondFactorPrompt() {
  const [open, setOpen] = useState(false);
  const [why, setWhy] = useState("");
  const [code, setCode] = useState("");
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    const h = (e: Event) => { setWhy((e as CustomEvent).detail || ""); setCode(""); setErr(""); setOpen(true); };
    window.addEventListener("mlp:mfa-needed", h);
    return () => window.removeEventListener("mlp:mfa-needed", h);
  }, []);
  const confirm = async () => {
    setBusy(true); setErr("");
    try { await api("POST", "/api/session/mfa", { code: code.trim() }); setOpen(false); }
    catch (e: any) { setErr(e.message); }
    setBusy(false);
  };
  return (
    <Modal title="Confirm it's you" open={open} onClose={() => setOpen(false)}
      footer={<><Button onClick={() => setOpen(false)}>Cancel</Button><Button variant="primary" loading={busy} disabled={code.trim().length < 6} onClick={confirm}>Confirm</Button></>}>
      <p className="mb-3 text-[13px] text-ink-700">{why || "This action needs a second factor."} Enter the 6-digit code from your authenticator app, then try the action again.</p>
      <input autoFocus inputMode="numeric" autoComplete="one-time-code" className={inputCls} value={code} onChange={(e) => setCode(e.target.value)}
        onKeyDown={(e) => e.key === "Enter" && code.trim().length >= 6 && confirm()} placeholder="123456" />
      {err && <p className="mt-2 text-[13px] text-rose-600">{err}</p>}
    </Modal>
  );
}

/** Set up an authenticator app for the signed-in user. */
export function SecondFactorSetup({ enrolled }: { enrolled: boolean }) {
  const [setup, setSetup] = useState<any>(null);
  const [code, setCode] = useState("");
  const [msg, setMsg] = useState("");
  const start = async () => { setMsg(""); try { setSetup(await api("POST", "/api/me/mfa/setup")); } catch (e: any) { setMsg(e.message); } };
  const enable = async () => {
    try { await api("POST", "/api/me/mfa/enable", { code: code.trim() }); setSetup(null); setMsg("Your authenticator is set up."); }
    catch (e: any) { setMsg(e.message); }
  };
  return (
    <Card title="Two-step sign-in" subtitle="Approvals and production changes can require a code from an authenticator app.">
      {enrolled && !setup ? <p className="flex items-center gap-2 text-[13px]"><ShieldCheck className="h-4 w-4 text-emerald-600" /> An authenticator app is set up for your account.</p>
        : setup ? (
          <div className="space-y-3 text-[13px]">
            <p>In your authenticator app (Google Authenticator, Microsoft Authenticator, 1Password…), add an account with this key, or open the link on your phone:</p>
            <code className="block select-all break-all rounded-xl bg-ink-50 p-3 text-[12px]">{setup.secret}</code>
            <a className="text-brand-600 underline" href={setup.otpauth_uri}>Open in an authenticator app</a>
            <Field label="Code from the app"><input inputMode="numeric" className={inputCls} value={code} onChange={(e) => setCode(e.target.value)} /></Field>
            <Button variant="primary" disabled={code.trim().length < 6} onClick={enable}>Turn on</Button>
          </div>)
          : <Button icon={KeyRound} onClick={start}>Set up an authenticator app</Button>}
      {msg && <p className="mt-2 text-[13px] text-ink-700">{msg}</p>}
    </Card>
  );
}

/** Which production controls are on (platform admins). */
export function SecurityPosture() {
  const q = useHub<any>("/api/security/posture", undefined, { retry: false });
  if (q.error || !q.data) return null;
  return (
    <Card title="Security posture" subtitle={`${q.data.score} production controls on`}>
      <ul className="space-y-2 text-[13px]">
        {q.data.controls.map((c: any) => (
          <li key={c.control} className="flex items-start gap-2">
            {c.ok ? <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" /> : <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />}
            <span><b className="capitalize">{c.control.replace(/_/g, " ")}</b>: {c.detail}</span>
          </li>))}
      </ul>
    </Card>
  );
}
