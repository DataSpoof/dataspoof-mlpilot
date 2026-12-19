import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { useQueryClient } from "@tanstack/react-query";
import { Folder, FolderPlus, LayoutGrid, List, Lock, Plus, RotateCcw, Star, Users, Wand2 } from "lucide-react";
import { Avatar, Badge, Button, Card, cx, Empty, ErrorBox, Loading } from "../../components/ui";
import { Field, inputCls, Modal, RowMenu, SearchInput, Toast, Toggle } from "../../components/controls";
import { Spark } from "../../components/bi";
import { api, useHub } from "../../lib/api";
import { useWorkspace } from "../../lib/workspace";
import { ago, dateTime } from "../../lib/format";
import { biPath, type DashCard, useBiDataset } from "../../lib/bi";
import { BiPage, DatasetPicker } from "./common";
import { RawAndCleanedModal, StagePill } from "./stage";

type Folders = { system: { id: string; name: string; count: number }[]; folders: { id: string; name: string; count: number }[]; owners: { id: string; name?: string }[] };

export default function BiDashboards() {
  const { workspace } = useWorkspace();
  const qc = useQueryClient();
  const ds = useBiDataset();
  const [folder, setFolder] = useState("all");
  const [q, setQ] = useState("");
  const [sort, setSort] = useState("modified");
  const [owner, setOwner] = useState("");
  const [layout, setLayout] = useState<"grid" | "list">("grid");
  const [sel, setSel] = useState<string | null>(null);
  const [creating, setCreating] = useState(false);
  const [pairing, setPairing] = useState(false);
  const [toast, setToast] = useState<{ text: string; tone: "green" | "red" } | null>(null);
  const folders = useHub<Folders>("/api/workspaces/{ws}/autobi/folders");
  const list = useHub<DashCard[]>("/api/workspaces/{ws}/autobi/dashboards", { folder, q: q.trim() || undefined, sort, owner: owner || undefined });
  const rows = list.data || [];
  useEffect(() => { if (rows.length && !rows.some((r) => r.id === sel)) setSel(rows[0].id); }, [rows.map((r) => r.id).join()]);
  const refresh = () => qc.invalidateQueries({ queryKey: ["hub"] });
  const act = async (fn: () => Promise<any>, ok?: string) => {
    try { const r = await fn(); refresh(); if (ok) setToast({ text: ok, tone: "green" }); return r; } catch (e: any) { setToast({ text: e.message, tone: "red" }); }
  };
  const newFolder = async () => {
    const name = window.prompt("Folder name");
    if (name?.trim()) await act(() => api("POST", biPath(workspace, "/folders"), { name: name.trim() }), `Folder ${name.trim()} created`);
  };
  const selected = rows.find((r) => r.id === sel) || null;

  return (
    <BiPage actions={<><DatasetPicker ds={ds} /><Button icon={Wand2} onClick={() => setPairing(true)} disabled={!ds.id}>Raw + cleaned</Button><Button variant="primary" icon={Plus} onClick={() => setCreating(true)} disabled={!ds.id}>New Dashboard</Button></>}>
      <div className="grid gap-4 xl:grid-cols-[220px_minmax(0,1fr)_330px]">
        <Card title="Folders" action={<button aria-label="New folder" title="New folder" onClick={newFolder} className="press rounded-md p-1 text-brand-600 hover:bg-brand-50"><FolderPlus className="h-4 w-4" /></button>} bodyClass="pt-2">
          <nav className="space-y-0.5 text-[13.5px]">
            {[...(folders.data?.system || []), ...(folders.data?.folders || [])].map((f, i) => (
              <button key={f.id} onClick={() => setFolder(f.id)}
                className={cx("press flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left", folder === f.id ? "bg-brand-50 font-semibold text-brand-700" : "text-ink-700 hover:bg-slate-50",
                  i === (folders.data?.system.length || 0) && "mt-2")}>
                {i < (folders.data?.system.length || 0) ? (f.id === "favorites" ? <Star className="h-4 w-4" /> : f.id === "shared" ? <Users className="h-4 w-4" /> : <LayoutGrid className="h-4 w-4" />) : <Folder className="h-4 w-4" />}
                <span className="min-w-0 flex-1 truncate">{f.name}</span><span className="text-[12px] text-ink-500">{f.count}</span>
              </button>
            ))}
          </nav>
        </Card>

        <div className="min-w-0">
          <div className="mb-3 flex flex-wrap items-center gap-2">
            <SearchInput value={q} onChange={setQ} placeholder="Search dashboards, tags…" />
            <select aria-label="Owner" value={owner} onChange={(e) => setOwner(e.target.value)} className="h-9 rounded-lg border border-line bg-white px-2 text-[13px] shadow-sm">
              <option value="">All owners</option>{(folders.data?.owners || []).map((o) => <option key={o.id} value={o.id}>{o.name || o.id}</option>)}</select>
            <select aria-label="Sort" value={sort} onChange={(e) => setSort(e.target.value)} className="h-9 rounded-lg border border-line bg-white px-2 text-[13px] shadow-sm">
              <option value="modified">Last updated</option><option value="name">Name</option><option value="created">Created</option></select>
            <div className="ml-auto flex rounded-lg border border-line bg-white p-0.5 shadow-sm" role="radiogroup" aria-label="Layout">
              {(["grid", "list"] as const).map((l) => <button key={l} role="radio" aria-checked={layout === l} aria-label={l === "grid" ? "Grid" : "List"} onClick={() => setLayout(l)}
                className={cx("press grid h-7 w-8 place-items-center rounded-md", layout === l ? "bg-brand-600 text-white" : "text-ink-700 hover:bg-slate-50")}>{l === "grid" ? <LayoutGrid className="h-4 w-4" /> : <List className="h-4 w-4" />}</button>)}
            </div>
          </div>
          {list.error ? <ErrorBox error={list.error} /> : list.isLoading ? <Loading /> : !rows.length ? <Empty>No dashboards here yet. Create one, or add a chart from Ask MLPilot AI.</Empty> : (
            <div className={cx(layout === "grid" ? "grid gap-3 sm:grid-cols-2 2xl:grid-cols-3" : "space-y-2")}>
              {rows.map((d) => <DashTile key={d.id} d={d} layout={layout} active={d.id === sel} onSelect={() => setSel(d.id)}
                onStar={() => act(() => api("POST", `/api/autobi/dashboards/${d.id}/star`))}
                onDuplicate={() => act(() => api("POST", `/api/autobi/dashboards/${d.id}/duplicate`, {}), `Copied ${d.name}`)}
                onDelete={() => { if (window.confirm(`Delete the dashboard "${d.name}"? Its versions go with it.`)) act(() => api("DELETE", `/api/autobi/dashboards/${d.id}`), "Dashboard deleted"); }} />)}
            </div>
          )}
        </div>

        {selected ? <Detail d={selected} folders={(folders.data?.folders || []).map((f) => f.name)} act={act} /> : <Card title="Details"><Empty>Select a dashboard.</Empty></Card>}
      </div>
      <RawAndCleanedModal open={pairing} onClose={() => setPairing(false)} datasetId={ds.id}
        datasetLabel={ds.datasets.find((x) => x.id === ds.id)?.name} />
      <NewDashboard open={creating} onClose={() => setCreating(false)} datasetId={ds.id} folders={(folders.data?.folders || []).map((f) => f.name)} />
      <Toast message={toast?.text || null} tone={toast?.tone} onClose={() => setToast(null)} />
    </BiPage>
  );
}

function Preview({ d }: { d: DashCard }) {
  const k = d.preview?.kpis || [];
  const t = (d.preview?.tiles || []).filter((x) => x.values?.length > 1).slice(0, 2);
  return (
    <div className="rounded-lg bg-slate-50 p-2">
      <div className="grid grid-cols-2 gap-1.5">
        {k.slice(0, 4).map((x, i) => (
          <div key={i} className="min-w-0 rounded-md bg-white px-2 py-1"><div className="truncate text-[10.5px] text-ink-500">{x.label}</div>
            <div className="flex items-center justify-between gap-1"><span className="truncate text-[13px] font-bold text-ink-900">{x.display}</span>
              {x.change != null && <span className={cx("text-[10.5px] font-semibold", x.good === false ? "text-red-600" : "text-green-600")}>{x.change >= 0 ? "▲" : "▼"}{Math.abs(x.change * 100).toFixed(0)}%</span>}</div></div>
        ))}
      </div>
      {t.length > 0 && <div className="mt-1.5 flex gap-1.5">{t.map((x, i) => <div key={i} className="min-w-0 flex-1 rounded-md bg-white px-1.5 pt-1"><Spark values={x.values} width={140} height={34} color={i ? "#8b5cf6" : "#2563eb"} /></div>)}</div>}
    </div>
  );
}

function DashTile({ d, layout, active, onSelect, onStar, onDuplicate, onDelete }: { d: DashCard; layout: "grid" | "list"; active: boolean; onSelect: () => void;
  onStar: () => void; onDuplicate: () => void; onDelete: () => void }) {
  const nav = useNavigate();
  const star = (
    <button aria-label={d.starred ? "Remove from favorites" : "Add to favorites"} aria-pressed={d.starred} onClick={(e) => { e.stopPropagation(); onStar(); }}
      className={cx("press rounded-md p-1", d.starred ? "text-amber-500" : "text-ink-400 hover:text-amber-500")}><Star className={cx("h-4 w-4", d.starred && "fill-current")} /></button>
  );
  const menu = <RowMenu items={[{ label: "Open", onClick: () => nav(`/autobi/dashboards/${d.id}`) }, { label: "Duplicate", onClick: onDuplicate }, { label: "Delete", danger: true, disabled: !d.mine && !d.can_edit, onClick: onDelete }]} />;
  if (layout === "list") {
    return (
      <div onClick={onSelect} className={cx("flex cursor-pointer items-center gap-3 rounded-xl border bg-white px-3 py-2.5 shadow-card", active ? "border-brand-400 ring-1 ring-brand-200" : "border-line hover:border-slate-300")}>
        {star}
        <div className="min-w-0 flex-1"><Link to={`/autobi/dashboards/${d.id}`} onClick={(e) => e.stopPropagation()} className="truncate font-semibold text-ink-900 hover:text-brand-600">{d.name}</Link>
          <div className="truncate text-[12px] text-ink-500">{d.folder || "No folder"} · {d.tiles} charts · {d.owner?.name} · updated {ago(d.updated_at)}</div></div>
        <StagePill stage={d.stage} className="hidden sm:inline-flex" />
        <div className="hidden gap-1 md:flex">{d.tags.slice(0, 3).map((t) => <Badge key={t} tone="gray">{t}</Badge>)}</div>
        {d.access === "private" && <Lock className="h-4 w-4 text-ink-400" aria-label="Private" />}
        {menu}
      </div>
    );
  }
  return (
    <div onClick={onSelect} className={cx("flex cursor-pointer flex-col rounded-xl border bg-white p-3 shadow-card", active ? "border-brand-400 ring-1 ring-brand-200" : "border-line hover:border-slate-300")}>
      <div className="relative"><Preview d={d} />{d.stage && <StagePill stage={d.stage} className="absolute right-2 top-2 shadow-sm" />}</div>
      <div className="mt-2 flex items-start gap-1">
        <div className="min-w-0 flex-1">
          <Link to={`/autobi/dashboards/${d.id}`} onClick={(e) => e.stopPropagation()} className="block truncate text-[14.5px] font-semibold text-ink-900 hover:text-brand-600">{d.name}</Link>
          <div className="truncate text-[12px] text-ink-500">{d.folder || "No folder"} · {d.tiles} charts</div>
        </div>
        {star}{menu}
      </div>
      <div className="mt-1.5 flex flex-wrap gap-1">{d.tags.slice(0, 3).map((t) => <Badge key={t} tone="gray">{t}</Badge>)}{d.access === "private" && <Badge tone="amber"><Lock className="h-3 w-3" />Private</Badge>}</div>
      <div className="mt-2 flex items-center gap-1.5 text-[12px] text-ink-500"><Avatar name={d.owner?.name} size={20} /><span className="truncate">{d.owner?.name}</span><span className="ml-auto whitespace-nowrap">{ago(d.updated_at)}</span></div>
    </div>
  );
}

function Detail({ d, folders, act }: { d: DashCard; folders: string[]; act: (fn: () => Promise<any>, ok?: string) => Promise<any> }) {
  const versions = useHub<{ version: number; current: boolean; at: string; tiles: number; by: any; note?: string }[]>(`/api/autobi/dashboards/${d.id}/versions`);
  const [tag, setTag] = useState("");
  const [share, setShare] = useState("");
  const patch = (body: any, ok?: string) => act(() => api("PATCH", `/api/autobi/dashboards/${d.id}`, body), ok);
  const canAdmin = d.mine;      // access and sharing: the owner (or a workspace admin, checked by the server)
  return (
    <Card title="Details" className="xl:sticky xl:top-[76px] xl:self-start" action={<Link to={`/autobi/dashboards/${d.id}`} className="text-[13px] font-semibold text-brand-600 hover:underline">Open</Link>}>
      <div className="space-y-3 text-[13px]">
        <div><div className="text-[16px] font-bold text-ink-900">{d.name}</div>{d.description && <p className="mt-0.5 text-ink-500">{d.description}</p>}</div>
        <dl className="grid grid-cols-[110px_1fr] gap-x-2 gap-y-1.5">
          <dt className="text-ink-500">Owner</dt><dd className="flex items-center gap-1.5 font-medium"><Avatar name={d.owner?.name} size={18} />{d.owner?.name}</dd>
          <dt className="text-ink-500">Dataset</dt><dd className="flex flex-wrap items-center gap-1.5 font-medium">{d.dataset ? `${d.dataset.name} v${d.dataset.version}` : "–"}<StagePill stage={d.stage} /></dd>
          <dt className="text-ink-500">Folder</dt><dd>
            <select aria-label="Folder" disabled={!d.can_edit} value={d.folder || ""} onChange={(e) => patch({ folder: e.target.value || "" }, "Moved")} className="rounded-md border border-line bg-white px-1.5 py-0.5">
              <option value="">No folder</option>{folders.map((f) => <option key={f}>{f}</option>)}</select></dd>
          <dt className="text-ink-500">Version</dt><dd className="font-medium">v{d.version}</dd>
          <dt className="text-ink-500">Created</dt><dd>{dateTime(d.created_at)}</dd>
          <dt className="text-ink-500">Last refreshed</dt><dd>{d.last_refreshed_at ? ago(d.last_refreshed_at) : "–"}</dd>
        </dl>
        <div className="flex items-center justify-between rounded-lg border border-line px-3 py-2">
          <div><div className="font-semibold text-ink-900">Auto Refresh</div><div className="text-[12px] text-ink-500">{d.auto_refresh_minutes ? `Every ${d.auto_refresh_minutes >= 60 ? `${d.auto_refresh_minutes / 60} h` : `${d.auto_refresh_minutes} min`}; checks its alert rules` : "Off"}</div></div>
          <div className="flex items-center gap-2">
            {!!d.auto_refresh_minutes && <select aria-label="Refresh interval" disabled={!d.can_edit} value={d.auto_refresh_minutes} onChange={(e) => patch({ auto_refresh_minutes: Number(e.target.value) })} className="rounded-md border border-line px-1 py-0.5 text-[12px]">
              {[15, 30, 60, 240, 1440].map((m) => <option key={m} value={m}>{m >= 60 ? `${m / 60} h` : `${m} min`}</option>)}</select>}
            <Toggle on={!!d.auto_refresh_minutes} disabled={!d.can_edit} label="Auto refresh" onChange={(on) => patch({ auto_refresh_minutes: on ? 60 : 0 }, on ? "Auto refresh on" : "Auto refresh off")} />
          </div>
        </div>
        <div>
          <div className="mb-1 font-semibold text-ink-900">Tags</div>
          <div className="flex flex-wrap items-center gap-1">
            {d.tags.map((t) => <span key={t} className="inline-flex items-center gap-1 rounded-md bg-slate-100 px-2 py-0.5 text-[12px] font-semibold text-slate-700">{t}
              {d.can_edit && <button aria-label={`Remove tag ${t}`} onClick={() => patch({ tags: d.tags.filter((x) => x !== t) })} className="text-slate-400 hover:text-slate-700">×</button>}</span>)}
            {d.can_edit && <form onSubmit={(e) => { e.preventDefault(); if (tag.trim()) { patch({ tags: [...d.tags, tag.trim().slice(0, 40)] }); setTag(""); } }}>
              <input value={tag} onChange={(e) => setTag(e.target.value)} placeholder="+ tag" aria-label="Add a tag" className="w-20 rounded-md border border-dashed border-line px-1.5 py-0.5 text-[12px] outline-none focus:border-brand-500" /></form>}
          </div>
        </div>
        <div>
          <div className="mb-1 font-semibold text-ink-900">Sharing</div>
          <select aria-label="Access" disabled={!canAdmin} value={d.access} onChange={(e) => patch({ access: e.target.value }, e.target.value === "private" ? "Now private" : "Visible to the workspace")}
            className="mb-1.5 w-full rounded-md border border-line bg-white px-2 py-1">
            <option value="workspace">Everyone in the workspace</option><option value="private">Only me and people I share with</option></select>
          <div className="space-y-1">{d.shared_with.map((p, i) => p && <div key={i} className="flex items-center gap-1.5"><Avatar name={p.name} size={18} /><span className="flex-1 truncate">{p.name || p.email}</span>
            {canAdmin && <button onClick={() => patch({ shared_with: d.shared_with.filter((x) => x?.id !== p.id).map((x) => x!.id) })} className="text-[12px] text-red-600 hover:underline">Remove</button>}</div>)}</div>
          {canAdmin && <form className="mt-1.5 flex gap-1.5" onSubmit={(e) => { e.preventDefault(); if (share.trim()) { patch({ shared_with: [...d.shared_with.map((x) => x!.id), share.trim()] }, "Shared"); setShare(""); } }}>
            <input value={share} onChange={(e) => setShare(e.target.value)} placeholder="Email of a workspace member" aria-label="Share with" className="min-w-0 flex-1 rounded-md border border-line px-2 py-1 outline-none focus:border-brand-500" />
            <Button type="submit" disabled={!share.trim()}>Share</Button></form>}
        </div>
        <div>
          <div className="mb-1 font-semibold text-ink-900">Versions</div>
          {versions.isLoading ? <Loading /> : (
            <ul className="max-h-48 space-y-1 overflow-y-auto">
              {(versions.data || []).map((v) => (
                <li key={v.version} className="flex items-center gap-2"><span className="w-8 font-semibold">v{v.version}</span>
                  <span className="min-w-0 flex-1 truncate text-[12px] text-ink-500" title={v.note || ""}>{v.note || "–"} · {v.by?.name || ""} · {ago(v.at)}</span>
                  {v.current ? <Badge tone="green">Current</Badge> : d.can_edit && <button onClick={() => act(() => api("POST", `/api/autobi/dashboards/${d.id}/restore`, { version: v.version }), `Restored version ${v.version}`)}
                    className="press inline-flex items-center gap-1 text-[12px] font-semibold text-brand-600 hover:underline"><RotateCcw className="h-3 w-3" />Restore</button>}</li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </Card>
  );
}

function NewDashboard({ open, onClose, datasetId, folders }: { open: boolean; onClose: () => void; datasetId: string; folders: string[] }) {
  const { workspace } = useWorkspace();
  const nav = useNavigate();
  const [name, setName] = useState("");
  const [folder, setFolder] = useState("");
  const [tags, setTags] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const go = async () => {
    setBusy(true); setErr(null);
    try {
      const d = await api<DashCard>("POST", biPath(workspace, "/dashboards"), { dataset_id: datasetId, name: name.trim(), folder: folder || undefined,
        tags: tags.split(",").map((t) => t.trim()).filter(Boolean).slice(0, 20) });
      onClose(); nav(`/autobi/dashboards/${d.id}`);
    } catch (e: any) { setErr(e.message); }
    setBusy(false);
  };
  return (
    <Modal title="New dashboard" open={open} onClose={onClose} footer={<><Button onClick={onClose}>Cancel</Button><Button variant="primary" loading={busy} disabled={!name.trim()} onClick={go}>Generate dashboard</Button></>}>
      <div className="space-y-3">
        <p className="text-[13px] text-ink-500">AutoBI reads the dataset, picks the KPIs and the most useful charts, and saves them as version 1. You can change everything afterwards.</p>
        <Field label="Name" required><input className={inputCls} value={name} onChange={(e) => setName(e.target.value)} maxLength={150} placeholder="e.g. Sales Performance" /></Field>
        <Field label="Folder"><select className={inputCls} value={folder} onChange={(e) => setFolder(e.target.value)}><option value="">No folder</option>{folders.map((f) => <option key={f}>{f}</option>)}</select></Field>
        <Field label="Tags" hint="Comma separated"><input className={inputCls} value={tags} onChange={(e) => setTags(e.target.value)} placeholder="sales, weekly" /></Field>
        {err && <div role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-[13px] text-red-700">{err}</div>}
      </div>
    </Modal>
  );
}
