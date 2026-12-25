import { createContext, useContext, useEffect, useState, type ReactNode } from "react";

type Me = { id: string; name?: string; email?: string; subject: string; is_admin: boolean; workspaces: Record<string, string>;
  mfa_enrolled?: boolean; mfa?: boolean; mfa_required?: boolean;
  sample_workspaces?: string[] };
type Ctx = { workspace: string; setWorkspace: (w: string) => void; me: Me | null; role: string | null; days: number; setDays: (d: number) => void;
  isSample: (w: string) => boolean };

const WorkspaceContext = createContext<Ctx>({ workspace: "", setWorkspace: () => {}, me: null, role: null, days: 7, setDays: () => {},
  isSample: () => false });

// Only a workspace the person picked themselves is remembered (an older key could hold one that was opened by default).
const KEY = "mlp_workspace_choice";

/** Your own workspaces first; sample data (the demo) only when there's nothing else, or when you chose it. */
export function defaultWorkspace(names: string[], samples: string[], saved: string): string {
  if (saved && names.includes(saved)) return saved;
  return names.find((n) => !samples.includes(n)) || names[0] || "";
}

export function WorkspaceProvider({ me, children }: { me: Me; children: ReactNode }) {
  const names = Object.keys(me.workspaces || {});
  const samples = me.sample_workspaces || [];
  const saved = (() => { try { return localStorage.getItem(KEY) || ""; } catch { return ""; } })();
  const [workspace, setWs] = useState(defaultWorkspace(names, samples, saved));
  const [days, setDays] = useState(7);
  useEffect(() => { if (!workspace && names.length) setWs(defaultWorkspace(names, samples, "")); }, [names.join(","), workspace]);
  const setWorkspace = (w: string) => { setWs(w); try { localStorage.setItem(KEY, w); } catch { /* ignore */ } };
  return (
    <WorkspaceContext.Provider value={{ workspace, setWorkspace, me, role: me.workspaces?.[workspace] || null, days, setDays,
      isSample: (w: string) => samples.includes(w) }}>
      {children}
    </WorkspaceContext.Provider>
  );
}

export const useWorkspace = () => useContext(WorkspaceContext);
