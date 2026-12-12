import { createContext, useContext, useEffect, useState, type ReactNode } from "react";

type Me = { id: string; name?: string; email?: string; subject: string; is_admin: boolean; workspaces: Record<string, string> };
type Ctx = { workspace: string; setWorkspace: (w: string) => void; me: Me | null; role: string | null; days: number; setDays: (d: number) => void };

const WorkspaceContext = createContext<Ctx>({ workspace: "", setWorkspace: () => {}, me: null, role: null, days: 7, setDays: () => {} });

const KEY = "mlp_workspace";

export function WorkspaceProvider({ me, children }: { me: Me; children: ReactNode }) {
  const names = Object.keys(me.workspaces || {});
  const saved = (() => { try { return localStorage.getItem(KEY) || ""; } catch { return ""; } })();
  const [workspace, setWs] = useState(names.includes(saved) ? saved : names[0] || "");
  const [days, setDays] = useState(7);
  useEffect(() => { if (!workspace && names[0]) setWs(names[0]); }, [names.join(","), workspace]);
  const setWorkspace = (w: string) => { setWs(w); try { localStorage.setItem(KEY, w); } catch { /* ignore */ } };
  return (
    <WorkspaceContext.Provider value={{ workspace, setWorkspace, me, role: me.workspaces?.[workspace] || null, days, setDays }}>
      {children}
    </WorkspaceContext.Provider>
  );
}

export const useWorkspace = () => useContext(WorkspaceContext);
