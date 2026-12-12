// A Jupyter kernel on the Hub (one per notebook, one per user's console): start it, run code with
// live output (polling), interrupt, restart, shut down, complete.
import { useCallback, useEffect, useRef, useState } from "react";
import { api, wsPath } from "./api";
import { useWorkspace } from "./workspace";

export type Output = { output_type: string; name?: string; text?: string; data?: Record<string, string>; ename?: string; evalue?: string; traceback?: string[]; execution_count?: number };
export type Execution = { id: string; status: "queued" | "running" | "ok" | "error" | "aborted"; outputs: Output[]; execution_count: number | null; seconds: number | null };
export type KernelState = "off" | "starting" | "idle" | "busy" | "dead" | "error";

export function useKernel(key: string | null, initial?: { id: string } | null) {
  const { workspace } = useWorkspace();
  const [sid, setSid] = useState<string | null>(initial?.id || null);
  const [state, setState] = useState<KernelState>(initial ? "idle" : "off");
  const [error, setError] = useState<string | null>(null);
  const running = useRef(0);
  const sidRef = useRef<string | null>(initial?.id || null);
  useEffect(() => { sidRef.current = sid; }, [sid]);
  useEffect(() => { if (initial?.id && !sidRef.current) { setSid(initial.id); setState("idle"); } }, [initial?.id]);

  const start = useCallback(async (): Promise<string> => {
    if (sidRef.current) return sidRef.current;
    if (!key) throw new Error("Nothing to start");
    setState("starting"); setError(null);
    try {
      const k = await api("POST", wsPath(workspace, "/kernels"), { key });
      sidRef.current = k.id; setSid(k.id); setState("idle");
      return k.id;
    } catch (e: any) { setState("error"); setError(e.message); throw e; }
  }, [key, workspace]);

  const execute = useCallback(async (code: string, onUpdate?: (ex: Execution) => void): Promise<Execution> => {
    const id = await start();
    running.current += 1; setState("busy");
    try {
      let ex: Execution = await api("POST", `/api/kernels/${id}/execute`, { code });
      onUpdate?.(ex);
      let wait = 150;
      while (ex.status === "queued" || ex.status === "running") {
        await new Promise((r) => setTimeout(r, wait));
        wait = Math.min(800, wait + 100);
        try {
          ex = await api("GET", `/api/kernels/${id}/executions/${ex.id}`);
        } catch (e: any) {
          if (e.status === 404) { sidRef.current = null; setSid(null); setState("dead"); setError("The kernel stopped. Run a cell to start a new one."); }
          throw e;
        }
        onUpdate?.(ex);
      }
      return ex;
    } finally {
      running.current -= 1;
      if (sidRef.current) setState(running.current > 0 ? "busy" : "idle");
    }
  }, [start]);

  const action = useCallback(async (a: "interrupt" | "restart" | "shutdown") => {
    const id = sidRef.current;
    if (!id) return;
    if (a === "restart") setState("starting");
    await api("POST", `/api/kernels/${id}/${a}`);
    if (a === "shutdown") { sidRef.current = null; setSid(null); setState("off"); }
    else if (a === "restart") setState("idle");
  }, []);

  const complete = useCallback(async (code: string, cursor: number): Promise<{ matches: string[]; cursor_start: number; cursor_end: number }> => {
    const id = sidRef.current;
    if (!id) return { matches: [], cursor_start: cursor, cursor_end: cursor };
    return api("POST", `/api/kernels/${id}/complete`, { code, cursor });
  }, []);

  return { sid, state, error, start, execute, action, complete };
}
