// API client for the MLPilot Hub. The API token lives in sessionStorage (shared with the classic UI),
// never in a URL; every request sends it as a Bearer token.
import { useQuery, useMutation, useQueryClient, type UseQueryOptions } from "@tanstack/react-query";
import { useWorkspace } from "./workspace";

const TOKEN_KEY = "ach_token";

export const auth = {
  get token(): string {
    try { return sessionStorage.getItem(TOKEN_KEY) || ""; } catch { return ""; }
  },
  set(token: string) { try { sessionStorage.setItem(TOKEN_KEY, token); } catch { /* private mode */ } },
  clear() { try { sessionStorage.removeItem(TOKEN_KEY); } catch { /* ignore */ } },
};

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

export async function api<T = any>(method: string, path: string, body?: unknown): Promise<T> {
  const headers: Record<string, string> = { Authorization: `Bearer ${auth.token}` };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  let res: Response;
  try {
    res = await fetch(path, { method, headers, body: body !== undefined ? JSON.stringify(body) : undefined });
  } catch {
    // The browser says only "Failed to fetch" when the Hub doesn't answer at all (stopped, restarting, offline).
    throw new ApiError(0, "Couldn't reach the Hub: it may be restarting or stopped. Check it's running, then try again.");
  }
  if (res.status === 401) {
    auth.clear();
    window.dispatchEvent(new Event("mlp:signed-out"));
  }
  const text = await res.text();
  let data: any = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = { detail: res.ok ? undefined : text.slice(0, 300) }; }
  if (!res.ok) {
    const d = data?.detail;
    // FastAPI validation errors: [{loc: ["body", "name"], msg: "..."}] -> "name: ..."
    const fields = Array.isArray(d) ? d.map((e: any) => `${(e.loc || []).filter((x: any) => x !== "body").join(".")}: ${e.msg}`).join("; ") : "";
    const msg = typeof d === "string" ? d : fields || (d?.message ? `${d.message}${d.failures ? ": " + d.failures.join("; ") : ""}` : res.statusText);
    throw new ApiError(res.status, msg);
  }
  return data as T;
}

function qs(params?: Record<string, unknown>): string {
  if (!params) return "";
  const p = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => { if (v !== undefined && v !== null && v !== "") p.set(k, String(v)); });
  const s = p.toString();
  return s ? `?${s}` : "";
}

/** GET a console endpoint of the current workspace, e.g. useConsole("compute", { days: 7 }). */
export function useConsole<T = any>(endpoint: string, params?: Record<string, unknown>,
                                    opts?: Partial<UseQueryOptions<T>>) {
  const { workspace } = useWorkspace();
  return useQuery<T>({
    queryKey: ["console", workspace, endpoint, params],
    queryFn: () => api<T>("GET", `/api/workspaces/${encodeURIComponent(workspace)}/console/${endpoint}${qs(params)}`),
    enabled: !!workspace,
    ...opts,
  });
}

/** GET any Hub path ({ws} is replaced by the current workspace). */
export function useHub<T = any>(path: string | null, params?: Record<string, unknown>, opts?: Partial<UseQueryOptions<T>>) {
  const { workspace } = useWorkspace();
  const p = path ? path.replace("{ws}", encodeURIComponent(workspace)) : "";
  return useQuery<T>({
    queryKey: ["hub", p, params],
    queryFn: () => api<T>("GET", `${p}${qs(params)}`),
    enabled: !!workspace && !!path,
    ...opts,
  });
}

/** A write that refreshes every console view afterwards. */
export function useAction<TVars = any, TOut = any>(fn: (vars: TVars, ws: string) => Promise<TOut>) {
  const qc = useQueryClient();
  const { workspace } = useWorkspace();
  return useMutation<TOut, ApiError, TVars>({
    mutationFn: (vars) => fn(vars, workspace),
    onSettled: () => { qc.invalidateQueries({ queryKey: ["console"] }); qc.invalidateQueries({ queryKey: ["hub"] }); },
  });
}

export const wsPath = (ws: string, rest: string) => `/api/workspaces/${encodeURIComponent(ws)}${rest}`;
