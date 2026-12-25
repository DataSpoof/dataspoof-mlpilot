// API client for the MLPilot Hub. Signing in exchanges the token for an HttpOnly session cookie, so no script on
// the page can read a credential; writes also send the CSRF token from the readable mlpilot_csrf cookie.
import { useQuery, useMutation, useQueryClient, type UseQueryOptions } from "@tanstack/react-query";
import { useWorkspace } from "./workspace";

function csrf(): string {
  const m = document.cookie.match(/(?:^|; )mlpilot_csrf=([^;]+)/);
  return m ? decodeURIComponent(m[1]) : "";
}

export const auth = {
  /** True while this browser has a Hub session (the session cookie itself is HttpOnly). */
  get signedIn(): boolean { return !!csrf(); },
  /** Headers for a raw fetch() to the Hub (uploads, downloads); the cookie goes along on its own. */
  headers(): Record<string, string> { const c = csrf(); return c ? { "X-CSRF-Token": c } : {}; },
  async signIn(token: string) {
    const res = await fetch("/api/session", { method: "POST", headers: { "Content-Type": "application/json" },
                                              body: JSON.stringify({ token }) });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new ApiError(res.status, typeof data?.detail === "string" ? data.detail : "That token was not accepted");
    try { sessionStorage.removeItem("ach_token"); } catch { /* left over from older versions */ }
    return data;
  },
  clear() { fetch("/api/session", { method: "DELETE", headers: this.headers() }).catch(() => undefined); },
};

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

export async function api<T = any>(method: string, path: string, body?: unknown): Promise<T> {
  const headers: Record<string, string> = auth.headers();
  if (body !== undefined) headers["Content-Type"] = "application/json";
  let res: Response;
  try {
    res = await fetch(path, { method, headers, body: body !== undefined ? JSON.stringify(body) : undefined });
  } catch {
    // The browser says only "Failed to fetch" when the Hub doesn't answer at all (stopped, restarting, offline).
    throw new ApiError(0, "Couldn't reach the Hub: it may be restarting or stopped. Check it's running, then try again.");
  }
  if (res.status === 401) {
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
    if (res.status === 403 && /second factor/i.test(msg)) window.dispatchEvent(new CustomEvent("mlp:mfa-needed", { detail: msg }));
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
