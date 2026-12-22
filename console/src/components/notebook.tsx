import { Fragment, useEffect, useRef, type ReactNode } from "react";
import type { Output } from "../lib/kernel";

/** Jupyter outputs. HTML (DataFrames, reports) renders in a sandboxed frame with scripts off. */
export function Outputs({ outputs }: { outputs: Output[] }) {
  if (!outputs?.length) return null;
  return <div className="space-y-1.5">{outputs.map((o, i) => <OutputView key={i} o={o} />)}</div>;
}

function OutputView({ o }: { o: Output }) {
  if (o.output_type === "stream") {
    return <pre className={`whitespace-pre-wrap break-words font-mono text-[12.5px] ${o.name === "stderr" ? "rounded bg-red-50/60 px-2 py-1 text-red-800" : "text-ink-900"}`}>{o.text}</pre>;
  }
  if (o.output_type === "error") {
    return <pre className="overflow-x-auto whitespace-pre-wrap rounded-lg bg-red-50 p-2.5 font-mono text-[12px] text-red-800">{(o.traceback?.length ? o.traceback.join("\n") : `${o.ename}: ${o.evalue}`)}</pre>;
  }
  const d = o.data || {};
  if (d["image/png"]) return <img alt="output" className="max-w-full rounded" src={`data:image/png;base64,${d["image/png"]}`} />;
  if (d["image/jpeg"]) return <img alt="output" className="max-w-full rounded" src={`data:image/jpeg;base64,${d["image/jpeg"]}`} />;
  if (d["image/svg+xml"]) return <img alt="output" className="max-w-full rounded" src={`data:image/svg+xml;charset=utf-8,${encodeURIComponent(d["image/svg+xml"])}`} />;
  if (d["text/html"]) return <HtmlFrame html={d["text/html"]} />;
  if (d["text/markdown"]) return <Markdown text={d["text/markdown"]} />;
  if (d["application/json"]) return <pre className="overflow-x-auto font-mono text-[12.5px]">{JSON.stringify(d["application/json"], null, 2)}</pre>;
  if (d["text/plain"]) return <pre className="overflow-x-auto whitespace-pre-wrap font-mono text-[12.5px] text-ink-900">{d["text/plain"]}</pre>;
  return null;
}

function HtmlFrame({ html }: { html: string }) {
  const ref = useRef<HTMLIFrameElement>(null);
  const doc = `<!doctype html><html><head><meta charset="utf-8"><style>
    body{margin:0;font:12.5px/1.45 Inter,system-ui,sans-serif;color:#0f172a}
    table{border-collapse:collapse;font-size:12px} th,td{border-bottom:1px solid #e6eaf2;padding:4px 8px;text-align:right}
    th{background:#f8fafc;font-weight:600} tr:hover td{background:#f8fafc}</style></head><body>${html}</body></html>`;
  const fit = () => {
    const f = ref.current;
    try { if (f?.contentDocument?.body) f.style.height = `${Math.min(520, f.contentDocument.body.scrollHeight + 4)}px`; } catch { /* cross-origin: keep default */ }
  };
  useEffect(fit);
  // allow-same-origin without allow-scripts: no script can run; the Console can still measure the height.
  return <iframe ref={ref} title="output" sandbox="allow-same-origin" srcDoc={doc} onLoad={fit} className="block w-full rounded border-0" style={{ height: 160 }} />;
}

/** A small, safe Markdown renderer (headings, emphasis, code, lists, links, quotes, rules): no raw HTML. */
export function Markdown({ text }: { text: string }) {
  const lines = (text || "").replace(/\r/g, "").split("\n");
  const out: ReactNode[] = [];
  let i = 0;
  while (i < lines.length) {
    const l = lines[i];
    if (/^```/.test(l)) {
      const body: string[] = [];
      i++;
      while (i < lines.length && !/^```/.test(lines[i])) body.push(lines[i++]);
      i++;
      out.push(<pre key={out.length} className="my-2 overflow-x-auto rounded-lg bg-slate-50 p-2.5 font-mono text-[12.5px]">{body.join("\n")}</pre>);
      continue;
    }
    const h = /^(#{1,6})\s+(.*)$/.exec(l);
    if (h) {
      const size = ["text-[22px]", "text-[19px]", "text-[16.5px]", "text-[15px]", "text-[14px]", "text-[13.5px]"][h[1].length - 1];
      out.push(<div key={out.length} className={`mb-1.5 mt-2 font-bold ${size}`}>{inline(h[2])}</div>);
      i++; continue;
    }
    if (/^(-{3,}|\*{3,})\s*$/.test(l)) { out.push(<hr key={out.length} className="my-3 border-line" />); i++; continue; }
    if (/^\s*([-*+]|\d+\.)\s+/.test(l)) {
      const ordered = /^\s*\d+\./.test(l);
      const items: string[] = [];
      while (i < lines.length && /^\s*([-*+]|\d+\.)\s+/.test(lines[i])) items.push(lines[i++].replace(/^\s*([-*+]|\d+\.)\s+/, ""));
      const L = ordered ? "ol" : "ul";
      out.push(<L key={out.length} className={`my-1.5 ml-5 space-y-0.5 ${ordered ? "list-decimal" : "list-disc"}`}>{items.map((t, j) => <li key={j}>{inline(t)}</li>)}</L>);
      continue;
    }
    if (/^>\s?/.test(l)) {
      const q: string[] = [];
      while (i < lines.length && /^>\s?/.test(lines[i])) q.push(lines[i++].replace(/^>\s?/, ""));
      out.push(<blockquote key={out.length} className="my-2 border-l-4 border-line pl-3 text-ink-700">{inline(q.join(" "))}</blockquote>);
      continue;
    }
    if (!l.trim()) { i++; continue; }
    const para: string[] = [];
    while (i < lines.length && lines[i].trim() && !/^(#{1,6}\s|```|>|\s*([-*+]|\d+\.)\s)/.test(lines[i])) para.push(lines[i++]);
    out.push(<p key={out.length} className="my-1.5 leading-relaxed">{inline(para.join(" "))}</p>);
  }
  return <div className="text-[14px] text-ink-900">{out}</div>;
}

function inline(s: string): ReactNode {
  const parts: ReactNode[] = [];
  const re = /(`[^`]+`)|(\*\*[^*]+\*\*)|(\*[^*\s][^*]*\*|(?<![A-Za-z0-9])_[^_\s][^_]*_(?![A-Za-z0-9]))|(\[[^\]]+\]\((https?:\/\/[^)\s]+)\))/g;
  let last = 0;
  let m: RegExpExecArray | null;
  while ((m = re.exec(s))) {
    if (m.index > last) parts.push(s.slice(last, m.index));
    const t = m[0];
    if (m[1]) parts.push(<code key={m.index} className="rounded bg-slate-100 px-1 font-mono text-[12.5px]">{t.slice(1, -1)}</code>);
    else if (m[2]) parts.push(<b key={m.index}>{t.slice(2, -2)}</b>);
    else if (m[3]) parts.push(<i key={m.index}>{t.slice(1, -1)}</i>);
    else if (m[4]) { const label = t.slice(1, t.indexOf("]")); parts.push(<a key={m.index} href={m[5]} target="_blank" rel="noreferrer noopener" className="text-brand-700 underline">{label}</a>); }
    last = m.index + t.length;
  }
  if (last < s.length) parts.push(s.slice(last));
  return <Fragment>{parts}</Fragment>;
}

const PY_KW = new Set("False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield match case".split(" "));
const PY_BI = new Set("print len range enumerate zip map filter sorted reversed list dict set tuple str int float bool type isinstance hasattr getattr open sum min max abs round any all super self cls display".split(" "));
const PY_TOKEN = /(#[^\n]*)|((?:\b[rRbBuUfF]{1,2})?(?:"""[\s\S]*?(?:"""|$)|'''[\s\S]*?(?:'''|$)|"(?:\\.|[^"\\\n])*"?|'(?:\\.|[^'\\\n])*'?))|(@[\w.]+)|(\b\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?j?\b)|([A-Za-z_]\w*)/g;
const esc = (t: string) => t.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

/** Python source as HTML with token classes (tok-kw, tok-str, ...). Everything is escaped. */
export function highlightPython(src: string): string {
  let out = "", last = 0, prev = "";
  for (const m of src.matchAll(PY_TOKEN)) {
    const at = m.index ?? 0, t = m[0];
    out += esc(src.slice(last, at));
    last = at + t.length;
    let cls = "";
    if (m[1]) cls = "tok-com";
    else if (m[2]) cls = "tok-str";
    else if (m[3]) cls = "tok-dec";
    else if (m[4]) cls = "tok-num";
    else if (PY_KW.has(t)) cls = "tok-kw";
    else if (prev === "def" || prev === "class") cls = "tok-fn";
    else if (PY_BI.has(t)) cls = "tok-bi";
    else if (src[last] === "(") cls = "tok-call";
    if (m[5]) prev = t;
    out += cls ? `<span class="${cls}">${esc(t)}</span>` : esc(t);
  }
  return out + esc(src.slice(last)) + "\n";
}

/** A code editor: a monospace textarea that grows, with Tab indentation, Jupyter keyboard shortcuts and
 *  (for code) Python syntax colours drawn underneath the text. */
export function CodeArea({ value, onChange, onRun, onRunNext, onComplete, placeholder, autoFocus, minRows = 2, readOnly, highlight }: {
  value: string; onChange: (v: string) => void; onRun?: () => void; onRunNext?: () => void;
  onComplete?: (code: string, cursor: number, apply: (start: number, end: number, text: string) => void) => void;
  placeholder?: string; autoFocus?: boolean; minRows?: number; readOnly?: boolean; highlight?: boolean;
}) {
  const ref = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    const t = ref.current;
    if (t) { t.style.height = "auto"; t.style.height = `${Math.max(t.scrollHeight, minRows * 20)}px`; }
  }, [value, minRows]);
  const apply = (start: number, end: number, text: string) => {
    const next = value.slice(0, start) + text + value.slice(end);
    onChange(next);
    requestAnimationFrame(() => { const t = ref.current; if (t) { t.focus(); t.selectionStart = t.selectionEnd = start + text.length; } });
  };
  const text = "m-0 whitespace-pre-wrap break-words font-mono text-[13px] leading-5 [tab-size:4]";
  return (
    <div className="relative">
      {highlight && <pre aria-hidden className={`code-hl pointer-events-none absolute inset-0 overflow-hidden text-ink-900 ${text}`} dangerouslySetInnerHTML={{ __html: highlightPython(value) }} />}
      <textarea ref={ref} value={value} readOnly={readOnly} autoFocus={autoFocus} placeholder={placeholder} spellCheck={false}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={(e) => {
          const t = e.currentTarget;
          if (e.key === "Enter" && e.shiftKey && onRunNext) { e.preventDefault(); onRunNext(); return; }
          if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && onRun) { e.preventDefault(); onRun(); return; }
          if (e.key === "Tab" && !e.shiftKey) {
            e.preventDefault();
            const before = value.slice(0, t.selectionStart);
            if (onComplete && t.selectionStart === t.selectionEnd && /[\w.]$/.test(before)) { onComplete(value, t.selectionStart, apply); return; }
            apply(t.selectionStart, t.selectionEnd, "    ");
          }
        }}
        className={`relative block w-full resize-none bg-transparent outline-none placeholder:text-ink-400 ${text} ${highlight ? "text-transparent caret-ink-900 selection:bg-brand-200/70" : "text-ink-900"}`} />
    </div>
  );
}
