"""AutoReport: reports built from a dashboard, a template or a prompt, exported as HTML, Excel or PDF.

A report is plain JSON: a title, the period, KPI cards, an executive summary, sections (a chart's rows
and a one-line finding) and the insights. Exports:

* ``to_html`` — one self-contained, printable page (inline SVG charts, no scripts, no external files);
* ``to_excel`` — a Summary sheet plus one sheet per section with its table and a native Excel chart (openpyxl);
* ``to_pdf`` — one page of summary and one page per section (matplotlib; needs ``matplotlib`` installed).
"""

from __future__ import annotations

import datetime as dt
import html
import io
import re

from .dashboard import Dashboard, render
from .insights import summary as summarize
from .semantic import SemanticModel, format_value

TEMPLATES = {
    "executive": {"name": "Executive summary", "description": "KPIs, the main trend and breakdowns, and the key findings.",
                  "questions": []},
    "sales": {"name": "Sales performance", "description": "Revenue trend, categories, regions and top products.",
              "questions": ["Monthly revenue trend", "Revenue by category", "Revenue by region", "Top 10 products by revenue"]},
    "customer": {"name": "Customer analysis", "description": "Customers over time, segments and the biggest customers.",
                 "questions": ["Monthly customers trend", "Customers by segment", "Top 10 customers by revenue"]},
    "product": {"name": "Product performance", "description": "Products and categories by revenue and units.",
                "questions": ["Top 10 products by revenue", "Top 10 products by units", "Revenue share by category"]},
    "forecast": {"name": "Forecast & anomalies", "description": "The next three periods and the unusual days.",
                 "questions": ["Forecast revenue next 3 months", "Detect anomalies"]},
    "quality": {"name": "Data quality", "description": "Completeness, duplicates and the columns with gaps.",
                "questions": []},
}


def _sections_from_tiles(rendered: dict, limit: int = 6) -> list[dict]:
    out = []
    for t in rendered.get("tiles", [])[:limit]:
        d = t.get("data") or {}
        if d.get("error"):
            continue
        out.append({"heading": t["title"], "chart": t["type"], "kind": t.get("kind", "query"), "columns": d.get("columns", []),
                    "rows": (d.get("rows") or [])[:200], "note": t.get("note") or "", "meta": d.get("meta") or {},
                    **{k: d[k] for k in ("points", "shapes") if d.get(k)}})
    return out


def build(rendered: dict, *, title: str | None = None, kind: str = "executive", sections: list | None = None,
          narrative: dict | None = None, prompt: str | None = None, quality: dict | None = None) -> dict:
    """A report from a rendered dashboard (see :func:`mlpilot.autobi.dashboard.render`)."""
    secs = sections if sections is not None else _sections_from_tiles(rendered)
    return {"title": title or rendered.get("name") or "Report", "kind": kind, "prompt": prompt,
            "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "period": rendered.get("period", {}), "currency": rendered.get("currency"),
            "kpis": [{k: c.get(k) for k in ("id", "label", "value", "display", "change", "good", "format")} for c in rendered.get("kpis", [])],
            "summary": narrative or {"text": "", "source": "none"}, "sections": secs,
            "insights": rendered.get("insights", []), "alerts": rendered.get("alerts", []),
            **({"quality": quality} if quality else {})}


def _split_prompt(prompt: str) -> list[str]:
    """``"monthly sales with top products, regional performance and anomalies"`` -> its parts."""
    p = re.sub(r"^(please\s+)?(create|make|build|generate|write|give me|prepare)\s+(an?\s+)?", "", prompt.strip(), flags=re.I)
    parts = re.split(r",|;|\band\b|\bwith\b|\bincluding\b|\bplus\b|\balso\b", p, flags=re.I)
    return [x.strip(" .") for x in parts if len(x.strip(" .")) >= 4]


def generate(df, model: SemanticModel, *, dashboard: Dashboard | None = None, template: str | None = None,
             prompt: str | None = None, title: str | None = None, filters: dict | None = None,
             use_llm: bool | None = None, client=None) -> dict:
    """Build a report: from a ``template`` (see ``TEMPLATES``), from a ``prompt`` (each part of it becomes a
    section through Ask MLPilot AI; parts it can't answer are listed, not invented), or from a ``dashboard``."""
    from .dashboard import auto_dashboard, data_quality
    from .nl import ask
    from .query import QueryError
    if dashboard is None:
        dashboard, _ = auto_dashboard(df, model=model)
    rendered = render(dashboard, df, model, filters=filters)
    kind = template or ("custom" if prompt else "executive")
    sections = None
    skipped: list[str] = []
    questions = list(TEMPLATES.get(template or "", {}).get("questions", []))
    if prompt:
        questions += _split_prompt(prompt)
    if questions:
        sections = []
        for q in questions:
            low = q.lower()
            if re.search(r"\b(insight|finding|summary|kpi|overview|highlight)s?\b", low) and not re.search(r"\bby\b|\btop\b", low):
                continue                                       # always included
            try:
                a = ask(q, df, model, filters=rendered["filters"], use_llm=use_llm, client=client)
            except QueryError:
                skipped.append(q)
                continue
            if a["data"].get("error"):
                skipped.append(q)
                continue
            sections.append({"heading": a["chart"]["title"], "chart": a["chart"]["type"], "kind": a["chart"].get("kind", "query"),
                             "columns": a["data"].get("columns", []), "rows": (a["data"].get("rows") or [])[:200],
                             "note": a["answer"], "meta": a["data"].get("meta") or {}, "question": q,
                             **{k: a["data"][k] for k in ("points", "shapes") if a["data"].get(k)}})
        if not sections and not template:
            sections = None                                    # nothing parsed: fall back to the dashboard's charts
    if template == "quality":
        sections = []
    ctx = {"rows": model.rows, "period": rendered["period"].get("label")}
    narrative = summarize([_I(i) for i in rendered.get("insights", [])], context=ctx, use_llm=use_llm, client=client)
    rep = build(rendered, title=title or (TEMPLATES[template]["name"] if template in TEMPLATES else
                                          (prompt[:80] if prompt else dashboard.name)),
                kind=kind, sections=sections, narrative=narrative, prompt=prompt,
                quality=data_quality(df) if template in ("quality", "executive", None) else None)
    if template == "quality":
        gaps = sorted([c for c in model.columns.values() if c.null_pct > 0], key=lambda c: -c.null_pct)
        rep["sections"] = [{"heading": "Missing values by column", "chart": "hbar", "kind": "query",
                            "columns": [{"name": "Column", "role": "dimension", "format": "text"},
                                        {"name": "Missing %", "role": "measure", "format": "number"}],
                            "rows": [{"Column": c.label, "Missing %": c.null_pct} for c in gaps[:30]],
                            "note": f"{len(gaps)} of {len(model.columns)} columns have missing values." if gaps else "No missing values."}]
    if skipped:
        rep["skipped"] = skipped
    from .query import plain
    return plain(rep)


class _I:                                    # insight dict -> the shape insights.summary expects
    def __init__(self, d: dict):
        self.headline, self.kind, self.evidence = d["headline"], d["kind"], d.get("evidence", {})


# ---------------------------------------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------------------------------------

_PALETTE = ["#3b5bdb", "#12b886", "#f59f00", "#e64980", "#7048e8", "#15aabf", "#fd7e14", "#82c91e"]


def _xy(section: dict):
    cols = section.get("columns") or []
    dims = [c for c in cols if c.get("role") == "dimension"]
    meas = [c for c in cols if c.get("role") == "measure"]
    return (dims[0] if dims else None), (meas[0] if meas else None)


# ---------------------------------------------------------------------------------------------------------
# the newer chart types, shared by the HTML, Excel and PDF exports
# ---------------------------------------------------------------------------------------------------------

def treemap_layout(items: list[tuple], x: float, y: float, w: float, h: float) -> list[tuple]:
    """Rectangles for ``[(key, value), ...]`` filling ``(x, y, w, h)``: split the sorted values into two halves
    of near-equal sum, along the longer side, recursively. Returns ``[(key, value, x, y, w, h), ...]``."""
    items = sorted([(k, float(v)) for k, v in items if v and v > 0], key=lambda kv: -kv[1])
    out: list[tuple] = []

    def split(part, x, y, w, h):
        if not part:
            return
        if len(part) == 1:
            out.append((part[0][0], part[0][1], x, y, w, h))
            return
        total = sum(v for _, v in part)
        acc, cut = 0.0, 1
        for i, (_, v) in enumerate(part[:-1], 1):
            if acc + v > total / 2 and i > 1:
                break
            acc += v
            cut = i
        a, b = part[:cut], part[cut:]
        fa = sum(v for _, v in a) / total
        if w >= h:
            split(a, x, y, w * fa, h)
            split(b, x + w * fa, y, w * (1 - fa), h)
        else:
            split(a, x, y, w, h * fa)
            split(b, x, y + h * fa, w, h * (1 - fa))
    split(items, x, y, w, h)
    return out


def waterfall_range(rows: list[dict]) -> tuple[float, float, bool]:
    """The value axis of a waterfall: from zero, unless the changes would be slivers on top of the totals; then
    zoomed to the part that moves (``zoomed`` is True and the chart says so)."""
    pts = [r["value"] for r in rows if r.get("type") == "total"] + \
          [v for r in rows if r.get("type") != "total" for v in (r["start"], r["end"])]
    vmin, vmax = min(pts), max(pts)
    if vmin > 0 and (vmax - vmin) < 0.5 * vmax:
        lo = max(0.0, vmin - (vmax - vmin) * 0.35)
        return lo, vmax + (vmax - lo) * 0.06, lo > 0
    return min(0.0, vmin), vmax * 1.06 if vmax > 0 else 1.0, False


def _two_series(section: dict):
    """A combo's bars and line: the first measure, then the second measure or a derived column."""
    cols = section.get("columns") or []
    meas = [c for c in cols if c.get("role") == "measure" and not c.get("derived")]
    der = [c for c in cols if c.get("derived")]
    second = meas[1] if len(meas) > 1 else (der[0] if der else None)
    return (meas[0] if meas else None), second


def _project(points: list[tuple], width: float, height: float, pad: float = 14):
    """Equirectangular projection (longitude scaled by the cosine of the middle latitude) that fits the points."""
    import math
    lats = [p[0] for p in points]
    lons = [p[1] for p in points]
    la0, la1, lo0, lo1 = min(lats), max(lats), min(lons), max(lons)
    if la1 - la0 < 4:
        la0, la1 = (la0 + la1) / 2 - 2, (la0 + la1) / 2 + 2
    if lo1 - lo0 < 4:
        lo0, lo1 = (lo0 + lo1) / 2 - 2, (lo0 + lo1) / 2 + 2
    k = math.cos(math.radians((la0 + la1) / 2))
    sx = (width - 2 * pad) / ((lo1 - lo0) * k)
    sy = (height - 2 * pad) / (la1 - la0)
    s = min(sx, sy)
    ox = pad + ((width - 2 * pad) - (lo1 - lo0) * k * s) / 2
    oy = pad + ((height - 2 * pad) - (la1 - la0) * s) / 2
    return lambda lat, lon: (ox + (lon - lo0) * k * s, oy + (la1 - lat) * s)


def _svg_special(section: dict, currency: str | None, width: int, height: int) -> str | None:
    """SVG for waterfall, box, bubble, funnel, gauge, map, treemap, combo and grouped bar sections (else None)."""
    import math
    e = html.escape
    rows = section.get("rows") or []
    kind, chart = section.get("kind", "query"), section.get("chart")
    cols = section.get("columns") or []
    fv = lambda v, f: format_value(v, f, currency)  # noqa: E731
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" role="img" '
            f'aria-label="{e(section.get("heading", "chart"))}">')
    txt = lambda x, y, s, size=10, anchor="middle", fill="#495057", weight="normal": (  # noqa: E731
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{fill}" font-weight="{weight}">{e(str(s))}</text>')
    pad_l, pad_b, pad_t = 70, 28, 12
    w, h = width - pad_l - 12, height - pad_b - pad_t
    parts = [head]

    def yaxis(lo, hi, fmt, right=False):
        for i in range(5):
            v = lo + (hi - lo) * i / 4
            yy = pad_t + h - (v - lo) / ((hi - lo) or 1) * h
            if not right:
                parts.append(f'<line x1="{pad_l}" x2="{width - 12}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="#e9ecef"/>')
            parts.append(txt(width - 8 if right else pad_l - 6, yy + 4, fv(v, fmt), anchor="start" if right else "end", fill="#868e96"))

    if kind == "waterfall":
        lo, hi, zoomed = waterfall_range(rows)
        fmt = cols[1]["format"] if len(cols) > 1 else "number"
        yaxis(lo, hi, fmt)
        sy = lambda v: pad_t + h - (v - lo) / ((hi - lo) or 1) * h  # noqa: E731
        bw = w / len(rows)
        for i, r in enumerate(rows):
            a, b = (lo, r["value"]) if r["type"] == "total" else (r["start"], r["end"])
            y0, y1 = sy(max(a, b)), sy(min(a, b))
            col = _PALETTE[0] if r["type"] == "total" else ("#12b886" if r["type"] == "increase" else "#e03131")
            parts.append(f'<rect x="{pad_l + i * bw + bw * 0.15:.1f}" y="{y0:.1f}" width="{bw * 0.7:.1f}" height="{max(y1 - y0, 1):.1f}" '
                         f'rx="2" fill="{col}"><title>{e(str(r["step"]))}: {e(fv(r["value"], fmt))}</title></rect>')
            parts.append(txt(pad_l + i * bw + bw / 2, height - 8, str(r["step"])[:12]))
        if zoomed:
            parts.append(txt(pad_l, pad_t - 2, "Axis doesn't start at zero", size=9, anchor="start", fill="#868e96"))
    elif kind == "box":
        fmt = cols[1]["format"] if len(cols) > 1 else "number"
        lo, hi = min(r["lo"] for r in rows), max(r["hi"] for r in rows)
        lo, hi = lo - (hi - lo) * 0.05, hi + (hi - lo) * 0.05
        yaxis(lo, hi, fmt)
        sy = lambda v: pad_t + h - (v - lo) / ((hi - lo) or 1) * h  # noqa: E731
        bw = w / len(rows)
        for i, r in enumerate(rows):
            cx = pad_l + i * bw + bw / 2
            parts.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{sy(r["hi"]):.1f}" y2="{sy(r["lo"]):.1f}" stroke="#868e96"/>')
            parts.append(f'<rect x="{cx - bw * 0.25:.1f}" y="{sy(r["q3"]):.1f}" width="{bw * 0.5:.1f}" height="{max(sy(r["q1"]) - sy(r["q3"]), 1):.1f}" '
                         f'fill="#dbe4ff" stroke="{_PALETTE[0]}"><title>{e(r["group"])}: median {e(fv(r["median"], fmt))}</title></rect>')
            parts.append(f'<line x1="{cx - bw * 0.25:.1f}" x2="{cx + bw * 0.25:.1f}" y1="{sy(r["median"]):.1f}" y2="{sy(r["median"]):.1f}" '
                         f'stroke="{_PALETTE[0]}" stroke-width="2"/>')
            parts.append(txt(cx, height - 8, str(r["group"])[:12]))
    elif kind == "bubble":
        meta = section.get("meta") or {}
        fm = {c["name"]: c.get("format", "number") for c in cols}
        dname = next((c["name"] for c in cols if c.get("role") == "dimension"), None)
        xk, yk, zk = meta.get("x"), meta.get("y"), meta.get("size")
        if not (dname and xk and yk and zk):
            return None
        pts = [r for r in rows if all(isinstance(r.get(k), (int, float)) for k in (xk, yk, zk))]
        if not pts:
            return None
        x0, x1 = min(r[xk] for r in pts), max(r[xk] for r in pts)
        y0, y1 = min(r[yk] for r in pts), max(r[yk] for r in pts)
        zmax = max(r[zk] for r in pts) or 1
        yaxis(y0, y1, fm[yk])
        for r in sorted(pts, key=lambda r: -r[zk]):
            cx = pad_l + 14 + (r[xk] - x0) / ((x1 - x0) or 1) * (w - 28)
            cy = pad_t + 14 + (y1 - r[yk]) / ((y1 - y0) or 1) * (h - 28)
            rad = 4 + 18 * math.sqrt(max(r[zk], 0) / zmax)
            parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad:.1f}" fill="{_PALETTE[0]}" fill-opacity="0.35" stroke="{_PALETTE[0]}">'
                         f'<title>{e(str(r[dname]))}: {e(xk)} {e(fv(r[xk], fm[xk]))}, {e(yk)} {e(fv(r[yk], fm[yk]))}, '
                         f'{e(zk)} {e(fv(r[zk], fm[zk]))}</title></circle>')
        for r in sorted(pts, key=lambda r: -r[zk])[:5]:
            cx = pad_l + 14 + (r[xk] - x0) / ((x1 - x0) or 1) * (w - 28)
            cy = pad_t + 14 + (y1 - r[yk]) / ((y1 - y0) or 1) * (h - 28)
            parts.append(txt(cx, cy + 3, str(r[dname])[:16], size=9, fill="#1a1d29"))
        parts.append(txt(pad_l + w / 2, height - 8, f"{xk} →  ·  bubble size: {zk}", fill="#868e96"))
    elif chart == "funnel":
        steps = _funnel_steps(section)
        if not steps:
            return None
        first = steps[0][1] or 1
        vmax = max(v for _, v in steps) or 1
        bh = min(34, (height - 10) / len(steps) - 6)
        for i, (lab, v) in enumerate(steps):
            bwid = max(4, (width - 260) * v / vmax)
            y = 6 + i * (bh + 6)
            parts.append(f'<rect x="{150 + (width - 260 - bwid) / 2:.1f}" y="{y:.1f}" width="{bwid:.1f}" height="{bh:.1f}" rx="3" '
                         f'fill="{_PALETTE[0]}" fill-opacity="{1 - i * 0.6 / max(len(steps) - 1, 1):.2f}"/>')
            parts.append(txt(140, y + bh / 2 + 4, lab[:22], anchor="end", fill="#1a1d29"))
            parts.append(txt(width - 100, y + bh / 2 + 4, f"{fv(v, _funnel_fmt(section))}  ({v / first * 100:.0f}%)", anchor="start"))
    elif chart == "gauge":
        mcol = next((c for c in cols if c.get("role") == "measure"), None)
        if mcol is None:
            return None
        v = rows[0].get(mcol["name"])
        meta = section.get("meta") or {}
        ref, what = (meta.get("target"), "target") if meta.get("target") else (meta.get("previous"), "previous period")
        if not isinstance(v, (int, float)):
            return None
        top = max(ref, v) * 1.15 if ref else (abs(v) * 1.25 or 1.0)     # same scale as the console's gauge
        frac = max(0.0, min(v / top, 1.0))
        cx, cy, r = width / 2, height - 40, min(width / 2 - 40, height - 70)
        def arc(f0, f1, color, sw):
            a0, a1 = math.pi * (1 - f0), math.pi * (1 - f1)
            x0, y0 = cx + r * math.cos(a0), cy - r * math.sin(a0)
            x1, y1 = cx + r * math.cos(a1), cy - r * math.sin(a1)
            return f'<path d="M{x0:.1f},{y0:.1f} A{r:.1f},{r:.1f} 0 0 1 {x1:.1f},{y1:.1f}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linecap="round"/>'
        parts.append(arc(0, 1, "#e9ecef", 18))
        if frac > 0:
            parts.append(arc(0, frac, "#12b886" if ref and v >= ref else _PALETTE[0], 18))
        if ref:                                                      # the target (or last period) as a tick
            a = math.pi * (1 - ref / top)
            parts.append(f'<line x1="{cx + (r - 14) * math.cos(a):.1f}" y1="{cy - (r - 14) * math.sin(a):.1f}" '
                         f'x2="{cx + (r + 14) * math.cos(a):.1f}" y2="{cy - (r + 14) * math.sin(a):.1f}" stroke="#1a1d29" stroke-width="3"/>')
        parts.append(txt(cx, cy - 8, fv(v, mcol.get("format", "number")), size=22, fill="#1a1d29", weight="bold"))
        if ref:
            parts.append(txt(cx, cy + 14, f"{v / ref * 100:.0f}% of the {fv(ref, mcol.get('format', 'number'))} {what}", size=11))
    elif chart == "map":
        pts_by = section.get("points") or {}
        shp = section.get("shapes")
        dcol = next((c for c in cols if c.get("role") == "dimension"), None)
        mcol = next((c for c in cols if c.get("role") == "measure"), None)
        if dcol is None or mcol is None or not (pts_by or shp):
            return None
        vals = {str(r.get(dcol["name"])): r.get(mcol["name"]) for r in rows}
        vmax = max([v for v in vals.values() if isinstance(v, (int, float))] or [1]) or 1
        allpts = [tuple(p) for p in pts_by.values()]
        if shp:
            allpts += [(lat, lon) for f in shp["features"] for ring in f["rings"] for lon, lat in ring]
        proj = _project(allpts, width, height)
        if shp:
            for f in shp["features"]:
                v = vals.get(f["value"]) if f["value"] is not None else None
                a = (0.15 + 0.8 * v / vmax) if isinstance(v, (int, float)) and v > 0 else 0
                for ring in f["rings"]:
                    d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in (proj(lat, lon) for lon, lat in ring)) + "Z"
                    parts.append(f'<path d="{d}" fill="{_PALETTE[0] if a else "#f1f3f5"}" fill-opacity="{a or 1:.2f}" stroke="#fff" '
                                 f'stroke-width="0.7"><title>{e(f["name"])}{": " + e(fv(v, mcol.get("format"))) if v is not None else ""}</title></path>')
            if shp.get("attribution"):                       # the boundaries' licence credit, on the drawing itself
                parts.append(txt(6, height - 6, "Boundaries: " + shp["attribution"][:110], size=8, anchor="start", fill="#868e96"))
        else:
            for name, (lat, lon) in sorted(pts_by.items(), key=lambda kv: -(vals.get(kv[0]) or 0)):
                v = vals.get(name)
                if not isinstance(v, (int, float)):
                    continue
                x, y = proj(lat, lon)
                rad = 3 + 16 * math.sqrt(max(v, 0) / vmax)
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rad:.1f}" fill="{_PALETTE[0]}" fill-opacity="0.45" stroke="{_PALETTE[0]}">'
                             f'<title>{e(name)}: {e(fv(v, mcol.get("format")))}</title></circle>')
                parts.append(txt(x, y - rad - 3, name[:16], size=9, fill="#1a1d29"))
    elif chart == "treemap":
        dims = [c for c in cols if c.get("role") == "dimension"]
        mcol = next((c for c in cols if c.get("role") == "measure"), None)
        if not dims or mcol is None:
            return None
        groups: dict = {}
        for r in rows:
            v = r.get(mcol["name"])
            if isinstance(v, (int, float)) and v > 0:
                groups.setdefault(str(r.get(dims[0]["name"])), []).append((str(r.get(dims[1]["name"])) if len(dims) > 1 else None, v))
        outer = treemap_layout([(g, sum(v for _, v in kids)) for g, kids in groups.items()], 2, 2, width - 4, height - 4)
        for gi, (g, gv, x, y, gw, gh) in enumerate(outer):
            color = _PALETTE[gi % len(_PALETTE)]
            inner = treemap_layout([(k, v) for k, v in groups[g]], x, y, gw, gh) if len(dims) > 1 else [(g, gv, x, y, gw, gh)]
            for k, v, ix, iy, iw, ih in inner:
                parts.append(f'<rect x="{ix:.1f}" y="{iy:.1f}" width="{iw:.1f}" height="{ih:.1f}" fill="{color}" fill-opacity="0.8" '
                             f'stroke="#fff" stroke-width="1.5"><title>{e(g)}{" · " + e(str(k)) if len(dims) > 1 else ""}: '
                             f'{e(fv(v, mcol.get("format")))}</title></rect>')
                if iw > 60 and ih > 22:
                    parts.append(txt(ix + 5, iy + 14, str(k if len(dims) > 1 else g)[:int(iw / 6)], size=10, anchor="start", fill="#fff"))
            if gw > 60 and gh > 40 and len(dims) > 1:
                parts.append(txt(x + 5, y + gh - 6, g[:int(gw / 7)], size=11, anchor="start", fill="#fff", weight="bold"))
    elif chart == "combo":
        a, b = _two_series(section)
        dcol = next((c for c in cols if c.get("role") == "dimension"), None)
        if a is None or b is None or dcol is None:
            return None
        av = [r.get(a["name"]) or 0 for r in rows[:60]]
        bv = [r.get(b["name"]) for r in rows[:60]]
        lo, hi = min(min(av), 0), max(max(av), 0) or 1
        yaxis(lo, hi, a.get("format", "number"))
        bw = w / len(av)
        sy = lambda v: pad_t + h - (v - lo) / ((hi - lo) or 1) * h  # noqa: E731
        for i, v in enumerate(av):
            parts.append(f'<rect x="{pad_l + i * bw + bw * 0.15:.1f}" y="{sy(max(v, 0)):.1f}" width="{bw * 0.7:.1f}" '
                         f'height="{max(abs(sy(v) - sy(0)), 1):.1f}" rx="2" fill="{_PALETTE[0]}" fill-opacity="0.85"/>')
        nums = [x for x in bv if isinstance(x, (int, float))]
        if nums:
            b0, b1 = min(nums), max(nums)
            sb = lambda v: pad_t + h - (v - b0) / ((b1 - b0) or 1) * h  # noqa: E731
            pts = " ".join(f"{pad_l + i * bw + bw / 2:.1f},{sb(v):.1f}" for i, v in enumerate(bv) if isinstance(v, (int, float)))
            parts.append(f'<polyline fill="none" stroke="{_PALETTE[2]}" stroke-width="2" points="{pts}"/>')
            parts.append(txt(width - 8, pad_t + 4, f"{b.get('label') or b['name']} (line)", size=9, anchor="end", fill=_PALETTE[2]))
        for i in (0, len(av) // 2, len(av) - 1):
            parts.append(txt(pad_l + i * bw + bw / 2, height - 8, str(rows[i].get(dcol["name"]))[:10]))
    elif chart == "grouped_bar":
        dims = [c for c in cols if c.get("role") == "dimension"]
        mcol = next((c for c in cols if c.get("role") == "measure"), None)
        if len(dims) < 2 or mcol is None:
            return None
        xs = list(dict.fromkeys(str(r.get(dims[0]["name"])) for r in rows))[:12]
        ss = list(dict.fromkeys(str(r.get(dims[1]["name"])) for r in rows))[:8]
        val = {(str(r.get(dims[0]["name"])), str(r.get(dims[1]["name"]))): r.get(mcol["name"]) or 0 for r in rows}
        hi = max([v for v in val.values()] + [0]) or 1
        yaxis(0, hi, mcol.get("format", "number"))
        gw = w / len(xs)
        bw = gw * 0.8 / len(ss)
        for i, x in enumerate(xs):
            for j, s in enumerate(ss):
                v = val.get((x, s), 0)
                bh = v / hi * h
                parts.append(f'<rect x="{pad_l + i * gw + gw * 0.1 + j * bw:.1f}" y="{pad_t + h - bh:.1f}" width="{bw * 0.92:.1f}" '
                             f'height="{max(bh, 0.5):.1f}" fill="{_PALETTE[j % len(_PALETTE)]}"><title>{e(x)} · {e(s)}: '
                             f'{e(fv(v, mcol.get("format")))}</title></rect>')
            parts.append(txt(pad_l + i * gw + gw / 2, height - 8, x[:12]))
    else:
        return None
    parts.append("</svg>")
    return "".join(parts)


def _funnel_steps(section: dict) -> list[tuple[str, float]]:
    cols = section.get("columns") or []
    rows = section.get("rows") or []
    dims = [c for c in cols if c.get("role") == "dimension"]
    meas = [c for c in cols if c.get("role") == "measure" and not c.get("derived")]
    if not meas or not rows:
        return []
    if dims:
        return [(str(r.get(dims[0]["name"])), float(r.get(meas[0]["name"]) or 0)) for r in rows]
    return [(str(c.get("label") or c["name"]).replace("Total ", ""), float(rows[0].get(c["name"]) or 0)) for c in meas]


def _funnel_fmt(section: dict) -> str:
    return next((c.get("format", "number") for c in section.get("columns") or [] if c.get("role") == "measure"), "number")


def svg_chart(section: dict, currency: str | None = None, width: int = 640, height: int = 240) -> str:
    """A small static SVG of a section (every chart type but the correlation heatmap, which is a table).
    Empty string when there's nothing to draw."""
    rows = section.get("rows") or []
    kind = section.get("kind", "query")
    if kind in ("correlation",) or not rows:
        return ""
    special = _svg_special(section, currency, width, height)
    if special is not None:
        return special
    if kind in ("forecast", "anomalies"):
        x, y = {"name": "period"}, {"name": "actual" if kind == "forecast" else "value", "format": section["columns"][1].get("format")}
    elif kind == "histogram":
        x, y = {"name": "bin"}, {"name": "count", "format": "integer"}
    else:
        x, y = _xy(section)
    if x is None or y is None:
        return ""
    pts = [(str(r.get(x["name"]))[:24], r.get(y["name"])) for r in rows[:60]]
    if kind == "forecast":
        pts = [(str(r["period"])[:10], r["actual"] if r["actual"] is not None else r["forecast"]) for r in rows[:60]]
    pts = [(a, float(b)) for a, b in pts if isinstance(b, (int, float))]
    if not pts:
        return ""
    fmt = y.get("format", "number")
    vmax = max(max(v for _, v in pts), 0) or 1.0
    vmin = min(min(v for _, v in pts), 0)
    pad_l, pad_b, pad_t = 70, 28, 10
    w, h = width - pad_l - 10, height - pad_b - pad_t
    def sy(v):
        return pad_t + h - (v - vmin) / ((vmax - vmin) or 1) * h
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" role="img" '
             f'aria-label="{html.escape(section.get("heading", "chart"))}">']
    for i in range(5):
        v = vmin + (vmax - vmin) * i / 4
        yy = sy(v)
        parts.append(f'<line x1="{pad_l}" x2="{width - 10}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="#e9ecef"/>'
                     f'<text x="{pad_l - 6}" y="{yy + 4:.1f}" font-size="10" text-anchor="end" fill="#868e96">'
                     f'{html.escape(format_value(v, fmt, currency))}</text>')
    chart = section.get("chart")
    if chart in ("line", "area", "forecast", "anomalies") or kind in ("forecast", "anomalies"):
        step = w / max(len(pts) - 1, 1)
        coords = " ".join(f"{pad_l + i * step:.1f},{sy(v):.1f}" for i, (_, v) in enumerate(pts))
        parts.append(f'<polyline fill="none" stroke="{_PALETTE[0]}" stroke-width="2" points="{coords}"/>')
        for i in (0, len(pts) // 2, len(pts) - 1):
            parts.append(f'<text x="{pad_l + i * step:.1f}" y="{height - 8}" font-size="10" text-anchor="middle" fill="#868e96">'
                         f'{html.escape(pts[i][0][:10])}</text>')
        if kind == "forecast":
            fut = [i for i, r in enumerate(rows[:60]) if r.get("actual") is None]
            if fut:
                xs = pad_l + fut[0] * step
                parts.append(f'<line x1="{xs:.1f}" x2="{xs:.1f}" y1="{pad_t}" y2="{pad_t + h}" stroke="#adb5bd" stroke-dasharray="4 3"/>')
    else:
        n = len(pts)
        bw = w / n
        for i, (lab, v) in enumerate(pts):
            y0, y1 = sy(max(v, 0)), sy(min(v, 0))
            parts.append(f'<rect x="{pad_l + i * bw + bw * 0.15:.1f}" y="{y0:.1f}" width="{bw * 0.7:.1f}" height="{max(y1 - y0, 1):.1f}" '
                         f'rx="2" fill="{_PALETTE[i % len(_PALETTE)] if chart == "donut" else _PALETTE[0]}"><title>'
                         f'{html.escape(lab)}: {html.escape(format_value(v, fmt, currency))}</title></rect>')
            if n <= 12:
                parts.append(f'<text x="{pad_l + i * bw + bw / 2:.1f}" y="{height - 8}" font-size="10" text-anchor="middle" '
                             f'fill="#495057">{html.escape(lab[:14])}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _table(section: dict, currency: str | None, max_rows: int = 15) -> str:
    cols = [c for c in section.get("columns") or []]
    if section.get("kind") in ("forecast", "anomalies"):
        cols = [{"name": "period", "format": "date"}] + [c for c in cols if c["name"] != "period"]
    if not cols:
        return ""
    rows = section.get("rows") or []
    if section.get("kind") == "forecast":
        rows = [r for r in rows if r.get("actual") is None] or rows[-max_rows:]
    head = "".join(f"<th>{html.escape(str(c.get('label') or c['name']))}</th>" for c in cols)
    body = []
    for r in rows[:max_rows]:
        cells = []
        for c in cols:
            v = r.get(c["name"])
            cells.append(f"<td>{html.escape(format_value(v, c.get('format', 'text'), currency) if isinstance(v, (int, float)) and not isinstance(v, bool) else ('' if v is None else str(v)[:60]))}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    more = f'<p class="muted">{len(rows) - max_rows} more rows in the Excel export.</p>' if len(rows) > max_rows else ""
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>{more}"


def _md(text: str) -> str:
    """The tiny bit of Markdown the summaries use: bullets, bold, paragraphs."""
    out, items = [], []
    for line in (text or "").splitlines():
        s = html.escape(line.strip())
        s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
        if s.startswith(("- ", "* ")):
            items.append(f"<li>{s[2:]}</li>")
            continue
        if items:
            out.append("<ul>" + "".join(items) + "</ul>")
            items = []
        if s.startswith("#"):
            out.append(f"<h3>{s.lstrip('#').strip()}</h3>")
        elif s:
            out.append(f"<p>{s}</p>")
    if items:
        out.append("<ul>" + "".join(items) + "</ul>")
    return "".join(out)


def to_html(report: dict) -> str:
    cur = report.get("currency")
    e = html.escape
    kp = "".join(
        f'<div class="kpi"><div class="muted">{e(k["label"])}</div><div class="v">{e(k.get("display") or "")}</div>'
        + (f'<div class="{"up" if k.get("good") else "down"}">{k["change"] * 100:+.1f}%</div>' if isinstance(k.get("change"), (int, float)) else "")
        + "</div>" for k in report.get("kpis", []))
    secs = "".join(f'<section><h2>{e(s["heading"])}</h2>' + (f'<p class="note">{e(s["note"])}</p>' if s.get("note") else "")
                   + svg_chart(s, cur) + _table(s, cur) + "</section>" for s in report.get("sections", []))
    ins = "".join(f'<li class="{e(i.get("tone", "neutral"))}"><strong>{e(i["headline"])}</strong> {e(i.get("detail", ""))}</li>'
                  for i in report.get("insights", []))
    q = report.get("quality")
    qual = (f'<p class="muted">Data quality {q["score"]}%: {q["completeness"]}% of cells filled, {q["duplicate_rows"]:,} duplicate rows '
            f'in {q["rows"]:,} rows.</p>') if q and q.get("score") is not None else ""
    per = report.get("period") or {}
    src = (report.get("summary") or {}).get("source", "")
    skipped = report.get("skipped")
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{e(report['title'])}</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{{font:14px/1.5 Inter,system-ui,'Segoe UI',Roboto,sans-serif;color:#1a1d29;max-width:960px;margin:32px auto;padding:0 20px}}
h1{{font-size:24px;margin:0}} h2{{font-size:16px;margin:28px 0 6px}} .muted{{color:#6b7280;font-size:12px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:18px 0}}
.kpi{{border:1px solid #e5e7eb;border-radius:10px;padding:12px}} .kpi .v{{font-size:22px;font-weight:700;margin-top:2px}}
.up{{color:#0f9d58;font-size:12px;font-weight:600}} .down{{color:#d93025;font-size:12px;font-weight:600}}
table{{border-collapse:collapse;width:100%;font-size:12.5px;margin-top:8px}} th,td{{text-align:left;padding:5px 8px;border-bottom:1px solid #f0f1f3}}
th{{color:#6b7280;font-weight:600}} .note{{margin:0 0 6px;color:#374151}} section{{break-inside:avoid}}
ul.ins li{{margin:4px 0}} li.positive strong{{color:#0f9d58}} li.negative strong{{color:#d93025}} li.warning strong{{color:#b7791f}}
.summary{{background:#f8f9fc;border:1px solid #eef0f6;border-radius:10px;padding:12px 16px}}
@media print{{body{{margin:0}} section{{page-break-inside:avoid}}}}
</style></head><body>
<h1>{e(report['title'])}</h1>
<div class="muted">{e(per.get('label') or '')}{(' · ' + e(per['compare_label'])) if per.get('compare_label') else ''} · generated {e(report['generated_at'][:16].replace('T', ' '))} UTC by MLPilot AutoBI</div>
<div class="kpis">{kp}</div>{qual}
{('<h2>Summary</h2><div class="summary">' + _md(report['summary']['text']) + f'<p class="muted">Written by {"Claude from the computed findings" if src.startswith("llm") else "a template from the computed findings"}.</p></div>') if (report.get('summary') or {}).get('text') else ''}
{('<h2>Key insights</h2><ul class="ins">' + ins + '</ul>') if ins else ''}
{secs}
{('<p class="muted">Not included (couldn\'t be answered from this data): ' + e('; '.join(skipped)) + '</p>') if skipped else ''}
</body></html>"""


# ---------------------------------------------------------------------------------------------------------
# Excel
# ---------------------------------------------------------------------------------------------------------

def to_excel(report: dict) -> bytes:
    from openpyxl import Workbook
    from openpyxl.chart import BarChart, LineChart, PieChart, Reference
    from openpyxl.styles import Alignment, Font, PatternFill
    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    bold = Font(bold=True)
    ws["A1"] = report["title"]
    ws["A1"].font = Font(bold=True, size=16)
    per = report.get("period") or {}
    ws["A2"] = f"{per.get('label') or ''}  ·  generated {report['generated_at']} by MLPilot AutoBI"
    ws["A4"], ws["B4"], ws["C4"], ws["D4"] = "KPI", "Value", "Shown as", "Change"
    for c in "ABCD":
        ws[f"{c}4"].font = bold
        ws[f"{c}4"].fill = PatternFill("solid", fgColor="EEF2FF")
    r = 5
    for k in report.get("kpis", []):
        ws.cell(r, 1, k["label"])
        ws.cell(r, 2, k.get("value"))
        ws.cell(r, 3, k.get("display"))
        if isinstance(k.get("change"), (int, float)):
            ws.cell(r, 4, k["change"]).number_format = "+0.0%;-0.0%"
        r += 1
    r += 1
    text = (report.get("summary") or {}).get("text") or ""
    if text:
        ws.cell(r, 1, "Summary").font = bold
        r += 1
        for line in text.splitlines():
            if line.strip():
                ws.cell(r, 1, line.strip()).alignment = Alignment(wrap_text=False)
                r += 1
        r += 1
    if report.get("insights"):
        ws.cell(r, 1, "Key insights").font = bold
        r += 1
        for i in report["insights"]:
            ws.cell(r, 1, i["headline"])
            ws.cell(r, 2, i.get("detail", ""))
            r += 1
    ws.column_dimensions["A"].width = 46
    ws.column_dimensions["B"].width = 20
    ws.column_dimensions["C"].width = 16
    used = {"Summary"}
    for s in report.get("sections", []):
        name = re.sub(r"[\[\]\*\?/\\:]", "", s["heading"])[:28] or "Section"
        base, i = name, 2
        while name in used:
            name = f"{base[:25]} {i}"
            i += 1
        used.add(name)
        sh = wb.create_sheet(name)
        cols = [c for c in s.get("columns") or []]
        rows = list(s.get("rows") or [])
        chart_type = s.get("chart")
        if chart_type == "funnel" and not any(c.get("role") == "dimension" for c in cols):
            rows = [{"Step": a, "Value": v} for a, v in _funnel_steps(s)]        # one row per step
            cols = [{"name": "Step", "role": "dimension"}, {"name": "Value", "role": "measure", "format": _funnel_fmt(s)}]
        elif chart_type == "map" and s.get("points"):
            dn = next((c["name"] for c in cols if c.get("role") == "dimension"), None)
            rows = [{**r, "Latitude": (s["points"].get(str(r.get(dn))) or [None, None])[0],
                     "Longitude": (s["points"].get(str(r.get(dn))) or [None, None])[1]} for r in rows]
            cols = cols + [{"name": "Latitude"}, {"name": "Longitude"}]
        elif chart_type == "gauge" and rows:
            meta = s.get("meta") or {}
            extra = {k: meta.get(k) for k in ("target", "previous") if meta.get(k) is not None}
            rows = [{**rows[0], **{k.capitalize(): v for k, v in extra.items()}}]
            cols = cols + [{"name": k.capitalize()} for k in extra]
        elif s.get("kind") == "waterfall":
            rows = [{**r, "Chart base": 0 if r["type"] == "total" else min(r["start"], r["end"]),
                     "Chart bar": r["value"] if r["type"] == "total" else abs(r["value"])} for r in rows]
            cols = cols + [{"name": "type", "label": "Kind"}, {"name": "Chart base"}, {"name": "Chart bar"}]
        if s.get("kind") in ("forecast",):
            cols = [{"name": "period"}, {"name": "actual"}, {"name": "forecast"}, {"name": "lower"}, {"name": "upper"}]
        elif s.get("kind") == "anomalies":
            cols = [{"name": "period"}, {"name": "value"}, {"name": "expected"}, {"name": "z"}, {"name": "anomaly"}]
        sh.cell(1, 1, s["heading"]).font = Font(bold=True, size=13)
        if s.get("note"):
            sh.cell(2, 1, s["note"])
        for j, c in enumerate(cols, 1):
            sh.cell(4, j, str(c.get("label") or c["name"])).font = bold
            sh.column_dimensions[chr(64 + j) if j < 27 else "A"].width = 22
        for i2, row in enumerate(rows, 5):
            for j, c in enumerate(cols, 1):
                v = row.get(c["name"])
                if isinstance(v, (list, dict)):
                    v = str(v)
                cell = sh.cell(i2, j, v)
                if c.get("format") == "percent" and isinstance(v, (int, float)):
                    cell.number_format = "0.0%"
        n = len(rows)
        anchor = f"{chr(64 + min(len(cols) + 2, 26))}4"
        if n and _excel_special(sh, s, cols, rows, anchor):
            pass
        elif n and len(cols) >= 2 and s.get("kind") in ("query", "forecast", "anomalies", "histogram", "box") \
                and chart_type != "gauge" and n <= 500:
            ch = (LineChart() if chart_type in ("line", "area", "forecast", "anomalies") else
                  PieChart() if chart_type == "donut" else BarChart())
            if isinstance(ch, BarChart) and chart_type == "hbar":
                ch.type = "bar"
            ch.title = s["heading"]
            last_col = 2 if not isinstance(ch, LineChart) or s.get("kind") not in ("forecast",) else 3
            data = Reference(sh, min_col=2, max_col=last_col, min_row=4, max_row=4 + n)
            cats = Reference(sh, min_col=1, min_row=5, max_row=4 + n)
            ch.add_data(data, titles_from_data=True)
            ch.set_categories(cats)
            ch.height, ch.width = 8, 16
            sh.add_chart(ch, anchor)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _excel_special(sh, s: dict, cols: list, rows: list, anchor: str) -> bool:
    """Native Excel charts for a waterfall (stacked bars on an invisible base), a bubble chart and a combo
    (bars plus a line on a second axis). Returns False for the other types."""
    from openpyxl.chart import BarChart, BubbleChart, LineChart, Reference, Series
    from openpyxl.chart.marker import DataPoint
    n = len(rows)
    idx = {c["name"]: j for j, c in enumerate(cols, 1)}
    if s.get("kind") == "waterfall":
        ch = BarChart()
        ch.grouping, ch.overlap = "stacked", 100
        ch.add_data(Reference(sh, min_col=idx["Chart base"], max_col=idx["Chart bar"], min_row=4, max_row=4 + n), titles_from_data=True)
        ch.set_categories(Reference(sh, min_col=1, min_row=5, max_row=4 + n))
        ch.series[0].graphicalProperties.noFill = True
        ch.series[0].graphicalProperties.line.noFill = True
        for i, r in enumerate(rows):
            pt = DataPoint(idx=i)
            pt.graphicalProperties.solidFill = {"total": "3B5BDB", "increase": "12B886"}.get(r["type"], "E03131")
            ch.series[1].dPt.append(pt)
        ch.legend = None
    elif s.get("kind") == "bubble":
        meta = s.get("meta") or {}
        if not all(meta.get(k) in idx for k in ("x", "y", "size")):
            return False
        ch = BubbleChart()
        ch.style = 18
        ser = Series(values=Reference(sh, min_col=idx[meta["y"]], min_row=5, max_row=4 + n),
                     xvalues=Reference(sh, min_col=idx[meta["x"]], min_row=5, max_row=4 + n),
                     zvalues=Reference(sh, min_col=idx[meta["size"]], min_row=5, max_row=4 + n), title=meta["size"])
        ch.series.append(ser)
        ch.x_axis.title, ch.y_axis.title = meta["x"], meta["y"]
    elif s.get("chart") == "combo":
        a, b = _two_series(s)
        if a is None or b is None or a["name"] not in idx or b["name"] not in idx:
            return False
        ch = BarChart()
        ch.add_data(Reference(sh, min_col=idx[a["name"]], min_row=4, max_row=4 + n), titles_from_data=True)
        ch.set_categories(Reference(sh, min_col=1, min_row=5, max_row=4 + n))
        line = LineChart()
        line.add_data(Reference(sh, min_col=idx[b["name"]], min_row=4, max_row=4 + n), titles_from_data=True)
        line.y_axis.axId = 200
        line.y_axis.crosses = "max"
        ch += line
    else:
        return False
    ch.title = s["heading"]
    ch.height, ch.width = 8, 16
    sh.add_chart(ch, anchor)
    return True


def _pdf_special(ax, s: dict, sym_safe) -> bool:
    """Matplotlib drawings of the newer types on ``ax``; False when ``s`` isn't one of them."""
    import math
    rows = s.get("rows") or []
    kind, chart = s.get("kind", "query"), s.get("chart")
    cols = s.get("columns") or []
    if kind == "waterfall":
        lo, hi, zoomed = waterfall_range(rows)
        labs = [str(r["step"])[:14] for r in rows]
        bottoms = [lo if r["type"] == "total" else min(r["start"], r["end"]) for r in rows]
        heights = [r["value"] - lo if r["type"] == "total" else abs(r["value"]) for r in rows]
        colors = [{"total": _PALETTE[0], "increase": "#12b886"}.get(r["type"], "#e03131") for r in rows]
        ax.bar(labs, heights, bottom=bottoms, color=colors)
        ax.set_ylim(lo, hi)
        if zoomed:
            ax.text(1, 1.01, "Axis doesn't start at zero", transform=ax.transAxes, fontsize=7, color="#868e96", ha="right")
    elif kind == "box":
        stats = [{"label": str(r["group"])[:14], "med": r["median"], "q1": r["q1"], "q3": r["q3"], "whislo": r["lo"],
                  "whishi": r["hi"], "fliers": []} for r in rows]
        ax.bxp(stats, showfliers=False, patch_artist=True, boxprops={"facecolor": "#dbe4ff", "edgecolor": _PALETTE[0]},
               medianprops={"color": _PALETTE[0], "linewidth": 2})
    elif kind == "bubble":
        meta = s.get("meta") or {}
        dn = next((c["name"] for c in cols if c.get("role") == "dimension"), None)
        xk, yk, zk = meta.get("x"), meta.get("y"), meta.get("size")
        pts = [r for r in rows if all(isinstance(r.get(k), (int, float)) for k in (xk, yk, zk))]
        if not pts or dn is None:
            return False
        zmax = max(r[zk] for r in pts) or 1
        ax.scatter([r[xk] for r in pts], [r[yk] for r in pts], s=[20 + 900 * max(r[zk], 0) / zmax for r in pts],
                   alpha=0.4, color=_PALETTE[0], edgecolors=_PALETTE[0])
        for r in sorted(pts, key=lambda r: -r[zk])[:6]:
            ax.annotate(str(r[dn])[:16], (r[xk], r[yk]), fontsize=7, ha="center")
        ax.set_xlabel(xk, fontsize=8)
        ax.set_ylabel(yk, fontsize=8)
    elif chart == "funnel":
        steps = _funnel_steps(s)
        if not steps:
            return False
        vmax = max(v for _, v in steps) or 1
        ys = list(range(len(steps)))[::-1]
        ax.barh(ys, [v for _, v in steps], left=[(vmax - v) / 2 for _, v in steps], color=_PALETTE[0])
        ax.set_yticks(ys, [a[:20] for a, _ in steps])
        first = steps[0][1] or 1
        for y, (_, v) in zip(ys, steps):
            ax.text(vmax / 2, y, f"{v:,.0f} ({v / first * 100:.0f}%)", ha="center", va="center", color="white", fontsize=8)
        ax.set_xticks([])
    elif chart == "gauge":
        mcol = next((c for c in cols if c.get("role") == "measure"), None)
        meta = s.get("meta") or {}
        v = rows[0].get(mcol["name"]) if mcol and rows else None
        ref = meta.get("target") or meta.get("previous")
        if not isinstance(v, (int, float)):
            return False
        ax.barh([0], [v], color=_PALETTE[0], height=0.4)
        if ref:
            ax.axvline(ref, color="#1a1d29", linewidth=2)
            ax.text(ref, 0.3, sym_safe(f"{'target' if meta.get('target') else 'previous'} {format_value(ref, mcol.get('format'), s.get('currency'))}"),
                    fontsize=8, ha="center")
        ax.text(v, 0, " " + sym_safe(format_value(v, mcol.get("format"), s.get("currency"))), va="center", fontsize=10, weight="bold")
        ax.set_yticks([])
        ax.set_ylim(-0.6, 0.6)
        ax.set_xlim(0, max(v, ref or 0) * 1.25 or 1)
    elif chart == "map":
        pts_by = s.get("points") or {}
        shp = s.get("shapes")
        dn = next((c["name"] for c in cols if c.get("role") == "dimension"), None)
        mn = next((c["name"] for c in cols if c.get("role") == "measure"), None)
        if not (pts_by or shp) or dn is None or mn is None:
            return False
        vals = {str(r.get(dn)): r.get(mn) for r in rows}
        vmax = max([v for v in vals.values() if isinstance(v, (int, float))] or [1]) or 1
        if shp:
            for f in shp["features"]:
                v = vals.get(f["value"]) if f["value"] is not None else None
                for ring in f["rings"]:
                    ax.fill([p[0] for p in ring], [p[1] for p in ring], color=_PALETTE[0] if isinstance(v, (int, float)) else "#f1f3f5",
                            alpha=(0.15 + 0.8 * v / vmax) if isinstance(v, (int, float)) and v > 0 else 1, edgecolor="white", linewidth=0.5)
            if shp.get("attribution"):
                ax.text(0, -0.02, sym_safe("Boundaries: " + shp["attribution"][:140]), transform=ax.transAxes, fontsize=6.5,
                        color="#868e96", va="top")
        for name, (lat, lon) in pts_by.items():
            v = vals.get(name)
            if isinstance(v, (int, float)) and not shp:
                ax.scatter([lon], [lat], s=30 + 900 * max(v, 0) / vmax, alpha=0.45, color=_PALETTE[0])
                ax.annotate(name[:16], (lon, lat), fontsize=7, ha="center")
        ax.set_aspect(1 / max(math.cos(math.radians(sum(p[0] for p in pts_by.values()) / max(len(pts_by), 1))), 0.2))
        ax.set_xticks([])
        ax.set_yticks([])
    elif chart == "treemap":
        dims = [c for c in cols if c.get("role") == "dimension"]
        mn = next((c["name"] for c in cols if c.get("role") == "measure"), None)
        if not dims or mn is None:
            return False
        groups: dict = {}
        for r in rows:
            v = r.get(mn)
            if isinstance(v, (int, float)) and v > 0:
                groups.setdefault(str(r.get(dims[0]["name"])), []).append((str(r.get(dims[1]["name"])) if len(dims) > 1 else None, v))
        from matplotlib.patches import Rectangle
        for gi, (g, gv, x, y, w, h) in enumerate(treemap_layout([(g, sum(v for _, v in k)) for g, k in groups.items()], 0, 0, 1, 1)):
            inner = treemap_layout(groups[g], x, y, w, h) if len(dims) > 1 else [(g, gv, x, y, w, h)]
            for k, v, ix, iy, iw, ih in inner:
                ax.add_patch(Rectangle((ix, 1 - iy - ih), iw, ih, facecolor=_PALETTE[gi % len(_PALETTE)], edgecolor="white", alpha=0.85))
                if iw > 0.08 and ih > 0.05:
                    ax.text(ix + 0.005, 1 - iy - 0.03, str(k)[:18], fontsize=6.5, color="white")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
    elif chart == "combo":
        a, b = _two_series(s)
        dn = next((c["name"] for c in cols if c.get("role") == "dimension"), None)
        if a is None or b is None or dn is None:
            return False
        labs = [str(r.get(dn))[:10] for r in rows[:40]]
        ax.bar(labs, [r.get(a["name"]) or 0 for r in rows[:40]], color=_PALETTE[0])
        ax2 = ax.twinx()
        ax2.plot(labs, [r.get(b["name"]) if r.get(b["name"]) is not None else float("nan") for r in rows[:40]], color=_PALETTE[2], marker="o", markersize=3)
        ax2.set_ylabel(b.get("label") or b["name"], fontsize=8)
    elif chart == "grouped_bar":
        dims = [c for c in cols if c.get("role") == "dimension"]
        mn = next((c["name"] for c in cols if c.get("role") == "measure"), None)
        if len(dims) < 2 or mn is None:
            return False
        xs = list(dict.fromkeys(str(r.get(dims[0]["name"])) for r in rows))[:12]
        ss = list(dict.fromkeys(str(r.get(dims[1]["name"])) for r in rows))[:8]
        val = {(str(r.get(dims[0]["name"])), str(r.get(dims[1]["name"]))): r.get(mn) or 0 for r in rows}
        bw = 0.8 / len(ss)
        for j, sname in enumerate(ss):
            ax.bar([i + j * bw for i in range(len(xs))], [val.get((x, sname), 0) for x in xs], width=bw, label=sname[:14],
                   color=_PALETTE[j % len(_PALETTE)])
        ax.set_xticks([i + 0.4 - bw / 2 for i in range(len(xs))], [x[:12] for x in xs])
        ax.legend(fontsize=7)
    else:
        return False
    return True


# ---------------------------------------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------------------------------------

def _axis_short(v: float, currency: str | None) -> str:
    """Tick label without matplotlib's ``1e7`` offset: 2.5Cr / 40L for rupees, 2.5M / 40K otherwise."""
    a = abs(v)
    steps = ((1e7, "Cr"), (1e5, "L"), (1e3, "K")) if currency == "INR" else ((1e9, "B"), (1e6, "M"), (1e3, "K"))
    for size, suffix in steps:
        if a >= size:
            return f"{v / size:.3g}{suffix}"
    return f"{v:.3g}"


def _tidy_axes(fig, currency: str | None) -> None:
    from matplotlib.ticker import FuncFormatter, ScalarFormatter
    for a in fig.axes:
        for axis in (a.xaxis, a.yaxis):
            if isinstance(axis.get_major_formatter(), ScalarFormatter):
                lo, hi = axis.get_view_interval()
                if max(abs(lo), abs(hi)) >= 1e4:
                    axis.set_major_formatter(FuncFormatter(lambda v, _p: _axis_short(v, currency)))


def to_pdf(report: dict) -> bytes:
    """A PDF: a summary page, then one page per section. Needs ``matplotlib``."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
    except ImportError as exc:                     # pragma: no cover - matplotlib is optional
        raise RuntimeError("PDF export needs matplotlib (pip install matplotlib); HTML and Excel work without it") from exc
    import textwrap
    cur = report.get("currency")
    sym_safe = (lambda s: s.replace("₹", "Rs ")) if cur == "INR" else (lambda s: s)   # the default PDF font has no ₹
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        y = 0.95
        fig.text(0.07, y, report["title"], fontsize=18, weight="bold")
        y -= 0.03
        per = report.get("period") or {}
        fig.text(0.07, y, f"{per.get('label') or ''}   generated {report['generated_at'][:16].replace('T', ' ')} UTC by MLPilot AutoBI",
                 fontsize=8, color="#6b7280")
        y -= 0.05
        for i, k in enumerate(report.get("kpis", [])[:8]):
            x = 0.07 + (i % 4) * 0.22
            yy = y - (i // 4) * 0.07
            fig.text(x, yy, k["label"], fontsize=8, color="#6b7280")
            fig.text(x, yy - 0.025, sym_safe(k.get("display") or ""), fontsize=14, weight="bold")
            if isinstance(k.get("change"), (int, float)):
                fig.text(x, yy - 0.042, f"{k['change'] * 100:+.1f}%", fontsize=8, color="#0f9d58" if k.get("good") else "#d93025")
        y -= 0.07 * ((min(len(report.get("kpis", [])), 8) + 3) // 4) + 0.03
        lines = []
        for para in ((report.get("summary") or {}).get("text") or "").splitlines():
            lines += textwrap.wrap(para.replace("**", ""), 100) or [""]
        if report.get("insights"):
            lines += ["", "Key insights"] + [w for i in report["insights"] for w in textwrap.wrap("- " + i["headline"], 100)]
        for line in lines[:60]:
            fig.text(0.07, y, sym_safe(line), fontsize=8.5, weight="bold" if line == "Key insights" else "normal")
            y -= 0.016
            if y < 0.05:
                break
        pdf.savefig(fig)
        plt.close(fig)
        for s in report.get("sections", []):
            rows = s.get("rows") or []
            fig, ax = plt.subplots(figsize=(8.27, 5.2))
            kind = s.get("kind", "query")
            try:
                if _pdf_special(ax, {**s, "currency": cur}, sym_safe):
                    pass
                elif kind == "forecast":
                    xs = [r["period"][:10] for r in rows]
                    ax.plot(xs, [r["actual"] for r in rows], color=_PALETTE[0], label="actual")
                    ax.plot(xs, [r["forecast"] for r in rows], color=_PALETTE[2], linestyle="--", label="forecast")
                    lo = [r["lower"] if r["lower"] is not None else float("nan") for r in rows]
                    hi = [r["upper"] if r["upper"] is not None else float("nan") for r in rows]
                    ax.fill_between(xs, lo, hi, color=_PALETTE[2], alpha=0.15)
                    ax.legend()
                elif kind == "anomalies":
                    xs = list(range(len(rows)))
                    ax.plot(xs, [r["value"] for r in rows], color=_PALETTE[0], linewidth=1)
                    hits = [(i, r["value"]) for i, r in enumerate(rows) if r["anomaly"]]
                    if hits:
                        ax.scatter(*zip(*hits), color="#d93025", zorder=3)
                    ax.set_xticks(xs[:: max(1, len(xs) // 6)])
                    ax.set_xticklabels([rows[i]["period"][:10] for i in xs[:: max(1, len(xs) // 6)]])
                elif kind == "correlation":
                    labels = sorted({r["x"] for r in rows})
                    mat = [[next((r["r"] for r in rows if r["x"] == a and r["y"] == b), 0) or 0 for b in labels] for a in labels]
                    im = ax.imshow(mat, cmap="RdBu", vmin=-1, vmax=1)
                    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
                    ax.set_yticks(range(len(labels)), labels)
                    fig.colorbar(im, ax=ax)
                elif kind == "scatter":
                    ax.scatter([r["x"] for r in rows], [r["y"] for r in rows], s=6, alpha=0.5, color=_PALETTE[0])
                else:
                    x, yc = ({"name": "bin"}, {"name": "count"}) if kind == "histogram" else _xy(s)
                    if x is None or yc is None:
                        raise ValueError("nothing to plot")
                    labs = [str(r.get(x["name"]))[:18] for r in rows[:40]]
                    vals = [r.get(yc["name"]) or 0 for r in rows[:40]]
                    if s.get("chart") in ("line", "area"):
                        ax.plot(labs, vals, color=_PALETTE[0], marker="o", markersize=3)
                    elif s.get("chart") == "donut" and all(v >= 0 for v in vals):
                        ax.pie(vals, labels=labs, colors=_PALETTE, wedgeprops={"width": 0.4})
                    elif s.get("chart") == "hbar":
                        ax.barh(labs[::-1], vals[::-1], color=_PALETTE[0])
                    else:
                        ax.bar(labs, vals, color=_PALETTE[0])
                ax.set_title(s["heading"], loc="left", fontsize=12, weight="bold")
                _tidy_axes(fig, cur)
                for lab in ax.get_xticklabels():
                    lab.set_fontsize(7)
                    if len(ax.get_xticklabels()) > (6 if kind == "waterfall" else 8):
                        lab.set_rotation(45)
                        lab.set_ha("right")
                ax.spines[["top", "right"]].set_visible(False)
            except Exception:  # noqa: BLE001 - a section we can't plot still gets its page with the note
                ax.axis("off")
                ax.set_title(s["heading"], loc="left", fontsize=12, weight="bold")
            if s.get("note"):
                fig.text(0.07, 0.02, "\n".join(textwrap.wrap(sym_safe(s["note"]), 110)), fontsize=8, color="#374151")
            fig.tight_layout(rect=(0, 0.06, 1, 1))
            pdf.savefig(fig)
            plt.close(fig)
        d = pdf.infodict()
        d["Title"] = report["title"]
        d["Creator"] = "MLPilot AutoBI"
    return buf.getvalue()


def export(report: dict, fmt: str) -> tuple[bytes, str, str]:
    """``(content, media_type, file extension)`` for ``fmt`` in ``html``, ``xlsx``, ``pdf``, ``json``."""
    import json
    if fmt == "html":
        return to_html(report).encode("utf-8"), "text/html; charset=utf-8", "html"
    if fmt in ("xlsx", "excel"):
        return to_excel(report), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "xlsx"
    if fmt == "pdf":
        return to_pdf(report), "application/pdf", "pdf"
    if fmt == "json":
        return json.dumps(report, default=str, indent=1).encode("utf-8"), "application/json", "json"
    raise ValueError(f"Unknown format {fmt!r}; use html, xlsx, pdf or json")


__all__ = ["TEMPLATES", "build", "generate", "to_html", "to_excel", "to_pdf", "export", "svg_chart", "treemap_layout",
           "waterfall_range"]
