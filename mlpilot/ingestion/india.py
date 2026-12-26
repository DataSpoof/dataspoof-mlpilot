"""Reading spreadsheets the way Indian businesses actually send them.

``read_indian_excel`` turns a typical export into a clean table:

* **title rows** above the table ("ABC Traders Pvt Ltd", "Sales Register 1-Apr-2024 to 31-Mar-2025") are
  skipped: the header is the first row that looks like column names over rows of data;
* **merged header cells** (a "Q1" spanning "Sales" and "Units") become "Q1 Sales", "Q1 Units";
* **total rows** ("Total", "Grand Total", "Sub Total", "कुल") and empty rows and columns are dropped;
* **amounts**: Indian grouping "12,34,567.50", "₹", "Rs.", "INR", a trailing "/-", negatives in brackets
  "(1,200)", lakh and crore units ("2.5 L", "50 lakh", "1.2 Cr", "3 crore"), and Tally's Dr/Cr suffixes
  ("1,200.00 Dr" is +1200, "300.00 Cr" is -300) when a column carries both;
* **dates** written day first: "05-04-2024", "05/04/2024", "05.04.2024", "5-Apr-2024", "05-Apr-24".

``tidy_indian`` applies the amount, date and total-row rules to a DataFrame you already have (from a
CSV, an API or a database).
"""

from __future__ import annotations

import io
import re
from pathlib import Path

import polars as pl

TOTAL_ROW = re.compile(r"^\s*(grand\s*total|sub[\s-]*total|total|net\s*total|कुल|योग)\b", re.I)
_CUR = r"(?:₹|rs\.?|inr)"
_UNIT = {"l": 1e5, "lac": 1e5, "lacs": 1e5, "lakh": 1e5, "lakhs": 1e5, "cr": 1e7, "crore": 1e7, "crores": 1e7,
         "k": 1e3, "thousand": 1e3}
AMOUNT = re.compile(rf"^\s*(?P<neg>-|\()?\s*{_CUR}?\s*(?P<num>\d[\d,]*(?:\.\d+)?|\.\d+)\s*\)?\s*"
                    rf"(?P<unit>lakhs?|lacs?|l|crores?|cr|k|thousand)?\.?\s*(?P<drcr>dr|cr)?\.?\s*(?:/-)?\s*{_CUR}?\s*$", re.I)
GAPS = {"", "-", "--", "na", "n/a", "nil", "null", "none", "?", "#n/a", "nan"}
DATE_FORMATS = ("%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y", "%d-%b-%Y", "%d-%b-%y", "%d %b %Y", "%d-%m-%y", "%d/%m/%y",
                "%d %B %Y", "%d-%B-%Y", "%Y-%m-%d")


def _text(v) -> str:
    return "" if v is None else str(v).strip()


# ── amounts ─────────────────────────────────────────────────────────────────
def parse_amount(text: str, *, drcr: bool = False) -> float | None:
    """One Indian-format amount, or None when it isn't one. ``drcr``: read a trailing Cr as credit (negative),
    not crore."""
    t = _text(text)
    if t.lower() in GAPS:
        return None
    m = AMOUNT.match(t)
    if not m:
        return None
    unit, suffix = (m.group("unit") or "").lower(), (m.group("drcr") or "").lower()
    if unit == "cr" and drcr and not suffix:          # "300 Cr" in a Dr/Cr column is a credit
        unit, suffix = "", "cr"
    value = float(m.group("num").replace(",", "")) * _UNIT.get(unit, 1.0)
    if m.group("neg") or suffix == "cr":
        value = -value
    return value


def _amount_column(s: pl.Series) -> pl.Series | None:
    vals = [_text(v) for v in s.to_list()]
    real = [v for v in vals if v.lower() not in GAPS]
    if not real:
        return None
    low = [v.lower() for v in real]
    drcr = any(re.search(r"\bdr\.?\s*$", v) for v in low) and any(re.search(r"\bcr\.?\s*$", v) for v in low)
    out = [parse_amount(v, drcr=drcr) for v in vals]
    if any(o is None and v.lower() not in GAPS for o, v in zip(out, vals)):
        return None                                     # genuine text in the column: leave it alone
    whole = all(o is None or float(o).is_integer() for o in out)
    return pl.Series(s.name, out, dtype=pl.Float64).cast(pl.Int64 if whole else pl.Float64)


# ── dates ───────────────────────────────────────────────────────────────────
def _date_column(s: pl.Series) -> pl.Series | None:
    import datetime as dt
    vals = [_text(v) for v in s.to_list()]
    real = [v for v in vals if v.lower() not in GAPS]
    if not real or not all(re.search(r"\d", v) for v in real):
        return None
    def one(v: str):
        for fmt in DATE_FORMATS:              # day first; a column may mix "05-04-2024" and "03/05/2024"
            try:
                return dt.datetime.strptime(v, fmt).date()
            except ValueError:
                continue
        raise ValueError(v)
    try:
        parsed = [None if v.lower() in GAPS else one(v) for v in vals]
    except ValueError:
        return None
    return pl.Series(s.name, parsed, dtype=pl.Date)


def tidy_indian(df: pl.DataFrame, *, drop_totals: bool = True) -> pl.DataFrame:
    """Total rows out; text amounts and day-first dates converted. Other columns are left as they are."""
    if drop_totals and df.width:
        text_cols = [c for c, t in df.schema.items() if t == pl.String]
        if text_cols:
            first = df.select(pl.coalesce([pl.col(c).str.strip_chars().replace("", None) for c in text_cols[:3]])).to_series()
            mask = first.map_elements(lambda v: bool(TOTAL_ROW.match(v)) if v else False, return_dtype=pl.Boolean).fill_null(False)
            df = df.filter(~mask)
    out = []
    for c, t in df.schema.items():
        if t != pl.String:
            continue
        conv = _date_column(df[c])
        if conv is None:
            conv = _amount_column(df[c])
        if conv is not None:
            out.append(conv)
    return df.with_columns(out) if out else df


# ── layout ──────────────────────────────────────────────────────────────────
def _grid(source, sheet: str | int | None) -> tuple[list[list], list[tuple[int, int, int, int]], str]:
    from openpyxl import load_workbook
    data = source if isinstance(source, (bytes, bytearray)) else Path(source).read_bytes()
    wb = load_workbook(io.BytesIO(data), data_only=True, read_only=False)
    if sheet is None:
        ws = max(wb.worksheets, key=lambda w: w.max_row * w.max_column)     # the sheet with the table
    elif isinstance(sheet, int):
        ws = wb.worksheets[sheet]
    else:
        ws = wb[sheet]
    rows = [list(r) for r in ws.iter_rows(values_only=True)]
    merges = [(m.min_row - 1, m.min_col - 1, m.max_row - 1, m.max_col - 1) for m in ws.merged_cells.ranges]
    return rows, merges, ws.title


def _is_texty(v) -> bool:
    t = _text(v)
    return bool(t) and parse_amount(t) is None and not isinstance(v, (int, float))


def find_header(rows: list[list], look: int = 30) -> int:
    """Index of the header row: the first row whose cells are mostly text labels, as wide as the table, with
    data rows under it."""
    width = max((sum(1 for v in r if _text(v)) for r in rows[: look + 20]), default=0)
    if not width:
        return 0
    for i, r in enumerate(rows[:look]):
        filled = [v for v in r if _text(v)]
        if len(filled) < max(2, 0.6 * width):
            continue
        if sum(_is_texty(v) for v in filled) < 0.7 * len(filled):
            continue
        below = [x for x in rows[i + 1:i + 6] if any(_text(v) for v in x)]
        if below and any(sum(1 for v in x if _text(v)) >= 0.5 * len(filled) for x in below):
            return i
    return 0


def read_indian_excel(source, sheet: str | int | None = None, *, return_report: bool = False):
    """A clean DataFrame from an Excel export (``.xlsx`` / ``.xlsm``): see the module docstring.
    ``return_report=True`` also returns what was done (header row, rows dropped, columns converted)."""
    rows, merges, title = _grid(source, sheet)
    if not rows:
        frame = pl.DataFrame()
        return (frame, {"sheet": title}) if return_report else frame
    h = find_header(rows)
    header = [_text(v) for v in rows[h]]
    # a merged group label in the row above the header ("Q1" over "Sales", "Units")
    for r0, c0, r1, c1 in merges:
        if r0 == h - 1 and r1 == h - 1 and c1 > c0:
            label = _text(rows[h - 1][c0])
            for c in range(c0, c1 + 1):
                if c < len(header) and label:
                    header[c] = f"{label} {header[c]}".strip()
        if r0 <= h <= r1 and c1 > c0:                  # a merged header cell spanning columns: fill across
            for c in range(c0 + 1, c1 + 1):
                if c < len(header) and not header[c]:
                    header[c] = header[c0]
    width = len(header)
    body = [list(r) + [None] * (width - len(r)) for r in rows[h + 1:]]
    keep_cols = [c for c in range(width) if header[c] or any(_text(r[c]) for r in body)]
    names, seen = [], {}
    for c in keep_cols:
        n = re.sub(r"\s+", " ", header[c]) or f"column_{c + 1}"
        seen[n] = seen.get(n, 0) + 1
        names.append(n if seen[n] == 1 else f"{n}_{seen[n]}")
    data = [[r[c] for c in keep_cols] for r in body if any(_text(r[c]) for c in keep_cols)]
    blank_rows = len(body) - len(data)
    cols = {}
    for j, n in enumerate(names):
        vals = [row[j] for row in data]
        kinds = {type(v) for v in vals if v is not None and _text(v)}
        if kinds and kinds <= {int, float} or kinds <= {int}:
            cols[n] = pl.Series(n, [None if v is None or not _text(v) else float(v) for v in vals], dtype=pl.Float64)
            if all(v is None or float(v).is_integer() for v in cols[n].to_list()):
                cols[n] = cols[n].cast(pl.Int64)
        elif kinds and all(k.__name__ in ("datetime", "date") for k in kinds):
            cols[n] = pl.Series(n, [v.date() if hasattr(v, "date") and callable(v.date) else v for v in vals], dtype=pl.Date)
        else:
            cols[n] = pl.Series(n, [None if v is None else _text(v) for v in vals], dtype=pl.String)
    frame = pl.DataFrame(cols)
    before = frame.height
    tidy = tidy_indian(frame)
    converted = [c for c in tidy.columns if tidy.schema[c] != frame.schema[c]]
    report = {"sheet": title, "header_row": h + 1, "title_rows_skipped": h, "blank_rows_dropped": blank_rows,
              "total_rows_dropped": before - tidy.height, "columns_converted": converted}
    return (tidy, report) if return_report else tidy


__all__ = ["read_indian_excel", "tidy_indian", "parse_amount", "find_header"]
