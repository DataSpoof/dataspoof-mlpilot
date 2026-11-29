"""Quote free-text values in the one-line ``{key: value, ...}`` items of domain packs.

YAML ends a plain value at a comma inside ``{...}``, so ``{term: X, definition: a, b and c}`` would
silently lose "b and c". Authors write naturally; this tool splits each flow mapping at the known
keys and double-quotes every free-text value (lists, nested mappings, numbers, booleans and values
already quoted are left alone). Run it after editing a pack:

    python scripts/normalize_domain_packs.py               # rewrite mlpilot/domains/packs/*.yaml
    python scripts/normalize_domain_packs.py --check       # exit 1 if a file needs it (CI)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KEYS = ("term", "full_form", "section", "definition", "formula", "related", "columns", "kpis", "use_cases", "name",
        "title", "check", "severity", "message", "optional", "kind", "params", "description", "task", "target",
        "requires", "models", "metrics", "unit", "direction", "fallbacks", "chart", "x", "y", "agg", "color", "when",
        "action", "key", "type", "synonyms", "steps", "use", "entity", "date", "amount", "order", "value", "numerator",
        "denominator", "start", "end", "windows", "aggs")
_KEY = re.compile(r"(" + "|".join(KEYS) + r"): ")      # matched only at the body start or after ", "
_LITERAL = re.compile(r"^(-?\d+(\.\d+)?|true|false|null|~)$")


def _split(body: str) -> list:
    """``[(key, raw value)]`` for the top level of a flow mapping body (without the braces)."""
    marks = []
    depth, quote, value_start = 0, None, -1
    for i, ch in enumerate(body):
        if quote:
            if ch == quote and body[i - 1] != "\\":
                quote = None
            continue
        if ch in "\"'" and i == value_start:        # a quote only opens a quoted value at its start
            quote = ch                             # (apostrophes inside text: "Simpson's paradox")
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        if depth == 0 and not quote:
            m = _KEY.match(body, i) if (i == 0 or body[i - 2:i] == ", ") else None
            if m:
                marks.append((i, m.group(1), m.end()))
                value_start = m.end()
    out = []
    for n, (start, key, vstart) in enumerate(marks):
        vend = marks[n + 1][0] - 2 if n + 1 < len(marks) else len(body)
        out.append((key, body[vstart:vend].strip()))
    return out


def _fix_value(v: str) -> str:
    if not v or v[0] in "[{\"'" or _LITERAL.match(v):
        return v
    return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'


def normalize_line(line: str) -> str:
    m = re.match(r"^(\s*(?:- |[A-Za-z0-9_]+: ))\{(.*)\}\s*$", line)
    if not m:
        return line
    prefix, body = m.group(1), m.group(2)
    parts = _split(body)
    if not parts:
        return line
    return prefix + "{" + ", ".join(f"{k}: {_fix_value(v)}" for k, v in parts) + "}"


def main(argv) -> int:
    check = "--check" in argv
    paths = sorted((ROOT / "mlpilot" / "domains" / "packs").glob("*.yaml"))
    changed = []
    for p in paths:
        text = p.read_text(encoding="utf-8")
        new = "\n".join(normalize_line(line) for line in text.split("\n"))
        if new != text:
            changed.append(p.name)
            if not check:
                p.write_text(new, encoding="utf-8")
    if check and changed:
        print("needs normalising:", ", ".join(changed))
        return 1
    print(("normalised: " + ", ".join(changed)) if changed and not check else "domain packs ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
