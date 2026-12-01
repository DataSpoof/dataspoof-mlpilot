"""Document processing: reading, structure, metadata, chunking and cross-document de-duplication.

* ``read_document(path)`` - .txt/.md/.html/.json/.csv natively; .pdf (``pip install pypdf``) and
  .docx (``pip install python-docx``) when installed. Returns a ``Document`` with text and metadata.
* ``segment_document(text)`` - blocks typed as heading (Markdown ``#``, numbered ``1.2 Title``,
  short title-case or ALL-CAPS lines), paragraph, list, table (Markdown pipes or tab-separated) and code.
* ``chunk_text(text, method=...)`` - ``fixed`` (with overlap), ``sentence``, ``paragraph``,
  ``recursive``, ``hierarchical`` (chunks carry their section path), ``semantic`` (split where
  consecutive sentences stop being similar) and ``contextual`` (each chunk prefixed with its document
  title and section, for retrieval). Sizes count words, or characters for Chinese/Japanese/Thai.
* ``dedupe_documents`` - near-duplicate documents with MinHash, any language.
"""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path

import numpy as np
import polars as pl

from .tokenize import count_tokens, split_paragraphs, split_sentences

DOCUMENT_EXTS = (".txt", ".md", ".markdown", ".html", ".htm", ".json", ".csv", ".pdf", ".docx", ".rst", ".log")


@dataclasses.dataclass
class Document:
    text: str
    metadata: dict = dataclasses.field(default_factory=dict)

    def blocks(self) -> list:
        return segment_document(self.text)

    def chunks(self, **options) -> list:
        return chunk_text(self.text, title=self.metadata.get("title"), **options)


def read_document(path) -> Document:
    """Read a document file into text plus metadata (title, pages, language, words ...)."""
    path = Path(path)
    ext = path.suffix.lower()
    meta: dict = {"source": str(path), "file_name": path.name, "extension": ext, "bytes": path.stat().st_size}
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ImportError("Reading PDF needs: pip install pypdf") from exc
        reader = PdfReader(str(path))
        text = "\n\n".join((p.extract_text() or "") for p in reader.pages)
        info = reader.metadata or {}
        meta.update({"pages": len(reader.pages), "title": getattr(info, "title", None),
                     "author": getattr(info, "author", None)})
    elif ext == ".docx":
        try:
            import docx   # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("Reading .docx needs: pip install python-docx") from exc
        d = docx.Document(str(path))
        parts = []
        for p in d.paragraphs:
            style = (p.style.name or "").lower() if p.style is not None else ""
            level = re.search(r"heading (\d)", style)
            parts.append(("#" * int(level.group(1)) + " " if level else "") + p.text)
        for t in d.tables:
            parts.append("\n".join(" | ".join(c.text for c in row.cells) for row in t.rows))
        text = "\n\n".join(x for x in parts if x.strip())
        cp = d.core_properties
        meta.update({"title": cp.title or None, "author": cp.author or None})
    else:
        raw = path.read_bytes()
        text = _decode(raw)
        if ext in (".html", ".htm"):
            title = re.search(r"(?is)<title[^>]*>(.*?)</title>", text)
            meta["title"] = title.group(1).strip() if title else None
            text = html_to_text(text)
        elif ext == ".json":
            try:
                text = _json_text(json.loads(text))
            except json.JSONDecodeError:
                pass
    return Document(text, {**meta, **document_metadata(text, title=meta.get("title"))})


def _decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    try:
        from charset_normalizer import from_bytes   # type: ignore[import-not-found]
        best = from_bytes(raw).best()
        if best is not None:
            return str(best)
    except ImportError:
        pass
    return raw.decode("latin-1")


def _json_text(obj) -> str:
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        return "\n".join(_json_text(v) for v in obj.values())
    if isinstance(obj, list):
        return "\n".join(_json_text(v) for v in obj)
    return ""


def html_to_text(html_text: str) -> str:
    """Readable text from HTML, keeping headings and paragraphs as lines."""
    import html as html_mod
    t = re.sub(r"(?is)<(script|style|noscript|nav|footer|header)[^>]*>.*?</\1>", " ", html_text)
    t = re.sub(r"(?is)<h([1-6])[^>]*>(.*?)</h\1>", lambda m: "\n\n" + "#" * int(m.group(1)) + " " + m.group(2) + "\n\n", t)
    t = re.sub(r"(?i)<li[^>]*>", "\n- ", t)
    t = re.sub(r"(?i)</t[dh]>", " | ", t)
    t = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</tr>|</table>|</ul>|</ol>", "\n", t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = html_mod.unescape(t)
    t = re.sub(r"[^\S\n]+", " ", t)
    return re.sub(r"\n\s*\n+", "\n\n", t).strip()


def document_metadata(text: str, *, title: str | None = None) -> dict:
    from .language import detect_language_scored
    lang, conf = detect_language_scored(text[:5000])
    blocks = segment_document(text)
    headings = [b["text"] for b in blocks if b["type"] == "heading"]
    return {"title": title or (headings[0] if headings else (text.strip().split("\n", 1)[0][:120] or None)),
            "language": lang, "language_confidence": conf, "characters": len(text), "words": count_tokens(text),
            "paragraphs": sum(b["type"] == "paragraph" for b in blocks), "headings": len(headings),
            "tables": sum(b["type"] == "table" for b in blocks), "lists": sum(b["type"] == "list" for b in blocks)}


# ── structure ────────────────────────────────────────────────────────────────

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_NUM_HEADING = re.compile(r"^((?:\d+\.)+\d*|[IVXLC]+\.|[A-Z]\.)\s+(\S.{0,100})$")
_LIST_ITEM = re.compile(r"^\s*(?:[-*•‣◦▪]|\d+[.)]|[a-z][.)])\s+")
_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$|\t")


def _heading_level(line: str):
    s = line.strip()
    m = _MD_HEADING.match(s)
    if m:
        return len(m.group(1)), m.group(2).strip()
    m = _NUM_HEADING.match(s)
    if m and not s.endswith((".", ",", ";", "。", "।")) and len(s.split()) <= 12:
        return min(6, m.group(1).count(".") or 1), s
    words = s.split()
    if 1 <= len(words) <= 10 and len(s) <= 80 and not s.endswith((".", ",", ";", ":", "?", "!", "。", "।", "؟")):
        letters = [c for c in s if c.isalpha()]
        if letters and len(letters) >= 3 and all(c.isupper() for c in letters if c.isascii()) and any(c.isascii() for c in letters):
            return 1, s
    return None


def segment_document(text: str) -> list:
    """Typed blocks: ``[{"type": "heading"|"paragraph"|"list"|"table"|"code", "text", "level", "section"}]``.

    ``section`` is the path of headings above the block (``"Intro > Scope"``).
    """
    blocks: list = []
    path: list = []
    lines = str(text or "").replace("\r\n", "\n").split("\n")
    i = 0

    def emit(kind, body, level=None):
        body = body.strip("\n")
        if body.strip():
            blocks.append({"type": kind, "text": body.strip(), "level": level,
                           "section": " > ".join(t for _, t in path) or None})

    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if line.strip().startswith("```"):
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith("```"):
                j += 1
            emit("code", "\n".join(lines[i + 1:j]))
            i = j + 1
            continue
        heading = _heading_level(line)
        prev_blank = i == 0 or not lines[i - 1].strip()
        next_blank = i + 1 >= len(lines) or not lines[i + 1].strip()
        if heading and (line.lstrip().startswith("#") or (prev_blank and next_blank) or _NUM_HEADING.match(line.strip())):
            level, title = heading
            while path and path[-1][0] >= level:
                path.pop()
            emit("heading", title, level)
            path.append((level, title))
            i += 1
            continue
        if _TABLE_ROW.search(line):
            j = i
            while j < len(lines) and lines[j].strip() and _TABLE_ROW.search(lines[j]):
                j += 1
            if j - i >= 2:
                emit("table", "\n".join(lines[i:j]))
                i = j
                continue
        if _LIST_ITEM.match(line):
            j = i
            while j < len(lines) and lines[j].strip() and (_LIST_ITEM.match(lines[j]) or lines[j].startswith("  ")):
                j += 1
            emit("list", "\n".join(lines[i:j]))
            i = j
            continue
        j = i
        while j < len(lines) and lines[j].strip() and not (j > i and (_LIST_ITEM.match(lines[j]) or
                                                                     lines[j].lstrip().startswith(("#", "```")))):
            j += 1
        emit("paragraph", " ".join(ln.strip() for ln in lines[i:j]) if not _is_unspaced(lines[i]) else "".join(
            ln.strip() for ln in lines[i:j]))
        i = j
    return blocks


def _is_unspaced(s: str) -> bool:
    from .metrics import is_unspaced
    return is_unspaced(s)


def extract_tables(text: str) -> list:
    """Tables in a text (Markdown pipe tables or tab-separated blocks) as Polars DataFrames."""
    out = []
    for b in segment_document(text):
        if b["type"] != "table":
            continue
        rows = []
        for ln in b["text"].split("\n"):
            if re.match(r"^\s*\|?\s*:?-{3,}", ln):
                continue
            cells = [c.strip() for c in (ln.strip().strip("|").split("|") if "|" in ln else ln.split("\t"))]
            rows.append(cells)
        if len(rows) >= 2:
            width = max(len(r) for r in rows)
            header, seen = [], set()
            for k, h in enumerate(rows[0] + [""] * (width - len(rows[0]))):
                h = h or f"column_{k}"
                header.append(h if h not in seen else f"{h}_{k}")
                seen.add(h)
            body = [r + [""] * (width - len(r)) for r in rows[1:]]
            out.append(pl.DataFrame(body, schema=header, orient="row"))
    return out


# ── chunking ─────────────────────────────────────────────────────────────────

def _size(text: str) -> int:
    return count_tokens(text)


def _join(parts) -> str:
    parts = [p for p in parts if p]
    if parts and all(_is_unspaced(p) for p in parts):
        return "".join(parts)
    return " ".join(parts)


def _pack(units, size: int, overlap: int) -> list:
    """Greedy packing of units (sentences / paragraphs) into chunks of ~``size``, with unit overlap."""
    chunks: list = []
    cur: list = []
    cur_size = 0
    for u in units:
        n = _size(u)
        if cur and cur_size + n > size:
            chunks.append(_join(cur))
            keep: list = []
            kept = 0
            for prev in reversed(cur):
                if kept + _size(prev) > overlap:
                    break
                keep.insert(0, prev)
                kept += _size(prev)
            cur, cur_size = keep, kept
        if n > size:   # a unit longer than a chunk: split it on words
            for piece in _fixed(u, size, overlap):
                chunks.append(piece)
            cur, cur_size = [], 0
            continue
        cur.append(u)
        cur_size += n
    if cur:
        chunks.append(_join(cur))
    return chunks


def _fixed(text: str, size: int, overlap: int) -> list:
    from .tokenize import graphemes
    if _is_unspaced(text):
        units = graphemes(text)
        sep = ""
    else:
        units = text.split()
        sep = " "
    step = max(1, size - overlap)
    return [sep.join(units[i:i + size]) for i in range(0, max(1, len(units) - overlap), step) if units[i:i + size]]


def _semantic(sentences: list, size: int, threshold: float | None, encoder) -> list:
    if len(sentences) < 3:
        return [_join(sentences)]
    if encoder is not None:
        v = encoder.encode(sentences)
    else:
        from sklearn.preprocessing import normalize

        from .vectorize import multilingual_vectorizer
        v = normalize(multilingual_vectorizer(min_df=1).fit_transform(sentences)).toarray()
    # similarity of each sentence to a window of the next ones
    sims = np.array([float(v[i] @ v[i + 1:i + 3].mean(axis=0)) for i in range(len(sentences) - 1)])
    cut = threshold if threshold is not None else float(np.percentile(sims, 25))
    chunks, cur = [], [sentences[0]]
    for i, s in enumerate(sentences[1:]):
        if (sims[i] < cut and _size(_join(cur)) >= size // 4) or _size(_join(cur + [s])) > size:
            chunks.append(_join(cur))
            cur = []
        cur.append(s)
    if cur:
        chunks.append(_join(cur))
    return chunks


def chunk_text(text, *, method: str = "recursive", size: int = 200, overlap: int = 30, title: str | None = None,
               threshold: float | None = None, encoder=None, as_frame: bool = False):
    """Split a document into chunks for retrieval or long-text models.

    Returns ``[{"text", "index", "section", "words"}]`` (or a DataFrame with ``as_frame=True``).
    ``size`` and ``overlap`` are in words (characters for unspaced scripts).
    """
    text = str(text or "").strip()
    if not text:
        return pl.DataFrame() if as_frame else []
    method = method.lower()
    sections: list = []           # (section path, text)
    if method in ("hierarchical", "contextual", "recursive"):
        cur_sec: str | None = None
        buf: list = []
        for b in segment_document(text):
            if b["type"] == "heading":
                if buf:
                    sections.append((cur_sec, buf))
                cur_sec, buf = (f"{b['section']} > {b['text']}" if b["section"] else b["text"]), []
            else:
                buf.append(b["text"])
        if buf:
            sections.append((cur_sec, buf))
    else:
        sections = [(None, [text])]
    out: list = []
    for section, parts in sections:
        body = "\n\n".join(parts)
        if method == "fixed":
            pieces = _fixed(body, size, overlap)
        elif method == "sentence":
            pieces = _pack(split_sentences(body), size, overlap)
        elif method == "paragraph":
            pieces = _pack(split_paragraphs(body), size, 0)
        elif method == "semantic":
            pieces = _semantic(split_sentences(body), size, threshold, encoder)
        elif method in ("recursive", "hierarchical", "contextual"):
            pieces = []
            for para in parts:      # paragraphs first, sentences inside long paragraphs
                pieces += [para] if _size(para) <= size else _pack(split_sentences(para), size, overlap)
            pieces = _pack(pieces, size, 0) if method == "recursive" else _merge_small(pieces, size)
        else:
            raise ValueError("method must be fixed, sentence, paragraph, recursive, hierarchical, semantic or contextual")
        for p in pieces:
            chunk = p
            if method == "contextual":
                prefix = " > ".join(x for x in (title, section) if x)
                chunk = f"{prefix}\n\n{p}" if prefix else p
            out.append({"text": chunk, "index": len(out), "section": section, "words": _size(p)})
    return pl.DataFrame(out) if as_frame else out


def _merge_small(pieces: list, size: int) -> list:
    out: list = []
    for p in pieces:
        if out and _size(out[-1]) + _size(p) <= size:
            out[-1] = out[-1] + "\n\n" + p
        else:
            out.append(p)
    return out


def chunk_frame(df: pl.DataFrame, column: str, *, id_column: str | None = None, **options) -> pl.DataFrame:
    """Chunk every document in a DataFrame column: one row per chunk with the document id."""
    rows = []
    ids = df[id_column].to_list() if id_column else list(range(df.height))
    for doc_id, text in zip(ids, df[column].to_list()):
        for c in chunk_text(text, **options):
            rows.append({"document": doc_id, **c})
    return pl.DataFrame(rows)


def dedupe_documents(texts, *, threshold: float = 0.8, keep: str = "first") -> dict:
    """Near-duplicate documents: ``{"keep": [indices], "drop": [indices], "groups": [[...]]}``."""
    from .quality import near_duplicate_groups
    groups = near_duplicate_groups(list(texts), threshold=threshold)
    drop = set()
    for g in groups:
        if keep == "longest":
            best = max(g, key=lambda i: len(str(texts[i] or "")))
        else:
            best = g[0]
        drop |= set(g) - {best}
    return {"keep": [i for i in range(len(texts)) if i not in drop], "drop": sorted(drop), "groups": groups}


def read_documents(folder, *, recursive: bool = True) -> pl.DataFrame:
    """Read every document in a folder: ``path, text, title, language, words, ...`` per file."""
    root = Path(folder)
    files = sorted(p for p in (root.rglob("*") if recursive else root.glob("*"))
                   if p.is_file() and p.suffix.lower() in DOCUMENT_EXTS)
    rows = []
    for f in files:
        try:
            d = read_document(f)
        except ImportError:
            continue
        rows.append({"path": str(f), "text": d.text, **{k: d.metadata.get(k) for k in
                     ("title", "language", "words", "paragraphs", "headings", "tables")},
                     "label": f.parent.name if f.parent != root else None})
    return pl.DataFrame(rows)
