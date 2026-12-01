"""Unicode building blocks shared by the text modules: scripts, word characters, emoji.

Nothing here assumes English or even spaces between words. Scripts are identified from Unicode
code-point ranges (no external data); a "word character" is any letter, digit or combining mark,
so Devanagari vowel signs, Arabic diacritics and Thai tone marks stay inside their words.
"""

from __future__ import annotations

import bisect
import functools
import re
import sys
import unicodedata

# (start, end, script) - sorted, non-overlapping. Covers the scripts of every widely written language.
_SCRIPT_RANGES = [
    (0x0041, 0x005A, "Latin"), (0x0061, 0x007A, "Latin"), (0x00C0, 0x024F, "Latin"),
    (0x0250, 0x02AF, "Latin"), (0x0370, 0x03FF, "Greek"), (0x0400, 0x052F, "Cyrillic"),
    (0x0530, 0x058F, "Armenian"), (0x0590, 0x05FF, "Hebrew"), (0x0600, 0x06FF, "Arabic"),
    (0x0700, 0x074F, "Syriac"), (0x0750, 0x077F, "Arabic"), (0x0780, 0x07BF, "Thaana"),
    (0x0860, 0x08FF, "Arabic"), (0x0900, 0x097F, "Devanagari"), (0x0980, 0x09FF, "Bengali"),
    (0x0A00, 0x0A7F, "Gurmukhi"), (0x0A80, 0x0AFF, "Gujarati"), (0x0B00, 0x0B7F, "Oriya"),
    (0x0B80, 0x0BFF, "Tamil"), (0x0C00, 0x0C7F, "Telugu"), (0x0C80, 0x0CFF, "Kannada"),
    (0x0D00, 0x0D7F, "Malayalam"), (0x0D80, 0x0DFF, "Sinhala"), (0x0E00, 0x0E7F, "Thai"),
    (0x0E80, 0x0EFF, "Lao"), (0x0F00, 0x0FFF, "Tibetan"), (0x1000, 0x109F, "Myanmar"),
    (0x10A0, 0x10FF, "Georgian"), (0x1100, 0x11FF, "Hangul"), (0x1200, 0x139F, "Ethiopic"),
    (0x13A0, 0x13FF, "Cherokee"), (0x1780, 0x17FF, "Khmer"), (0x1800, 0x18AF, "Mongolian"),
    (0x1C80, 0x1C8F, "Cyrillic"), (0x1E00, 0x1EFF, "Latin"), (0x1F00, 0x1FFF, "Greek"),
    (0x2C00, 0x2C5F, "Glagolitic"), (0x2C60, 0x2C7F, "Latin"), (0x2D30, 0x2D7F, "Tifinagh"),
    (0x2DE0, 0x2DFF, "Cyrillic"), (0x2E80, 0x2FDF, "Han"), (0x3005, 0x3007, "Han"),
    (0x3021, 0x3029, "Han"), (0x3038, 0x303B, "Han"), (0x3040, 0x309F, "Hiragana"),
    (0x30A0, 0x30FF, "Katakana"), (0x3100, 0x312F, "Bopomofo"), (0x3130, 0x318F, "Hangul"),
    (0x31A0, 0x31BF, "Bopomofo"), (0x31F0, 0x31FF, "Katakana"), (0x3400, 0x4DBF, "Han"),
    (0x4E00, 0x9FFF, "Han"), (0xA640, 0xA69F, "Cyrillic"), (0xA720, 0xA7FF, "Latin"),
    (0xA8E0, 0xA8FF, "Devanagari"), (0xA960, 0xA97F, "Hangul"), (0xAB30, 0xAB6F, "Latin"),
    (0xAC00, 0xD7FF, "Hangul"), (0xF900, 0xFAFF, "Han"), (0xFB00, 0xFB06, "Latin"),
    (0xFB1D, 0xFB4F, "Hebrew"), (0xFB50, 0xFDFF, "Arabic"), (0xFE70, 0xFEFF, "Arabic"),
    (0xFF21, 0xFF3A, "Latin"), (0xFF41, 0xFF5A, "Latin"), (0xFF66, 0xFF9F, "Katakana"),
    (0xFFA0, 0xFFDC, "Hangul"), (0x20000, 0x323AF, "Han"),
]
_STARTS = [r[0] for r in _SCRIPT_RANGES]

# Scripts written without spaces between words: tokenised by a segmenter when one is installed,
# otherwise into character n-grams (the standard approach of CJK search engines).
UNSPACED_SCRIPTS = frozenset({"Han", "Hiragana", "Katakana", "Thai", "Lao", "Khmer", "Myanmar", "Tibetan"})
RTL_SCRIPTS = frozenset({"Arabic", "Hebrew", "Syriac", "Thaana"})

# Emoji and pictographs (kept narrow: the old cleaner's range swallowed every CJK character).
_EMOJI_RANGES = (r"\U0001F000-\U0001FAFF☀-➿⬀-⯿⌀-⏿←-⇿"
                 r"Ⓜ〰〽㊗㊙\U0001F1E6-\U0001F1FF")
EMOJI = re.compile(f"[{_EMOJI_RANGES}](?:[️‍\U0001F3FB-\U0001F3FF]*[{_EMOJI_RANGES}])*[️]?")


def script_of(ch: str) -> str | None:
    """The script of one character (``"Latin"``, ``"Devanagari"``, ``"Han"`` ...), or None."""
    cp = ord(ch)
    i = bisect.bisect_right(_STARTS, cp) - 1
    if i >= 0 and _SCRIPT_RANGES[i][0] <= cp <= _SCRIPT_RANGES[i][1]:
        return _SCRIPT_RANGES[i][2]
    return None


@functools.lru_cache(maxsize=1)
def _mark_class() -> str:
    """A regex character class of every combining mark (Mn, Mc, Me) in the main Unicode planes."""
    ranges: list = []
    start: int | None = None
    prev = 0
    for cp in list(range(0x0300, 0x30000)) + list(range(0xE0100, 0xE01F0)):
        if unicodedata.category(chr(cp))[0] == "M":
            if start is None:
                start = prev = cp
            elif cp == prev + 1:
                prev = cp
            else:
                ranges.append((start, prev))
                start = prev = cp
    if start is not None:
        ranges.append((start, prev))
    return "".join(re.escape(chr(a)) if a == b else f"{re.escape(chr(a))}-{re.escape(chr(b))}" for a, b in ranges)


@functools.lru_cache(maxsize=1)
def word_pattern() -> re.Pattern:
    """Runs of letters, digits and combining marks, joined by internal apostrophes or hyphens."""
    w = rf"[^\W_]|[{_mark_class()}]|[‌‍]"     # ZWNJ / ZWJ are part of Persian and Indic words
    return re.compile(rf"(?:{w})+(?:['’\-](?:{w})+)*")


def is_word_char(ch: str) -> bool:
    return ch.isalnum() or unicodedata.category(ch)[0] == "M"


def script_counts(text: str) -> dict:
    """How many letters of each script a text contains (marks, digits and punctuation not counted)."""
    out: dict = {}
    for ch in text or "":
        if ch.isalpha():
            s = script_of(ch) or "Other"
            out[s] = out.get(s, 0) + 1
    return out


def dominant_script(text: str) -> str | None:
    counts = script_counts(text)
    if not counts:
        return None
    # Japanese mixes Han and kana: kana anywhere makes the text Japanese-script
    if counts.get("Hiragana", 0) + counts.get("Katakana", 0) and "Han" in counts:
        kana = counts.pop("Hiragana", 0) + counts.pop("Katakana", 0)
        counts["Japanese"] = kana + counts.pop("Han")
    return max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]


def strip_marks_of(text: str, scripts=("Latin", "Greek", "Cyrillic")) -> str:
    """Remove accents from letters of the given scripts only.

    Combining marks are letters' vowels in Indic and Southeast-Asian scripts, so removing every
    mark (the usual ``unicodedata`` recipe) would destroy Hindi or Thai words.
    """
    out, keep = [], set(scripts)
    base_script = None
    for ch in unicodedata.normalize("NFD", text):
        if unicodedata.category(ch)[0] == "M":
            if base_script in keep:
                continue
        else:
            base_script = script_of(ch)
        out.append(ch)
    return unicodedata.normalize("NFC", "".join(out))


MAX_UNICODE = sys.maxunicode
