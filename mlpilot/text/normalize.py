"""Text normalization for any language.

``normalize_text`` is one configurable function; every option defaults to a safe choice that
never destroys meaning in non-Latin scripts (accents are only stripped from Latin, Greek and
Cyrillic letters; joiners that Persian and Indic spelling needs are kept). Language-specific rules:

* **Arabic / Persian / Urdu**: remove tashkeel (short-vowel marks) and tatweel, unify alef forms,
  optionally ``ى``->``ي`` and ``ة``->``ه``; Persian/Urdu yeh and kaf unified for search.
* **Hindi and other Indic scripts**: canonical nukta forms (``क़`` vs ``क़``), optional nukta removal,
  danda (``।``) kept as sentence punctuation.
* **Chinese / Japanese**: full-width letters and digits to half-width (NFKC), optional
  Traditional <-> Simplified conversion (``pip install opencc-python-reimplemented``).
* **Turkish / Azerbaijani**: dotted and dotless i lowercase correctly; **German**: ``casefold`` turns ß into ss.
* Native digits (Arabic-Indic, Devanagari, Bengali, Thai ...) to ASCII with ``digits="ascii"``.
"""

from __future__ import annotations

import html
import re
import unicodedata

from ._unicode import EMOJI, strip_marks_of

_URL = re.compile(r"(?i)\b(?:https?://|ftp://|www\.)[^\s<>\"']+")
_EMAIL = re.compile(r"(?i)\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_MENTION = re.compile(r"(?<![\w@])@[^\W_][\w.]{0,30}")
_HASHTAG = re.compile(r"(?<![\w#])#([^\W_][\w]*)")
_NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:[.,]\d+)*(?:%|\b)")
_TAG = re.compile(r"<[^>]{1,500}>")
_SCRIPT_STYLE = re.compile(r"(?is)<(script|style)[^>]*>.*?</\1>")
_ZERO_WIDTH_SAFE = dict.fromkeys(map(ord, "​⁠﻿­᠎"), None)
_ZERO_WIDTH_ALL = {**_ZERO_WIDTH_SAFE, **dict.fromkeys(map(ord, "‌‍"), None)}
_BIDI = dict.fromkeys(map(ord, "‎‏‪‫‬‭‮⁦⁧⁨⁩"), None)
_CONTROL = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x9F]")
_SPACE = re.compile(r"[^\S\n]+")
_NEWLINES = re.compile(r"\n{3,}")
_PUNCT_MAP = str.maketrans({"‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
                            "“": '"', "”": '"', "„": '"', "«": '"', "»": '"',
                            "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-",
                            "―": "-", "−": "-", "…": "...", " ": " "})

# Markdown: images, links, code fences, inline code, headings, emphasis, lists, quotes, tables
_MD_RULES = [
    (re.compile(r"```.*?```", re.S), " "), (re.compile(r"!\[([^\]]*)\]\([^)]*\)"), r"\1"),
    (re.compile(r"\[([^\]]+)\]\([^)]*\)"), r"\1"), (re.compile(r"`([^`]*)`"), r"\1"),
    (re.compile(r"(?m)^\s{0,3}#{1,6}\s*"), ""), (re.compile(r"(\*\*|__)(.+?)\1"), r"\2"),
    (re.compile(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])"), r"\1"), (re.compile(r"~~(.+?)~~"), r"\1"),
    (re.compile(r"(?m)^\s{0,3}>\s?"), ""), (re.compile(r"(?m)^\s*[-*+]\s+"), ""),
    (re.compile(r"(?m)^\s*\|?(\s*:?-{3,}:?\s*\|)+\s*:?-*:?\s*$"), ""), (re.compile(r"\s*\|\s*"), " "),
]

# Arabic script
_TASHKEEL = re.compile("[ؐ-ًؚ-ٰٟۖ-ۜ۟-۪ۨ-ۭ࣓-ࣿ]")
_TATWEEL = "ـ"
_ALEF = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"})
_ARABIC_TO_PERSIAN = str.maketrans({"ي": "ی", "ك": "ک", "ى": "ی"})
_NUKTA = "़"

_REPLACE_CHOICES = ("keep", "remove", "token")


def _apply(pattern, text, how, token):
    if how == "keep":
        return text
    if how not in _REPLACE_CHOICES:
        raise ValueError(f"expected one of {_REPLACE_CHOICES}, got {how!r}")
    return pattern.sub(f" {token} " if how == "token" else " ", text)


def _native_digits(text: str) -> str:
    return "".join(str(unicodedata.digit(c)) if c.isdigit() and not c.isascii() and unicodedata.digit(c, None) is not None
                   else c for c in text)


def _strip_punct(text: str, keep: str = "") -> str:
    return "".join(" " if unicodedata.category(c)[0] == "P" and c not in keep else c for c in text)


def _lower(text: str, language: str | None, case: str) -> str:
    if case == "none":
        return text
    if language in ("tr", "az"):
        text = text.replace("I", "ı").replace("İ", "i")
    return text.casefold() if case == "casefold" else text.lower()


def normalize_text(text, *, language: str | None = None, form: str = "NFKC", case: str = "lower",
                   strip_accents: bool = False, zero_width: str = "safe", html_entities: bool = True,
                   html_tags: bool = True, markdown: bool = False, urls: str = "keep", emails: str = "keep",
                   mentions: str = "keep", hashtags: str = "keep", numbers: str = "keep", emoji: str = "keep",
                   digits: str = "keep", max_repeat: int | None = 3, punctuation: str = "keep",
                   arabic: str = "standard", nukta: str = "canonical", chinese: str | None = None,
                   whitespace: bool = True) -> str:
    """Normalize one text. Returns ``""`` for None.

    ``form``: Unicode normal form ``"NFC"``, ``"NFKC"`` (default: also unfolds ligatures ``ﬁ``->``fi``,
    full-width ``Ａ``->``A``, superscripts), ``"NFD"``, ``"NFKD"`` or ``None``.
    ``case``: ``"lower"``, ``"casefold"`` (ß->ss) or ``"none"``. Turkish dotted/dotless i is handled when
    ``language="tr"``.
    ``strip_accents``: remove accents from Latin/Greek/Cyrillic letters only (``café``->``cafe``).
    ``zero_width``: ``"safe"`` removes zero-width spaces, BOM and soft hyphens but keeps ZWJ/ZWNJ,
    which Persian, Indic scripts and emoji sequences need; ``"all"`` removes them too; ``"keep"``.
    ``urls`` / ``emails`` / ``mentions`` / ``hashtags`` / ``numbers`` / ``emoji``: ``"keep"``, ``"remove"``,
    or ``"token"`` (replace with ``<url>``, ``<email>``, ``<user>``, ``<hashtag>``, ``<num>``, ``<emoji>``).
    ``hashtags="text"`` keeps the word without ``#``.
    ``digits="ascii"``: native digits (``٣``, ``३``, ``৩``, ``๓``) to ``3``.
    ``max_repeat``: collapse a character repeated more than N times (``soooooo``->``sooo``).
    ``punctuation``: ``"keep"``, ``"normalize"`` (curly quotes, dashes, ellipsis to ASCII) or ``"remove"``
    (every Unicode punctuation mark, including ``।``, ``؟``, ``。``).
    ``arabic``: ``"none"``, ``"standard"`` (tashkeel, tatweel, alef forms) or ``"aggressive"`` (also
    ``ى``->``ي``, ``ة``->``ه``; Persian/Urdu: Arabic yeh/kaf to Persian forms).
    ``nukta`` (Devanagari): ``"canonical"`` or ``"remove"``.
    ``chinese``: ``None``, ``"t2s"`` (Traditional to Simplified) or ``"s2t"``.
    """
    if text is None:
        return ""
    text = str(text)
    if html_tags and "<" in text:
        text = _SCRIPT_STYLE.sub(" ", text)
        text = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</li>|</h\d>", "\n", text)
        text = _TAG.sub(" ", text)
    if html_entities and "&" in text:
        text = html.unescape(text)
    if markdown:
        for pattern, repl in _MD_RULES:
            text = pattern.sub(repl, text)
    if form:
        text = unicodedata.normalize(form, text)   # type: ignore[arg-type]
    if zero_width != "keep":
        text = text.translate(_ZERO_WIDTH_ALL if zero_width == "all" else _ZERO_WIDTH_SAFE)
    text = text.translate(_BIDI)
    text = _CONTROL.sub(" ", text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " "))
    text = _apply(_URL, text, urls, "<url>")
    text = _apply(_EMAIL, text, emails, "<email>")
    text = _apply(_MENTION, text, mentions, "<user>")
    if hashtags == "text":
        text = _HASHTAG.sub(r"\1", text)
    else:
        text = _apply(_HASHTAG, text, hashtags, "<hashtag>")
    text = _apply(EMOJI, text, emoji, "<emoji>")
    if digits == "ascii":
        text = _native_digits(text)
    text = _apply(_NUMBER, text, numbers, "<num>")
    if arabic != "none" and any("؀" <= c <= "ۿ" for c in text):
        text = _TASHKEEL.sub("", text).replace(_TATWEEL, "").translate(_ALEF)
        if arabic == "aggressive":
            if language in ("fa", "ur"):
                text = text.translate(_ARABIC_TO_PERSIAN)
            else:
                text = text.replace("ى", "ي").replace("ة", "ه")
    if _NUKTA in text or any("क़" <= c <= "य़" for c in text):
        text = unicodedata.normalize("NFC", text)      # one spelling of क़ ख़ ग़ ज़ ड़ ढ़ फ़ य़
        if nukta == "remove":
            text = unicodedata.normalize("NFD", text).replace(_NUKTA, "")
    if chinese:
        text = _convert_chinese(text, chinese)
    if strip_accents:
        text = strip_marks_of(text)
    text = _lower(text, language, case)
    if punctuation == "normalize":
        text = text.translate(_PUNCT_MAP)
    elif punctuation == "remove":
        keep = "<>" if "token" in (urls, emails, mentions, hashtags, numbers, emoji) else ""
        text = _strip_punct(text.translate(_PUNCT_MAP), keep)
    elif punctuation != "keep":
        raise ValueError("punctuation must be 'keep', 'normalize' or 'remove'")
    if max_repeat:
        text = re.sub(rf"(\D)\1{{{max_repeat},}}", lambda m: m.group(1) * max_repeat, text)
    if whitespace:
        text = _NEWLINES.sub("\n\n", _SPACE.sub(" ", text))
        text = "\n".join(line.strip() for line in text.split("\n")).strip()
    return text


def _convert_chinese(text: str, how: str) -> str:
    try:
        import opencc   # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError("chinese='t2s'/'s2t' needs: pip install opencc-python-reimplemented") from exc
    return opencc.OpenCC(how).convert(text)


def normalize_texts(texts, **options) -> list:
    """``normalize_text`` over a list (None stays ``""``)."""
    return [normalize_text(t, **options) for t in texts]


# presets for common jobs
PRESETS: dict[str, dict] = {
    "search": dict(case="casefold", strip_accents=True, punctuation="remove", arabic="aggressive", digits="ascii"),
    "ml": dict(urls="token", emails="token", mentions="token", numbers="keep", emoji="keep", punctuation="normalize"),
    "social": dict(urls="token", emails="token", mentions="token", hashtags="text", emoji="token", max_repeat=2,
                   punctuation="normalize"),
    "display": dict(form="NFC", case="none", punctuation="keep", max_repeat=None),
    "llm": dict(form="NFC", case="none", html_tags=True, markdown=False, max_repeat=None),
}


def normalize_preset(text, preset: str = "ml", **overrides) -> str:
    """``normalize_text`` with a named preset: ``search``, ``ml``, ``social``, ``display`` or ``llm``."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    return normalize_text(text, **{**PRESETS[preset], **overrides})
