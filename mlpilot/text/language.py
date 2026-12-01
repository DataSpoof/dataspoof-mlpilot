"""Language and script detection that works offline, for any language.

``detect_script`` is exact (Unicode ranges). ``detect_language`` combines three signals:

1. the script: most scripts identify the language directly (Hangul -> ko, kana -> ja, Thai -> th,
   Bengali -> bn ...), and letters unique to Persian or Urdu separate them from Arabic;
2. for scripts shared by many languages (Latin, Cyrillic, Devanagari, Arabic) a stopword-overlap
   score over the built-in lists;
3. ``langdetect`` (``pip install langdetect``) when installed and the text is long enough, as a tie-breaker.
"""

from __future__ import annotations

from collections import Counter

import polars as pl

from ._unicode import RTL_SCRIPTS, UNSPACED_SCRIPTS, dominant_script, script_counts, word_pattern
from .stopwords import STOPWORDS

# language -> (English name, main script)
LANGUAGES = {
    "en": ("English", "Latin"), "es": ("Spanish", "Latin"), "fr": ("French", "Latin"), "de": ("German", "Latin"),
    "it": ("Italian", "Latin"), "pt": ("Portuguese", "Latin"), "nl": ("Dutch", "Latin"), "sv": ("Swedish", "Latin"),
    "da": ("Danish", "Latin"), "no": ("Norwegian", "Latin"), "fi": ("Finnish", "Latin"), "pl": ("Polish", "Latin"),
    "cs": ("Czech", "Latin"), "ro": ("Romanian", "Latin"), "hu": ("Hungarian", "Latin"), "tr": ("Turkish", "Latin"),
    "id": ("Indonesian", "Latin"), "ms": ("Malay", "Latin"), "vi": ("Vietnamese", "Latin"), "tl": ("Tagalog", "Latin"),
    "sw": ("Swahili", "Latin"), "ru": ("Russian", "Cyrillic"), "uk": ("Ukrainian", "Cyrillic"),
    "bg": ("Bulgarian", "Cyrillic"), "sr": ("Serbian", "Cyrillic"), "el": ("Greek", "Greek"),
    "ar": ("Arabic", "Arabic"), "fa": ("Persian", "Arabic"), "ur": ("Urdu", "Arabic"), "he": ("Hebrew", "Hebrew"),
    "hi": ("Hindi", "Devanagari"), "mr": ("Marathi", "Devanagari"), "ne": ("Nepali", "Devanagari"),
    "bn": ("Bengali", "Bengali"), "pa": ("Punjabi", "Gurmukhi"), "gu": ("Gujarati", "Gujarati"),
    "or": ("Odia", "Oriya"), "ta": ("Tamil", "Tamil"), "te": ("Telugu", "Telugu"), "kn": ("Kannada", "Kannada"),
    "ml": ("Malayalam", "Malayalam"), "si": ("Sinhala", "Sinhala"), "th": ("Thai", "Thai"), "lo": ("Lao", "Lao"),
    "km": ("Khmer", "Khmer"), "my": ("Burmese", "Myanmar"), "bo": ("Tibetan", "Tibetan"),
    "ka": ("Georgian", "Georgian"), "hy": ("Armenian", "Armenian"), "am": ("Amharic", "Ethiopic"),
    "zh": ("Chinese", "Han"), "ja": ("Japanese", "Japanese"), "ko": ("Korean", "Hangul"),
    "hi-Latn": ("Hindi (romanised / Hinglish)", "Latin"), "mn": ("Mongolian", "Cyrillic"), "dv": ("Dhivehi", "Thaana"),
}

# scripts that (nearly always) mean one language
_SCRIPT_LANGUAGE = {"Hangul": "ko", "Japanese": "ja", "Hiragana": "ja", "Katakana": "ja", "Han": "zh",
                    "Thai": "th", "Lao": "lo", "Khmer": "km", "Myanmar": "my", "Tibetan": "bo", "Greek": "el",
                    "Hebrew": "he", "Bengali": "bn", "Gurmukhi": "pa", "Gujarati": "gu", "Oriya": "or",
                    "Tamil": "ta", "Telugu": "te", "Kannada": "kn", "Malayalam": "ml", "Sinhala": "si",
                    "Georgian": "ka", "Armenian": "hy", "Ethiopic": "am", "Thaana": "dv"}
_SHARED = {"Latin": [lang for lang, (_, s) in LANGUAGES.items() if s == "Latin"],
           "Cyrillic": ["ru", "uk", "bg", "sr"], "Devanagari": ["hi", "mr", "ne"], "Arabic": ["ar", "fa", "ur"]}
_DEFAULT_FOR_SCRIPT = {"Latin": "en", "Cyrillic": "ru", "Devanagari": "hi", "Arabic": "ar"}
_URDU = set("ٹڈڑںےھۓ")
_PERSIAN = set("پچژگ") | {"ی", "ک"}
_UKRAINIAN = set("іїєґ")


def detect_script(text: str) -> str | None:
    """The dominant writing system of a text: ``Latin``, ``Arabic``, ``Devanagari``, ``Han``, ``Japanese`` ..."""
    return dominant_script(text)


def script_mix(text: str) -> dict:
    """Share of letters in each script, e.g. ``{"Latin": 0.6, "Devanagari": 0.4}`` for Hinglish."""
    counts = script_counts(text)
    total = sum(counts.values())
    return {s: round(n / total, 4) for s, n in sorted(counts.items(), key=lambda kv: -kv[1])} if total else {}


def _stopword_vote(text: str, candidates) -> tuple:
    words = [w.lower() for w in word_pattern().findall(text)]
    if not words:
        return None, 0.0
    scores = {lang: sum(w in STOPWORDS.get(lang.lower(), ()) for w in words) / len(words) for lang in candidates}
    best = max(scores.items(), key=lambda kv: (kv[1], kv[0] == "en"))
    second = sorted(scores.values())[-2] if len(scores) > 1 else 0.0
    return (best[0], best[1] - second) if best[1] > 0 else (None, 0.0)


def _langdetect(text: str):
    try:
        from langdetect import DetectorFactory, detect_langs
    except ImportError:
        return None
    DetectorFactory.seed = 0
    try:
        best = detect_langs(text)[0]
    except Exception:          # noqa: BLE001 - no features in text
        return None
    code = {"zh-cn": "zh", "zh-tw": "zh"}.get(best.lang, best.lang)
    return code, float(best.prob)


def detect_language(text: str, *, default: str = "und", use_langdetect: bool = True) -> str:
    """ISO 639-1 code of the text's language (``"und"`` when there is nothing to go on)."""
    return detect_language_scored(text, default=default, use_langdetect=use_langdetect)[0]


def detect_language_scored(text: str, *, default: str = "und", use_langdetect: bool = True) -> tuple:
    """``(language, confidence)`` - confidence is 0..1 and low for short or mixed texts."""
    if not text or not text.strip():
        return default, 0.0
    counts = script_counts(text)
    script = dominant_script(text)
    if script is None:
        return default, 0.0
    total = sum(counts.values())
    purity = max(counts.values()) / total if total else 0.0
    if script == "Japanese":
        purity = (counts.get("Han", 0) + counts.get("Hiragana", 0) + counts.get("Katakana", 0)) / total
    if script in _SCRIPT_LANGUAGE:
        return _SCRIPT_LANGUAGE[script], round(min(1.0, 0.5 + 0.5 * purity), 3)
    if script == "Arabic":
        letters = set(text)
        if letters & _URDU:
            return "ur", round(0.6 + 0.4 * purity, 3)
        if letters & _PERSIAN:
            return "fa", round(0.6 + 0.4 * purity, 3)
    if script == "Cyrillic" and set(text.lower()) & _UKRAINIAN:
        return "uk", round(0.6 + 0.4 * purity, 3)
    candidates = _SHARED.get(script)
    if not candidates:
        return default, 0.0
    lang, margin = _stopword_vote(text, candidates)
    n_words = len(word_pattern().findall(text))
    if use_langdetect and n_words >= 4 and (lang is None or margin < 0.08):
        found = _langdetect(text)
        if found and found[0] in candidates and (lang != "hi-Latn" or found[1] > 0.95):
            return found[0], round(found[1] * purity, 3)
    if lang is None:
        return _DEFAULT_FOR_SCRIPT.get(script, default), round(0.3 * purity, 3)
    return lang, round(min(1.0, 0.4 + 2.5 * margin) * purity, 3)


def language_info(code: str) -> dict:
    name, script = LANGUAGES.get(code, (code, None))
    return {"code": code, "name": name, "script": script, "rtl": script in RTL_SCRIPTS,
            "spaces": script not in UNSPACED_SCRIPTS | {"Japanese"}}


def language_profile(texts, *, sample: int = 5000) -> pl.DataFrame:
    """Language and script distribution of a collection: one row per language, most common first."""
    texts = [t for t in list(texts)[:sample] if isinstance(t, str) and t.strip()]
    langs = Counter(detect_language(t) for t in texts)
    total = max(1, len(texts))
    rows = [{"language": lang, "name": LANGUAGES.get(lang, (lang,))[0], "texts": n, "share": round(n / total, 4),
             "script": LANGUAGES.get(lang, (None, None))[1]} for lang, n in langs.most_common()]
    return pl.DataFrame(rows, schema={"language": pl.String, "name": pl.String, "texts": pl.Int64,
                                      "share": pl.Float64, "script": pl.String})


def script_profile(texts, *, sample: int = 5000) -> dict:
    """``{script: share of texts}`` over a collection, plus ``"mixed"``: texts mixing two scripts."""
    texts = [t for t in list(texts)[:sample] if isinstance(t, str) and t.strip()]
    scripts: Counter = Counter(detect_script(t) or "none" for t in texts)
    mixed = sum(1 for t in texts if len([s for s, v in script_mix(t).items() if v >= 0.2]) > 1)
    total = max(1, len(texts))
    out = {s: round(n / total, 4) for s, n in scripts.most_common()}
    out["mixed"] = round(mixed / total, 4)
    return out


def dominant_language(texts, *, sample: int = 500) -> str:
    """The most common language in a collection (``"und"`` when empty)."""
    langs = Counter(detect_language(t) for t in list(texts)[:sample] if isinstance(t, str) and t.strip())
    langs.pop("und", None)
    return langs.most_common(1)[0][0] if langs else "und"
