"""Text-quality analysis for any language.

Per text: length, words, sentences, lexical diversity, repetition, readability, gibberish,
information density, completeness, script mix, language and its confidence, PII hits, toxicity.
Per collection: exact and near duplicates (MinHash), boilerplate lines, language consistency,
label-text consistency (texts whose label a cross-validated model strongly disputes).

``analyze_text_quality(df, "review")`` returns a ``TextQualityReport`` with a 0-100 score,
an issue list, per-row flags (``report.rows``) and ``summary()``.
"""

from __future__ import annotations

import dataclasses
import math
import re
from collections import Counter

import numpy as np
import polars as pl

from ._unicode import UNSPACED_SCRIPTS, script_of
from .language import detect_language_scored, script_mix
from .stopwords import get_stopwords
from .tokenize import count_tokens, split_sentences, tokenize

_VOWELS = set("aeiouyàáâãäåèéêëìíîïòóôõöùúûüýÿæœ")
_KEYBOARD_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm", "1234567890")
_PII = {
    "email": re.compile(r"(?i)\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"),
    "phone": re.compile(r"(?<!\d)(?:\+\d{1,3}[\s-]?)?(?:\(?\d{2,5}\)?[\s-]?)?\d{3,5}[\s-]?\d{4}(?!\d)"),
    "credit_card": re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)"),
    "ip_address": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "iban": re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
    "aadhaar": re.compile(r"(?<!\d)\d{4}\s\d{4}\s\d{4}(?!\d)"),
}
# a small multilingual lexicon of strong abuse; pass your own with toxic_words=... or use detoxify
_TOXIC = {
    "en": "idiot stupid moron dumb loser trash scum bastard bitch asshole fuck fucking shit crap hate kill die".split(),
    "es": "idiota estúpido imbécil basura mierda puta cabrón pendejo".split(),
    "fr": "idiot stupide connard merde salope putain débile".split(),
    "de": "idiot dumm arschloch scheiße scheisse hure blöd".split(),
    "hi": "बेवकूफ मूर्ख कमीना गधा हरामी पागल".split(),
    "hi-latn": "bewakoof chutiya kamina harami pagal gadha bakwas".split(),
    "ar": "غبي حمار حقير كلب تافه".split(),
    "zh": "傻逼 白痴 笨蛋 垃圾 去死 混蛋".split(),
    "ru": "идиот дурак тупой сука мразь".split(),
    "pt": "idiota estúpido merda lixo burro".split(),
}
_TOXIC_ALL = frozenset(w for words in _TOXIC.values() for w in words)


def _letters(text: str) -> int:
    return sum(c.isalpha() for c in text)


def _syllables_latin(word: str) -> int:
    groups = re.findall(r"[aeiouyàáâäèéêëìíîïòóôöùúûü]+", word.lower())
    n = len(groups) - (1 if word.lower().endswith("e") and len(groups) > 1 else 0)
    return max(1, n)


def readability(text: str, language: str | None = None) -> dict:
    """Readability in a form that is meaningful for the language.

    English: Flesch reading ease and Flesch-Kincaid grade; Spanish: Fernández-Huerta; French: Kandel-Moles;
    German: Amstad; Italian: Flesch-Vacca. Every language: average sentence length (in words; in characters
    for Chinese/Japanese/Thai) and average word length, plus a 0-100 ``ease`` comparable across texts of the same language.
    """
    sentences = split_sentences(text) or ([text] if text else [])
    n_sent = max(1, len(sentences))
    words = tokenize(text, lowercase=False, cjk="char")
    n_words = max(1, len(words))
    unspaced = bool(words) and sum(script_of(w[0]) in UNSPACED_SCRIPTS for w in words) > len(words) / 2
    asl = n_words / n_sent
    awl = sum(len(w) for w in words) / n_words
    out = {"sentences": len(sentences), "avg_sentence_length": round(asl, 2), "avg_word_length": round(awl, 2)}
    lang = (language or "").lower()
    if lang in ("en", "es", "fr", "de", "it", "pt", "nl") and not unspaced:
        spw = sum(_syllables_latin(w) for w in words) / n_words
        formulas = {
            "en": 206.835 - 1.015 * asl - 84.6 * spw, "es": 206.84 - 1.02 * asl - 60 * spw,
            "fr": 207 - 1.015 * asl - 73.6 * spw, "de": 180 - asl - 58.5 * spw,
            "it": 217 - 1.3 * asl - 60 * spw, "pt": 248.835 - 1.015 * asl - 84.6 * spw,
            "nl": 206.84 - 0.93 * asl - 77 * spw,
        }
        out["flesch"] = round(formulas[lang], 2)
        if lang == "en":
            out["fk_grade"] = round(0.39 * asl + 11.8 * spw - 15.59, 2)
        ease = formulas[lang]
    else:
        # language-neutral: shorter sentences and words read more easily
        target_asl = 25.0 if unspaced else 15.0
        target_awl = 1.5 if unspaced else 5.0
        ease = 100 - 35 * max(0.0, asl / target_asl - 0.5) - 25 * max(0.0, awl / target_awl - 0.8)
    out["ease"] = round(float(min(100.0, max(0.0, ease))), 2)
    return out


def lexical_diversity(tokens: list) -> float:
    """Moving-average type-token ratio (window 50): length-independent, 0..1."""
    if not tokens:
        return 0.0
    w = min(50, len(tokens))
    ratios = [len(set(tokens[i:i + w])) / w for i in range(0, len(tokens) - w + 1)]
    return round(float(np.mean(ratios)), 4)


def repetition_ratio(tokens: list, n: int = 3) -> float:
    """Share of word n-grams that repeat an earlier n-gram (0 = none, near 1 = copy-paste loops)."""
    if len(tokens) < n + 1:
        return 0.0
    grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    counts = Counter(grams)
    return round(sum(c - 1 for c in counts.values()) / len(grams), 4)


def gibberish_score(text: str) -> float:
    """0 (natural language) .. 1 (keyboard mashing, random characters, encoding garbage).

    Script-aware: vowel ratios are only judged for Latin text; every script is judged on character
    entropy, symbol density, repeated characters and mixed-case noise.
    """
    text = str(text or "").strip()
    if not text:
        return 0.0
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    letters = [c for c in chars if c.isalpha() or c.isdigit()]
    symbol_share = 1 - len(letters) / len(chars)
    score = max(0.0, symbol_share - 0.25) * 1.4
    latin = [c.lower() for c in letters if script_of(c) == "Latin"]
    if len(latin) >= 6 and len(latin) > 0.6 * len(letters):
        vowel_share = sum(c in _VOWELS for c in latin) / len(latin)
        if vowel_share < 0.15 or vowel_share > 0.8:
            score += 0.45
        words = re.findall(r"[a-z]+", text.lower())
        if words:
            long_consonant = sum(1 for w in words if re.search(r"[^aeiouy\W\d]{6,}", w))
            score += 0.4 * long_consonant / len(words)
            mash = sum(1 for w in words if len(w) >= 4 and any(w in row or w[::-1] in row for row in _KEYBOARD_ROWS))
            score += 0.5 * mash / len(words)
    if len(letters) >= 8:
        counts = Counter(c.lower() for c in letters)
        entropy = -sum(n / len(letters) * math.log2(n / len(letters)) for n in counts.values())
        if entropy < 1.5:          # "aaaaaaab", "hahahahaha"
            score += 0.35
    if re.search(r"(.)\1{5,}", text):
        score += 0.2
    if re.search(r"[ÃÂ][\x80-\xBF¡-¿]|â€", text):   # mojibake
        score += 0.5
    return round(min(1.0, score), 3)


def information_density(tokens: list, language: str | None = None) -> float:
    """Share of distinct content words (not stopwords) among all words."""
    if not tokens:
        return 0.0
    stop = get_stopwords(language or "en")
    content = [t for t in tokens if t not in stop and not t.isdigit()]
    return round(len(set(content)) / len(tokens), 4)


def toxicity_score(text: str, *, words=None) -> float:
    """Share of words in an abuse lexicon (built-in multilingual seed list, or your ``words``), 0..1."""
    tokens = tokenize(text)
    if not tokens:
        return 0.0
    lexicon = frozenset(w.lower() for w in words) if words is not None else _TOXIC_ALL
    joined = str(text).lower()
    hits = sum(t in lexicon for t in tokens) + sum(1 for w in lexicon if len(w) > 1 and script_of(w[0]) in UNSPACED_SCRIPTS
                                                  and w in joined)
    return round(min(1.0, 3 * hits / len(tokens)), 3)


def pii_hits(text: str) -> dict:
    return {k: len(p.findall(str(text or ""))) for k, p in _PII.items() if p.search(str(text or ""))}


def text_stats(text, *, language: str | None = None) -> dict:
    """Every per-text measure in one dict."""
    text = "" if text is None else str(text)
    lang, conf = (language, 1.0) if language else detect_language_scored(text)
    tokens = tokenize(text)
    mix = script_mix(text)
    stripped = text.rstrip()
    return {
        "chars": len(text), "words": count_tokens(text), "sentences": len(split_sentences(text)),
        "language": lang, "language_confidence": conf, "script": next(iter(mix), None),
        "mixed_script": len([s for s, v in mix.items() if v >= 0.2]) > 1,
        "lexical_diversity": lexical_diversity(tokens), "repetition": repetition_ratio(tokens),
        "gibberish": gibberish_score(text), "information_density": information_density(tokens, lang),
        "readability": readability(text, lang)["ease"] if text.strip() else None,
        "toxicity": toxicity_score(text), "pii": sum(pii_hits(text).values()),
        "truncated": bool(stripped) and len(stripped) > 80 and stripped[-1].isalnum() and not re.search(r"[.!?。！？।؟]\s*$", stripped),
        "upper_share": round(sum(c.isupper() for c in text) / max(1, _letters(text)), 3),
    }


# ── duplicates ───────────────────────────────────────────────────────────────

def shingles(text, k: int = 5) -> set:
    t = re.sub(r"\s+", " ", str(text or "").lower()).strip()
    return {t[i:i + k] for i in range(max(1, len(t) - k + 1))} if t else set()


def minhash_signatures(texts, *, num_perm: int = 64, k: int = 5, seed: int = 0) -> np.ndarray:
    """MinHash signatures over character k-shingles (script-independent), shape (n, num_perm)."""
    import zlib
    rng = np.random.default_rng(seed)
    prime = (1 << 61) - 1
    a = rng.integers(1, prime, size=num_perm, dtype=np.uint64)
    b = rng.integers(0, prime, size=num_perm, dtype=np.uint64)
    sigs = np.full((len(texts), num_perm), np.iinfo(np.uint64).max, dtype=np.uint64)
    for i, t in enumerate(texts):
        sh = shingles(t, k)
        if not sh:
            continue
        hv = np.fromiter((zlib.crc32(s.encode("utf-8")) for s in sh), dtype=np.uint64)
        with np.errstate(over="ignore"):
            perm = (np.outer(hv, a) + b) % np.uint64(prime)
        sigs[i] = perm.min(axis=0)
    return sigs


def near_duplicate_groups(texts, *, threshold: float = 0.8, num_perm: int = 64, bands: int | None = None,
                          k: int = 5) -> list:
    """Groups of row indices whose texts are near-duplicates (estimated Jaccard >= threshold).

    MinHash + locality-sensitive hashing: roughly linear time, so it scales to millions of rows,
    and character shingles make it work for every language.
    """
    texts = ["" if t is None else str(t) for t in texts]
    if len(texts) < 2:
        return []
    sigs = minhash_signatures(texts, num_perm=num_perm, k=k)
    bands = bands or max(1, min(num_perm, round(num_perm * (1 - threshold) * 1.6) or 1))
    while num_perm % bands:
        bands -= 1
    rows = num_perm // bands
    parent = list(range(len(texts)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    empty = np.iinfo(np.uint64).max
    for bnd in range(bands):
        buckets: dict = {}
        for i in range(len(texts)):
            if sigs[i, 0] == empty:
                continue
            buckets.setdefault(sigs[i, bnd * rows:(bnd + 1) * rows].tobytes(), []).append(i)
        for members in buckets.values():
            for j in members[1:]:
                if float(np.mean(sigs[members[0]] == sigs[j])) >= threshold:
                    parent[find(j)] = find(members[0])
    groups: dict = {}
    for i in range(len(texts)):
        groups.setdefault(find(i), []).append(i)
    return sorted((g for g in groups.values() if len(g) > 1), key=lambda g: (-len(g), g[0]))


def boilerplate_lines(texts, *, min_share: float = 0.05, min_count: int = 3, max_lines: int = 50) -> list:
    """Lines repeated across many documents: signatures, disclaimers, cookie banners, menus."""
    counts: Counter = Counter()
    for t in texts:
        lines = {re.sub(r"\s+", " ", ln).strip().lower() for ln in str(t or "").splitlines()}
        counts.update(ln for ln in lines if len(ln) >= 12)
    n = max(1, len(texts))
    return [(ln, c) for ln, c in counts.most_common(max_lines) if c >= min_count and c / n >= min_share]


def remove_boilerplate(texts, lines=None, **options) -> list:
    found = {ln for ln, _ in (lines if lines is not None else boilerplate_lines(texts, **options))}
    out = []
    for t in texts:
        kept = [ln for ln in str(t or "").splitlines() if re.sub(r"\s+", " ", ln).strip().lower() not in found]
        out.append("\n".join(kept).strip())
    return out


# ── label-text consistency ───────────────────────────────────────────────────

def label_consistency(texts, labels, *, folds: int = 5, threshold: float = 0.8, seed: int = 0) -> pl.DataFrame:
    """Texts whose given label a cross-validated classifier strongly disputes (likely mislabelled).

    Out-of-fold predictions from a character + word TF-IDF model, so nothing is judged by a model
    that saw it. Returns rows with ``given``, ``suggested`` and ``confidence``, most suspicious first.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline

    from .vectorize import multilingual_vectorizer
    texts = ["" if t is None else str(t) for t in texts]
    labels = [str(v) for v in labels]
    counts = Counter(labels)
    k = min(folds, min(counts.values())) if counts else 0
    schema = {"row": pl.Int64, "text": pl.String, "given": pl.String, "suggested": pl.String, "confidence": pl.Float64}
    if len(counts) < 2 or k < 2:
        return pl.DataFrame(schema=schema)
    model = make_pipeline(multilingual_vectorizer(), LogisticRegression(max_iter=2000, C=4.0))
    proba = cross_val_predict(model, texts, labels, cv=StratifiedKFold(k, shuffle=True, random_state=seed),
                              method="predict_proba")
    classes = sorted(counts)
    rows = []
    for i, (p, given) in enumerate(zip(proba, labels)):
        best = int(np.argmax(p))
        if classes[best] != given and p[best] >= threshold:
            rows.append({"row": i, "text": texts[i][:200], "given": given, "suggested": classes[best],
                         "confidence": round(float(p[best]), 4)})
    return pl.DataFrame(rows, schema=schema).sort("confidence", descending=True)


# ── report ───────────────────────────────────────────────────────────────────

@dataclasses.dataclass
class TextIssue:
    kind: str
    severity: str
    message: str
    rows: list = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class TextQualityReport:
    column: str
    n_texts: int
    score: float
    issues: list
    rows: pl.DataFrame
    languages: pl.DataFrame
    stats: dict

    def summary(self) -> str:
        lines = [f"Text quality of '{self.column}': {self.score:.0f}/100 over {self.n_texts} texts"]
        langs = ", ".join(f"{r['name']} {r['share']:.0%}" for r in self.languages.head(5).iter_rows(named=True))
        lines.append(f"  languages: {langs or 'none'}")
        for k in ("median_words", "median_readability", "mean_lexical_diversity"):
            if self.stats.get(k) is not None:
                lines.append(f"  {k.replace('_', ' ')}: {self.stats[k]}")
        if not self.issues:
            lines.append("  no issues found")
        for issue in self.issues:
            lines.append(f"  [{issue.severity}] {issue.kind}: {issue.message}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def flagged(self, *kinds) -> pl.DataFrame:
        """Rows flagged by any (or the given) issue kinds."""
        wanted = [i for i in self.issues if not kinds or i.kind in kinds]
        idx = sorted({r for i in wanted for r in i.rows})
        return self.rows.filter(pl.col("row").is_in(idx))

    def to_dict(self) -> dict:
        return {"column": self.column, "n_texts": self.n_texts, "score": self.score, "stats": self.stats,
                "issues": [dataclasses.asdict(i) | {"rows": i.rows[:100]} for i in self.issues],
                "languages": self.languages.to_dicts()}


def _num(value, digits: int | None = None):
    if value is None:
        return None
    v = float(value)  # type: ignore[arg-type]
    return round(v, digits) if digits is not None else v


_SEVERITY_WEIGHT = {"high": 1.0, "medium": 0.5, "low": 0.2}


def analyze_text_quality(data, column: str | None = None, *, label: str | None = None, language: str | None = None,
                         near_duplicate_threshold: float = 0.85, min_words: int = 3, gibberish_threshold: float = 0.6,
                         toxicity_threshold: float = 0.3, sample: int | None = None, check_labels: bool = True) -> TextQualityReport:
    """Analyse the quality of a text column (or a list of texts), in any language."""
    if isinstance(data, pl.DataFrame):
        if column is None:
            from ..engines.builtin import TextEngine
            column = TextEngine._guess_column(data)
            if column is None:
                raise ValueError("no free-text column found: pass column=...")
        frame = data if sample is None or data.height <= sample else data.sample(sample, seed=0)
        texts = frame[column].cast(pl.String).to_list()
        labels = frame[label].to_list() if label and label in frame.columns else None
    else:
        texts, labels, column = [None if t is None else str(t) for t in data], None, column or "text"
    stats = [text_stats(t, language=language) for t in texts]
    rows = pl.DataFrame([{"row": i, **s} for i, s in enumerate(stats)]) if stats else pl.DataFrame({"row": []})
    n = len(texts)
    issues: list = []

    def add(kind, severity, message, idx):
        if idx:
            issues.append(TextIssue(kind, severity, message, list(idx)))

    empty = [i for i, t in enumerate(texts) if t is None or not str(t).strip()]
    add("empty_text", "high", f"{len(empty)} empty or missing texts", empty)
    short = [i for i, s in enumerate(stats) if 0 < s["words"] < min_words]
    add("very_short", "low", f"{len(short)} texts shorter than {min_words} words", short)
    exact: dict = {}
    for i, t in enumerate(texts):
        if t and t.strip():
            exact.setdefault(re.sub(r"\s+", " ", t.strip().lower()), []).append(i)
    dups = [i for g in exact.values() if len(g) > 1 for i in g[1:]]
    add("exact_duplicates", "medium", f"{len(dups)} texts repeat an earlier one", dups)
    near = [g for g in near_duplicate_groups(texts, threshold=near_duplicate_threshold)]
    near_rows = [i for g in near for i in g[1:] if i not in set(dups)]
    add("near_duplicates", "low", f"{len(near_rows)} texts nearly repeat another ({len(near)} groups)", near_rows)
    gib = [i for i, s in enumerate(stats) if s["gibberish"] >= gibberish_threshold]
    add("gibberish", "medium", f"{len(gib)} texts look like noise or encoding garbage", gib)
    rep = [i for i, s in enumerate(stats) if s["repetition"] >= 0.5 and s["words"] >= 12]
    add("repetitive", "low", f"{len(rep)} texts repeat the same phrases", rep)
    tox = [i for i, s in enumerate(stats) if s["toxicity"] >= toxicity_threshold]
    add("toxic", "medium", f"{len(tox)} texts contain abusive words", tox)
    pii = [i for i, s in enumerate(stats) if s["pii"]]
    add("pii", "high", f"{len(pii)} texts contain emails, phone numbers or other personal data", pii)
    trunc = [i for i, s in enumerate(stats) if s["truncated"]]
    add("truncated", "low", f"{len(trunc)} long texts end mid-sentence (possibly cut off)", trunc)
    shouting = [i for i, s in enumerate(stats) if s["upper_share"] > 0.7 and s["chars"] >= 20]
    add("all_caps", "low", f"{len(shouting)} texts are mostly capital letters", shouting)
    mixed = [i for i, s in enumerate(stats) if s["mixed_script"]]
    add("mixed_script", "low", f"{len(mixed)} texts mix writing systems (code-switching or transliteration)", mixed)
    lang_counts = Counter(s["language"] for s in stats if s["language"] not in (None, "und"))
    if lang_counts:
        main, main_n = lang_counts.most_common(1)[0]
        other = [i for i, s in enumerate(stats) if s["language"] not in (None, "und", main) and s["language_confidence"] >= 0.6
                 and s["words"] >= 4]
        if len(lang_counts) > 1 and other and main_n >= 0.6 * sum(lang_counts.values()):
            add("language_mix", "low", f"{len(other)} texts are not in the main language ({main}); "
                f"{len(lang_counts)} languages found", other)
    boiler = boilerplate_lines(texts)
    if boiler:
        brows = [i for i, t in enumerate(texts) if t and any(ln in t.lower() for ln, _ in boiler[:10])]
        add("boilerplate", "low", f"{len(boiler)} lines repeat across documents (e.g. '{boiler[0][0][:50]}')", brows)
    if labels is not None:
        conflict = []
        for group in exact.values():
            if len(group) > 1 and len({str(labels[i]) for i in group}) > 1:
                conflict += group
        add("label_conflict", "high", f"{len(conflict)} identical texts carry different labels", conflict)
    if labels is not None and check_labels:
        try:
            susp = label_consistency([t or "" for t in texts], labels)
            add("label_mismatch", "medium", f"{susp.height} texts whose label a cross-validated model disputes",
                susp["row"].to_list())
        except Exception:     # noqa: BLE001 - labels unusable for a classifier
            pass
        counts = Counter(str(v) for v in labels if v is not None)
        if len(counts) >= 2 and max(counts.values()) >= 5 * min(counts.values()):
            issues.append(TextIssue("label_imbalance", "medium", f"most common label has {max(counts.values())} "
                                    f"texts, rarest {min(counts.values())}"))
    penalty = sum(_SEVERITY_WEIGHT[i.severity] * len(set(i.rows)) for i in issues) / max(1, n)
    score = round(max(0.0, 100.0 * (1 - min(1.0, penalty))), 1)
    from .language import LANGUAGES
    langs = pl.DataFrame([{"language": k, "name": LANGUAGES.get(k, (k,))[0], "texts": v, "share": round(v / max(1, n), 4)}
                          for k, v in lang_counts.most_common()],
                         schema={"language": pl.String, "name": pl.String, "texts": pl.Int64, "share": pl.Float64})
    num = lambda col: rows[col].drop_nulls() if col in rows.columns else pl.Series([])  # noqa: E731
    summary_stats = {
        "median_words": _num(num("words").median()), "median_readability": _num(num("readability").median()),
        "mean_lexical_diversity": _num(num("lexical_diversity").mean(), 3),
        "languages": len(lang_counts),
    }
    return TextQualityReport(column, n, score, issues, rows, langs, summary_stats)
