"""Tokenization and sentence splitting for any language.

* Spaced scripts (Latin, Cyrillic, Arabic, Devanagari, Hangul ...): Unicode word tokens that keep
  combining marks, so ``अच्छी`` and ``فيلمًا`` stay whole words.
* Unspaced scripts (Chinese, Japanese, Thai, Lao, Khmer, Burmese): a real word segmenter when one is
  installed (``jieba`` for Chinese, ``fugashi``/``janome`` for Japanese, ``pythainlp`` for Thai), otherwise
  overlapping character bigrams - the language-independent method CJK search engines use.
* Subwords: ``SubwordTokenizer`` learns byte-pair encoding from your corpus in pure Python, or wraps a
  Hugging Face tokenizer (``SubwordTokenizer.pretrained("xlm-roberta-base")``).
"""

from __future__ import annotations

import functools
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from ._unicode import UNSPACED_SCRIPTS, script_of, word_pattern
from .stopwords import get_stopwords

# sentence-final punctuation of many scripts: . ! ? (Latin), । ॥ (Indic), ؟ ۔ (Arabic/Urdu),
# 。！？ (CJK full-width), ። (Ethiopic), ။ (Burmese), ฯ is not final in Thai so Thai uses spaces/newlines
_SENT_END = ".!?।॥؟۔。！？．።။…"
_SENT_SPLIT = re.compile(rf"(?<=[{_SENT_END}])[\"'”’»)\]]*\s+|(?<=[。！？।॥؟۔])|\n\s*\n|\n(?=\s*[-*•\d])")
_ABBREV = frozenset("mr mrs ms dr prof sr jr st vs etc e.g i.e fig no vol inc ltd co corp jan feb mar apr jun jul "
                    "aug sep sept oct nov dec approx dept est min max".split())


@functools.lru_cache(maxsize=None)
def _segmenter(lang: str):
    """A word segmenter for an unspaced language, or None when none is installed."""
    try:
        if lang == "zh":
            import jieba   # type: ignore[import-not-found]
            jieba.setLogLevel(60)
            return lambda s: list(jieba.cut(s))
        if lang == "ja":
            try:
                import fugashi   # type: ignore[import-not-found]
                tagger = fugashi.Tagger()
                return lambda s: [w.surface for w in tagger(s)]
            except Exception:    # noqa: BLE001 - fugashi needs a dictionary package
                from janome.tokenizer import Tokenizer   # type: ignore[import-not-found]
                tok = Tokenizer()
                return lambda s: [t.surface for t in tok.tokenize(s)]
        if lang == "th":
            from pythainlp.tokenize import word_tokenize as th   # type: ignore[import-not-found]
            return lambda s: th(s, keep_whitespace=False)
    except Exception:            # noqa: BLE001 - optional dependency missing or broken
        return None
    return None


def _runs(token: str):
    """Split a token into (is_unspaced_script, text) runs: ``"iPhone是"`` -> Latin run + Han run."""
    out: list = []
    cur, cur_unspaced = "", None
    for ch in token:
        s = script_of(ch)
        flag = s in UNSPACED_SCRIPTS if s else (cur_unspaced or False)
        if cur and flag != cur_unspaced:
            out.append((cur_unspaced, cur))
            cur = ""
        cur += ch
        cur_unspaced = flag
    if cur:
        out.append((cur_unspaced, cur))
    return out


def _unspaced_lang(run: str) -> str:
    s = script_of(run[0])
    if s in ("Hiragana", "Katakana"):
        return "ja"
    if s == "Han":
        return "ja" if any(script_of(c) in ("Hiragana", "Katakana") for c in run) else "zh"
    return {"Thai": "th", "Lao": "lo", "Khmer": "km", "Myanmar": "my", "Tibetan": "bo"}.get(s or "", "und")


def graphemes(text: str) -> list:
    """User-perceived characters: a base character plus its combining marks (Thai, Indic, accents)."""
    out: list = []
    for ch in text:
        if out and (unicodedata.category(ch)[0] == "M" or ch in "\u200c\u200d"):
            out[-1] += ch
        else:
            out.append(ch)
    return out


def _char_ngrams(run: str, n: int):
    g = graphemes(run)
    if len(g) <= n:
        return ["".join(g)]
    return ["".join(g[i:i + n]) for i in range(len(g) - n + 1)]


def tokenize(text, *, language: str | None = None, lowercase: bool = True, cjk: str = "auto",
             stopwords=None, min_length: int = 1, segmenter=None) -> list:
    """Word tokens of one text, in any language.

    ``cjk`` controls unspaced scripts: ``"auto"`` (segmenter if installed, else bigrams),
    ``"segment"`` (require a segmenter), ``"bigram"``, ``"char"`` (single characters).
    ``stopwords``: ``None``, a language code / ``"auto"`` (built-in list), or a set of words to drop.
    ``segmenter``: your own ``str -> list[str]`` for unspaced runs.
    """
    if not text:
        return []
    text = str(text)
    if lowercase:
        text = text.lower()
    tokens: list = []
    for word in word_pattern().findall(text):
        for unspaced, run in _runs(word):
            if not unspaced:
                tokens.append(run)
                continue
            seg = segmenter
            if seg is None and cjk in ("auto", "segment"):
                seg = _segmenter(_unspaced_lang(run))
                if seg is None and cjk == "segment":
                    raise ImportError("No word segmenter for this script: pip install jieba (Chinese), "
                                      "fugashi[unidic-lite] or janome (Japanese), pythainlp (Thai)")
            if seg is not None:
                tokens += [t for t in seg(run) if t.strip()]
            elif cjk == "char":
                tokens += graphemes(run)
            else:
                tokens += _char_ngrams(run, 2)
    if stopwords is not None:
        if isinstance(stopwords, str):
            from .language import detect_language
            lang = language or (detect_language(text) if stopwords == "auto" else stopwords)
            stopwords = get_stopwords(lang)
        single = {w for w in stopwords if len(w) == 1 and script_of(w) in UNSPACED_SCRIPTS}
        tokens = [t for t in tokens if t not in stopwords
                  and not (single and len(t) == 2 and script_of(t[0]) in UNSPACED_SCRIPTS and (t[0] in single or t[1] in single))]
    if min_length > 1:
        tokens = [t for t in tokens if len(t) >= min_length or script_of(t[0]) in UNSPACED_SCRIPTS]
    return tokens


def count_tokens(text, **options) -> int:
    """Number of words; for Chinese/Japanese/Thai without a segmenter, characters of those scripts."""
    n = 0
    for word in word_pattern().findall(str(text or "")):
        for unspaced, run in _runs(word):
            n += len(graphemes(run)) if unspaced else 1
    return n


def char_ngrams(text, n=(2, 4), *, lowercase: bool = True, word_boundaries: bool = True) -> list:
    """Character n-grams (works for every script, no tokenizer needed). ``n`` is an int or ``(min, max)``."""
    lo, hi = (n, n) if isinstance(n, int) else n
    text = str(text or "")
    if lowercase:
        text = text.lower()
    pieces = [f" {w} " for w in word_pattern().findall(text)] if word_boundaries else [text]
    out = []
    for piece in pieces:
        for k in range(lo, hi + 1):
            out += [piece[i:i + k] for i in range(max(0, len(piece) - k + 1))]
    return out


def split_sentences(text, *, language: str | None = None) -> list:
    """Sentences of a text: handles ``. ! ?``, Hindi ``।``, Arabic/Urdu ``؟ ۔``, Chinese/Japanese ``。！？``."""
    text = str(text or "").strip()
    if not text:
        return []
    parts = [p.strip() for p in _SENT_SPLIT.split(text) if p and p.strip()]
    merged: list = []
    for p in parts:   # re-join after abbreviations like "Dr." or "e.g."
        if merged:
            last_word = merged[-1].rstrip(".").split()[-1].lower() if merged[-1].split() else ""
            if merged[-1].endswith(".") and (last_word in _ABBREV or (len(last_word) == 1 and last_word.isalpha())):
                merged[-1] = f"{merged[-1]} {p}"
                continue
        merged.append(p)
    return merged


def split_paragraphs(text) -> list:
    return [p.strip() for p in re.split(r"\n\s*\n", str(text or "")) if p.strip()]


# ── subword tokenizers ───────────────────────────────────────────────────────

class SubwordTokenizer:
    """Byte-pair encoding learned from a corpus (pure Python), or a pretrained Hugging Face tokenizer.

    >>> tok = SubwordTokenizer.train(texts, vocab_size=2000)
    >>> tok.tokenize("unbelievable")        # ['un', 'believ', 'able</w>'] (depends on the corpus)
    """

    END = "</w>"

    def __init__(self, merges=None, vocab=None, *, hf=None, lowercase=True):
        self.merges = [tuple(m) for m in (merges or [])]
        self.ranks = {m: i for i, m in enumerate(self.merges)}
        self.vocab = dict(vocab or {})
        self.lowercase = lowercase
        self._hf = hf

    @classmethod
    def train(cls, texts, *, vocab_size: int = 8000, min_frequency: int = 2, lowercase: bool = True):
        words: Counter = Counter()
        for t in texts:
            words.update(tokenize(t, lowercase=lowercase, cjk="char"))
        corpus = {tuple(w) + (cls.END,): n for w, n in words.items()}
        symbols = Counter(s for w, n in corpus.items() for s in w for _ in range(n))
        merges: list = []
        while len(symbols) + len(merges) < vocab_size:
            pairs: Counter = Counter()
            for w, n in corpus.items():
                for a, b in zip(w, w[1:]):
                    pairs[(a, b)] += n
            if not pairs:
                break
            (a, b), freq = pairs.most_common(1)[0]
            if freq < min_frequency:
                break
            merges.append((a, b))
            merged: dict = {}
            for w, n in corpus.items():
                out, i = [], 0
                while i < len(w):
                    if i < len(w) - 1 and w[i] == a and w[i + 1] == b:
                        out.append(a + b)
                        i += 2
                    else:
                        out.append(w[i])
                        i += 1
                merged[tuple(out)] = merged.get(tuple(out), 0) + n
            corpus = merged
        vocab: dict = {}
        for w in corpus:
            for s in w:
                vocab.setdefault(s, len(vocab))
        for a, b in merges:
            vocab.setdefault(a + b, len(vocab))
        return cls(merges, vocab, lowercase=lowercase)

    @classmethod
    def pretrained(cls, name: str = "xlm-roberta-base"):
        """Any Hugging Face tokenizer (``pip install transformers``); multilingual by default."""
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise ImportError("SubwordTokenizer.pretrained needs: pip install transformers") from exc
        return cls(hf=AutoTokenizer.from_pretrained(name))

    def _bpe(self, word: str) -> list:
        parts = list(word) + [self.END]
        while len(parts) > 1:
            ranked = [(self.ranks.get((a, b), 1 << 30), i) for i, (a, b) in enumerate(zip(parts, parts[1:]))]
            rank, i = min(ranked)
            if rank == 1 << 30:
                break
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        return parts

    def tokenize(self, text) -> list:
        if self._hf is not None:
            return self._hf.tokenize(str(text or ""))
        out = []
        for w in tokenize(text, lowercase=self.lowercase, cjk="char"):
            out += self._bpe(w)
        return out

    def encode(self, text) -> list:
        if self._hf is not None:
            return self._hf.encode(str(text or ""), add_special_tokens=False)
        unk = len(self.vocab)
        return [self.vocab.get(t, unk) for t in self.tokenize(text)]

    def save(self, path) -> Path:
        if self._hf is not None:
            raise ValueError("save a pretrained tokenizer with its own save_pretrained()")
        path = Path(path)
        path.write_text(json.dumps({"merges": self.merges, "vocab": self.vocab, "lowercase": self.lowercase},
                                   ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["merges"], data["vocab"], lowercase=data.get("lowercase", True))
