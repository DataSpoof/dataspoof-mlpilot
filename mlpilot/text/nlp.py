"""NLP intelligence that runs locally in any language, with optional transformer back-ends.

* ``extract_keywords`` - keyphrases by YAKE-style statistics (no model, any language), TF-IDF
  against a corpus, or TextRank.
* ``TopicModel`` - NMF or LDA topics over multilingual tokens, with NPMI coherence and topic diversity.
* ``summarize`` - extractive TextRank summary (any language); ``abstractive=True`` uses a
  multilingual mT5 model via Hugging Face.
* ``extract_entities`` - rule-based entities (emails, URLs, phones, dates, money, percentages,
  hashtags, mentions) for every language; ``backend="spacy"`` or ``"transformers"`` for people,
  organisations and places (multilingual models by default).
* ``linguistic_analysis`` - POS tags, lemmas, dependency parse and noun chunks via spaCy.
"""

from __future__ import annotations

import dataclasses
import math
import re
from collections import Counter, defaultdict

import numpy as np
import polars as pl

from ._unicode import UNSPACED_SCRIPTS, script_of, word_pattern
from .language import detect_language
from .stopwords import get_stopwords
from .tokenize import split_sentences, tokenize

# ── keywords ─────────────────────────────────────────────────────────────────


def _split_punct(text: str) -> list:
    """Split at every Unicode punctuation mark except word-internal apostrophes and hyphens."""
    import unicodedata
    return "".join("\n" if unicodedata.category(c)[0] == "P" and c not in "'’-" else c for c in text).split("\n")


def _candidate_phrases(text: str, stop: frozenset, max_words: int):
    """Phrases of up to ``max_words`` content words, split at stopwords and punctuation."""
    phrases = []
    for sentence in split_sentences(text) or [text]:
        chunk: list = []
        for piece in _split_punct(sentence):
            for tok in tokenize(piece, lowercase=False):
                low = tok.lower()
                if low in stop or low.isdigit() or (len(low) < 2 and script_of(low[0]) not in UNSPACED_SCRIPTS):
                    if chunk:
                        phrases.append(chunk)
                    chunk = []
                else:
                    chunk.append(tok)
            if chunk:
                phrases.append(chunk)
            chunk = []
    out = []
    for ph in phrases:
        for n in range(1, max_words + 1):
            for i in range(len(ph) - n + 1):
                out.append(ph[i:i + n])
    return out


def _join(tokens) -> str:
    if all(script_of(t[0]) in UNSPACED_SCRIPTS for t in tokens if t):
        return "".join(tokens)
    return " ".join(tokens)


def _yake(text: str, language: str, top_k: int, max_words: int) -> list:
    stop = get_stopwords(language)
    words = tokenize(text, lowercase=False)
    if not words:
        return []
    low = [w.lower() for w in words]
    tf = Counter(low)
    sentences = split_sentences(text) or [text]
    sent_of: dict = defaultdict(set)
    first_pos: dict = {}
    for si, s in enumerate(sentences):
        for w in tokenize(s):
            sent_of[w].add(si)
    for i, w in enumerate(low):
        first_pos.setdefault(w, i)
    upper = Counter(w.lower() for w in words if w[:1].isupper())
    mean_tf = np.mean(list(tf.values()))
    std_tf = np.std(list(tf.values())) or 1.0
    left: dict = defaultdict(set)
    right: dict = defaultdict(set)
    for a, b in zip(low, low[1:]):
        right[a].add(b)
        left[b].add(a)
    score = {}
    for w, f in tf.items():
        casing = upper[w] / (1 + math.log(f))
        position = math.log(math.log(3 + first_pos[w]))
        freq = f / (mean_tf + std_tf)
        relatedness = 1 + (len(left[w]) + len(right[w])) / (2 * f)
        spread = len(sent_of[w]) / len(sentences)
        score[w] = (relatedness * position) / (casing + freq / relatedness + spread / relatedness + 1e-9)
    candidates: dict = {}
    for ph in _candidate_phrases(text, stop, max_words):
        key = tuple(t.lower() for t in ph)
        prod = float(np.prod(np.array([score.get(t, 1.0) for t in key], dtype=float)))
        s = prod / (len(key) * (1 + sum(score.get(t, 1.0) for t in key)))
        cnt = candidates.get(key, (s, 0))[1] + 1
        candidates[key] = (s, cnt)
    ranked = sorted(((s / cnt, key) for key, (s, cnt) in candidates.items()), key=lambda x: x[0])
    out: list = []
    seen: list = []
    for s, key in ranked:
        phrase = _join(list(key))
        if any(phrase in kept or kept in phrase for kept in seen):
            continue
        seen.append(phrase)
        out.append((phrase, round(float(1 / (1 + s)), 4)))
        if len(out) >= top_k:
            break
    return out


def _textrank_scores(n: int, sim: np.ndarray, damping: float = 0.85, iters: int = 50) -> np.ndarray:
    np.fill_diagonal(sim, 0)
    rowsum = sim.sum(axis=1, keepdims=True)
    m = np.divide(sim, rowsum, out=np.zeros_like(sim), where=rowsum > 0)
    r = np.full(n, 1 / max(1, n))
    for _ in range(iters):
        r = (1 - damping) / n + damping * m.T @ r
    return r


def _textrank_keywords(text: str, language: str, top_k: int, max_words: int, window: int = 4) -> list:
    stop = get_stopwords(language)
    toks = [t for t in tokenize(text) if t not in stop and not t.isdigit()]
    vocab = sorted(set(toks))
    if not vocab:
        return []
    idx = {w: i for i, w in enumerate(vocab)}
    sim = np.zeros((len(vocab), len(vocab)))
    for i, w in enumerate(toks):
        for v in toks[i + 1:i + window]:
            if v != w:
                sim[idx[w], idx[v]] += 1
                sim[idx[v], idx[w]] += 1
    rank = _textrank_scores(len(vocab), sim)
    word_score = {w: rank[i] for w, i in idx.items()}
    phrases: dict = {}
    for ph in _candidate_phrases(text, stop, max_words):
        key = tuple(t.lower() for t in ph)
        phrases[key] = sum(word_score.get(t, 0) for t in key) / (len(key) ** 0.5)
    ranked = sorted(phrases.items(), key=lambda kv: -kv[1])
    top = max((s for _, s in ranked), default=1.0) or 1.0
    out: list = []
    seen: list = []
    for key, s in ranked:
        phrase = _join(list(key))
        if any(phrase in kept for kept in seen):
            continue
        seen.append(phrase)
        out.append((phrase, round(float(s / top), 4)))
        if len(out) >= top_k:
            break
    return out


def _cjk_keywords(text: str, language: str, top_k: int, max_chars: int = 4) -> list:
    """Keyphrases for Chinese / Japanese / Thai when no word segmenter is installed.

    Japanese: runs of kanji / katakana (content words; hiragana is mostly grammar). Chinese and
    others: character n-grams inside segments split at function characters (的, 了, 和 ...), keeping
    the longest form of each frequent phrase.
    """
    from .tokenize import graphemes
    stop = {w for w in get_stopwords(language) if len(w) == 1}
    counts: Counter = Counter()
    if language == "ja":
        for m in re.finditer(r"[一-鿿㐀-䶿゠-ヿㇰ-ㇿｦ-ﾟー々]{2,}", text):
            counts[m.group()] += 1
        kept = dict(counts)
    else:
        segments = []
        for piece in _split_punct(text):
            for run in re.split(r"\s+", piece):
                seg = ""
                for ch in graphemes(run):
                    if ch in stop or script_of(ch[0]) not in UNSPACED_SCRIPTS:
                        if seg:
                            segments.append(seg)
                        seg = ""
                    else:
                        seg += ch
                if seg:
                    segments.append(seg)
        for seg in segments:
            g = graphemes(seg)
            for n in range(2, max_chars + 1):
                for i in range(len(g) - n + 1):
                    counts["".join(g[i:i + n])] += 1
        cands = {k: v for k, v in counts.items() if v >= 2} or dict(counts)
        # drop a phrase when a longer phrase containing it is (almost) as frequent
        kept = {k: v for k, v in cands.items()
                if not any(len(o) > len(k) and k in o and cands[o] >= 0.8 * v for o in cands)}
    scored = sorted(((v * len(k) ** 0.5, k) for k, v in kept.items()), reverse=True)
    top = scored[0][0] if scored else 1.0
    return [(k, round(float(s / top), 4)) for s, k in scored[:top_k]]


def extract_keywords(text, *, top_k: int = 10, method: str = "yake", language: str | None = None,
                     max_words: int = 3, corpus=None) -> list:
    """Top keyphrases of a text as ``[(phrase, score 0..1)]``, best first.

    ``method="yake"`` (statistical, needs nothing else), ``"textrank"`` (graph-based) or ``"tfidf"``
    (distinctive against ``corpus``, a list of other documents). Works in any language; Chinese and
    Japanese phrases are joined without spaces.
    """
    text = str(text or "")
    language = language or detect_language(text)
    letters = [c for c in text if c.isalpha()]
    unspaced = bool(letters) and sum(script_of(c) in UNSPACED_SCRIPTS for c in letters) > len(letters) / 2
    if unspaced and method in ("yake", "textrank"):
        from .tokenize import _segmenter, _unspaced_lang
        first = next((c for c in text if script_of(c) in UNSPACED_SCRIPTS), "")
        if _segmenter(_unspaced_lang(first)) is None:
            return _cjk_keywords(text, language, top_k)
    if method == "yake":
        return _yake(text, language, top_k, max_words)
    if method == "textrank":
        return _textrank_keywords(text, language, top_k, max_words)
    if method == "tfidf":
        from .vectorize import word_vectorizer
        docs = [text] + [str(d) for d in (corpus or [])]
        vec = word_vectorizer(stopwords=language, ngram_range=(1, max_words))
        m = vec.fit_transform(docs)
        row = m[0].toarray().ravel()
        terms = vec.get_feature_names_out()
        order = np.argsort(-row)
        top = row[order[0]] if row.size and row[order[0]] > 0 else 1.0
        return [(terms[i], round(float(row[i] / top), 4)) for i in order[:top_k] if row[i] > 0]
    raise ValueError("method must be 'yake', 'textrank' or 'tfidf'")


def keywords_frame(texts, **options) -> pl.DataFrame:
    """``extract_keywords`` for many texts: one row per text with a list of keyphrases."""
    return pl.DataFrame({"keywords": [[k for k, _ in extract_keywords(t, **options)] for t in texts]})


# ── topics ───────────────────────────────────────────────────────────────────

@dataclasses.dataclass
class TopicModel:
    """Topic model over multilingual tokens.

    >>> tm = TopicModel(n_topics=8).fit(texts)
    >>> tm.topics()                 # top words per topic
    >>> tm.transform(new_texts)     # topic mixture per text
    >>> tm.coherence, tm.diversity
    """

    n_topics: int = 10
    method: str = "nmf"            # "nmf" or "lda"
    language: str | list | None = None
    top_words: int = 10
    max_features: int = 20000
    min_df: int = 2
    seed: int = 0

    def fit(self, texts):
        from sklearn.decomposition import NMF, LatentDirichletAllocation

        from .vectorize import word_vectorizer
        texts = ["" if t is None else str(t) for t in texts]
        lang = self.language or corpus_languages(texts)
        min_df = self.min_df if len(texts) >= 20 else 1
        kind = "tfidf" if self.method == "nmf" else "count"
        self.vectorizer_ = word_vectorizer(kind=kind, stopwords=lang, ngram_range=(1, 1), min_df=min_df,
                                           max_features=self.max_features, drop_numbers=True)
        x = self.vectorizer_.fit_transform(texts)
        k = max(1, min(self.n_topics, x.shape[1] - 1, len(texts) - 1))
        if self.method == "nmf":
            self.model_ = NMF(n_components=k, random_state=self.seed, init="nndsvda", max_iter=400)
        elif self.method == "lda":
            self.model_ = LatentDirichletAllocation(n_components=k, random_state=self.seed, learning_method="batch")
        else:
            raise ValueError("method must be 'nmf' or 'lda'")
        self.doc_topics_ = self.model_.fit_transform(x)
        self.terms_ = self.vectorizer_.get_feature_names_out()
        self._docs = [set(tokenize(t)) for t in texts]
        self.coherence = self._npmi()
        self.diversity = self._diversity()
        return self

    def topics(self, top_words: int | None = None) -> list:
        n = top_words or self.top_words
        return [[str(self.terms_[i]) for i in np.argsort(-comp)[:n]] for comp in self.model_.components_]

    def topics_frame(self) -> pl.DataFrame:
        sizes = np.bincount(self.doc_topics_.argmax(axis=1), minlength=len(self.model_.components_))
        return pl.DataFrame({"topic": list(range(len(sizes))), "words": [", ".join(t) for t in self.topics()],
                             "documents": sizes.tolist()})

    def transform(self, texts) -> np.ndarray:
        m = self.model_.transform(self.vectorizer_.transform(["" if t is None else str(t) for t in texts]))
        s = m.sum(axis=1, keepdims=True)
        return np.divide(m, s, out=np.zeros_like(m), where=s > 0)

    def assign(self, texts) -> list:
        return self.transform(texts).argmax(axis=1).tolist()

    def _npmi(self, top: int = 10) -> float:
        n = len(self._docs)
        if not n:
            return 0.0
        scores = []
        for words in self.topics(top):
            for i, a in enumerate(words):
                for b in words[i + 1:]:
                    da = sum(a in d for d in self._docs)
                    db = sum(b in d for d in self._docs)
                    dab = sum(a in d and b in d for d in self._docs)
                    if dab == 0:
                        scores.append(-1.0)
                        continue
                    pab, pa, pb = dab / n, da / n, db / n
                    pmi = math.log(pab / (pa * pb))
                    scores.append(pmi / -math.log(pab) if pab < 1 else 1.0)
        return round(float(np.mean(scores)), 4) if scores else 0.0

    def _diversity(self, top: int = 10) -> float:
        words = [w for t in self.topics(top) for w in t]
        return round(len(set(words)) / max(1, len(words)), 4)

    def summary(self) -> str:
        lines = [f"{len(self.model_.components_)} topics ({self.method}) | coherence (NPMI) {self.coherence:+.3f} | "
                 f"diversity {self.diversity:.2f}"]
        for r in self.topics_frame().iter_rows(named=True):
            lines.append(f"  topic {r['topic']} ({r['documents']} docs): {r['words']}")
        return "\n".join(lines)


def topic_drift(model: TopicModel, reference, current) -> dict:
    """Change in topic mixture between two collections (Jensen-Shannon distance, 0..1)."""
    from .monitor import js_divergence
    a = model.transform(reference).mean(axis=0)
    b = model.transform(current).mean(axis=0)
    return {"js_distance": round(math.sqrt(js_divergence(a, b)), 4),
            "reference": [round(float(v), 4) for v in a], "current": [round(float(v), 4) for v in b]}


# ── summarization ────────────────────────────────────────────────────────────

def summarize(text, *, sentences: int = 3, ratio: float | None = None, language: str | None = None,
              abstractive: bool = False, model: str | None = None, max_length: int = 120) -> str:
    """Summary of a text.

    Extractive (default): TextRank over sentences with word + character similarity, so it works for
    every language including Hindi, Arabic and Chinese; sentences are returned in original order.
    ``abstractive=True``: a sequence-to-sequence model (default ``csebuetnlp/mT5_multilingual_XLSum``,
    45 languages; needs ``transformers`` and ``torch``).
    """
    text = str(text or "").strip()
    if not text:
        return ""
    if abstractive:
        from .transformers_tasks import pipeline
        pipe = pipeline("summarization", model=model)
        return pipe(text[:4000], max_length=max_length, truncation=True)[0]["summary_text"]
    sents = split_sentences(text, language=language)
    if len(sents) <= 1:
        return text
    k = max(1, round(len(sents) * ratio)) if ratio else min(sentences, len(sents))
    from .vectorize import multilingual_vectorizer
    try:
        x = multilingual_vectorizer(min_df=1).fit_transform(sents)
    except ValueError:
        return " ".join(sents[:k])
    sim = (x @ x.T).toarray()
    rank = _textrank_scores(len(sents), sim)
    # a slight preference for early sentences, which usually carry the topic
    rank = rank * (1 + 0.1 / np.arange(1, len(sents) + 1))
    keep = sorted(np.argsort(-rank)[:k])
    joiner = "" if all(_is_unspaced_sentence(sents[i]) for i in keep) else " "
    return joiner.join(sents[i] for i in keep)


def _is_unspaced_sentence(s: str) -> bool:
    letters = [c for c in s if c.isalpha()]
    return bool(letters) and sum(script_of(c) in UNSPACED_SCRIPTS for c in letters) > len(letters) / 2


# ── entities ─────────────────────────────────────────────────────────────────

_MONTHS = (r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
           r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?")
_RULES = [
    ("EMAIL", re.compile(r"(?i)\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
    ("URL", re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"']+[^\s<>\"'.,;:!?)]")),
    ("DATE", re.compile(rf"(?i)\b(?:\d{{4}}-\d{{1,2}}-\d{{1,2}}|\d{{1,2}}[/.-]\d{{1,2}}[/.-]\d{{2,4}}|\d{{1,2}}\s+(?:{_MONTHS})\.?\s+\d{{4}}|(?:{_MONTHS})\.?\s+\d{{1,2}},?\s+\d{{4}})\b"
                        r"|\d{4}年\d{1,2}月\d{1,2}日")),
    ("MONEY", re.compile(r"(?i)(?:[$€£¥₹₩₽₺]|rs\.?|inr|usd|eur|gbp)\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:k|m|bn|million|billion|lakh|crore))?\b"
                         r"|\b\d[\d,]*(?:\.\d+)?\s?(?:dollars|euros|rupees|yuan|yen|元|円|रुपये|روپے)")),
    ("PERCENT", re.compile(r"\d+(?:[.,]\d+)?\s?(?:%|٪|percent|प्रतिशत)")),
    ("PHONE", re.compile(r"(?<![\w+])(?:\+\d{1,3}[\s-]?)?(?:\(?\d{2,5}\)?[\s-]?)\d{3,5}[\s-]?\d{3,5}(?![\w])")),
    ("HASHTAG", re.compile(r"(?<![\w#])#[^\W_][\w]*")),
    ("MENTION", re.compile(r"(?<![\w@])@[^\W_][\w.]{0,30}")),
]
_SPACY_MODELS = {"en": "en_core_web_sm", "es": "es_core_news_sm", "fr": "fr_core_news_sm", "de": "de_core_news_sm",
                 "it": "it_core_news_sm", "pt": "pt_core_news_sm", "nl": "nl_core_news_sm", "zh": "zh_core_web_sm",
                 "ja": "ja_core_news_sm", "ru": "ru_core_news_sm", "pl": "pl_core_news_sm", "ko": "ko_core_news_sm",
                 "el": "el_core_news_sm", "uk": "uk_core_news_sm", "ca": "ca_core_news_sm", "da": "da_core_news_sm",
                 "fi": "fi_core_news_sm", "sv": "sv_core_news_sm", "ro": "ro_core_news_sm", "hr": "hr_core_news_sm"}
_spacy_cache: dict = {}


def _spacy(language: str, model: str | None = None):
    try:
        import spacy
    except ImportError as exc:
        raise ImportError("backend='spacy' needs: pip install spacy (and a model, e.g. "
                          "python -m spacy download xx_ent_wiki_sm)") from exc
    names = [model] if model else [_SPACY_MODELS.get(language, ""), language + "_core_web_lg", language + "_core_web_sm",
                                   "xx_ent_wiki_sm", "xx_sent_ud_sm"]
    for name in names:
        if not name:
            continue
        if name in _spacy_cache:
            return _spacy_cache[name]
        try:
            _spacy_cache[name] = spacy.load(name)
            return _spacy_cache[name]
        except OSError:
            continue
    installed = spacy.util.get_installed_models()
    if model is None and installed:
        same = [m for m in installed if m.startswith(language + "_")] or (installed if language == "en" else [])
        if same:
            _spacy_cache[same[0]] = spacy.load(same[0])
            return _spacy_cache[same[0]]
    raise OSError(f"No spaCy model for '{language}': python -m spacy download "
                  f"{_SPACY_MODELS.get(language, 'xx_ent_wiki_sm')}")


def extract_entities(text, *, backend: str = "rules", language: str | None = None, model: str | None = None,
                     labels=None) -> list:
    """Entities as ``[{"text", "label", "start", "end"}]`` sorted by position.

    ``backend="rules"``: EMAIL, URL, DATE, MONEY, PERCENT, PHONE, HASHTAG, MENTION - any language.
    ``"spacy"``: adds PERSON, ORG, GPE/LOC ... with the language's spaCy model (or the multilingual
    ``xx_ent_wiki_sm``). ``"transformers"``: a multilingual NER model (default
    ``Davlan/xlm-roberta-base-ner-hrl``, 10 high-resource languages). Combine with ``"rules+spacy"`` etc.
    """
    text = str(text or "")
    found: list = []
    backends = backend.split("+")
    if "rules" in backends:
        taken: list = []
        for label, pattern in _RULES:
            for m in pattern.finditer(text):
                if any(m.start() < e and s < m.end() for s, e in taken):
                    continue
                if label == "PHONE" and len(re.sub(r"\D", "", m.group())) < 7:
                    continue
                taken.append((m.start(), m.end()))
                found.append({"text": m.group().strip(), "label": label, "start": m.start(), "end": m.end()})
    if "spacy" in backends:
        nlp = _spacy(language or detect_language(text), model)
        found += [{"text": e.text, "label": e.label_, "start": e.start_char, "end": e.end_char} for e in nlp(text).ents]
    if "transformers" in backends:
        from .transformers_tasks import pipeline
        pipe = pipeline("ner", model=model)
        found += [{"text": e["word"], "label": e["entity_group"], "start": int(e["start"]), "end": int(e["end"]),
                   "score": round(float(e["score"]), 4)} for e in pipe(text)]
    if labels:
        found = [e for e in found if e["label"] in set(labels)]
    unique: dict = {}
    for e in found:
        unique.setdefault((e["start"], e["end"], e["label"]), e)
    return sorted(unique.values(), key=lambda e: (e["start"], -e["end"]))


def entities_frame(texts, **options) -> pl.DataFrame:
    """One row per entity over many texts: ``row, text, label, start, end``."""
    rows = [{"row": i, **{k: e[k] for k in ("text", "label", "start", "end")}}
            for i, t in enumerate(texts) for e in extract_entities(t, **options)]
    return pl.DataFrame(rows, schema={"row": pl.Int64, "text": pl.String, "label": pl.String,
                                      "start": pl.Int64, "end": pl.Int64})


def linguistic_analysis(text, *, language: str | None = None, model: str | None = None) -> pl.DataFrame:
    """Per-token POS tag, lemma, dependency relation and head, plus noun-chunk membership (spaCy)."""
    doc = _spacy(language or detect_language(str(text)), model)(str(text or ""))
    chunk_of = {}
    try:
        for ci, ch in enumerate(doc.noun_chunks):
            for tok in ch:
                chunk_of[tok.i] = ci
    except (NotImplementedError, ValueError):     # languages without a noun-chunk iterator
        pass
    return pl.DataFrame([{"token": t.text, "lemma": t.lemma_, "pos": t.pos_, "tag": t.tag_, "dep": t.dep_,
                          "head": t.head.text, "noun_chunk": chunk_of.get(t.i), "entity": t.ent_type_ or None}
                         for t in doc])


def noun_chunks(text, *, language: str | None = None, model: str | None = None) -> list:
    doc = _spacy(language or detect_language(str(text)), model)(str(text or ""))
    try:
        return [c.text for c in doc.noun_chunks]
    except (NotImplementedError, ValueError):
        return []


def corpus_languages(texts, *, min_share: float = 0.05, sample: int = 500) -> list:
    """Languages making up at least ``min_share`` of a collection (for multilingual stopword lists)."""
    langs = Counter(detect_language(t) for t in list(texts)[:sample] if isinstance(t, str) and t.strip())
    langs.pop("und", None)
    total = sum(langs.values()) or 1
    return [k for k, v in langs.most_common() if v / total >= min_share] or ["en"]


def vocabulary(texts, *, top: int = 50, language: str | list | None = None, stopwords: bool = True) -> pl.DataFrame:
    """Most frequent words (stopwords removed by default) with document frequency."""
    lang = language or corpus_languages(texts)
    stop = get_stopwords(lang) if stopwords else frozenset()
    tf: Counter = Counter()
    df: Counter = Counter()
    for t in texts:
        toks = [w for w in tokenize(t) if w not in stop and not w.isdigit() and word_pattern().fullmatch(w)]
        tf.update(toks)
        df.update(set(toks))
    return pl.DataFrame([{"word": w, "count": c, "documents": df[w]} for w, c in tf.most_common(top)],
                        schema={"word": pl.String, "count": pl.Int64, "documents": pl.Int64})
