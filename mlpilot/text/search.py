"""Search, similarity and semantic duplicates in any language.

``SearchIndex(method=...)``:

* ``"bm25"`` - Okapi BM25 over multilingual tokens (CJK bigrams, Indic words intact);
* ``"tfidf"`` - word + character TF-IDF cosine (typo- and morphology-tolerant);
* ``"dense"`` - embeddings from a ``TextEncoder`` (multilingual models find matches across languages);
* ``"hybrid"`` - BM25 and dense fused with reciprocal-rank fusion.

``index.search(query, k)`` returns ``[(doc_id, score)]``; ``index.evaluate(queries, relevant)``
reports Recall@K, MRR, NDCG@K and MAP.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
import polars as pl

from .tokenize import tokenize


class _BM25:
    def __init__(self, docs, k1: float = 1.5, b: float = 0.75, stopwords=None):
        self.k1, self.b, self.stop = k1, b, stopwords
        self.docs = [Counter(tokenize(d, stopwords=stopwords)) for d in docs]
        self.lengths = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg = float(self.lengths.mean()) if len(self.lengths) else 0.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.postings: dict = {}
        for i, d in enumerate(self.docs):
            for t, f in d.items():
                self.postings.setdefault(t, []).append((i, f))

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(len(self.docs))
        for t in set(tokenize(query, stopwords=self.stop)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, f in self.postings[t]:
                denom = f + self.k1 * (1 - self.b + self.b * self.lengths[i] / (self.avg or 1.0))
                s[i] += idf * f * (self.k1 + 1) / denom
        return s


class SearchIndex:
    """A searchable collection of documents. ``ids`` default to positions 0..n-1."""

    def __init__(self, docs, *, ids=None, method: str = "bm25", encoder=None, stopwords=None, rrf_k: int = 60):
        if method not in ("bm25", "tfidf", "dense", "hybrid"):
            raise ValueError("method must be 'bm25', 'tfidf', 'dense' or 'hybrid'")
        self.docs = ["" if d is None else str(d) for d in docs]
        self.ids = list(ids) if ids is not None else list(range(len(self.docs)))
        self.method, self.rrf_k = method, rrf_k
        if isinstance(stopwords, str):
            from .stopwords import get_stopwords
            stopwords = get_stopwords(stopwords)
        if method in ("bm25", "hybrid"):
            self._bm25 = _BM25(self.docs, stopwords=stopwords)
        if method == "tfidf":
            from .vectorize import multilingual_vectorizer
            self._vec = multilingual_vectorizer(min_df=1)
            self._matrix = self._vec.fit_transform(self.docs)
        if method in ("dense", "hybrid"):
            from .embeddings import TextEncoder
            self.encoder = encoder if encoder is not None else TextEncoder("auto")
            if isinstance(self.encoder, str):
                self.encoder = TextEncoder(self.encoder)
            if self.encoder.is_local and not self.encoder.fitted_:
                self.encoder.fit(self.docs)
            self._vectors = self.encoder.encode(self.docs)

    def _scores(self, query: str) -> np.ndarray:
        if self.method == "bm25":
            return self._bm25.scores(query)
        if self.method == "tfidf":
            from sklearn.preprocessing import normalize
            q = normalize(self._vec.transform([query]))
            return np.asarray((normalize(self._matrix) @ q.T).todense()).ravel()
        dense = self._vectors @ self.encoder.encode([query], kind="query")[0]
        if self.method == "dense":
            return dense
        bm = self._bm25.scores(query)
        fused = np.zeros(len(self.docs))
        for s in (bm, dense):
            ranks = np.empty(len(s))
            ranks[np.argsort(-s)] = np.arange(1, len(s) + 1)
            fused += 1 / (self.rrf_k + ranks)
        return fused

    def search(self, query: str, k: int = 10) -> list:
        s = self._scores(str(query))
        top = np.argsort(-s)[:k]
        return [(self.ids[i], round(float(s[i]), 6)) for i in top if s[i] > 0 or self.method in ("dense", "hybrid")]

    def search_frame(self, query: str, k: int = 10) -> pl.DataFrame:
        hits = self.search(query, k)
        pos = {d: i for i, d in enumerate(self.ids)}
        return pl.DataFrame({"id": [h[0] for h in hits], "score": [h[1] for h in hits],
                             "text": [self.docs[pos[h[0]]][:300] for h in hits]})

    def rank(self, query: str) -> list:
        return [self.ids[i] for i in np.argsort(-self._scores(str(query)))]

    def evaluate(self, queries, relevant, *, k: int = 10) -> dict:
        """Recall@k, Precision@k, MRR, NDCG@k and MAP for queries with known relevant document ids."""
        from .metrics import average_precision, mrr, ndcg_at_k, precision_at_k, recall_at_k
        ranking = [self.rank(q) for q in queries]
        return {f"recall@{k}": round(recall_at_k(ranking, relevant, k), 4),
                f"precision@{k}": round(precision_at_k(ranking, relevant, k), 4),
                "mrr": round(mrr(ranking, relevant), 4), f"ndcg@{k}": round(ndcg_at_k(ranking, relevant, k), 4),
                "map": round(average_precision(ranking, relevant), 4)}


def similarity(a, b, *, method: str = "tfidf", encoder=None) -> float:
    """Similarity of two texts, 0..1: ``"tfidf"`` (word + char), ``"jaccard"`` (tokens), ``"chars"``
    (character 3-gram Jaccard) or ``"dense"`` (embeddings; multilingual models compare across languages)."""
    a, b = str(a or ""), str(b or "")
    if method == "jaccard":
        sa, sb = set(tokenize(a)), set(tokenize(b))
        return round(len(sa & sb) / len(sa | sb), 4) if sa | sb else 1.0
    if method == "chars":
        from .quality import shingles
        sa, sb = shingles(a, 3), shingles(b, 3)
        return round(len(sa & sb) / len(sa | sb), 4) if sa | sb else 1.0
    if method == "dense":
        from .embeddings import TextEncoder
        enc = encoder or TextEncoder("auto")
        if enc.is_local and not enc.fitted_:
            enc.fit([a, b])
        return round(float(enc.similarity([a], [b])[0, 0]), 4)
    from sklearn.preprocessing import normalize

    from .vectorize import multilingual_vectorizer
    try:
        m = normalize(multilingual_vectorizer(min_df=1).fit_transform([a, b]))
    except ValueError:
        return 0.0
    return round(float((m[0] @ m[1].T).toarray()[0, 0]), 4)


def semantic_duplicates(texts, *, threshold: float = 0.9, encoder=None, max_pairs: int = 10000) -> pl.DataFrame:
    """Pairs of texts that mean the same thing (paraphrases, translations with a multilingual encoder).

    Cosine similarity of embeddings, computed in blocks so memory stays bounded.
    """
    from .embeddings import TextEncoder
    texts = ["" if t is None else str(t) for t in texts]
    enc = encoder if encoder is not None else TextEncoder("auto")
    if isinstance(enc, str):
        enc = TextEncoder(enc)
    if enc.is_local and not enc.fitted_:
        enc.fit(texts)
    v = enc.encode(texts)
    rows = []
    for start in range(0, len(texts), 1024):
        block = v[start:start + 1024] @ v.T
        for bi, row in enumerate(block):
            i = start + bi
            for j in np.nonzero(row[i + 1:] >= threshold)[0] + i + 1:
                rows.append({"a": i, "b": int(j), "similarity": round(float(row[j]), 4)})
                if len(rows) >= max_pairs:
                    break
    return pl.DataFrame(rows, schema={"a": pl.Int64, "b": pl.Int64, "similarity": pl.Float64}).sort(
        "similarity", descending=True)
