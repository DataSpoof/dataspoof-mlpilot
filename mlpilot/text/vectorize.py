"""scikit-learn vectorizers that understand every language.

``multilingual_vectorizer()`` = word TF-IDF (Unicode tokens, CJK bigrams, optional stopwords) plus
character n-gram TF-IDF. Character n-grams carry most of the signal for morphologically rich
languages (Arabic, Turkish, Finnish, Hindi) and for text without spaces, so the combination is a
strong default everywhere.
"""

from __future__ import annotations

import functools

from .stopwords import get_stopwords
from .tokenize import tokenize


class _Tokenizer:
    """Picklable tokenizer callable for scikit-learn vectorizers."""

    def __init__(self, stopwords=None, cjk: str = "auto", drop_numbers: bool = False):
        self.stopwords = frozenset(stopwords) if stopwords else None
        self.cjk, self.drop_numbers = cjk, drop_numbers

    def __call__(self, text):
        toks = tokenize(text, cjk=self.cjk, stopwords=self.stopwords)
        return [t for t in toks if not t.isdigit()] if self.drop_numbers else toks


@functools.lru_cache(maxsize=32)
def _stop(langs: tuple) -> frozenset:
    return get_stopwords(list(langs))


def word_vectorizer(*, kind: str = "tfidf", stopwords=None, ngram_range=(1, 2), min_df=1, max_features=None,
                    n_features: int = 2 ** 18, cjk: str = "auto", drop_numbers: bool = False, **kwargs):
    """Word-level vectorizer: ``kind="tfidf"``, ``"count"`` or ``"hashing"`` (no vocabulary, constant memory).

    ``stopwords``: None, a language code, a list of codes, or a set of words.
    """
    from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer, TfidfVectorizer
    if isinstance(stopwords, str):
        stopwords = _stop((stopwords,))
    elif isinstance(stopwords, (list, tuple)):
        stopwords = _stop(tuple(stopwords))
    common = dict(tokenizer=_Tokenizer(stopwords, cjk, drop_numbers), lowercase=False, token_pattern=None, ngram_range=ngram_range)
    if kind == "hashing":
        return HashingVectorizer(n_features=n_features, alternate_sign=False, **common, **kwargs)
    cls = TfidfVectorizer if kind == "tfidf" else CountVectorizer
    if kind not in ("tfidf", "count"):
        raise ValueError("kind must be 'tfidf', 'count' or 'hashing'")
    extra = {"sublinear_tf": True} if kind == "tfidf" else {}
    return cls(min_df=min_df, max_features=max_features, **common, **extra, **kwargs)


def char_vectorizer(*, kind: str = "tfidf", ngram_range=(2, 4), min_df=1, max_features=None, n_features: int = 2 ** 18,
                    **kwargs):
    """Character n-grams within word boundaries: script-independent, robust to typos and morphology."""
    from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer, TfidfVectorizer
    common = dict(analyzer="char_wb", ngram_range=ngram_range, lowercase=True)
    if kind == "hashing":
        return HashingVectorizer(n_features=n_features, alternate_sign=False, **common, **kwargs)
    cls = TfidfVectorizer if kind == "tfidf" else CountVectorizer
    extra = {"sublinear_tf": True} if kind == "tfidf" else {}
    return cls(min_df=min_df, max_features=max_features, **common, **extra, **kwargs)


def multilingual_vectorizer(*, stopwords=None, word_ngrams=(1, 2), char_ngrams=(2, 4), min_df=1,
                            max_features: int | None = 200_000, kind: str = "tfidf"):
    """Word + character TF-IDF, concatenated (a ``FeatureUnion``)."""
    from sklearn.pipeline import FeatureUnion
    half = max_features // 2 if max_features else None
    return FeatureUnion([
        ("word", word_vectorizer(kind=kind, stopwords=stopwords, ngram_range=word_ngrams, min_df=min_df, max_features=half)),
        ("char", char_vectorizer(kind=kind, ngram_range=char_ngrams, min_df=min_df, max_features=half)),
    ])
