"""Text embeddings: dense numeric vectors for free-text columns."""

from __future__ import annotations

import math
import re
import warnings
from collections import Counter

import numpy as np
import polars as pl

from ..core import Step, register_step

_TOKEN = re.compile(r"(?u)\b\w\w+\b")


def _tokens(text) -> list:
    """The original (1.x - 2.4) tokenizer: kept so pipelines saved before 2.5 reproduce their vectors."""
    return _TOKEN.findall(text.lower()) if text else []


def _tokenizer(analyzer: str):
    """Tokenizer for an analyzer: ``word`` (any language: Unicode words, CJK bigrams), ``char``
    (character 2-4-grams, script-independent) or ``legacy`` (the pre-2.5 regex, English-centric)."""
    if analyzer in ("auto", "word"):
        from ..text.tokenize import tokenize
        return tokenize
    if analyzer == "char":
        from ..text.tokenize import char_ngrams
        return lambda text: char_ngrams(text, (2, 4))
    return _tokens


def _tfidf(texts, index: dict, idf: list, tokens=_tokens):
    """L2-normalised TF-IDF rows as a scipy CSR matrix (same maths for fit and transform)."""
    from scipy.sparse import csr_matrix

    rows, cols, vals = [], [], []
    for i, text in enumerate(texts):
        counts = Counter(t for t in tokens(text) if t in index)
        if not counts:
            continue
        weights = {index[t]: n * idf[index[t]] for t, n in counts.items()}
        norm = math.sqrt(sum(w * w for w in weights.values())) or 1.0
        for j, w in weights.items():
            rows.append(i)
            cols.append(j)
            vals.append(w / norm)
    return csr_matrix((vals, (rows, cols)), shape=(len(texts), len(index)))


# pl.Float16 only exists in newer Polars; older ones (e.g. Google Colab's 1.35) store "float16" vectors as Float32
_DTYPES = {"float64": pl.Float64, "float32": pl.Float32, "float16": getattr(pl, "Float16", pl.Float32), "int8": pl.Int8}


def _int8_scale(vectors: np.ndarray) -> list:
    from ..compression import quantize_vectors
    return quantize_vectors(vectors, "int8")[1]["scale"]


def _text_columns(df, exclude=()):
    from ..quality.profile import semantic_type
    return [c for c, t in df.schema.items()
            if c not in exclude and t == pl.String and semantic_type(df[c], c) == "text"]


@register_step
class TextEmbeddings(Step):
    """Turn free-text columns into ``<col>_emb0..N`` numeric columns.

    ``method="tfidf_svd"`` (default, no extra dependencies): TF-IDF over the training
    vocabulary, compressed with truncated SVD (latent semantic analysis). Everything learned is
    stored as plain JSON, so saved pipelines reproduce the same vectors.

    ``method="sentence_transformers"``: neural sentence embeddings from a pretrained model
    (``pip install sentence-transformers``); only the model name is stored. ``model="auto"`` picks
    ``all-MiniLM-L6-v2`` for English text and ``paraphrase-multilingual-MiniLM-L12-v2`` (50+ languages)
    otherwise; presets from ``mlpilot.text.ENCODER_PRESETS`` (``"labse"``, ``"e5"``, ...) work too.

    ``analyzer`` (TF-IDF): ``"auto"``/``"word"`` - Unicode words in any language (Hindi vowel signs
    kept, Chinese/Japanese/Thai as character bigrams); ``"char"`` - character 2-4-grams, robust for
    morphologically rich languages and typos. Pipelines saved before 2.5 keep their original tokenizer.

    By default every column whose semantic type is ``text`` (long, varied strings) is embedded.

    ``dtype`` sets how the vectors are stored: ``"float64"`` (default), ``"float32"`` (2x
    smaller), ``"float16"`` (4x) or ``"int8"`` (8x: each dimension scaled to -127..127 with a
    scale learned on the training data, see ``mlpilot.compression.quantize_vectors``).
    """

    name = "text_embeddings"

    def __init__(self, *, columns=None, method="tfidf_svd", n_components=16, max_features=1000,
                 min_df=2, model="auto", drop_original=True, seed=0, dtype="float64", analyzer="auto", fit_only=None):
        if method not in ("tfidf_svd", "sentence_transformers"):
            raise ValueError("method must be 'tfidf_svd' or 'sentence_transformers'")
        if dtype not in _DTYPES:
            raise ValueError(f"dtype must be one of {list(_DTYPES)}")
        if analyzer not in ("auto", "word", "char", "legacy"):
            raise ValueError("analyzer must be 'auto', 'word', 'char' or 'legacy'")
        super().__init__(fit_only=fit_only, columns=columns, method=method,
                         n_components=n_components, max_features=max_features, min_df=min_df,
                         model=model, drop_original=drop_original, seed=seed, dtype=dtype, analyzer=analyzer)
        self._encoder = None

    # -- sentence-transformers ----------------------------------------------
    def _st_encoder(self):
        if self._encoder is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError("method='sentence_transformers' needs: "
                                  "pip install sentence-transformers") from exc
            self._encoder = SentenceTransformer(self._model_name())
        return self._encoder

    def _model_name(self, texts=None) -> str:
        from ..text.embeddings import PRESETS
        model = (self.state_ or {}).get("model") or self.params.get("model") or "auto"
        if model == "auto":
            from ..text.language import dominant_language
            english = texts is None or dominant_language(texts) in ("en", "und")
            model = "sentence-transformers/all-MiniLM-L6-v2" if english else PRESETS["multilingual-minilm"]
        return PRESETS.get(model, model)

    # -- fit / transform -----------------------------------------------------
    def _fit(self, df):
        p = self.params
        target = getattr(self, "_pipeline_target", None)
        cols = ([c for c in p["columns"] if c in df.columns] if p["columns"] is not None
                else _text_columns(df, exclude={target}))
        learned = {}
        analyzer = p.get("analyzer", "auto")
        tokens = _tokenizer(analyzer)
        model_name = None
        for c in cols:
            texts = df[c].cast(pl.String).fill_null("").to_list()
            if p["method"] == "sentence_transformers":
                if model_name is None:
                    model_name = self._model_name(texts)
                    self.state_ = {"model": model_name}      # _st_encoder reads it
                if p.get("dtype") == "int8":              # the int8 scale is learned from training vectors
                    vectors = np.asarray(self._st_encoder().encode(texts), dtype=float)
                    learned[c] = {"dim": int(vectors.shape[1]), "scale": _int8_scale(vectors)}
                else:
                    learned[c] = {"dim": int(np.asarray(self._st_encoder().encode(["probe"])).shape[1])}
                continue
            doc_freq = Counter(t for text in texts for t in set(tokens(text)))
            terms = [t for t, n in doc_freq.items() if n >= p["min_df"]]
            terms = sorted(sorted(terms), key=lambda t: -doc_freq[t])[: p["max_features"]]
            if len(terms) < 2:
                continue
            terms.sort()
            n = len(texts)
            idf = [math.log((1 + n) / (1 + doc_freq[t])) + 1.0 for t in terms]
            matrix = _tfidf(texts, {t: i for i, t in enumerate(terms)}, idf, tokens)
            k = min(p["n_components"], len(terms) - 1, n - 1)
            if k < 1:
                continue
            from sklearn.decomposition import TruncatedSVD
            with warnings.catch_warnings():     # identical documents: zero variance ratio
                warnings.simplefilter("ignore", RuntimeWarning)
                svd = TruncatedSVD(n_components=k, random_state=p["seed"]).fit(matrix)
            learned[c] = {"vocab": terms, "idf": idf, "components": svd.components_.tolist(), "dim": k}
            if p.get("dtype") == "int8":
                learned[c]["scale"] = _int8_scale(np.asarray(matrix @ svd.components_.T))
        state = {"columns": learned, "analyzer": analyzer}
        if model_name:
            state["model"] = model_name
        return state

    def _transform(self, df):
        p = self.params
        out, embedded = [], []
        for c, info in self.state_["columns"].items():
            if c not in df.columns:
                continue
            texts = df[c].cast(pl.String).fill_null("").to_list()
            if p["method"] == "sentence_transformers":
                vectors = np.asarray(self._st_encoder().encode(texts), dtype=float)
            else:
                index = {t: i for i, t in enumerate(info["vocab"])}
                tokens = _tokenizer(self.state_.get("analyzer", "legacy"))   # saved before 2.5: legacy
                vectors = _tfidf(texts, index, info["idf"], tokens) @ np.asarray(info["components"]).T
                vectors = np.asarray(vectors)
            embedded.append(c)
            dtype = p.get("dtype", "float64")              # pipelines saved before dtype existed: float64
            if dtype == "int8":
                from ..compression import quantize_vectors
                vectors = quantize_vectors(vectors, "int8", scale=info["scale"])[0]
            out += [pl.Series(f"{c}_emb{i}", vectors[:, i]).cast(_DTYPES[dtype]) for i in range(info["dim"])]
        if out:
            df = df.with_columns(out)
        if p["drop_original"] and embedded:
            df = df.drop(embedded)
        return df
