"""Text embeddings: one encoder interface over local and neural models, in any language.

``TextEncoder(model)`` where ``model`` is

* a local method that needs no download: ``"lsa"`` (word + character TF-IDF compressed with SVD, fitted
  on your corpus), ``"hashing"`` (no fitting at all), ``"word2vec"`` / ``"fasttext"`` (trained on your
  corpus with gensim; FastText handles unseen words through character n-grams);
* a preset name for a pretrained sentence-transformers model, e.g. ``"multilingual-minilm"`` (default
  for ``"auto"``, 50+ languages), ``"labse"`` (109 languages), ``"e5"`` / ``"e5-large"`` (multilingual E5,
  query/passage prefixes added for you), ``"bge-m3"``, ``"bge-small-en"``, ``"minilm"``, ``"mpnet"``;
* any Hugging Face sentence-transformers model name.

It batches, runs on the GPU when there is one (``device="auto"``), L2-normalizes, and can cache
vectors on disk (``cache_dir=...``) so re-encoding the same texts is free. ``SparseEncoder`` (SPLADE)
and ``LateInteractionEncoder`` (ColBERT-style MaxSim) cover sparse and multi-vector retrieval.
Utilities: ``reduce_dimensions`` (PCA / SVD / UMAP / t-SNE), ``quantize``, ``evaluate_embeddings``,
``compare_encoders`` and ``embedding_drift``.
"""

from __future__ import annotations

import hashlib
import sqlite3
import time
from pathlib import Path

import numpy as np
import polars as pl

PRESETS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "mpnet": "sentence-transformers/all-mpnet-base-v2",
    "multilingual-minilm": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "multilingual-mpnet": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    "labse": "sentence-transformers/LaBSE",
    "e5-small": "intfloat/multilingual-e5-small",
    "e5": "intfloat/multilingual-e5-base",
    "e5-large": "intfloat/multilingual-e5-large",
    "bge-m3": "BAAI/bge-m3",
    "bge-small-en": "BAAI/bge-small-en-v1.5",
    "bge-base-en": "BAAI/bge-base-en-v1.5",
    "gte-multilingual": "Alibaba-NLP/gte-multilingual-base",
}
LOCAL_METHODS = ("lsa", "hashing", "word2vec", "fasttext")
_BGE_QUERY = "Represent this sentence for searching relevant passages: "


def _prefix(model: str, kind: str) -> str:
    name = model.lower()
    if "e5" in name:
        return "query: " if kind == "query" else "passage: "
    if "bge" in name and "-en" in name and kind == "query":
        return _BGE_QUERY
    return ""


def _device(device):
    if device not in (None, "auto"):
        return device
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def _l2(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(norms == 0, 1.0, norms)


class _Cache:
    def __init__(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path / "embeddings.sqlite", check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS vec (key TEXT PRIMARY KEY, dim INTEGER, data BLOB)")

    def get(self, keys):
        out = {}
        for i in range(0, len(keys), 500):
            chunk = keys[i:i + 500]
            q = f"SELECT key, data FROM vec WHERE key IN ({','.join('?' * len(chunk))})"
            out.update({k: np.frombuffer(d, dtype=np.float32) for k, d in self.db.execute(q, chunk)})
        return out

    def put(self, items):
        self.db.executemany("INSERT OR REPLACE INTO vec VALUES (?, ?, ?)",
                            [(k, len(v), np.asarray(v, dtype=np.float32).tobytes()) for k, v in items])
        self.db.commit()


class TextEncoder:
    """Encode texts as dense vectors. See the module docstring for the available models."""

    def __init__(self, model: str = "auto", *, dim: int = 256, device="auto", batch_size: int = 32,
                 normalize: bool = True, cache_dir=None, seed: int = 0, show_progress: bool = False):
        if model == "auto":
            model = "multilingual-minilm" if _has("sentence_transformers") else "lsa"
        self.model = model
        self.model_name = PRESETS.get(model, model)
        self.dim, self.device, self.batch_size = dim, device, batch_size
        self.normalize, self.seed, self.show_progress = normalize, seed, show_progress
        self._cache = _Cache(Path(cache_dir)) if cache_dir else None
        self._st = None
        self._local = None
        self.fitted_ = model not in ("lsa", "word2vec", "fasttext")

    @property
    def is_local(self) -> bool:
        return self.model in LOCAL_METHODS

    # -- local methods --------------------------------------------------------
    def fit(self, texts):
        """Learn a local model (``lsa``, ``word2vec``, ``fasttext``) from a corpus; a no-op for pretrained ones."""
        texts = ["" if t is None else str(t) for t in texts]
        if self.model == "lsa":
            from sklearn.decomposition import TruncatedSVD

            from .vectorize import multilingual_vectorizer
            vec = multilingual_vectorizer(max_features=50_000)
            matrix = vec.fit_transform(texts)
            k = max(1, min(self.dim, matrix.shape[1] - 1, len(texts) - 1))
            self._local = (vec, TruncatedSVD(k, random_state=self.seed).fit(matrix))
        elif self.model in ("word2vec", "fasttext"):
            try:
                from gensim.models import FastText, Word2Vec
            except ImportError as exc:
                raise ImportError(f"model='{self.model}' needs: pip install gensim") from exc
            from .tokenize import tokenize
            sentences = [tokenize(t) for t in texts]
            cls = FastText if self.model == "fasttext" else Word2Vec
            self._local = cls(sentences=sentences, vector_size=min(self.dim, 300), window=5, min_count=1,
                              workers=1, seed=self.seed, epochs=10)
        self.fitted_ = True
        return self

    def _encode_local(self, texts):
        if self.model == "hashing":
            from sklearn.pipeline import FeatureUnion

            from .vectorize import char_vectorizer, word_vectorizer
            union = FeatureUnion([("w", word_vectorizer(kind="hashing", n_features=self.dim // 2)),
                                  ("c", char_vectorizer(kind="hashing", n_features=self.dim - self.dim // 2))])
            return np.asarray(union.transform(texts).todense(), dtype=np.float64)
        if not self.fitted_:
            raise RuntimeError(f"model='{self.model}' is trained on your corpus: call encoder.fit(texts) first")
        if self.model == "lsa":
            vec, svd = self._local
            return np.asarray(svd.transform(vec.transform(texts)), dtype=np.float64)
        from .tokenize import tokenize
        wv = self._local.wv
        out = np.zeros((len(texts), wv.vector_size))
        for i, t in enumerate(texts):
            toks = [w for w in tokenize(t) if self.model == "fasttext" or w in wv]
            if toks:
                out[i] = np.mean([wv[w] for w in toks], axis=0)
        return out

    # -- pretrained -----------------------------------------------------------
    def _encoder(self):
        if self._st is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(f"model '{self.model}' needs: pip install sentence-transformers "
                                  "(or use a local model: 'lsa', 'hashing', 'fasttext')") from exc
            self._st = SentenceTransformer(self.model_name, device=_device(self.device))
        return self._st

    def encode(self, texts, *, kind: str = "passage") -> np.ndarray:
        """Vectors for ``texts`` (shape ``(n, dim)``). ``kind="query"`` adds E5/BGE query prefixes."""
        single = isinstance(texts, str)
        texts = [texts] if single else ["" if t is None else str(t) for t in texts]
        if not texts:
            return np.zeros((0, self.dim))
        if self.is_local:
            vecs = self._encode_local(texts)
        else:
            prefix = _prefix(self.model_name, kind)
            inputs = [prefix + t for t in texts]
            keys = [hashlib.sha1(f"{self.model_name}\x00{t}".encode("utf-8")).hexdigest() for t in inputs]
            cached = self._cache.get(list(set(keys))) if self._cache else {}
            todo = [i for i, k in enumerate(keys) if k not in cached]
            if todo:
                new = np.asarray(self._encoder().encode([inputs[i] for i in todo], batch_size=self.batch_size,
                                                        show_progress_bar=self.show_progress), dtype=np.float64)
                for j, i in enumerate(todo):
                    cached[keys[i]] = new[j]
                if self._cache:
                    self._cache.put([(keys[i], new[j]) for j, i in enumerate(todo)])
            vecs = np.vstack([np.asarray(cached[k], dtype=np.float64) for k in keys])
        if self.normalize:
            vecs = _l2(vecs)
        return vecs[0] if single else vecs

    def similarity(self, a, b) -> np.ndarray:
        """Cosine similarity matrix between two lists of texts."""
        va, vb = _l2(np.atleast_2d(self.encode(a))), _l2(np.atleast_2d(self.encode(b)))
        return va @ vb.T

    def __repr__(self) -> str:
        return f"TextEncoder({self.model!r})"


def _has(module: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(module) is not None


# ── sparse and late-interaction retrieval encoders ───────────────────────────

class SparseEncoder:
    """SPLADE learned sparse vectors (``{token: weight}``), e.g. ``naver/splade-cocondenser-ensembledistil``.

    Needs ``pip install transformers torch``. Use ``score(query, docs)`` or the dict output with any
    inverted index.
    """

    def __init__(self, model: str = "naver/splade-cocondenser-ensembledistil", *, device="auto", max_length: int = 256):
        try:
            import torch  # noqa: F401
            from transformers import AutoModelForMaskedLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError("SparseEncoder needs: pip install transformers torch") from exc
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForMaskedLM.from_pretrained(model).to(_device(device)).eval()
        self.max_length = max_length

    def encode(self, texts) -> list:
        import torch
        out = []
        for t in ([texts] if isinstance(texts, str) else texts):
            batch = self.tokenizer(str(t), return_tensors="pt", truncation=True, max_length=self.max_length)
            batch = {k: v.to(self.model.device) for k, v in batch.items()}
            with torch.no_grad():
                logits = self.model(**batch).logits[0]
            weights = torch.log1p(torch.relu(logits)).max(dim=0).values
            idx = torch.nonzero(weights).squeeze(-1).tolist()
            out.append({self.tokenizer.convert_ids_to_tokens(i): float(weights[i]) for i in idx})
        return out

    def score(self, query: str, docs) -> list:
        q = self.encode(query)[0]
        return [sum(w * d.get(t, 0.0) for t, w in q.items()) for d in self.encode(docs)]


class LateInteractionEncoder:
    """ColBERT-style multi-vector retrieval: per-token embeddings scored with MaxSim.

    Works with any Hugging Face encoder (``colbert-ir/colbertv2.0``, or a multilingual one such as
    ``xlm-roberta-base``). Needs ``pip install transformers torch``.
    """

    def __init__(self, model: str = "colbert-ir/colbertv2.0", *, device="auto", max_length: int = 180):
        try:
            import torch  # noqa: F401
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ImportError("LateInteractionEncoder needs: pip install transformers torch") from exc
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModel.from_pretrained(model).to(_device(device)).eval()
        self.max_length = max_length

    def encode(self, texts) -> list:
        import torch
        out = []
        for t in ([texts] if isinstance(texts, str) else texts):
            batch = self.tokenizer(str(t), return_tensors="pt", truncation=True, max_length=self.max_length)
            batch = {k: v.to(self.model.device) for k, v in batch.items()}
            with torch.no_grad():
                h = self.model(**batch).last_hidden_state[0]
            out.append(_l2(h.cpu().numpy()))
        return out

    def score(self, query: str, docs) -> list:
        q = self.encode(query)[0]
        return [float((q @ d.T).max(axis=1).sum()) for d in self.encode(docs)]


# ── utilities ────────────────────────────────────────────────────────────────

def reduce_dimensions(vectors, n_components: int = 2, *, method: str = "pca", seed: int = 0) -> np.ndarray:
    """Project vectors to fewer dimensions: ``pca``, ``svd``, ``umap`` (``pip install umap-learn``) or ``tsne``."""
    x = np.asarray(vectors, dtype=np.float64)
    n_components = max(1, min(n_components, x.shape[1], max(1, x.shape[0] - 1)))
    if method == "pca":
        from sklearn.decomposition import PCA
        return PCA(n_components, random_state=seed).fit_transform(x)
    if method == "svd":
        from sklearn.decomposition import TruncatedSVD
        return TruncatedSVD(n_components, random_state=seed).fit_transform(x)
    if method == "tsne":
        from sklearn.manifold import TSNE
        return TSNE(n_components, random_state=seed, perplexity=min(30, max(2, x.shape[0] // 4)),
                    init="pca").fit_transform(x)
    if method == "umap":
        try:
            import umap   # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("method='umap' needs: pip install umap-learn") from exc
        return umap.UMAP(n_components=n_components, random_state=seed).fit_transform(x)
    raise ValueError("method must be 'pca', 'svd', 'umap' or 'tsne'")


def normalize_vectors(vectors) -> np.ndarray:
    return _l2(np.asarray(vectors, dtype=np.float64))


def quantize(vectors, mode: str = "int8"):
    """``(quantized, params)`` - ``float32``, ``float16``, ``int8`` or ``binary`` (1 bit per dimension)."""
    if mode == "binary":
        x = np.asarray(vectors, dtype=np.float64)
        return np.packbits(x > 0, axis=1), {"mode": "binary", "dim": x.shape[1]}
    from ..compression import quantize_vectors
    return quantize_vectors(vectors, mode)


def evaluate_embeddings(vectors, labels=None, *, k: int = 5, seed: int = 0) -> dict:
    """Intrinsic quality of a set of vectors.

    With labels: k-NN accuracy (cross-validated), silhouette, and recall@k of same-label neighbours.
    Always: alignment-free uniformity (lower = vectors spread over the sphere), mean cosine
    similarity (near 1 = collapsed embeddings) and effective dimensionality.
    """
    x = _l2(np.asarray(vectors, dtype=np.float64))
    n = x.shape[0]
    out: dict = {"n": n, "dim": int(x.shape[1])}
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=min(n, 2000), replace=False)
    sub = x[idx]
    sims = sub @ sub.T
    off = sims[~np.eye(len(sub), dtype=bool)]
    out["mean_cosine"] = round(float(off.mean()), 4) if off.size else None
    sq = np.maximum(0.0, 2 - 2 * off)
    out["uniformity"] = round(float(np.log(np.mean(np.exp(-2 * sq)))), 4) if off.size else None
    sv = np.linalg.svd(sub - sub.mean(axis=0), compute_uv=False)
    p = sv ** 2 / max(1e-12, float((sv ** 2).sum()))
    out["effective_dim"] = round(float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())), 2)
    if labels is not None:
        from sklearn.metrics import silhouette_score
        from sklearn.model_selection import cross_val_score
        from sklearn.neighbors import KNeighborsClassifier
        y = np.asarray([str(v) for v in labels])
        classes, counts = np.unique(y, return_counts=True)
        if len(classes) >= 2:
            folds = int(min(5, counts.min()))
            if folds >= 2:
                knn = KNeighborsClassifier(n_neighbors=min(k, max(1, n // folds - 1)), metric="cosine")
                out["knn_accuracy"] = round(float(cross_val_score(knn, x, y, cv=folds).mean()), 4)
            if n > len(classes):
                out["silhouette"] = round(float(silhouette_score(x[idx], y[idx], metric="cosine")), 4)
            full = sub @ sub.T
            np.fill_diagonal(full, -np.inf)
            nn = np.argsort(-full, axis=1)[:, :k]
            ys = y[idx]
            out[f"neighbour_precision@{k}"] = round(float(np.mean(ys[nn] == ys[:, None])), 4)
    return out


def compare_encoders(encoders, texts, labels=None, *, queries=None, relevant=None) -> pl.DataFrame:
    """Side-by-side comparison of encoders (names, ``TextEncoder`` objects, or a dict of them).

    Reports encode time, dimension and ``evaluate_embeddings`` metrics; with ``queries`` and ``relevant``
    (for each query, the indices of relevant ``texts``) also Recall@10, MRR and NDCG@10.
    """
    from .metrics import mrr, ndcg_at_k, recall_at_k
    if isinstance(encoders, dict):
        items = list(encoders.items())
    else:
        items = [(e if isinstance(e, str) else e.model, e) for e in encoders]
    rows = []
    for name, enc in items:
        enc = TextEncoder(enc) if isinstance(enc, str) else enc
        if enc.is_local and not enc.fitted_:
            enc.fit(texts)
        t0 = time.perf_counter()
        vecs = enc.encode(texts)
        row = {"encoder": name, "seconds": round(time.perf_counter() - t0, 3), **evaluate_embeddings(vecs, labels)}
        if queries is not None and relevant is not None:
            q = np.atleast_2d(enc.encode(queries, kind="query"))
            ranking = np.argsort(-(q @ vecs.T), axis=1)
            row["recall@10"] = round(recall_at_k(ranking, relevant, 10), 4)
            row["mrr"] = round(mrr(ranking, relevant), 4)
            row["ndcg@10"] = round(ndcg_at_k(ranking, relevant, 10), 4)
        rows.append(row)
    return pl.DataFrame(rows)


def embedding_drift(reference, current, *, seed: int = 0, max_rows: int = 2000) -> dict:
    """How far the embedding distribution moved: centroid cosine distance, RBF MMD and the AUC of a
    classifier telling the two sets apart (0.5 = indistinguishable, 1.0 = completely different)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    rng = np.random.default_rng(seed)
    a = _l2(np.asarray(reference, dtype=np.float64))
    b = _l2(np.asarray(current, dtype=np.float64))
    a = a[rng.choice(len(a), size=min(len(a), max_rows), replace=False)]
    b = b[rng.choice(len(b), size=min(len(b), max_rows), replace=False)]
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    cos = float(ca @ cb / max(1e-12, np.linalg.norm(ca) * np.linalg.norm(cb)))

    def k(x, y):
        d = np.maximum(0.0, 2 - 2 * (x @ y.T))
        return np.exp(-d / 1.0)
    mmd = float(k(a, a).mean() + k(b, b).mean() - 2 * k(a, b).mean())
    auc = None
    if len(a) >= 10 and len(b) >= 10:
        x = np.vstack([a, b])
        y = np.r_[np.zeros(len(a)), np.ones(len(b))]
        auc = float(cross_val_score(LogisticRegression(max_iter=1000), x, y, cv=5, scoring="roc_auc").mean())
    drift = (auc is not None and auc > 0.7) or (1 - cos) > 0.05
    return {"centroid_distance": round(1 - cos, 4), "mmd": round(max(0.0, mmd), 5),
            "domain_auc": None if auc is None else round(auc, 4), "drift": bool(drift)}
