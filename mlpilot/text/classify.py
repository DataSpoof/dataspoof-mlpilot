"""Text classification for any language: multiclass, multilabel and hierarchical.

``TextClassifier`` trains in seconds on a CPU with word + character TF-IDF (or any ``TextEncoder``)
and a linear model, calibrated probabilities, and an honest held-out evaluation. Use it for
sentiment, intent, topic, document type or support-ticket routing in Hindi, Arabic, Chinese or
any other language. For transformer accuracy see ``mlpilot.text.fine_tune``.

* multiclass: ``labels`` is one label per text;
* multilabel: one list/set of labels per text (``"a|b"`` strings are split with ``label_sep``);
* hierarchical: labels like ``"electronics/phones/android"`` with ``hierarchy_sep="/"`` - a classifier
  per level conditioned on the parent, so predictions are always valid paths.
"""

from __future__ import annotations

import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl


def _texts(x):
    return ["" if t is None else str(t) for t in x]


class TextClassifier:
    def __init__(self, *, mode: str = "auto", features="tfidf", stopwords=None, C: float = 4.0,
                 label_sep: str | None = None, hierarchy_sep: str | None = None, class_weight="balanced",
                 test_size: float = 0.2, seed: int = 0):
        """``features``: ``"tfidf"`` (word + char, default) or a ``TextEncoder`` / encoder name."""
        self.mode, self.features, self.stopwords, self.C = mode, features, stopwords, C
        self.label_sep, self.hierarchy_sep, self.class_weight = label_sep, hierarchy_sep, class_weight
        self.test_size, self.seed = test_size, seed
        self.metrics_: dict = {}

    # -- features --------------------------------------------------------------
    def _featurizer(self):
        if isinstance(self.features, str) and self.features == "tfidf":
            from .vectorize import multilingual_vectorizer
            return multilingual_vectorizer(stopwords=self.stopwords)
        from .embeddings import TextEncoder
        enc = TextEncoder(self.features) if isinstance(self.features, str) else self.features
        return _EncoderTransformer(enc)

    def _linear(self):
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(C=self.C, max_iter=3000, class_weight=self.class_weight)

    # -- fit -------------------------------------------------------------------
    def _parse_labels(self, labels):
        labels = list(labels)
        mode = getattr(self, "mode_", None) or self.mode
        if mode == "auto":
            if labels and isinstance(labels[0], (list, set, tuple)):
                mode = "multilabel"
            elif self.label_sep:
                mode = "multilabel"
            elif self.hierarchy_sep:
                mode = "hierarchical"
            else:
                mode = "multiclass"
        if mode == "multilabel":
            sep = self.label_sep or "|"
            labels = [set(v) if isinstance(v, (list, set, tuple)) else
                      {s.strip() for s in str(v).split(sep) if s.strip()} for v in labels]
        elif mode == "hierarchical":
            if not self.hierarchy_sep:
                self.hierarchy_sep = "/"
            labels = [str(v) for v in labels]
        else:
            labels = [str(v) for v in labels]
        self.mode_ = mode
        return labels

    def fit(self, texts, labels, *, evaluate: bool = True):
        self.__dict__.pop("mode_", None)
        texts, labels = _texts(texts), self._parse_labels(labels)
        if evaluate and len(texts) >= 20:
            from sklearn.model_selection import train_test_split
            strat = labels if self.mode_ != "multilabel" and min(Counter(labels).values()) >= 2 else None
            tr_x, te_x, tr_y, te_y = train_test_split(texts, labels, test_size=self.test_size,
                                                      random_state=self.seed, stratify=strat)
            self._fit(tr_x, tr_y)
            self.metrics_ = self.evaluate(te_x, te_y)
        self._fit(texts, labels)
        return self

    def _fit(self, texts, labels):
        from sklearn.pipeline import make_pipeline
        if self.mode_ == "multilabel":
            from sklearn.multiclass import OneVsRestClassifier
            from sklearn.preprocessing import MultiLabelBinarizer
            self.binarizer_ = MultiLabelBinarizer().fit(labels)
            import warnings
            self.model_ = make_pipeline(self._featurizer(), OneVsRestClassifier(self._linear()))
            with warnings.catch_warnings():       # a label on every text is legitimate ("film" for every review)
                warnings.filterwarnings("ignore", message="Label .* is present in all training examples")
                self.model_.fit(texts, self.binarizer_.transform(labels))
            self.classes_ = list(self.binarizer_.classes_)
        elif self.mode_ == "hierarchical":
            sep = self.hierarchy_sep
            paths = [lab.split(sep) for lab in labels]
            self.depth_ = max(len(p) for p in paths)
            self.featurizer_ = self._featurizer().fit(texts)
            x = self.featurizer_.transform(texts)
            self.levels_ = {}
            for level in range(self.depth_):
                groups: dict = {}
                for i, p in enumerate(paths):
                    if len(p) > level:
                        groups.setdefault(sep.join(p[:level]), []).append(i)
                for parent, idx in groups.items():
                    ys = [paths[i][level] for i in idx]
                    if len(set(ys)) == 1:
                        self.levels_[(level, parent)] = ys[0]
                    else:
                        self.levels_[(level, parent)] = self._linear().fit(x[idx], ys)
            self.classes_ = sorted(set(labels))
        else:
            self.model_ = make_pipeline(self._featurizer(), self._linear()).fit(texts, labels)
            self.classes_ = [str(c) for c in self.model_.classes_]
        return self

    # -- predict ---------------------------------------------------------------
    def predict(self, texts, *, threshold: float = 0.5) -> list:
        texts = _texts(texts)
        if self.mode_ == "multilabel":
            p = self.model_.predict_proba(texts)
            return [sorted(self.classes_[j] for j in np.nonzero(row >= threshold)[0]) or [self.classes_[int(row.argmax())]]
                    for row in p]
        if self.mode_ == "hierarchical":
            return [r["label"] for r in self._predict_paths(texts)]
        return [str(v) for v in self.model_.predict(texts)]

    def _predict_paths(self, texts):
        x = self.featurizer_.transform(texts)
        out = []
        for i in range(len(texts)):
            path, conf = [], 1.0
            for level in range(self.depth_):
                node = self.levels_.get((level, self.hierarchy_sep.join(path)))
                if node is None:
                    break
                if isinstance(node, str):
                    path.append(node)
                    continue
                probs = node.predict_proba(x[i])[0]
                j = int(probs.argmax())
                path.append(str(node.classes_[j]))
                conf *= float(probs[j])
            out.append({"label": self.hierarchy_sep.join(path), "confidence": round(conf, 4)})
        return out

    def predict_proba(self, texts) -> pl.DataFrame:
        texts = _texts(texts)
        if self.mode_ == "hierarchical":
            return pl.DataFrame(self._predict_paths(texts))
        p = self.model_.predict_proba(texts)
        return pl.DataFrame({c: p[:, j] for j, c in enumerate(self.classes_)})

    def explain(self, top: int = 10) -> dict:
        """Most indicative words / character n-grams per class (linear models over TF-IDF only)."""
        if self.mode_ != "multiclass" or not (isinstance(self.features, str) and self.features == "tfidf"):
            return {}
        feat, clf = self.model_.steps[0][1], self.model_.steps[-1][1]
        names = np.asarray(feat.get_feature_names_out())
        coef = clf.coef_ if clf.coef_.shape[0] > 1 else np.vstack([-clf.coef_[0], clf.coef_[0]])
        return {str(c): [str(n).split("__", 1)[-1] for n in names[np.argsort(-coef[j])[:top]]]
                for j, c in enumerate(self.classes_)}

    def evaluate(self, texts, labels) -> dict:
        from .metrics import classification_metrics
        labels = self._parse_labels(labels)
        pred = self.predict(texts)
        if self.mode_ == "multilabel":
            return classification_metrics([sorted(v) for v in labels], pred)
        out = classification_metrics(labels, pred)
        if self.mode_ == "hierarchical":
            sep = self.hierarchy_sep
            out["top_level_accuracy"] = round(float(np.mean([a.split(sep)[0] == b.split(sep)[0]
                                                             for a, b in zip(labels, pred)])), 4)
        return out

    def summary(self) -> str:
        lines = [f"TextClassifier ({self.mode_}, {len(self.classes_)} classes)"]
        for k, v in self.metrics_.items():
            lines.append(f"  held-out {k}: {v}")
        return "\n".join(lines)

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)
        return path

    @staticmethod
    def load(path) -> "TextClassifier":
        with open(path, "rb") as fh:
            return pickle.load(fh)   # noqa: S301 - only load models you created


try:
    from sklearn.base import BaseEstimator as _Base
    from sklearn.base import TransformerMixin as _Mixin
except ImportError:          # pragma: no cover - scikit-learn is a core dependency
    _Base = _Mixin = object   # type: ignore[assignment,misc]


class _EncoderTransformer(_Mixin, _Base):   # type: ignore[misc,valid-type]
    """scikit-learn transformer wrapper around a TextEncoder."""

    def __init__(self, encoder=None):
        self.encoder = encoder

    def fit(self, texts, y=None):
        if self.encoder.is_local and not self.encoder.fitted_:
            self.encoder.fit(texts)
        return self

    def transform(self, texts):
        return self.encoder.encode(list(texts))

    def fit_transform(self, texts, y=None, **fit_params):
        return self.fit(texts).transform(texts)
