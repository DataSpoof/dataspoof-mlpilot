"""Text drift monitoring: is production text still like the training text?

``TextDriftMonitor(reference_texts).check(current_texts)`` compares

* vocabulary distribution (Jensen-Shannon distance) and the newly emerging terms,
* out-of-vocabulary rate (share of current tokens never seen in the reference),
* language and script distribution,
* text length (PSI over token counts),
* embedding distribution (centroid distance + domain-classifier AUC over multilingual TF-IDF/SVD,
  or your own ``TextEncoder``),
* optional: model confidence (pass ``reference_confidence`` / ``current_confidence``), topic mixture
  (a fitted ``TopicModel``) and toxicity rate.

Each check is flagged against a threshold, and ``report.drift`` is True when any is.
"""

from __future__ import annotations

import dataclasses
import math
from collections import Counter

import numpy as np

from .language import detect_language, detect_script
from .tokenize import count_tokens, tokenize


def js_divergence(p, q) -> float:
    """Jensen-Shannon divergence (base 2, 0..1) between two distributions (arrays or count dicts)."""
    if isinstance(p, dict) or isinstance(q, dict):
        keys = sorted(set(p) | set(q))
        p = np.array([p.get(k, 0) for k in keys], dtype=float)
        q = np.array([q.get(k, 0) for k in keys], dtype=float)
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    if p.sum() == 0 or q.sum() == 0:
        return 0.0
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))
    return max(0.0, min(1.0, (kl(p, m) + kl(q, m)) / 2))


def psi(reference, current, bins: int = 10) -> float:
    """Population stability index of a numeric distribution (> 0.2 usually means a real shift)."""
    ref, cur = np.asarray(reference, dtype=float), np.asarray(current, dtype=float)
    if not len(ref) or not len(cur):
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    a = np.histogram(ref, edges)[0] / len(ref)
    b = np.histogram(cur, edges)[0] / len(cur)
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))


@dataclasses.dataclass
class TextDriftCheck:
    name: str
    value: float
    threshold: float
    drift: bool
    detail: str = ""


@dataclasses.dataclass
class TextDriftReport:
    checks: list
    new_terms: list
    language_shift: dict

    @property
    def drift(self) -> bool:
        return any(c.drift for c in self.checks)

    def summary(self) -> str:
        lines = [f"Text drift: {'DETECTED' if self.drift else 'none'}"]
        for c in self.checks:
            mark = "!!" if c.drift else "ok"
            lines.append(f"  [{mark}] {c.name}: {c.value:.4f} (threshold {c.threshold}) {c.detail}".rstrip())
        if self.new_terms:
            lines.append("  emerging terms: " + ", ".join(t for t, _ in self.new_terms[:15]))
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def to_dict(self) -> dict:
        return {"drift": self.drift, "checks": [dataclasses.asdict(c) for c in self.checks],
                "new_terms": self.new_terms, "language_shift": self.language_shift}


class TextDriftMonitor:
    def __init__(self, reference, *, encoder=None, topic_model=None, reference_confidence=None, sample: int = 5000,
                 thresholds: dict | None = None, seed: int = 0):
        rng = np.random.default_rng(seed)
        ref = ["" if t is None else str(t) for t in reference]
        if len(ref) > sample:
            ref = [ref[i] for i in rng.choice(len(ref), sample, replace=False)]
        self.reference = ref
        self.seed, self.sample = seed, sample
        self.thresholds = {"vocabulary_js": 0.3, "oov_rate": 0.15, "language_js": 0.05, "script_js": 0.05,
                           "length_psi": 0.2, "embedding_auc": 0.75, "confidence_drop": 0.05, "topic_js": 0.1,
                           "toxicity_increase": 0.02, **(thresholds or {})}
        self.vocab = Counter(t for x in ref for t in tokenize(x) if not t.isdigit())
        self.languages = Counter(detect_language(x) for x in ref)
        self.scripts = Counter(detect_script(x) or "none" for x in ref)
        self.lengths = [count_tokens(x) for x in ref]
        self.encoder = encoder
        if self.encoder is None:
            from .embeddings import TextEncoder
            self.encoder = TextEncoder("lsa", dim=64, seed=seed)
        if self.encoder.is_local and not self.encoder.fitted_:
            self.encoder.fit(ref)
        self.ref_vectors = self.encoder.encode(ref)
        self.topic_model = topic_model
        self.reference_confidence = None if reference_confidence is None else np.asarray(reference_confidence, dtype=float)
        from .quality import toxicity_score
        self.ref_toxic = float(np.mean([toxicity_score(x) >= 0.3 for x in ref])) if ref else 0.0

    def check(self, current, *, current_confidence=None) -> TextDriftReport:
        from .embeddings import embedding_drift
        from .quality import toxicity_score
        cur = ["" if t is None else str(t) for t in current]
        if len(cur) > self.sample:
            rng = np.random.default_rng(self.seed + 1)
            cur = [cur[i] for i in rng.choice(len(cur), self.sample, replace=False)]
        th = self.thresholds
        checks = []
        vocab = Counter(t for x in cur for t in tokenize(x) if not t.isdigit())
        # the distance over words seen at least twice: rare words make small samples look different
        common = {t for t in set(self.vocab) | set(vocab) if self.vocab.get(t, 0) + vocab.get(t, 0) >= 2}
        vjs = math.sqrt(js_divergence({t: self.vocab.get(t, 0) for t in common}, {t: vocab.get(t, 0) for t in common}))
        checks.append(TextDriftCheck("vocabulary_js", vjs, th["vocabulary_js"], vjs > th["vocabulary_js"]))
        total = sum(vocab.values()) or 1
        oov = sum(n for t, n in vocab.items() if t not in self.vocab) / total
        checks.append(TextDriftCheck("oov_rate", oov, th["oov_rate"], oov > th["oov_rate"],
                                     "share of tokens never seen in the reference"))
        ref_total = sum(self.vocab.values()) or 1
        emerging = []
        for t, n in vocab.most_common(2000):
            ref_rate = (self.vocab.get(t, 0) + 0.5) / ref_total
            lift = (n / total) / ref_rate
            if n >= 3 and lift >= 5:
                emerging.append((t, round(float(lift), 2)))
        emerging.sort(key=lambda x: -x[1])
        langs = Counter(detect_language(x) for x in cur)
        ljs = js_divergence(dict(self.languages), dict(langs))
        ref_n, cur_n = max(1, sum(self.languages.values())), max(1, sum(langs.values()))
        shift = {k: round(langs.get(k, 0) / cur_n - self.languages.get(k, 0) / ref_n, 4)
                 for k in set(langs) | set(self.languages)}
        shift = {k: v for k, v in sorted(shift.items(), key=lambda kv: -abs(kv[1])) if abs(v) >= 0.01}
        top = ", ".join(f"{k} {v:+.0%}" for k, v in list(shift.items())[:3])
        checks.append(TextDriftCheck("language_js", ljs, th["language_js"], ljs > th["language_js"], top))
        scripts = Counter(detect_script(x) or "none" for x in cur)
        sjs = js_divergence(dict(self.scripts), dict(scripts))
        checks.append(TextDriftCheck("script_js", sjs, th["script_js"], sjs > th["script_js"]))
        lpsi = psi(self.lengths, [count_tokens(x) for x in cur])
        med_ref, med_cur = float(np.median(self.lengths or [0])), float(np.median([count_tokens(x) for x in cur] or [0]))
        checks.append(TextDriftCheck("length_psi", lpsi, th["length_psi"], lpsi > th["length_psi"],
                                     f"median {med_ref:.0f} -> {med_cur:.0f} words"))
        emb = embedding_drift(self.ref_vectors, self.encoder.encode(cur), seed=self.seed)
        auc = emb["domain_auc"] if emb["domain_auc"] is not None else 0.5
        checks.append(TextDriftCheck("embedding_auc", auc, th["embedding_auc"], auc > th["embedding_auc"],
                                     f"centroid distance {emb['centroid_distance']}"))
        if self.reference_confidence is not None and current_confidence is not None:
            drop = float(np.mean(self.reference_confidence) - np.mean(np.asarray(current_confidence, dtype=float)))
            checks.append(TextDriftCheck("confidence_drop", drop, th["confidence_drop"], drop > th["confidence_drop"],
                                         "mean prediction confidence fell"))
        if self.topic_model is not None:
            from .nlp import topic_drift
            tjs = topic_drift(self.topic_model, self.reference, cur)["js_distance"]
            checks.append(TextDriftCheck("topic_js", tjs, th["topic_js"], tjs > th["topic_js"]))
        tox = float(np.mean([toxicity_score(x) >= 0.3 for x in cur])) if cur else 0.0
        checks.append(TextDriftCheck("toxicity_increase", tox - self.ref_toxic, th["toxicity_increase"],
                                     tox - self.ref_toxic > th["toxicity_increase"], f"{self.ref_toxic:.1%} -> {tox:.1%}"))
        return TextDriftReport(checks, emerging[:50], shift)


def text_drift(reference, current, **options) -> TextDriftReport:
    """One-shot ``TextDriftMonitor(reference).check(current)``."""
    conf = options.pop("current_confidence", None)
    return TextDriftMonitor(reference, **options).check(current, current_confidence=conf)
