"""Image drift: are production images still like the training images?

``ImageDriftMonitor(reference_images).check(current_images)`` compares

* brightness, contrast, sharpness, colourfulness and resolution (PSI per measure);
* capture conditions (share of fog / rain / low light / glare / blur / noise images);
* background (border colour and uniformity) and quality issues (dark, blurry, tiny);
* embedding distribution (domain-classifier AUC and centroid shift) with any ``ImageEncoder``;
* semantic content: the mix of visual clusters learned on the reference images (and, with a
  ``ZeroShotClassifier`` and ``concepts=``, the mix of named concepts).
"""

from __future__ import annotations

from typing import Any

import dataclasses

import numpy as np

from ._io import image_list, readable, to_array


def _measures(items) -> dict:
    from ..media.image import sharpness
    out: dict = {k: [] for k in ("brightness", "contrast", "sharpness", "colourfulness", "megapixels", "border_uniformity")}
    for it in items:
        from ._io import to_pil
        pil = to_pil(it)
        out["megapixels"].append(pil.width * pil.height / 1e6)
        a = to_array(pil, (128, 128))
        g = a @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        out["brightness"].append(float(g.mean()))
        out["contrast"].append(float(g.std()))
        out["sharpness"].append(sharpness(g * 255))
        rg, yb = a[..., 0] - a[..., 1], 0.5 * (a[..., 0] + a[..., 1]) - a[..., 2]
        out["colourfulness"].append(float(np.sqrt(rg.std() ** 2 + yb.std() ** 2)))
        border = np.concatenate([a[:6].reshape(-1, 3), a[-6:].reshape(-1, 3)])
        out["border_uniformity"].append(float(1 - border.std(axis=0).mean()))
    return {k: np.asarray(v) for k, v in out.items()}


def _conditions(items) -> dict:
    from ..media.conditions import detect_conditions
    from ._io import to_pil
    counts: dict = {}
    for it in items:
        for c in detect_conditions(to_pil(it)).tags or ["clear"]:
            counts[c] = counts.get(c, 0) + 1
    n = max(1, len(items))
    return {k: v / n for k, v in counts.items()}


@dataclasses.dataclass
class ImageDriftCheck:
    name: str
    value: float
    threshold: float
    drift: bool
    detail: str = ""


@dataclasses.dataclass
class ImageDriftReport:
    checks: list

    @property
    def drift(self) -> bool:
        return any(c.drift for c in self.checks)

    def summary(self) -> str:
        lines = [f"Image drift: {'DETECTED' if self.drift else 'none'}"]
        for c in self.checks:
            lines.append(f"  [{'!!' if c.drift else 'ok'}] {c.name}: {c.value:.4f} (threshold {c.threshold}) {c.detail}".rstrip())
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def to_dict(self) -> dict:
        return {"drift": self.drift, "checks": [dataclasses.asdict(c) for c in self.checks]}


class ImageDriftMonitor:
    def __init__(self, reference, *, encoder=None, zero_shot=None, concepts=None, sample: int = 1000,
                 thresholds: dict | None = None, conditions: bool = True, seed: int = 0):
        from .encoders import ImageEncoder
        rng = np.random.default_rng(seed)
        items = readable(image_list(reference))
        if len(items) > sample:
            items = [items[i] for i in rng.choice(len(items), sample, replace=False)]
        self.sample, self.seed, self.use_conditions = sample, seed, conditions
        self.thresholds = {"psi": 0.25, "ks_pvalue": 0.001, "condition_shift": 0.15, "embedding_auc": 0.75, "cluster_js": 0.1,
                           "concept_js": 0.1, **(thresholds or {})}
        self.ref_measures = _measures(items)
        self.ref_conditions = _conditions(items) if conditions else {}
        self.encoder = ImageEncoder(encoder) if isinstance(encoder, str) else (encoder or ImageEncoder("auto"))
        self.ref_vectors = self.encoder.encode(items)
        from sklearn.cluster import KMeans
        k = max(2, min(8, len(items) // 10))
        self.km = KMeans(n_clusters=k, n_init=4, random_state=seed).fit(self.ref_vectors) if len(items) >= 2 * k else None
        self.ref_clusters: Any = np.bincount(self.km.labels_, minlength=k) / len(items) if self.km is not None else None
        self.zero_shot, self.concepts = zero_shot, list(concepts or [])
        self.ref_concepts = self._concept_mix(items) if zero_shot is not None and self.concepts else None

    def _concept_mix(self, items):
        df = self.zero_shot.classify(items, self.concepts)
        counts = df["label"].value_counts()
        mix = {r[0]: r[1] / len(items) for r in counts.iter_rows()}
        return np.array([mix.get(c, 0.0) for c in self.concepts])

    def check(self, current) -> ImageDriftReport:
        from ..text.monitor import js_divergence, psi
        from ..text.embeddings import embedding_drift
        rng = np.random.default_rng(self.seed + 1)
        items = readable(image_list(current))
        if len(items) > self.sample:
            items = [items[i] for i in rng.choice(len(items), self.sample, replace=False)]
        th, checks = self.thresholds, []
        cur = _measures(items)
        from scipy.stats import ks_2samp
        for k, ref in self.ref_measures.items():
            v = psi(ref, cur[k], bins=int(max(3, min(10, min(len(ref), len(cur[k])) // 10))))
            # PSI alone over-reacts on small samples: a shift must also be statistically significant
            p = float(ks_2samp(ref, cur[k]).pvalue) if len(ref) > 1 and len(cur[k]) > 1 else 1.0
            checks.append(ImageDriftCheck(f"{k}_psi", v, th["psi"], v > th["psi"] and p < th["ks_pvalue"],
                                          f"median {np.median(ref):.3g} -> {np.median(cur[k]):.3g}, KS p={p:.3g}"))
        if self.use_conditions:
            cc = _conditions(items)
            keys = set(cc) | set(self.ref_conditions)
            shifts = {k: cc.get(k, 0) - self.ref_conditions.get(k, 0) for k in keys}
            worst = max(shifts, key=lambda k: abs(shifts[k])) if shifts else "clear"
            val = abs(shifts.get(worst, 0.0))
            checks.append(ImageDriftCheck("condition_shift", val, th["condition_shift"], val > th["condition_shift"],
                                          f"{worst} {self.ref_conditions.get(worst, 0):.0%} -> {cc.get(worst, 0):.0%}"))
        vec = self.encoder.encode(items)
        emb = embedding_drift(self.ref_vectors, vec, seed=self.seed)
        auc = emb["domain_auc"] if emb["domain_auc"] is not None else 0.5
        checks.append(ImageDriftCheck("embedding_auc", auc, th["embedding_auc"], auc > th["embedding_auc"],
                                      f"centroid distance {emb['centroid_distance']}"))
        if self.km is not None:
            cur_mix = np.bincount(self.km.predict(vec), minlength=len(self.ref_clusters)) / max(1, len(items))
            js = js_divergence(self.ref_clusters, cur_mix)
            checks.append(ImageDriftCheck("cluster_js", js, th["cluster_js"], js > th["cluster_js"],
                                          "mix of visual content clusters"))
        if self.ref_concepts is not None:
            js = js_divergence(self.ref_concepts, self._concept_mix(items))
            checks.append(ImageDriftCheck("concept_js", js, th["concept_js"], js > th["concept_js"], "named concepts"))
        return ImageDriftReport(checks)


def image_drift(reference, current, **options) -> ImageDriftReport:
    return ImageDriftMonitor(reference, **options).check(current)
