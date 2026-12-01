"""Production monitoring for audio: data, noise, device, speaker, language, embedding and performance drift.

``AudioDriftMonitor(reference_clips).check(live_clips)`` compares (PSI + KS test so small samples
don't raise false alarms):

* duration, loudness, peak / clipping, silence and speech ratio;
* noise: noise floor, estimated SNR, mains hum share;
* recording device: sample rate mix, effective bandwidth (telephone 3.4 kHz vs wideband), DC offset;
* embeddings (domain-classifier AUC) and the mix of acoustic clusters;
* speakers: share of live clips whose voice matches no reference speaker cluster;
* language (``language_fn=`` e.g. ``lambda c: identify_language(c)["language"]``).

``PerformanceMonitor`` tracks accuracy / WER over time windows when ground truth arrives and
recommends retraining when it degrades beyond a tolerance.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from typing import Any

import numpy as np
import polars as pl

from ._io import audio_list, db, frames, load, rms


def clip_measures(c) -> dict:
    """Signal statistics used for drift and dataset profiling."""
    from .dsp import detect_hum
    from .speech import effective_bandwidth, estimate_snr, speech_ratio
    hop = max(1, int(0.02 * c.sr))
    e = db(np.sqrt((frames(c.x, hop, hop) ** 2).mean(axis=1)) + 1e-12) if len(c.x) else np.array([-120.0])
    return {"duration": c.duration, "loudness_db": float(db(rms(c.x) + 1e-12)), "peak": float(np.abs(c.x).max() or 0),
            "clipped_ratio": float(np.mean(np.abs(c.x) >= 0.99)) if len(c.x) else 0.0,
            "silence_ratio": float(np.mean(e < -50)), "noise_floor_db": float(np.percentile(e, 10)),
            "snr_db": estimate_snr(c) if c.duration >= 0.5 else None, "speech_ratio": speech_ratio(c) if c.duration >= 0.5 else 0.0,
            "bandwidth_hz": effective_bandwidth(c), "hum": bool(detect_hum(c)), "dc_offset": float(c.x.mean()) if len(c.x) else 0.0}


@dataclasses.dataclass
class AudioDriftCheck:
    name: str
    value: float
    threshold: float
    drift: bool
    detail: str = ""


@dataclasses.dataclass
class AudioDriftReport:
    checks: list

    @property
    def drift(self) -> bool:
        return any(c.drift for c in self.checks)

    def summary(self) -> str:
        lines = [f"Audio drift: {'DETECTED' if self.drift else 'none'}"]
        for c in self.checks:
            lines.append(f"  [{'!!' if c.drift else 'ok'}] {c.name}: {c.value:.4f} (threshold {c.threshold}) {c.detail}".rstrip())
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def to_dict(self) -> dict:
        return {"drift": self.drift, "checks": [dataclasses.asdict(c) for c in self.checks]}


_NUMERIC = ("duration", "loudness_db", "silence_ratio", "noise_floor_db", "snr_db", "speech_ratio", "bandwidth_hz")


class AudioDriftMonitor:
    def __init__(self, reference, *, encoder=None, language_fn=None, sample: int = 500, sr: int = 16000,
                 thresholds: dict | None = None, seed: int = 0):
        from .encoders import AudioEncoder
        from .speech import _standardize, speaker_embedding
        rng = np.random.default_rng(seed)
        items = audio_list(reference)
        if len(items) > sample:
            items = [items[i] for i in rng.choice(len(items), sample, replace=False)]
        self.sr, self.sample, self.seed, self.language_fn = sr, sample, seed, language_fn
        self.thresholds = {"psi": 0.25, "ks_pvalue": 0.001, "embedding_auc": 0.75, "cluster_js": 0.1, "new_speakers": 0.3,
                           "language_js": 0.05, "sample_rate_shift": 0.2, "hum_shift": 0.15, **(thresholds or {})}
        raw = [load(it, sr=None) for it in items]
        clips = [load(c, sr=sr) for c in raw]
        self.ref_rates = Counter(c.sr for c in raw)
        self.ref = [clip_measures(c) for c in clips]
        self.encoder = AudioEncoder(encoder) if isinstance(encoder, str) else (encoder or AudioEncoder("handcrafted"))
        self.ref_vectors = self.encoder.encode(clips)
        from sklearn.cluster import KMeans
        k = max(2, min(8, len(clips) // 10))
        self.km: Any = KMeans(k, n_init=4, random_state=seed).fit(self.ref_vectors) if len(clips) >= 2 * k else None
        self.ref_mix: Any = np.bincount(self.km.labels_, minlength=k) / len(clips) if self.km is not None else None
        spk = np.stack([speaker_embedding(c) for c in clips]) if clips else np.zeros((0, 1))
        self._spk_mu, self._spk_sd = spk.mean(axis=0), spk.std(axis=0) + 1e-9
        self.ref_speakers = _standardize(spk) if len(spk) > 1 else spk
        d = 1 - self.ref_speakers @ self.ref_speakers.T
        np.fill_diagonal(d, np.inf)
        self.speaker_radius = float(np.quantile(d.min(axis=1), 0.95)) if len(spk) > 2 else 0.5
        self.ref_lang = Counter(language_fn(c) for c in clips) if language_fn else None

    def check(self, current) -> AudioDriftReport:
        from scipy.stats import ks_2samp

        from ..text.embeddings import embedding_drift
        from ..text.monitor import js_divergence, psi
        from .speech import speaker_embedding
        rng = np.random.default_rng(self.seed + 1)
        items = audio_list(current)
        if len(items) > self.sample:
            items = [items[i] for i in rng.choice(len(items), self.sample, replace=False)]
        raw = [load(it, sr=None) for it in items]
        clips = [load(c, sr=self.sr) for c in raw]
        cur = [clip_measures(c) for c in clips]
        th, checks = self.thresholds, []
        for k in _NUMERIC:
            a = np.array([m[k] for m in self.ref if m[k] is not None], dtype=float)
            b = np.array([m[k] for m in cur if m[k] is not None], dtype=float)
            if len(a) < 2 or len(b) < 2:
                continue
            v = psi(a, b, bins=int(max(3, min(10, min(len(a), len(b)) // 10))))
            p = float(ks_2samp(a, b).pvalue)
            checks.append(AudioDriftCheck(f"{k}_psi", v, th["psi"], v > th["psi"] and p < th["ks_pvalue"],
                                          f"median {np.median(a):.3g} -> {np.median(b):.3g}, KS p={p:.3g}"))
        rates = Counter(c.sr for c in raw)
        n_ref, n_cur = sum(self.ref_rates.values()), max(1, sum(rates.values()))
        shift = max(abs(rates.get(r, 0) / n_cur - self.ref_rates.get(r, 0) / n_ref) for r in set(rates) | set(self.ref_rates))
        checks.append(AudioDriftCheck("sample_rate_shift", shift, th["sample_rate_shift"], shift > th["sample_rate_shift"],
                                      f"{dict(self.ref_rates)} -> {dict(rates)} (recording devices)"))
        hum_ref = np.mean([m["hum"] for m in self.ref])
        hum_cur = np.mean([m["hum"] for m in cur]) if cur else 0.0
        checks.append(AudioDriftCheck("hum_shift", float(hum_cur - hum_ref), th["hum_shift"], hum_cur - hum_ref > th["hum_shift"],
                                      f"mains hum {hum_ref:.0%} -> {hum_cur:.0%}"))
        vec = self.encoder.encode(clips)
        emb = embedding_drift(self.ref_vectors, vec, seed=self.seed)
        auc = emb["domain_auc"] if emb["domain_auc"] is not None else 0.5
        checks.append(AudioDriftCheck("embedding_auc", auc, th["embedding_auc"], auc > th["embedding_auc"],
                                      f"centroid distance {emb['centroid_distance']}"))
        if self.km is not None and self.ref_mix is not None:
            mix = np.bincount(self.km.predict(vec), minlength=len(self.ref_mix)) / max(1, len(clips))
            js = js_divergence(self.ref_mix, mix)
            checks.append(AudioDriftCheck("cluster_js", js, th["cluster_js"], js > th["cluster_js"], "mix of acoustic clusters"))
        if len(self.ref_speakers) > 2 and clips:
            spk = np.stack([speaker_embedding(c) for c in clips])
            z = (spk - self._spk_mu) / self._spk_sd
            z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
            nearest = (1 - z @ self.ref_speakers.T).min(axis=1)
            new = float(np.mean(nearest > self.speaker_radius * 1.2))
            checks.append(AudioDriftCheck("new_speakers", new, th["new_speakers"], new > th["new_speakers"],
                                          "share of live voices unlike any reference voice"))
        if self.language_fn is not None and self.ref_lang is not None:
            lang = Counter(self.language_fn(c) for c in clips)
            js = js_divergence(dict(self.ref_lang), dict(lang))
            checks.append(AudioDriftCheck("language_js", js, th["language_js"], js > th["language_js"],
                                          f"{dict(self.ref_lang.most_common(3))} -> {dict(lang.most_common(3))}"))
        return AudioDriftReport(checks)


def audio_drift(reference, current, **options) -> AudioDriftReport:
    return AudioDriftMonitor(reference, **options).check(current)


class PerformanceMonitor:
    """Track live model quality as ground truth arrives and recommend retraining.

    >>> pm = PerformanceMonitor(metric="wer", baseline=0.12, tolerance=0.05)
    >>> pm.log(references, hypotheses, period="2026-11")       # transcripts (WER / CER) or labels (accuracy)
    >>> pm.report(); pm.should_retrain()
    """

    def __init__(self, *, metric: str = "accuracy", baseline: float | None = None, tolerance: float = 0.05, min_samples: int = 50):
        if metric not in ("accuracy", "wer", "cer", "f1"):
            raise ValueError("metric must be accuracy, wer, cer or f1")
        self.metric, self.baseline, self.tolerance, self.min_samples = metric, baseline, tolerance, min_samples
        self.rows: list = []

    @property
    def higher_is_better(self) -> bool:
        return self.metric in ("accuracy", "f1")

    def log(self, truth, predicted, *, period: str) -> float:
        from .metrics import cer, wer
        truth, predicted = list(truth), list(predicted)
        if self.metric == "wer":
            v = wer(truth, predicted)
        elif self.metric == "cer":
            v = cer(truth, predicted)
        elif self.metric == "f1":
            from sklearn.metrics import f1_score
            v = float(f1_score([str(t) for t in truth], [str(p) for p in predicted], average="macro", zero_division=0))
        else:
            v = float(np.mean([str(t) == str(p) for t, p in zip(truth, predicted)]))
        if self.baseline is None:
            self.baseline = v
        self.rows.append({"period": period, "n": len(truth), self.metric: round(v, 4)})
        return v

    def report(self) -> pl.DataFrame:
        df = pl.DataFrame(self.rows, schema={"period": pl.String, "n": pl.Int64, self.metric: pl.Float64})
        return df.with_columns((pl.col(self.metric) - (self.baseline or 0)).round(4).alias("vs_baseline"))

    def should_retrain(self) -> dict:
        recent = [r for r in self.rows[-3:] if r["n"] >= self.min_samples] or self.rows[-1:]
        if not recent or self.baseline is None:
            return {"retrain": False, "reason": "not enough labelled production data yet"}
        cur = float(np.mean([r[self.metric] for r in recent]))
        worse = (self.baseline - cur) if self.higher_is_better else (cur - self.baseline)
        retrain = worse > self.tolerance
        return {"retrain": retrain, "current": round(cur, 4), "baseline": round(self.baseline, 4),
                "degradation": round(worse, 4),
                "reason": (f"{self.metric} degraded by {worse:.3f} (tolerance {self.tolerance})" if retrain
                           else f"{self.metric} within tolerance")}
