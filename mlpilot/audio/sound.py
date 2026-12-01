"""Sound intelligence: classification, event detection, anomalies, impulsive events, counting, localization.

CPU, no downloads:

* ``detect_events`` - onset / energy-based segmentation into events ``[(start, end, peak_db)]``;
  ``SoundEventDetector`` labels them with any clip classifier (sliding windows, median smoothing,
  hysteresis) -> timestamped events.
* ``AnomalyDetector`` - learns "normal" from recordings of a healthy machine / place (log-mel patch
  statistics or any embedding) and scores new audio per clip and over time: Gaussian (Mahalanobis),
  k-NN or isolation forest, threshold from the normal data; for predictive maintenance.
* ``detect_impulses`` - gunshot / explosion / slam / glass-break candidates: sudden broadband energy
  jumps with fast decay (flag for review - never an automated alert on its own).
* ``count_events`` - how many times a sound occurs (onsets, or matches of an example sound).
* ``localize`` - direction of arrival from a microphone array (GCC-PHAT time differences).

With models: ``classify_sounds`` (AudioSet's 527 classes with AST / PANNs-style transformers models, or
CLAP zero-shot with your own labels), ``classify_scene``.
"""

from __future__ import annotations

import dataclasses
import functools

import numpy as np
import polars as pl

from ._io import Clip, db, frames, load, melspectrogram

AUDIOSET_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
DANGER_LABELS = ("Gunshot, gunfire", "Machine gun", "Explosion", "Glass", "Shatter", "Screaming", "Siren", "Fire alarm",
                 "Smoke detector, smoke alarm", "Boom", "Fusillade", "Artillery fire")


def _clip(x, sr: int | None = 16000) -> Clip:
    return load(x, sr=sr) if not (isinstance(x, Clip) and (sr is None or x.sr == sr)) else x


# ── events from the signal ───────────────────────────────────────────────────

def onset_envelope(audio, *, hop: float = 0.01, n_mels: int = 64) -> tuple:
    """Spectral flux onset strength (positive log-mel differences) and its frame rate."""
    c = _clip(audio)
    h = int(hop * c.sr)
    p = melspectrogram(c.x, c.sr, n_fft=1024, hop=h, n_mels=n_mels, log=False)
    m = np.log1p(1000 * p / max(float(p.max()), 1e-12))     # compressed magnitude: noise-floor wiggles don't count
    flux = np.maximum(np.diff(m, axis=1), 0).mean(axis=0)
    return np.concatenate([[0.0], flux]), 1 / hop


def detect_onsets(audio, *, delta: float = 0.07, wait: float = 0.05) -> np.ndarray:
    """Onset times (seconds): peaks of the normalized onset envelope."""
    env, fps = onset_envelope(audio)
    if not len(env) or env.max() <= 0:
        return np.zeros(0)
    e = env / env.max()
    k = 5
    local_mean = np.convolve(e, np.ones(2 * k + 1) / (2 * k + 1), mode="same")
    peaks, last = [], -np.inf
    for i in range(1, len(e) - 1):
        if e[i] >= e[i - 1] and e[i] >= e[i + 1] and e[i] > local_mean[i] + delta and (i - last) / fps >= wait:
            peaks.append(i)
            last = i
    return np.asarray(peaks) / fps


def detect_events(audio, *, threshold_db: float | None = None, min_duration: float = 0.05, min_gap: float = 0.1) -> list:
    """Sound events by energy: ``[{"start", "end", "peak_db"}]``; the threshold adapts to the noise floor."""
    c = _clip(audio)
    hop = int(0.01 * c.sr)
    energy = db(np.sqrt((frames(c.x, hop * 2, hop) ** 2).mean(axis=1)) + 1e-12)
    floor, peak = np.percentile(energy, 20), np.percentile(energy, 99)
    thr = threshold_db if threshold_db is not None else floor + max(6.0, 0.3 * (peak - floor))
    on = energy > thr
    events, start = [], None
    for i, v in enumerate(on):
        if v and start is None:
            start = i
        elif not v and start is not None:
            events.append([start, i])
            start = None
    if start is not None:
        events.append([start, len(on)])
    merged: list = []
    for s, e in events:
        if merged and (s - merged[-1][1]) * 0.01 < min_gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [{"start": round(s * 0.01, 3), "end": round(e * 0.01, 3), "peak_db": round(float(energy[s:e].max()), 2)}
            for s, e in merged if (e - s) * 0.01 >= min_duration]


def detect_impulses(audio, *, rise_db: float = 18.0, max_duration: float = 0.6, min_bandwidth: float = 0.8) -> list:
    """Impulsive-sound candidates (gunshots, explosions, slams, glass): a jump of ``rise_db`` within
    ~20 ms that is broadband (energy across ``min_bandwidth`` of the mel bands) and decays within
    ``max_duration``. Returns ``[{"time", "rise_db", "duration", "bandwidth"}]`` for human review."""
    c = _clip(audio)
    hop = 0.005
    h = int(hop * c.sr)
    m = melspectrogram(c.x, c.sr, n_fft=512, hop=h, n_mels=40)
    level = m.max(axis=0)
    out = []
    i = 20                                    # 100 ms of context before an event is needed to judge a jump
    while i < m.shape[1] - 2:
        before = np.median(level[max(0, i - 40):i - 2])
        if level[i] - before >= rise_db and level[i] - level[i - 4] >= rise_db * 0.7:
            band = float((m[:, i] - np.median(m[:, max(0, i - 40):i - 2], axis=1) > 10).mean())
            j = i
            while j < m.shape[1] - 1 and level[j] > before + 6:
                j += 1
            dur = (j - i) * hop
            if band >= min_bandwidth and dur <= max_duration:
                out.append({"time": round(i * hop, 3), "rise_db": round(float(level[i] - before), 2),
                            "duration": round(dur, 3), "bandwidth": round(band, 3)})
            i = j + 1
            continue
        i += 1
    return out


def count_events(audio, *, example=None, threshold: float = 0.3) -> int:
    """Occurrences of a sound: onsets, or matches of an ``example`` clip (DTW on MFCCs)."""
    if example is None:
        return int(len(detect_onsets(audio)))
    from .speech import spot_keywords
    return len(spot_keywords(audio, {"x": example}, threshold=threshold))


# ── localization ─────────────────────────────────────────────────────────────

def gcc_phat(a: np.ndarray, b: np.ndarray, sr: int, *, max_tau: float | None = None, interp: int = 16) -> float:
    """Time delay (seconds) of ``b`` relative to ``a`` by generalized cross-correlation with phase transform."""
    n = len(a) + len(b)
    A, B = np.fft.rfft(a, n), np.fft.rfft(b, n)
    R = B * np.conj(A)
    cc = np.fft.irfft(R / np.maximum(np.abs(R), 1e-12), n * interp)
    max_shift = int(interp * n / 2)
    if max_tau is not None:
        max_shift = min(int(interp * sr * max_tau), max_shift)
    cc = np.concatenate((cc[-max_shift:], cc[:max_shift + 1]))
    return float((np.argmax(np.abs(cc)) - max_shift) / float(interp * sr))


def localize(channels, sr: int, *, mic_positions, speed_of_sound: float = 343.0) -> dict:
    """Direction of arrival from a microphone array.

    ``channels``: ``(n_mics, samples)``; ``mic_positions``: ``(n_mics, 2)`` metres in a plane. Far-field
    model: time differences of arrival (GCC-PHAT) against every mic pair, solved for the bearing by
    least squares. Returns ``{"azimuth_deg", "delays", "residual"}`` (0 deg = +x axis, counter-clockwise)."""
    ch = np.asarray(channels, dtype=np.float64)
    pos = np.asarray(mic_positions, dtype=np.float64)
    pairs, delays = [], []
    for i in range(len(ch)):
        for j in range(i + 1, len(ch)):
            dist = np.linalg.norm(pos[j] - pos[i])
            tau = gcc_phat(ch[i], ch[j], sr, max_tau=float(dist / speed_of_sound * 1.1))
            pairs.append((i, j))
            delays.append(tau)
    angles = np.radians(np.arange(0, 360, 0.5))
    dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    pred = np.stack([-(dirs @ (pos[j] - pos[i])) / speed_of_sound for i, j in pairs], axis=1)   # (angles, pairs)
    err = ((pred - np.asarray(delays)[None]) ** 2).sum(axis=1)
    k = int(np.argmin(err))
    return {"azimuth_deg": round(float(np.degrees(angles[k])), 1), "delays": [round(d * 1e6, 1) for d in delays],
            "residual": float(err[k])}


# ── anomaly detection ────────────────────────────────────────────────────────

def _patch_features(c: Clip, *, n_mels: int = 64, context: int = 5, hop: float = 0.016) -> np.ndarray:
    """Per-frame features: ``context`` stacked log-mel frames (the standard DCASE anomaly-detection input)."""
    m = melspectrogram(c.x, c.sr, n_fft=1024, hop=int(hop * c.sr), n_mels=n_mels).T     # (frames, mels)
    if len(m) < context:
        m = np.pad(m, ((0, context - len(m)), (0, 0)), mode="edge")
    return np.stack([m[i:len(m) - context + 1 + i] for i in range(context)], axis=1).reshape(len(m) - context + 1, -1)


@dataclasses.dataclass
class AnomalyResult:
    clip: str
    score: float
    anomaly: bool
    timeline: np.ndarray       # per-frame scores
    hop: float

    def segments(self, threshold: float) -> list:
        """Time ranges where the frame score exceeds ``threshold``."""
        on = self.timeline > threshold
        out, start = [], None
        for i, v in enumerate(on):
            if v and start is None:
                start = i
            elif not v and start is not None:
                out.append((round(start * self.hop, 3), round(i * self.hop, 3)))
                start = None
        if start is not None:
            out.append((round(start * self.hop, 3), round(len(on) * self.hop, 3)))
        return out


class AnomalyDetector:
    """Unsupervised anomalous-sound detection: fit on normal recordings only.

    ``method``: ``gaussian`` (Mahalanobis distance of log-mel patches, a strong DCASE baseline),
    ``knn`` (distance to the nearest normal patches) or ``isolation_forest``. ``features="embedding"``
    uses clip embeddings from ``AudioEncoder`` instead. The threshold is the ``quantile`` of scores of
    held-out normal clips."""

    def __init__(self, *, method: str = "gaussian", features: str = "logmel", encoder=None, quantile: float = 0.99,
                 n_components: int = 32, sr: int = 16000, seed: int = 0):
        self.method, self.features, self.encoder, self.quantile = method, features, encoder, quantile
        self.n_components, self.sr, self.seed = n_components, sr, seed

    def _feats(self, item) -> np.ndarray:
        c = _clip(item, self.sr)
        if self.features == "embedding":
            from .encoders import AudioEncoder
            enc = self.encoder or AudioEncoder("handcrafted")
            self.encoder = enc
            return np.atleast_2d(enc.encode([c]))
        return _patch_features(c)

    def fit(self, normal_clips) -> "AnomalyDetector":
        from sklearn.decomposition import PCA
        from ._io import audio_list
        items = audio_list(normal_clips)
        rng = np.random.default_rng(self.seed)
        order = rng.permutation(len(items))
        n_hold = max(1, len(items) // 5) if len(items) >= 5 else 0
        hold, train = [items[i] for i in order[:n_hold]], [items[i] for i in order[n_hold:]]
        X = np.vstack([self._feats(it) for it in train])
        self.mu_ = X.mean(axis=0)
        self.sd_ = X.std(axis=0) + 1e-6
        Z = (X - self.mu_) / self.sd_
        k = min(self.n_components, Z.shape[1], max(1, Z.shape[0] - 1))
        self.pca_ = PCA(k, random_state=self.seed).fit(Z)
        P = self.pca_.transform(Z)
        if self.method == "gaussian":
            cov = np.cov(P, rowvar=False) + 1e-3 * np.eye(P.shape[1])
            self.inv_ = np.linalg.pinv(np.atleast_2d(cov))
            self.center_ = P.mean(axis=0)
        elif self.method == "knn":
            from sklearn.neighbors import NearestNeighbors
            sub = P[rng.choice(len(P), size=min(len(P), 20000), replace=False)]
            self.nn_ = NearestNeighbors(n_neighbors=min(5, len(sub))).fit(sub)
        elif self.method == "isolation_forest":
            from sklearn.ensemble import IsolationForest
            self.iso_ = IsolationForest(random_state=self.seed).fit(P)
        else:
            raise ValueError("method must be gaussian, knn or isolation_forest")
        ref = hold or train
        scores = np.array([self.score(it).score for it in list(hold) + list(train)])
        med = float(np.median(scores))
        mad = float(np.median(np.abs(scores - med))) * 1.4826
        # a few held-out clips can't pin a 99th percentile: also require a robust distance from typical normal sound
        self.threshold_ = max(float(np.quantile(scores, self.quantile)), med + 4 * mad)
        self.frame_threshold_ = float(np.quantile(np.concatenate([self.score(it).timeline for it in ref[:20]]), 0.995))
        return self

    def _frame_scores(self, F) -> np.ndarray:
        P = self.pca_.transform((F - self.mu_) / self.sd_)
        if self.method == "gaussian":
            d = P - self.center_
            return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", d, self.inv_, d), 0))
        if self.method == "knn":
            return self.nn_.kneighbors(P)[0].mean(axis=1)
        return -self.iso_.score_samples(P)

    def score(self, audio) -> AnomalyResult:
        c = _clip(audio, self.sr)
        f = self._frame_scores(self._feats(c))
        clip_score = float(np.mean(np.sort(f)[-max(1, len(f) // 10):]))     # mean of the top 10 % frames
        thr = getattr(self, "threshold_", np.inf)
        return AnomalyResult(c.name or "audio", round(clip_score, 4), clip_score > thr, f, 0.016)

    def score_many(self, clips) -> pl.DataFrame:
        from ._io import audio_list, name_of
        rows = []
        for i, it in enumerate(audio_list(clips)):
            r = self.score(it)
            rows.append({"clip": name_of(it, i), "score": r.score, "anomaly": r.anomaly,
                         "anomalous_seconds": round(sum(e - s for s, e in r.segments(self.frame_threshold_)), 3)})
        return pl.DataFrame(rows).sort("score", descending=True)


# ── model-backed classification ──────────────────────────────────────────────

@functools.lru_cache(maxsize=4)
def _classifier(model: str, revision: str | None = None):
    from .speech import _hf_pipeline
    return _hf_pipeline("audio-classification", model, revision)


def classify_sounds(audio, *, model: str = AUDIOSET_MODEL, labels=None, top: int = 5, revision: str | None = None) -> list:
    """What sounds a clip contains, strongest first: ``[{"label", "score"}]``.

    Default: Audio Spectrogram Transformer fine-tuned on AudioSet (527 classes: speech, music, dog,
    siren, engine, rain, gunshot ...). ``labels=[...]`` switches to CLAP zero-shot classification with
    your own words (``model`` then defaults to ``laion/clap-htsat-unfused``)."""
    c = _clip(audio)
    if labels is not None:
        from .encoders import ClapModel
        clap = ClapModel(model if model != AUDIOSET_MODEL else "laion/clap-htsat-unfused")
        scores = clap.zero_shot(c, labels)
        return sorted(({"label": k, "score": round(v, 4)} for k, v in scores.items()), key=lambda r: -r["score"])[:top]
    res = _classifier(model, revision)({"raw": c.x, "sampling_rate": c.sr}, top_k=top)
    return [{"label": r["label"], "score": round(float(r["score"]), 4)} for r in res]


def classify_scene(audio, *, labels=("street", "office", "factory", "park", "home", "shopping mall", "train station",
                                     "restaurant", "vehicle", "forest"), top: int = 3) -> list:
    """Acoustic scene (where was this recorded?) with CLAP zero-shot over ``labels``."""
    return classify_sounds(audio, labels=[f"the sound of a {s}" for s in labels], top=top)


def detect_dangerous(audio, *, model: str | None = None, threshold: float = 0.3) -> list:
    """Impulsive events (always, from the signal) plus, when a model is available, windows whose
    AudioSet labels include gunshots, explosions, glass breaking, screams, sirens or alarms.
    Results are leads for a human to review, not verdicts."""
    events = [{"time": e["time"], "kind": "impulse", "score": min(1.0, e["rise_db"] / 40)} for e in detect_impulses(audio)]
    if model is not None:
        c = _clip(audio)
        win = int(c.sr * 2)
        for s in range(0, max(1, len(c.x) - win // 2), win // 2):
            seg = Clip(c.x[s:s + win], c.sr)
            for r in classify_sounds(seg, model=model, top=10):
                if r["score"] >= threshold and any(d.lower() in r["label"].lower() for d in DANGER_LABELS):
                    events.append({"time": round(s / c.sr, 3), "kind": r["label"], "score": r["score"]})
    return sorted(events, key=lambda e: e["time"])


class SoundEventDetector:
    """Timestamped sound events from any clip classifier.

    ``classifier``: a callable ``(clip) -> {label: probability}``, an ``AudioClassifier`` /
    AutoAudio model with ``predict_proba``, or ``"audioset"`` (AST). Sliding windows -> per-frame
    probabilities -> median smoothing -> hysteresis thresholds -> events ``[{"label", "start", "end", "score"}]``."""

    def __init__(self, classifier="audioset", *, window: float = 1.0, hop: float = 0.25, on: float = 0.5,
                 off: float = 0.3, min_duration: float = 0.2, smooth: int = 3, labels=None):
        self.classifier, self.window, self.hop = classifier, window, hop
        self.on, self.off, self.min_duration, self.smooth, self.labels = on, off, min_duration, smooth, labels

    def _probs(self, clip: Clip) -> dict:
        if self.classifier == "audioset":
            return {r["label"]: r["score"] for r in classify_sounds(clip, top=10)}
        if callable(self.classifier) and not hasattr(self.classifier, "predict_proba"):
            return dict(self.classifier(clip))
        p = self.classifier.predict_proba([clip])
        if isinstance(p, pl.DataFrame):
            return {k: float(v[0]) for k, v in p.to_dict(as_series=False).items()}
        classes = getattr(self.classifier, "classes_", range(np.asarray(p).shape[1]))
        return {str(k): float(v) for k, v in zip(classes, np.asarray(p)[0])}

    def detect(self, audio) -> list:
        from scipy.ndimage import median_filter
        c = _clip(audio)
        w, h = int(self.window * c.sr), int(self.hop * c.sr)
        starts = list(range(0, max(1, len(c.x) - w + 1), h)) or [0]
        rows = [self._probs(Clip(c.x[s:s + w], c.sr)) for s in starts]
        labels = self.labels or sorted({k for r in rows for k in r})
        P = np.array([[r.get(k, 0.0) for k in labels] for r in rows])
        if self.smooth > 1 and len(P) >= self.smooth:
            P = median_filter(P, size=(self.smooth, 1))
        events = []
        for j, lab in enumerate(labels):
            active, start, peak = False, 0, 0.0
            for i, p in enumerate(P[:, j]):
                if not active and p >= self.on:
                    active, start, peak = True, i, p
                elif active:
                    peak = max(peak, p)
                    if p < self.off:
                        events.append((lab, start, i, peak))
                        active = False
            if active:
                events.append((lab, start, len(P), peak))
        out = []
        for lab, s, e, peak in events:
            t0, t1 = s * self.hop, min(c.duration, (e - 1) * self.hop + self.window)
            if t1 - t0 >= self.min_duration:
                out.append({"label": lab, "start": round(t0, 3), "end": round(t1, 3), "score": round(float(peak), 4)})
        return sorted(out, key=lambda ev: (ev["start"], ev["label"]))
