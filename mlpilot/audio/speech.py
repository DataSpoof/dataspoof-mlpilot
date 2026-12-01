"""Speech intelligence: VAD, speech-to-text, diarization, speakers, emotion, language, quality.

CPU, no downloads:

* ``detect_speech`` - voice activity detection (energy + spectral flatness + speech-band ratio,
  hysteresis and minimum durations) -> ``[(start, end)]``; ``method="silero"`` / ``"webrtc"`` when installed.
* ``speaker_embedding`` - MFCC / spectral statistics voiceprint; ``model="ecapa"`` (SpeechBrain) or a
  WavLM speaker-verification model (transformers) for neural embeddings.
* ``diarize`` - who spoke when: VAD -> sliding-window speaker embeddings -> agglomerative clustering
  with an automatic speaker count; ``method="pyannote"`` when installed (needs a Hugging Face token).
* ``SpeakerVerifier`` (same speaker? threshold set at the equal-error rate) and ``SpeakerRegistry``
  (enrol / identify known speakers - only with their consent).
* ``spot_keywords`` - query-by-example keyword spotting with DTW on MFCCs, or exact words from a transcript.
* ``speech_quality`` - SNR, clipping, speech ratio, reverberation, bandwidth, speaking rate and a 1-5
  quality estimate.
* ``prosody`` - pitch (YIN), energy, speaking rate, pauses (features for emotion / stress models).

With models (optional): ``transcribe`` (faster-whisper / openai-whisper / transformers Whisper or
wav2vec2: text, segments, word timestamps, language), ``identify_language``, ``recognize_emotion``,
``classify_accent`` and ``punctuate``.
"""

from __future__ import annotations

import dataclasses
import functools
import re

import numpy as np
import polars as pl

from ._io import Clip, db, frames, load, melspectrogram, rms, stft


def _clip(x, sr: int | None = 16000) -> Clip:
    return load(x, sr=sr) if not (isinstance(x, Clip) and (sr is None or x.sr == sr)) else x


# ── voice activity detection ─────────────────────────────────────────────────

def _frame_features(x: np.ndarray, sr: int, win: float = 0.03, hop: float = 0.01):
    n, h = int(win * sr), int(hop * sr)
    fr = frames(x, n, h)
    energy = db(np.sqrt((fr ** 2).mean(axis=1)) + 1e-12)
    spec = np.abs(np.fft.rfft(fr * np.hanning(n), axis=1)) + 1e-10
    freqs = np.fft.rfftfreq(n, 1 / sr)
    flatness = np.exp(np.log(spec).mean(axis=1)) / spec.mean(axis=1)
    band = (freqs >= 250) & (freqs <= 3800)
    speech_ratio = spec[:, band].sum(axis=1) / spec.sum(axis=1)
    return energy, flatness, speech_ratio, h


def detect_speech(audio, *, method: str = "auto", threshold_db: float | None = None, min_speech: float = 0.25,
                  min_silence: float = 0.3, pad: float = 0.1) -> list:
    """Speech segments ``[(start_s, end_s)]``. ``method``: ``energy`` (CPU), ``silero`` (``torch.hub``
    download), ``webrtc`` (``pip install webrtcvad``) or ``auto`` (energy)."""
    c = _clip(audio)
    if method == "silero":
        import torch
        model, utils = torch.hub.load("snakers4/silero-vad", "silero_vad", trust_repo=True)
        ts = utils[0](torch.tensor(c.x), model, sampling_rate=c.sr)
        return [(t["start"] / c.sr, t["end"] / c.sr) for t in ts]
    if method == "webrtc":
        try:
            import webrtcvad   # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("method='webrtc' needs: pip install webrtcvad") from exc
        vad = webrtcvad.Vad(2)
        n = int(0.03 * c.sr)
        pcm = (np.clip(c.x, -1, 1) * 32767).astype(np.int16)
        flags = [vad.is_speech(pcm[i:i + n].tobytes(), c.sr) for i in range(0, len(pcm) - n + 1, n)]
        return _segments(np.array(flags), 0.03, min_speech, min_silence, pad, c.duration)
    energy, flat, ratio, hop = _frame_features(c.x, c.sr)
    if not len(energy):
        return []
    noise = np.percentile(energy, 10)
    peak = np.percentile(energy, 95)
    thr = threshold_db if threshold_db is not None else max(noise + 0.35 * (peak - noise), noise + 6)
    voiced = (energy > thr) & (flat < 0.5) & (ratio > 0.35)
    # hysteresis: extend runs while energy stays above a lower threshold
    low = thr - 6
    for _ in range(2):
        grow = np.zeros_like(voiced)
        grow[1:] |= voiced[:-1]
        grow[:-1] |= voiced[1:]
        voiced = voiced | (grow & (energy > low))
    return _segments(voiced, hop / c.sr, min_speech, min_silence, pad, c.duration)


def _segments(flags, step: float, min_speech: float, min_silence: float, pad: float, total: float) -> list:
    segs: list = []
    start = None
    for i, f in enumerate(flags):
        if f and start is None:
            start = i
        elif not f and start is not None:
            segs.append([start * step, i * step])
            start = None
    if start is not None:
        segs.append([start * step, len(flags) * step])
    merged: list = []
    for s in segs:
        if merged and s[0] - merged[-1][1] < min_silence:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return [(round(max(0.0, s - pad), 3), round(min(total, e + pad), 3)) for s, e in merged if e - s >= min_speech]


def speech_ratio(audio, **kw) -> float:
    c = _clip(audio)
    segs = detect_speech(c, **kw)
    return round(sum(e - s for s, e in segs) / c.duration, 4) if c.duration else 0.0


# ── features: MFCC, pitch, prosody ───────────────────────────────────────────

def mfcc(audio, *, n_mfcc: int = 20, n_mels: int = 40, hop: float = 0.01) -> np.ndarray:
    """MFCCs, shape ``(frames, n_mfcc)``."""
    from scipy.fft import dct
    c = _clip(audio)
    m = melspectrogram(c.x, c.sr, n_fft=512, hop=int(hop * c.sr), n_mels=n_mels)
    return dct(m.T, type=2, axis=1, norm="ortho")[:, :n_mfcc]


def pitch_track(audio, *, fmin: float = 60.0, fmax: float = 500.0, hop: float = 0.01, threshold: float = 0.15) -> np.ndarray:
    """Fundamental frequency per frame (YIN, de Cheveigné & Kawahara 2002); 0 where unvoiced.

    The difference function of every frame is computed at once with FFT cross-correlation."""
    c = _clip(audio)
    sr = c.sr
    tau_min, tau_max = max(2, int(sr / fmax)), int(sr / fmin)
    half = tau_max + 1
    w = half + tau_max + 1
    fr = frames(c.x.astype(np.float64), w, int(hop * sr))
    if not len(fr):
        return np.zeros(0)
    x1 = fr[:, :half]
    nfft = 1 << int(np.ceil(np.log2(2 * w)))
    corr = np.fft.irfft(np.fft.rfft(fr, nfft) * np.conj(np.fft.rfft(x1, nfft)), nfft)[:, :tau_max + 1]
    cs = np.concatenate([np.zeros((len(fr), 1)), np.cumsum(fr ** 2, axis=1)], axis=1)
    taus = np.arange(tau_max + 1)
    e2 = cs[:, taus + half] - cs[:, taus]
    d = np.maximum((x1 ** 2).sum(axis=1)[:, None] + e2 - 2 * corr, 0)
    cmnd = np.ones_like(d)
    cum = np.cumsum(d[:, 1:], axis=1)
    cmnd[:, 1:] = d[:, 1:] * taus[1:] / np.maximum(cum, 1e-12)
    out = np.zeros(len(fr))
    loud = np.sqrt((fr ** 2).mean(axis=1)) >= 1e-3
    below = cmnd[:, tau_min:tau_max] < threshold
    for k in np.where(loud & below.any(axis=1))[0]:
        t = int(np.argmax(below[k])) + tau_min
        while t + 1 < tau_max and cmnd[k, t + 1] < cmnd[k, t]:
            t += 1
        a, b, cc = cmnd[k, t - 1], cmnd[k, t], cmnd[k, t + 1]
        refined = t + 0.5 * (a - cc) / max(a - 2 * b + cc, 1e-12)
        out[k] = sr / refined
    return out


def prosody(audio) -> dict:
    """Pitch, energy, speaking-rate and pause statistics of a speech clip."""
    c = _clip(audio)
    f0 = pitch_track(c)
    voiced = f0[f0 > 0]
    energy, _, _, hop = _frame_features(c.x, c.sr)
    segs = detect_speech(c)
    speech_time = sum(e - s for s, e in segs)
    pauses = [segs[i + 1][0] - segs[i][1] for i in range(len(segs) - 1)]
    # syllable-rate proxy: peaks of the smoothed speech-band envelope
    env = np.convolve(energy, np.ones(5) / 5, mode="same")
    peaks = int(np.sum((env[1:-1] > env[:-2]) & (env[1:-1] >= env[2:]) & (env[1:-1] > np.percentile(env, 60))))
    return {"pitch_mean": round(float(voiced.mean()), 2) if len(voiced) else None,
            "pitch_std": round(float(voiced.std()), 2) if len(voiced) else None,
            "pitch_range": round(float(np.percentile(voiced, 95) - np.percentile(voiced, 5)), 2) if len(voiced) > 4 else None,
            "voiced_ratio": round(len(voiced) / max(1, len(f0)), 4),
            "energy_mean_db": round(float(energy.mean()), 2), "energy_std_db": round(float(energy.std()), 2),
            "speech_ratio": round(speech_time / c.duration, 4) if c.duration else 0.0,
            "syllable_rate": round(peaks / speech_time, 3) if speech_time else 0.0,
            "pause_count": len(pauses), "mean_pause": round(float(np.mean(pauses)), 3) if pauses else 0.0}


# ── speaker embeddings, verification, identification ─────────────────────────

@functools.lru_cache(maxsize=4)
def _neural_speaker_model(model: str):
    if model == "ecapa":
        try:
            from speechbrain.inference.speaker import EncoderClassifier   # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("model='ecapa' needs: pip install speechbrain") from exc
        return ("speechbrain", EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb"))
    try:
        from transformers import AutoFeatureExtractor, WavLMForXVector
    except ImportError as exc:
        raise ImportError(f"model='{model}' needs: pip install transformers torch") from exc
    repo = {"wavlm": "microsoft/wavlm-base-plus-sv"}.get(model, model)
    return ("hf", (AutoFeatureExtractor.from_pretrained(repo), WavLMForXVector.from_pretrained(repo).eval()))


def speaker_embedding(audio, *, model: str = "mfcc", speech_only: bool = True) -> np.ndarray:
    """A voiceprint vector (L2-normalized). ``model``: ``mfcc`` (CPU statistics: MFCC means / stds,
    deltas, pitch), ``ecapa`` (SpeechBrain ECAPA-TDNN) or ``wavlm`` / any WavLM-x-vector repo."""
    c = _clip(audio)
    if speech_only:
        segs = detect_speech(c)
        if segs:
            c = Clip(np.concatenate([c.x[int(s * c.sr):int(e * c.sr)] for s, e in segs]), c.sr, c.name)
    if model == "mfcc":
        m = mfcc(c, n_mfcc=24)
        m = m - m.mean(axis=0)                         # cepstral mean normalization removes the channel
        raw = mfcc(c, n_mfcc=24)
        d = np.diff(raw, axis=0) if len(raw) > 1 else np.zeros_like(raw)
        f0 = pitch_track(c)
        v = f0[f0 > 0]
        vec = np.concatenate([raw.mean(axis=0)[1:], m.std(axis=0), d.std(axis=0),
                              [np.log(v.mean()) if len(v) else 0.0, np.std(np.log(v)) if len(v) > 1 else 0.0]])
    else:
        kind, net = _neural_speaker_model(model)
        import torch
        if kind == "speechbrain":
            vec = net.encode_batch(torch.tensor(c.x)[None]).squeeze().numpy()
        else:
            fe, m_ = net
            inputs = fe(c.x, sampling_rate=c.sr, return_tensors="pt")
            with torch.no_grad():
                vec = m_(**inputs).embeddings[0].numpy()
    vec = np.asarray(vec, dtype=np.float64)
    return vec / (np.linalg.norm(vec) or 1.0)


def _standardize(vectors: np.ndarray) -> np.ndarray:
    mu, sd = vectors.mean(axis=0), vectors.std(axis=0)
    z = (vectors - mu) / np.where(sd < 1e-9, 1, sd)
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)


class SpeakerVerifier:
    """Same speaker or not, from cosine similarity of voiceprints.

    ``calibrate(pairs, same)`` sets the threshold at the equal-error rate on labelled trial pairs - do it:
    the right threshold depends on the embedding and the recording conditions (defaults: 0.95 for the
    CPU ``mfcc`` voiceprint, 0.7 for neural embeddings)."""

    def __init__(self, *, model: str = "mfcc", threshold: float | None = None):
        threshold = threshold if threshold is not None else (0.95 if model == "mfcc" else 0.7)
        self.model, self.threshold = model, threshold
        self.eer_: float | None = None

    def score(self, a, b) -> float:
        ea = a if isinstance(a, np.ndarray) and a.ndim == 1 else speaker_embedding(a, model=self.model)
        eb = b if isinstance(b, np.ndarray) and b.ndim == 1 else speaker_embedding(b, model=self.model)
        return float(ea @ eb)

    def verify(self, a, b) -> dict:
        s = self.score(a, b)
        return {"score": round(s, 4), "same_speaker": s >= self.threshold, "threshold": self.threshold}

    def calibrate(self, pairs, same) -> "SpeakerVerifier":
        from .metrics import equal_error_rate
        scores = [self.score(a, b) for a, b in pairs]
        self.eer_, self.threshold = equal_error_rate(scores, same)
        return self


class SpeakerRegistry:
    """Enrol known speakers and identify who is talking. Store and use voiceprints only with the
    speakers' consent: ``enroll(..., consent=True)`` is required."""

    def __init__(self, *, model: str = "mfcc", threshold: float | None = None):
        self.model = model
        self.threshold = threshold if threshold is not None else (0.95 if model == "mfcc" else 0.6)
        self.voiceprints: dict = {}

    def enroll(self, name: str, clips, *, consent: bool = False) -> "SpeakerRegistry":
        if not consent:
            raise PermissionError("Enrolling a voiceprint needs the speaker's consent: enroll(..., consent=True)")
        clips = clips if isinstance(clips, (list, tuple)) else [clips]
        vecs = np.stack([speaker_embedding(c, model=self.model) for c in clips])
        v = vecs.mean(axis=0)
        self.voiceprints[name] = v / (np.linalg.norm(v) or 1)
        return self

    def remove(self, name: str):
        self.voiceprints.pop(name, None)

    def identify(self, audio, *, top: int = 3) -> dict:
        if not self.voiceprints:
            raise ValueError("no enrolled speakers")
        e = speaker_embedding(audio, model=self.model)
        scores = sorted(((n, float(v @ e)) for n, v in self.voiceprints.items()), key=lambda kv: -kv[1])
        best, s = scores[0]
        return {"speaker": best if s >= self.threshold else None, "score": round(s, 4),
                "candidates": [(n, round(v, 4)) for n, v in scores[:top]]}


# ── diarization ──────────────────────────────────────────────────────────────

@dataclasses.dataclass
class Turn:
    start: float
    end: float
    speaker: str


def diarize(audio, *, num_speakers: int | None = None, max_speakers: int = 8, method: str = "auto", window: float = 1.5,
            step: float = 0.75, model: str = "mfcc", hf_token: str | None = None) -> list:
    """Who spoke when: ``[Turn(start, end, speaker)]``.

    ``method="pyannote"`` uses pyannote.audio 3 (``pip install pyannote.audio`` and a Hugging Face token);
    otherwise VAD + windowed speaker embeddings + agglomerative clustering (speaker count by silhouette
    unless ``num_speakers`` is given)."""
    c = _clip(audio)
    if method == "pyannote" or (method == "auto" and hf_token):
        try:
            from pyannote.audio import Pipeline   # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("method='pyannote' needs: pip install pyannote.audio") from exc
        import torch
        pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=hf_token)
        ann = pipe({"waveform": torch.tensor(c.x)[None], "sample_rate": c.sr}, num_speakers=num_speakers)
        return [Turn(round(seg.start, 3), round(seg.end, 3), str(spk)) for seg, _, spk in ann.itertracks(yield_label=True)]
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score
    segs = detect_speech(c)
    windows = []
    for s, e in segs:
        t = s
        while t < e:
            windows.append((t, min(e, t + window)))
            if t + window >= e:
                break
            t += step
    windows = [w for w in windows if w[1] - w[0] >= 0.4]
    if not windows:
        return []
    vecs = np.stack([speaker_embedding(Clip(c.x[int(a * c.sr):int(b * c.sr)], c.sr), model=model, speech_only=False)
                     for a, b in windows])
    z = _standardize(vecs) if model == "mfcc" else vecs
    if len(z) == 1:
        labels = np.zeros(1, dtype=int)
    elif num_speakers:
        labels = AgglomerativeClustering(n_clusters=min(num_speakers, len(z)), metric="cosine", linkage="average").fit_predict(z)
    else:
        best = (np.zeros(len(z), dtype=int), -1.0)
        for k in range(2, min(max_speakers, len(z) - 1) + 1):
            lab = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(z)
            sc = silhouette_score(z, lab, metric="cosine")
            if sc > best[1]:
                best = (lab, sc)
        labels = best[0] if best[1] > 0.12 else np.zeros(len(z), dtype=int)
    # assign each 0.25 s of speech to the window label covering it, then merge into turns
    res = 0.25
    stamps = []
    for s, e in segs:
        t = s
        while t < e:
            mid = t + res / 2
            cover = [labels[i] for i, (a, b) in enumerate(windows) if a <= mid < b]
            if cover:
                stamps.append((t, min(e, t + res), int(np.bincount(cover).argmax())))
            t += res
    turns: list = []
    for a, b, lab in stamps:
        name = f"SPEAKER_{lab:02d}"
        if turns and turns[-1].speaker == name and a - turns[-1].end < 0.3:
            turns[-1].end = round(b, 3)
        else:
            turns.append(Turn(round(a, 3), round(b, 3), name))
    order: dict = {}
    for t in turns:                                    # number speakers in order of appearance
        order.setdefault(t.speaker, f"SPEAKER_{len(order):02d}")
    return [Turn(t.start, t.end, order[t.speaker]) for t in turns]


def turns_frame(turns) -> pl.DataFrame:
    return pl.DataFrame([dataclasses.asdict(t) for t in turns], schema={"start": pl.Float64, "end": pl.Float64,
                                                                         "speaker": pl.String})


def speaker_stats(turns) -> pl.DataFrame:
    """Talk time, turns and share per speaker."""
    df = turns_frame(turns).with_columns((pl.col("end") - pl.col("start")).alias("seconds"))
    total = float(df["seconds"].sum() or 1)
    return df.group_by("speaker").agg(pl.col("seconds").sum().round(2), pl.len().alias("turns")) \
        .with_columns((pl.col("seconds") / total).round(4).alias("share")).sort("seconds", descending=True)


# ── keyword spotting ─────────────────────────────────────────────────────────

def _dtw_subsequence(query: np.ndarray, target: np.ndarray) -> tuple:
    """Subsequence DTW: best matching cost per end frame of ``target``."""
    mu, sd = target.mean(axis=0), target.std(axis=0) + 1e-9      # one transform for both: exact copies cost 0
    q, t = (query - mu) / sd, (target - mu) / sd
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
    t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    cost = 1 - q @ t.T                                  # (len_q, len_t)
    n, m = cost.shape
    D = np.full((n + 1, m + 1), np.inf)
    D[0, :] = 0
    start = np.zeros((n + 1, m + 1), dtype=int)
    start[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            choices = (D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
            k = int(np.argmin(choices))
            D[i, j] = cost[i - 1, j - 1] + choices[k]
            start[i, j] = (start[i - 1, j - 1], start[i - 1, j], start[i, j - 1])[k]
    return D[n, 1:] / n, start[n, 1:]


def spot_keywords(audio, keywords, *, threshold: float = 0.25, transcript=None) -> list:
    """Find keywords. ``keywords``: ``{name: example_clip}`` (query-by-example, DTW on MFCCs, any
    language, no model), or a list of words matched in a ``transcript`` from ``transcribe`` (with word
    timestamps). Returns ``[{"keyword", "start", "end", "score"}]``."""
    if transcript is not None:
        words = [w.lower() for w in (keywords if isinstance(keywords, (list, tuple)) else list(keywords))]
        hits = []
        for w in transcript.get("words", []):
            token = re.sub(r"[^\w']", "", w["word"].lower())
            if token in words:
                hits.append({"keyword": token, "start": w["start"], "end": w["end"], "score": w.get("probability", 1.0)})
        return hits
    c = _clip(audio)
    target = mfcc(c, n_mfcc=13)[:, 1:]
    hop = 0.01
    hits = []
    for name, example in keywords.items():
        q = mfcc(_clip(example), n_mfcc=13)[:, 1:]
        if len(q) > len(target):
            continue
        costs, starts = _dtw_subsequence(q, target)
        used = np.zeros(len(costs), dtype=bool)
        for j in np.argsort(costs):
            if costs[j] > threshold:
                break
            s = int(starts[j])
            if not 0.5 * len(q) <= j + 1 - s <= 2 * len(q):      # a match can't be warped far from the keyword's length
                continue
            if used[max(0, s - len(q) // 2):j + 1].any():
                continue
            used[s:j + 1] = True
            hits.append({"keyword": name, "start": round(float(s * hop), 3), "end": round(float((j + 1) * hop), 3),
                         "score": round(float(1 - costs[j]), 4)})
    return sorted(hits, key=lambda h: h["start"])


# ── speech quality ───────────────────────────────────────────────────────────

def estimate_snr(audio) -> float | None:
    """Speech-to-noise ratio (dB): speech segments' power vs the non-speech background."""
    c = _clip(audio)
    segs = detect_speech(c, pad=0.0)
    if not segs:
        return None
    mask = np.zeros(len(c.x), dtype=bool)
    for s, e in segs:
        mask[int(s * c.sr):int(e * c.sr)] = True
    if mask.all() or not mask.any():
        energy, _, _, hop = _frame_features(c.x, c.sr)
        return round(float(np.percentile(energy, 95) - np.percentile(energy, 10)), 2)
    sp, nz = rms(c.x[mask]), rms(c.x[~mask])
    sig = max(sp ** 2 - nz ** 2, 1e-12)
    return round(float(10 * np.log10(sig / max(nz ** 2, 1e-12))), 2)


def effective_bandwidth(audio, *, energy: float = 0.99) -> float:
    """Frequency (Hz) below which ``energy`` of the spectrum lies: 3.4 kHz telephone, 8 kHz wideband ..."""
    c = _clip(audio, sr=None)
    S = (np.abs(stft(c.x, 1024, 512)) ** 2).sum(axis=0)
    freqs = np.fft.rfftfreq(1024, 1 / c.sr)
    cum = np.cumsum(S) / max(S.sum(), 1e-12)
    return float(freqs[int(np.searchsorted(cum, energy))]) if len(cum) else 0.0


def speech_quality(audio) -> dict:
    """Clarity, noise and intelligibility indicators, plus a 1-5 ``quality`` estimate (a heuristic MOS)."""
    from .dsp import detect_hum, estimate_rt60
    c = _clip(audio, sr=None)
    c16 = _clip(c, 16000)
    snr = estimate_snr(c16)
    clipped = float(np.mean(np.abs(c.x) >= 0.99)) if len(c.x) else 0.0
    ratio = speech_ratio(c16)
    rt60 = estimate_rt60(c16)
    bw = effective_bandwidth(c)
    hum = detect_hum(c)
    score = 4.5
    if snr is not None:
        score -= max(0.0, (25 - snr) / 10)
    score -= min(1.5, clipped * 200)
    if rt60:
        score -= max(0.0, (rt60 - 0.4) * 1.2)
    if bw < 3000:
        score -= 0.7
    elif bw < 6000:
        score -= 0.3
    if hum:
        score -= 0.3
    if ratio < 0.1:
        score -= 1.0
    return {"snr_db": snr, "clipped_ratio": round(clipped, 5), "speech_ratio": ratio,
            "rt60": round(rt60, 3) if rt60 else None, "bandwidth_hz": round(bw), "hum_hz": hum,
            "quality": round(float(np.clip(score, 1.0, 5.0)), 2),
            "intelligibility": "good" if score >= 3.5 else ("fair" if score >= 2.5 else "poor")}


# ── model-backed tasks ───────────────────────────────────────────────────────

def _device_index():
    try:
        import torch
        return 0 if torch.cuda.is_available() else -1
    except ImportError:
        return -1


@functools.lru_cache(maxsize=8)
def _hf_pipeline(task: str, model: str, revision: str | None = None):
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise ImportError(f"{task} needs: pip install transformers torch") from exc
    return pipeline(task, model=model, revision=revision, device=_device_index())


ASR_MODELS = {"whisper-tiny": "openai/whisper-tiny", "whisper-base": "openai/whisper-base",
              "whisper-small": "openai/whisper-small", "whisper-medium": "openai/whisper-medium",
              "whisper-large": "openai/whisper-large-v3", "whisper-turbo": "openai/whisper-large-v3-turbo",
              "wav2vec2": "facebook/wav2vec2-base-960h"}


def transcribe(audio, *, model: str = "auto", language: str | None = None, word_timestamps: bool = True,
               backend: str = "auto", revision: str | None = None, beam_size: int = 5, device: str = "auto") -> dict:
    """Speech-to-text: ``{"text", "language", "segments": [{start, end, text}], "words": [{word, start, end, probability}]}``.

    Back-ends, first available: ``faster-whisper`` (CTranslate2, fastest on CPU), ``whisper`` (openai-whisper),
    ``transformers`` (Whisper or wav2vec2 / any ASR repo). ``model``: ``tiny`` .. ``large-v3``, ``turbo``, a
    preset from ``ASR_MODELS`` or a Hugging Face id; ``revision`` pins a model version."""
    c = _clip(audio)
    size = "small" if model == "auto" else model.removeprefix("whisper-")
    if backend in ("auto", "faster-whisper"):
        try:
            from faster_whisper import WhisperModel   # type: ignore[import-not-found]
            dev = "cuda" if device in ("auto", "cuda") and _device_index() == 0 else "cpu"
            wm = _faster_whisper(size, dev)
            segs, info = wm.transcribe(c.x, language=language, word_timestamps=word_timestamps, beam_size=beam_size)
            segs = list(segs)
            words = [{"word": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3),
                      "probability": round(w.probability, 4)} for s in segs for w in (s.words or [])]
            return {"text": " ".join(s.text.strip() for s in segs).strip(), "language": info.language,
                    "language_probability": round(info.language_probability, 4),
                    "segments": [{"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip()} for s in segs],
                    "words": words}
        except ImportError:
            if backend == "faster-whisper":
                raise ImportError("backend='faster-whisper' needs: pip install faster-whisper") from None
    if backend in ("auto", "whisper"):
        try:
            import whisper   # type: ignore[import-not-found]
            wm = whisper.load_model(size)
            r = wm.transcribe(c.x, language=language, word_timestamps=word_timestamps)
            words = [{"word": w["word"].strip(), "start": round(w["start"], 3), "end": round(w["end"], 3),
                      "probability": round(w.get("probability", 1.0), 4)} for s in r["segments"] for w in s.get("words", [])]
            return {"text": r["text"].strip(), "language": r.get("language"),
                    "segments": [{"start": round(s["start"], 3), "end": round(s["end"], 3), "text": s["text"].strip()}
                                 for s in r["segments"]], "words": words}
        except ImportError:
            if backend == "whisper":
                raise ImportError("backend='whisper' needs: pip install openai-whisper") from None
    repo = ASR_MODELS.get(model, ASR_MODELS.get(f"whisper-{size}", model)) if model != "auto" else ASR_MODELS["whisper-small"]
    pipe = _hf_pipeline("automatic-speech-recognition", repo, revision)
    kw: dict = {"return_timestamps": "word" if word_timestamps else False}
    if "whisper" in repo.lower() and language:
        kw["generate_kwargs"] = {"language": language, "task": "transcribe"}
    try:
        r = pipe({"raw": c.x, "sampling_rate": c.sr}, **kw)
    except (ValueError, TypeError):                     # models without (word) timestamp support
        kw["return_timestamps"] = False
        r = pipe({"raw": c.x, "sampling_rate": c.sr}, **kw)
    chunks = r.get("chunks") or []
    words = [{"word": ch["text"].strip(), "start": float(ch["timestamp"][0]),
              "end": float(ch["timestamp"][1]) if ch["timestamp"][1] is not None else None, "probability": None}
             for ch in chunks if ch.get("timestamp") and ch["timestamp"][0] is not None]
    return {"text": r["text"].strip(), "language": language, "segments": [], "words": words}


@functools.lru_cache(maxsize=2)
def _faster_whisper(size: str, device: str):
    from faster_whisper import WhisperModel   # type: ignore[import-not-found]
    return WhisperModel(size, device=device, compute_type="int8" if device == "cpu" else "float16")


def transcribe_with_speakers(audio, **kw) -> list:
    """Transcript turns with speakers: ``[{"speaker", "start", "end", "text"}]`` (ASR words aligned to diarization)."""
    c = _clip(audio)
    tr = transcribe(c, word_timestamps=True, **{k: v for k, v in kw.items() if k in ("model", "language", "backend")})
    turns = diarize(c, **{k: v for k, v in kw.items() if k in ("num_speakers", "method", "hf_token")})
    out = []
    for t in turns:
        words = [w["word"] for w in tr["words"] if w["start"] is not None and t.start <= (w["start"] + w["end"]) / 2 < t.end]
        if words:
            out.append({"speaker": t.speaker, "start": t.start, "end": t.end, "text": " ".join(words)})
    return out


def identify_language(audio, *, model: str = "auto", top: int = 3) -> dict:
    """Spoken language: ``{"language", "probability", "candidates"}``. Whisper (faster-whisper or
    transformers) or a VoxLingua107 classifier (``model="voxlingua"``, SpeechBrain / transformers)."""
    c = _clip(audio)
    if model in ("auto", "whisper"):
        try:
            from faster_whisper import WhisperModel   # type: ignore[import-not-found]  # noqa: F401
            wm = _faster_whisper("small", "cuda" if _device_index() == 0 else "cpu")
            _, info = wm.transcribe(c.x[:c.sr * 30], beam_size=1)
            probs = sorted((info.all_language_probs or [(info.language, info.language_probability)]), key=lambda kv: -kv[1])
            return {"language": info.language, "probability": round(info.language_probability, 4),
                    "candidates": [(k, round(v, 4)) for k, v in probs[:top]]}
        except ImportError:
            pass
    repo = {"voxlingua": "speechbrain/lang-id-voxlingua107-ecapa", "auto": "facebook/mms-lid-126"}.get(model, model)
    pipe = _hf_pipeline("audio-classification", repo)
    res = pipe({"raw": c.x[:c.sr * 30], "sampling_rate": c.sr}, top_k=top)
    return {"language": res[0]["label"], "probability": round(float(res[0]["score"]), 4),
            "candidates": [(r["label"], round(float(r["score"]), 4)) for r in res]}


def recognize_emotion(audio, *, model: str = "superb/wav2vec2-base-superb-er", top: int = 4) -> list:
    """Emotion in speech (neutral / happy / angry / sad ...), strongest first (transformers)."""
    c = _clip(audio)
    res = _hf_pipeline("audio-classification", model)({"raw": c.x, "sampling_rate": c.sr}, top_k=top)
    return [{"label": r["label"], "score": round(float(r["score"]), 4)} for r in res]


def classify_accent(audio, *, model: str = "Jzuluaga/accent-id-commonaccent_xlsr-en-english", top: int = 3) -> list:
    """English accent classification (CommonAccent XLS-R by default; any audio-classification repo)."""
    c = _clip(audio)
    res = _hf_pipeline("audio-classification", model)({"raw": c.x, "sampling_rate": c.sr}, top_k=top)
    return [{"label": r["label"], "score": round(float(r["score"]), 4)} for r in res]


def punctuate(text: str, *, model: str | None = None) -> str:
    """Restore punctuation and capitalization in a raw transcript.

    ``model=None`` (default): rules only - capitalize sentence starts and "I", add a final period.
    ``model="auto"`` (``oliverguhr/fullstop-punctuation-multilang-large``, 6 languages) or any
    token-classification repo: a neural model (downloaded on first use, so the choice is explicit)."""
    text = str(text or "").strip()
    if not text:
        return ""
    if model is not None:
        pipe = _hf_pipeline("token-classification", "oliverguhr/fullstop-punctuation-multilang-large" if model == "auto" else model)
        words = text.split()
        preds = pipe(" ".join(words))
        label_at = {p["end"]: p["entity"] for p in preds}
        out, pos = [], 0
        for w in words:
            pos += len(w)
            lab = label_at.get(pos, "0")
            out.append(w + (lab if lab in ".,?-:" else ""))
            pos += 1
        text = " ".join(out)
    text = re.sub(r"\bi\b", "I", text)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    text = " ".join(s[:1].upper() + s[1:] for s in sentences if s)
    return text if text[-1] in ".!?" else text + "."
