"""Music intelligence (NumPy / SciPy; optional neural models).

* ``estimate_tempo`` / ``track_beats`` - BPM from the onset envelope's autocorrelation (with a
  log-normal tempo prior around 120) and beat times by dynamic programming (Ellis 2007).
* ``chroma`` / ``estimate_key`` - 12-bin pitch-class profile and the key by Krumhansl-Schmuckler
  correlation with the 24 major / minor profiles.
* ``recognize_chords`` - major / minor / seventh triad templates matched per beat (or per window).
* ``transcribe_melody`` - monophonic pitch (YIN) -> notes ``[(start, end, midi, name)]``; ``write_midi``
  writes a standard MIDI file; ``method="basic-pitch"`` for polyphonic transcription when installed.
* ``detect_singing`` - vocal-likelihood over time from harmonic energy in the singing band and pitch
  continuity; ``separate_sources`` (in ``dsp``) splits vocals / drums / bass / other with Demucs.
* ``fingerprint`` / ``FingerprintIndex`` - landmark (constellation) hashing, Shazam-style: match a
  noisy snippet against reference recordings, with the time offset.
* ``music_features`` / ``MusicIndex`` - tempo, key, chroma, timbre, rhythm descriptors and similarity.
* ``classify_genre`` / ``recognize_instruments`` - pretrained AudioSet / GTZAN models (transformers).
"""

from __future__ import annotations

import dataclasses
import hashlib
import struct
from collections import Counter, defaultdict

import numpy as np
import polars as pl

from ._io import Clip, load, melspectrogram, stft

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def _clip(x, sr: int | None = 22050) -> Clip:
    return load(x, sr=sr) if not (isinstance(x, Clip) and (sr is None or x.sr == sr)) else x


def midi_to_name(m: float) -> str:
    m = int(round(m))
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def hz_to_midi(f):
    return 69 + 12 * np.log2(np.asarray(f, dtype=float) / 440.0)


# ── rhythm ───────────────────────────────────────────────────────────────────

def _onset_env(c: Clip, hop: int = 512):
    m = melspectrogram(c.x, c.sr, n_fft=2048, hop=hop, n_mels=96)
    flux = np.maximum(np.diff(m, axis=1), 0).mean(axis=0)
    env = np.concatenate([[0.0], flux])
    env = env - np.convolve(env, np.ones(16) / 16, mode="same")
    return np.maximum(env, 0), c.sr / hop


def estimate_tempo(audio, *, min_bpm: float = 40, max_bpm: float = 220, prior: float = 120.0) -> float:
    """Tempo in beats per minute: onset-envelope autocorrelation evaluated on a 0.25-BPM grid (interpolated
    lags), reinforced by its 2x / 3x lag harmonics so the true beat beats its multiples, with a log-normal
    tempo prior around ``prior``."""
    c = _clip(audio)
    env, fps = _onset_env(c, hop=256)
    if env.max() <= 0:
        return 0.0
    ac = np.correlate(env, env, mode="full")[len(env) - 1:]
    ac = ac / (ac[0] or 1.0)
    lags = np.arange(len(ac), dtype=float)
    bpms = np.arange(min_bpm, max_bpm + 0.25, 0.25)
    lag = 60 * fps / bpms

    def at(lg):
        return np.interp(lg, lags, ac, right=0.0)
    score = at(lag) + 0.5 * at(2 * lag) + 0.33 * at(3 * lag)
    score *= np.exp(-0.5 * (np.log2(bpms / prior) / 1.0) ** 2)
    return round(float(bpms[int(np.argmax(score))]), 2)


def track_beats(audio, *, bpm: float | None = None, tightness: float = 100.0) -> np.ndarray:
    """Beat times (seconds) by dynamic programming over the onset envelope."""
    c = _clip(audio)
    env, fps = _onset_env(c)
    if env.max() <= 0:
        return np.zeros(0)
    tempo = bpm or estimate_tempo(c)
    if not tempo:
        return np.zeros(0)
    period = 60 * fps / tempo
    env = env / env.std()
    score = env.copy()
    back = np.full(len(env), -1)
    window = np.arange(-int(2 * period), -int(period / 2))
    txcost = -tightness * np.log(-window / period) ** 2
    for i in range(len(env)):
        prev = i + window
        ok = prev >= 0
        if not ok.any():
            continue
        cand = score[prev[ok]] + txcost[ok]
        k = int(np.argmax(cand))
        score[i] = env[i] + cand[k]
        back[i] = prev[ok][k]
    # best end in the last period, then backtrack
    tail = np.arange(max(0, len(env) - int(period)), len(env))
    i = int(tail[np.argmax(score[tail])])
    beats = []
    while i >= 0:
        beats.append(i)
        i = back[i]
    return np.asarray(beats[::-1]) / fps


# ── harmony ──────────────────────────────────────────────────────────────────

def chroma(audio, *, hop: int = 2048, n_fft: int = 4096, fmin: float = 55.0, fmax: float = 4200.0) -> np.ndarray:
    """Pitch-class energy, shape ``(12, frames)``, each frame normalized."""
    c = _clip(audio)
    S = np.abs(stft(c.x, n_fft, hop)) ** 2              # (frames, bins)
    freqs = np.fft.rfftfreq(n_fft, 1 / c.sr)
    keep = (freqs >= fmin) & (freqs <= fmax)
    pcs = np.round(hz_to_midi(freqs[keep])).astype(int) % 12
    C = np.zeros((12, S.shape[0]))
    for pc in range(12):
        C[pc] = S[:, keep][:, pcs == pc].sum(axis=1)
    return C / np.maximum(C.max(axis=0, keepdims=True), 1e-12)


def estimate_key(audio) -> dict:
    """``{"key": "A minor", "tonic", "mode", "confidence", "candidates"}`` (Krumhansl-Schmuckler)."""
    prof = chroma(audio).sum(axis=1)
    scores = []
    for mode, template in (("major", _MAJOR), ("minor", _MINOR)):
        for t in range(12):
            r = np.corrcoef(prof, np.roll(template, t))[0, 1]
            scores.append((float(r), NOTE_NAMES[t], mode))
    scores.sort(reverse=True)
    best = scores[0]
    return {"key": f"{best[1]} {best[2]}", "tonic": best[1], "mode": best[2], "confidence": round(best[0] - scores[1][0], 4),
            "candidates": [(f"{n} {m}", round(r, 4)) for r, n, m in scores[:3]]}


_CHORD_TEMPLATES: dict = {}
for _root in range(12):
    for _q, _iv in (("", (0, 4, 7)), ("m", (0, 3, 7)), ("7", (0, 4, 7, 10)), ("maj7", (0, 4, 7, 11)), ("m7", (0, 3, 7, 10))):
        _t = np.zeros(12)
        _t[[(_root + i) % 12 for i in _iv]] = 1
        _CHORD_TEMPLATES[f"{NOTE_NAMES[_root]}{_q}"] = _t / np.linalg.norm(_t)


def recognize_chords(audio, *, beats=None, window: float = 0.5, min_strength: float = 0.5) -> list:
    """Chord per segment (beats when given, else ``window`` seconds): ``[{"start", "end", "chord", "score"}]``
    with ``N`` for no chord; repeated chords are merged."""
    c = _clip(audio)
    hop = 2048
    C = chroma(c, hop=hop)
    fps = c.sr / hop
    edges = list(beats) if beats is not None else list(np.arange(0, c.duration, window))
    edges = [e for e in edges if e < c.duration] + [c.duration]
    names = list(_CHORD_TEMPLATES)
    T = np.stack([_CHORD_TEMPLATES[n] for n in names])
    out: list = []
    for a, b in zip(edges[:-1], edges[1:]):
        seg = C[:, int(a * fps):max(int(a * fps) + 1, int(b * fps))]
        v = seg.mean(axis=1)
        if np.linalg.norm(v) == 0:
            continue
        sims = T @ (v / np.linalg.norm(v))
        k = int(np.argmax(sims))
        chord = names[k] if sims[k] >= min_strength else "N"
        if out and out[-1]["chord"] == chord:
            out[-1]["end"] = round(float(b), 3)
        else:
            out.append({"start": round(float(a), 3), "end": round(float(b), 3), "chord": chord, "score": round(float(sims[k]), 4)})
    return out


# ── melody transcription and MIDI ────────────────────────────────────────────

def transcribe_melody(audio, *, method: str = "yin", min_note: float = 0.08, fmin: float = 65.0, fmax: float = 1500.0) -> list:
    """Notes ``[{"start", "end", "midi", "note", "velocity"}]``. ``method="yin"``: monophonic (voice, flute,
    lead line); ``"basic-pitch"``: polyphonic (``pip install basic-pitch``)."""
    c = _clip(audio)
    if method == "basic-pitch":
        try:
            from basic_pitch.inference import predict   # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("method='basic-pitch' needs: pip install basic-pitch") from exc
        import tempfile

        from ._io import save
        with tempfile.TemporaryDirectory() as d:
            p = save(c, f"{d}/x.wav")
            _, _, events = predict(str(p))
        return [{"start": round(s, 3), "end": round(e, 3), "midi": int(m), "note": midi_to_name(m), "velocity": int(a * 127)}
                for s, e, m, a, *_ in events]
    from .speech import pitch_track
    hop = 0.01
    f0 = pitch_track(Clip(c.x, c.sr), fmin=fmin, fmax=fmax, hop=hop, threshold=0.2)
    midi = np.where(f0 > 0, np.round(hz_to_midi(np.maximum(f0, 1e-9))), -1)
    from scipy.ndimage import median_filter
    midi = median_filter(midi, size=5)
    notes, start = [], None
    for i in range(len(midi) + 1):
        cur = midi[i] if i < len(midi) else -1
        if start is not None and (cur != midi[start]):
            if midi[start] > 0 and (i - start) * hop >= min_note:
                seg = c.x[int(start * hop * c.sr):int(i * hop * c.sr)]
                vel = int(np.clip(np.sqrt(np.mean(seg ** 2)) * 400, 20, 127)) if len(seg) else 64
                notes.append({"start": round(start * hop, 3), "end": round(i * hop, 3), "midi": int(midi[start]),
                              "note": midi_to_name(midi[start]), "velocity": vel})
            start = None
        if start is None and i < len(midi) and cur > 0:
            start = i
    return notes


def write_midi(notes, path, *, tempo_bpm: float = 120.0, program: int = 0):
    """Write notes (from ``transcribe_melody``) as a type-0 Standard MIDI File."""
    from pathlib import Path
    tpq = 480
    us_per_beat = int(60_000_000 / tempo_bpm)
    to_ticks = lambda t: int(round(t * tempo_bpm / 60 * tpq))  # noqa: E731
    events = []
    for n in notes:
        events.append((to_ticks(n["start"]), 0x90, n["midi"], n.get("velocity", 64)))
        events.append((to_ticks(n["end"]), 0x80, n["midi"], 0))
    events.sort(key=lambda e: (e[0], e[1] == 0x90))

    def vlq(v):
        out = [v & 0x7F]
        v >>= 7
        while v:
            out.insert(0, (v & 0x7F) | 0x80)
            v >>= 7
        return bytes(out)
    track = bytearray(b"\x00\xff\x51\x03" + us_per_beat.to_bytes(3, "big") + b"\x00" + bytes([0xC0, program & 0x7F]))
    last = 0
    for t, kind, note, vel in events:
        track += vlq(t - last) + bytes([kind, note & 0x7F, vel & 0x7F])
        last = t
    track += b"\x00\xff\x2f\x00"
    data = b"MThd" + struct.pack(">IHHH", 6, 0, 1, tpq) + b"MTrk" + struct.pack(">I", len(track)) + bytes(track)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def detect_singing(audio, *, window: float = 0.5) -> list:
    """Vocal likelihood per window ``[{"start", "end", "singing", "score"}]`` from harmonic energy in
    the 200-1500 Hz singing band and stable, vibrato-like pitch (heuristic; a vocal model is more accurate)."""
    from .dsp import hpss
    from .speech import pitch_track
    c = _clip(audio, 16000)
    harm, _ = hpss(c)
    f0 = pitch_track(harm, fmin=80, fmax=1000, hop=0.01)
    S = np.abs(stft(harm.x, 1024, 160)) ** 2
    freqs = np.fft.rfftfreq(1024, 1 / c.sr)
    band = (freqs >= 200) & (freqs <= 1500)
    band_ratio = S[:, band].sum(axis=1) / np.maximum(S.sum(axis=1), 1e-12)
    out = []
    n = int(window / 0.01)
    for i in range(0, len(f0), n):
        seg = f0[i:i + n]
        br = band_ratio[i:i + n]
        voiced = (seg > 0).mean() if len(seg) else 0
        cents = np.diff(1200 * np.log2(np.maximum(seg[seg > 0], 1))) if (seg > 0).sum() > 2 else np.array([0])
        smooth = float(np.mean(np.abs(cents) < 60)) if len(cents) else 0
        score = float(0.45 * voiced + 0.35 * (br.mean() if len(br) else 0) + 0.2 * smooth)
        out.append({"start": round(i * 0.01, 3), "end": round(min(c.duration, (i + n) * 0.01), 3),
                    "singing": score > 0.55, "score": round(score, 4)})
    return out


# ── fingerprinting ───────────────────────────────────────────────────────────

def fingerprint(audio, *, sr: int = 11025, fan_out: int = 10, neighborhood: int = 15) -> list:
    """Landmark hashes ``[(hash, time_frame)]`` from spectrogram peak pairs (robust to noise and level)."""
    from scipy.ndimage import maximum_filter
    c = _clip(audio, sr)
    S = np.log(np.abs(stft(c.x, 1024, 256)) + 1e-9).T        # (freq, time)
    peaks = (S == maximum_filter(S, size=neighborhood)) & (S > np.percentile(S, 90))
    fi, ti = np.nonzero(peaks)
    order = np.argsort(ti)
    fi, ti = fi[order], ti[order]
    hashes = []
    for i in range(len(ti)):
        for j in range(1, fan_out + 1):
            if i + j >= len(ti):
                break
            dt = ti[i + j] - ti[i]
            if 0 < dt <= 200:
                h = hashlib.sha1(f"{fi[i]}|{fi[i + j]}|{dt}".encode()).hexdigest()[:16]
                hashes.append((h, int(ti[i])))
    return hashes


class FingerprintIndex:
    """Reference recordings you can match noisy snippets against (song ID, ad / jingle detection, duplicates)."""

    def __init__(self):
        self.table: dict = defaultdict(list)
        self.names: list = []

    def add(self, audio, name: str | None = None) -> "FingerprintIndex":
        idx = len(self.names)
        self.names.append(name or (audio if isinstance(audio, str) else f"track {idx}"))
        for h, t in fingerprint(audio):
            self.table[h].append((idx, t))
        return self

    def match(self, audio, *, top: int = 3) -> list:
        """``[{"name", "score", "offset_s"}]``: score = hashes aligned at the same time offset."""
        votes: Counter = Counter()
        for h, t in fingerprint(audio):
            for idx, tr in self.table.get(h, ()):
                votes[(idx, tr - t)] += 1
        best: dict = {}
        for (idx, off), n in votes.items():
            if n > best.get(idx, (0, 0))[0]:
                best[idx] = (n, off)
        ranked = sorted(best.items(), key=lambda kv: -kv[1][0])[:top]
        return [{"name": self.names[i], "score": n, "offset_s": round(off * 256 / 11025, 2)} for i, (n, off) in ranked]


# ── descriptors, similarity, models ──────────────────────────────────────────

def music_features(audio) -> dict:
    """Tempo, key, chroma profile, timbre (MFCC), brightness, rhythm strength, dynamics."""
    from .speech import mfcc
    c = _clip(audio)
    key = estimate_key(c)
    ch = chroma(c).mean(axis=1)
    env, _ = _onset_env(c)
    m = mfcc(Clip(c.x, c.sr), n_mfcc=13)
    S = np.abs(stft(c.x, 2048, 512)) ** 2
    freqs = np.fft.rfftfreq(2048, 1 / c.sr)
    centroid = (S * freqs).sum(axis=1) / np.maximum(S.sum(axis=1), 1e-12)
    loud = 10 * np.log10(np.maximum((c.x.reshape(-1)[: len(c.x) // 2048 * 2048].reshape(-1, 2048) ** 2).mean(axis=1), 1e-10)) \
        if len(c.x) >= 2048 else np.zeros(1)
    out = {"tempo": estimate_tempo(c), "key": key["key"], "mode_major": key["mode"] == "major",
           "brightness_hz": round(float(np.median(centroid)), 1), "rhythm_strength": round(float(env.mean()), 4),
           "dynamic_range_db": round(float(np.percentile(loud, 95) - np.percentile(loud, 10)), 2)}
    out.update({f"chroma_{NOTE_NAMES[i]}": round(float(v), 4) for i, v in enumerate(ch / max(ch.sum(), 1e-12))})
    out.update({f"mfcc_{i}": round(float(v), 3) for i, v in enumerate(m.mean(axis=0))})
    return out


class MusicIndex:
    """Find musically similar recordings (timbre, harmony, rhythm descriptors; or an ``AudioEncoder``)."""

    def __init__(self, tracks, *, encoder=None):
        from ._io import audio_list, name_of
        self.items = audio_list(tracks)
        self.names = [name_of(t, i) for i, t in enumerate(self.items)]
        if encoder is not None:
            self.vectors = encoder.encode(self.items)
            self._encoder = encoder
        else:
            self._encoder = None
            feats = [music_features(t) for t in self.items]
            cols = [k for k in feats[0] if isinstance(feats[0][k], (int, float)) and not isinstance(feats[0][k], bool)]
            X = np.array([[f[k] for k in cols] for f in feats], dtype=float)
            self._cols, self._mu, self._sd = cols, X.mean(0), X.std(0) + 1e-9
            Z = (X - self._mu) / self._sd
            self.vectors = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)

    def search(self, query, k: int = 5) -> list:
        if self._encoder is not None:
            q = self._encoder.encode([query])[0]
        else:
            f = music_features(query)
            z = (np.array([f[c] for c in self._cols], float) - self._mu) / self._sd
            q = z / (np.linalg.norm(z) or 1)
        sims = self.vectors @ q
        return [(self.names[i], round(float(sims[i]), 4)) for i in np.argsort(-sims)[:k]]


def classify_genre(audio, *, model: str = "dima806/music_genres_classification", top: int = 3) -> list:
    """Music genre (GTZAN-style labels by default; any audio-classification repo)."""
    from .sound import classify_sounds
    return classify_sounds(_clip(audio, 16000), model=model, top=top)


def recognize_instruments(audio, *, top: int = 5, threshold: float = 0.05) -> list:
    """Instruments heard (AudioSet instrument classes via the AST model)."""
    from .sound import classify_sounds
    instruments = ("guitar", "piano", "drum", "violin", "fiddle", "bass", "trumpet", "saxophone", "flute", "organ",
                   "synthesizer", "cello", "harp", "clarinet", "keyboard", "ukulele", "banjo", "sitar", "tabla", "harmonica",
                   "accordion", "percussion", "cymbal", "trombone", "singing", "choir")
    res = classify_sounds(_clip(audio, 16000), top=50)
    return [r for r in res if r["score"] >= threshold and any(k in r["label"].lower() for k in instruments)][:top]


@dataclasses.dataclass
class MusicReport:
    tempo: float
    beats: int
    key: str
    chords: list
    notes: int
    singing_share: float

    def summary(self) -> str:
        top = Counter(c["chord"] for c in self.chords if c["chord"] != "N").most_common(4)
        return (f"{self.tempo:.0f} BPM, {self.beats} beats, key {self.key}, chords {', '.join(k for k, _ in top) or '-'}, "
                f"{self.notes} melody notes, singing {self.singing_share:.0%}")


def analyze_music(audio) -> MusicReport:
    """Tempo, beats, key, chords, melody and singing in one pass."""
    c = _clip(audio)
    beats = track_beats(c)
    sing = detect_singing(c)
    return MusicReport(estimate_tempo(c), len(beats), estimate_key(c)["key"],
                       recognize_chords(c, beats=beats if len(beats) > 2 else None), len(transcribe_melody(c)),
                       float(np.mean([s["singing"] for s in sing])) if sing else 0.0)


def notes_frame(notes) -> pl.DataFrame:
    return pl.DataFrame(notes, schema={"start": pl.Float64, "end": pl.Float64, "midi": pl.Int64, "note": pl.String,
                                       "velocity": pl.Int64})
