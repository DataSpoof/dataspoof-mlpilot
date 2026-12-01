"""Signal processing: filters, noise reduction, dereverberation, compression, clipping repair,
source separation and speech enhancement - NumPy / SciPy, with optional neural back-ends.

Every function takes a ``Clip`` (or anything ``load`` accepts) and returns a new ``Clip``.
"""

from __future__ import annotations

import numpy as np

from ._io import Clip, db, frames, istft, load, rms, stft


def _clip(x) -> Clip:
    return x if isinstance(x, Clip) else load(x, sr=None)


def _sos(kind: str, cutoff, sr: int, order: int):
    from scipy.signal import butter
    nyq = sr / 2
    wn = [c / nyq for c in cutoff] if isinstance(cutoff, (list, tuple)) else cutoff / nyq
    return butter(order, wn, btype=kind, output="sos")


def highpass(audio, cutoff: float = 80.0, *, order: int = 4) -> Clip:
    """Remove rumble, wind and handling noise below ``cutoff`` Hz."""
    from scipy.signal import sosfiltfilt
    c = _clip(audio)
    return Clip(sosfiltfilt(_sos("highpass", cutoff, c.sr, order), c.x), c.sr, c.name)


def lowpass(audio, cutoff: float = 7000.0, *, order: int = 4) -> Clip:
    from scipy.signal import sosfiltfilt
    c = _clip(audio)
    return Clip(sosfiltfilt(_sos("lowpass", min(cutoff, c.sr / 2 - 1), c.sr, order), c.x), c.sr, c.name)


def bandpass(audio, low: float = 300.0, high: float = 3400.0, *, order: int = 4) -> Clip:
    """Keep ``low``..``high`` Hz (300-3400 Hz is the telephone speech band)."""
    from scipy.signal import sosfiltfilt
    c = _clip(audio)
    return Clip(sosfiltfilt(_sos("bandpass", [low, min(high, c.sr / 2 - 1)], c.sr, order), c.x), c.sr, c.name)


def notch(audio, freq: float = 50.0, *, harmonics: int = 5, width: float = 4.0) -> Clip:
    """Remove mains hum at ``freq`` (50 or 60 Hz) and its harmonics: zero-phase band-stops ``width`` Hz wide
    (second-order sections, numerically stable even at 50 Hz with high sample rates)."""
    from scipy.signal import butter, sosfiltfilt
    c = _clip(audio)
    y = c.x.astype(np.float64)
    nyq = c.sr / 2
    for k in range(1, harmonics + 1):
        f = freq * k
        if f + width >= nyq:
            break
        sos = butter(2, [(f - width / 2) / nyq, (f + width / 2) / nyq], btype="bandstop", output="sos")
        y = sosfiltfilt(sos, y)
    return Clip(y, c.sr, c.name)


def reduce_noise(audio, *, noise=None, strength: float = 1.0, n_fft: int = 1024, hop: int = 256,
                 floor: float = 0.05, smoothing: int = 3) -> Clip:
    """Spectral gating: estimate the noise spectrum (from ``noise``, or the quietest 10% of frames)
    and attenuate time-frequency bins that don't rise above it. Works for stationary noise
    (fans, hiss, hum, traffic rumble)."""
    c = _clip(audio)
    S = stft(c.x, n_fft, hop)
    mag, phase = np.abs(S), np.angle(S)
    if noise is not None:
        nprof = np.abs(stft(_clip(noise).x, n_fft, hop)).mean(axis=0)
    else:
        energy = mag.sum(axis=1)
        quiet = mag[energy <= np.quantile(energy, 0.1)]
        nprof = quiet.mean(axis=0) if len(quiet) else mag.min(axis=0)
    thresh = nprof * (1.5 + strength)
    gain = np.clip((mag - thresh) / np.maximum(mag, 1e-9), 0, 1)
    gain = np.maximum(gain, floor)
    if smoothing > 1:
        k = np.ones(smoothing) / smoothing
        gain = np.apply_along_axis(lambda g: np.convolve(g, k, mode="same"), 0, gain)
    y = istft(mag * gain * np.exp(1j * phase), n_fft, hop, len(c.x))
    return Clip(y, c.sr, c.name)


def dereverberate(audio, *, rt60: float | None = None, n_fft: int = 1024, hop: int = 256, strength: float = 1.0) -> Clip:
    """Late-reverberation suppression (Lebart-style spectral subtraction): the reverberant tail is
    predicted from earlier frames with an exponential decay set by ``rt60`` (estimated when omitted)."""
    c = _clip(audio)
    rt = rt60 or max(0.2, estimate_rt60(c) or 0.5)
    S = stft(c.x, n_fft, hop)
    P = np.abs(S) ** 2
    delay = max(1, int(0.05 * c.sr / hop))                      # 50 ms: early reflections are kept
    decay = np.exp(-6.9 * delay * hop / c.sr / rt)              # energy decay over the delay
    late = np.zeros_like(P)
    late[delay:] = decay * P[:-delay]
    gain = np.sqrt(np.clip(1 - strength * late / np.maximum(P, 1e-12), 0.1, 1))
    return Clip(istft(S * gain, n_fft, hop, len(c.x)), c.sr, c.name)


def estimate_rt60(audio, *, min_drop_db: float = 10.0) -> float | None:
    """Blind reverberation time (seconds). Every steadily falling stretch of the energy envelope gives
    a decay time; the room's own decay is the *fastest* decay a signal can show (sound can stop faster
    than the room lets it fade, not slower), so a low percentile of the observed decay times estimates
    RT60. None when the recording has no usable decays."""
    c = _clip(audio)
    hop = max(1, int(0.01 * c.sr))
    env = db(np.sqrt((frames(c.x, hop * 2, hop) ** 2).mean(axis=1)) + 1e-12)
    env = np.convolve(env, np.ones(3) / 3, mode="same")
    floor = np.percentile(env, 10)
    times = []
    i = 1
    while i < len(env):
        if env[i] < env[i - 1] and env[i - 1] > floor + min_drop_db + 5:
            j = i
            while j < len(env) and env[j] < env[j - 1] + 0.3:
                j += 1
            seg = env[i - 1:j]
            seg = seg[seg > floor + 5]                       # stop before the noise floor
            if len(seg) >= 5 and seg[0] - seg[-1] >= min_drop_db:
                t = np.arange(len(seg)) * hop / c.sr
                slope = np.polyfit(t, seg, 1)[0]
                if slope < 0:
                    times.append(-60.0 / slope)
            i = max(j, i + 1)
        else:
            i += 1
    if len(times) < 3:
        return None
    return round(float(np.percentile(times, 20)), 3)


def compress(audio, *, threshold_db: float = -20.0, ratio: float = 4.0, attack_ms: float = 5.0,
             release_ms: float = 80.0, makeup_db: float | None = None) -> Clip:
    """Dynamic-range compression: loud passages above ``threshold_db`` are reduced by ``ratio``."""
    c = _clip(audio)
    x = c.x.astype(np.float64)
    a_att = np.exp(-1.0 / (attack_ms * 1e-3 * c.sr))
    a_rel = np.exp(-1.0 / (release_ms * 1e-3 * c.sr))
    level = db(x)
    over = np.maximum(level - threshold_db, 0)
    target = -over * (1 - 1 / ratio)
    gain = np.empty_like(target)
    g = 0.0
    for i, t in enumerate(target):
        coef = a_att if t < g else a_rel
        g = coef * g + (1 - coef) * t
        gain[i] = g
    if makeup_db is None:
        makeup_db = -float(np.median(gain[over > 0])) / 2 if (over > 0).any() else 0.0
    y = x * 10 ** ((gain + makeup_db) / 20)
    return Clip(np.clip(y, -1, 1), c.sr, c.name)


def normalize(audio, *, target_dbfs: float = -20.0, mode: str = "rms") -> Clip:
    c = _clip(audio)
    level = rms(c.x) if mode == "rms" else float(np.abs(c.x).max() or 0)
    if level <= 0:
        return c
    return Clip(np.clip(c.x * (10 ** (target_dbfs / 20) / level), -1, 1), c.sr, c.name)


def repair_clipping(audio, *, threshold: float = 0.98) -> Clip:
    """Rebuild clipped peaks: each run of samples at full scale is replaced by a cubic spline through
    the surrounding unclipped samples (so the waveform can exceed 1.0 again), then the clip is rescaled."""
    from scipy.interpolate import CubicSpline
    c = _clip(audio)
    x = c.x.astype(np.float64).copy()
    bad = np.abs(x) >= threshold
    if not bad.any():
        return c
    good = np.where(~bad)[0]
    if len(good) < 4:
        return c
    idx = np.where(bad)[0]
    runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
    for r in runs:
        lo, hi = max(0, r[0] - 4), min(len(x), r[-1] + 5)
        ctx = [i for i in range(lo, hi) if not bad[i]]
        if len(ctx) >= 4:
            cs = CubicSpline(ctx, x[ctx])
            fill = cs(r)
            sign = np.sign(x[r])
            x[r] = sign * np.maximum(np.abs(fill), np.abs(x[r]))
    peak = np.abs(x).max()
    return Clip(x / peak * 0.99 if peak > 1 else x, c.sr, c.name)


def hpss(audio, *, n_fft: int = 1024, hop: int = 256, kernel: int = 17) -> tuple:
    """Harmonic / percussive source separation by median filtering (Fitzgerald 2010): ``(harmonic, percussive)``."""
    from scipy.ndimage import median_filter
    c = _clip(audio)
    S = stft(c.x, n_fft, hop)
    mag = np.abs(S)
    harm = median_filter(mag, size=(kernel, 1))
    perc = median_filter(mag, size=(1, kernel))
    mh = harm ** 2 / np.maximum(harm ** 2 + perc ** 2, 1e-12)
    return (Clip(istft(S * mh, n_fft, hop, len(c.x)), c.sr, c.name),
            Clip(istft(S * (1 - mh), n_fft, hop, len(c.x)), c.sr, c.name))


def separate_sources(audio, *, method: str = "auto", n_sources: int = 2, model: str = "htdemucs", seed: int = 0) -> dict:
    """Split a mix into sources.

    ``method="demucs"`` (``pip install demucs``): vocals, drums, bass, other. ``"hpss"``: harmonic vs
    percussive. ``"nmf"``: ``n_sources`` components by non-negative matrix factorization of the spectrogram.
    ``"auto"``: Demucs when installed, else NMF."""
    c = _clip(audio)
    if method in ("auto", "demucs"):
        try:
            import torch
            from demucs.apply import apply_model   # type: ignore[import-not-found]
            from demucs.pretrained import get_model   # type: ignore[import-not-found]
            net = get_model(model)
            from ..media.audio import resample
            x = resample(c.x, c.sr, net.samplerate)
            wav = torch.tensor(np.stack([x, x]))[None]
            out = apply_model(net, wav)[0].mean(dim=1).numpy()
            return {name: Clip(resample(out[i], net.samplerate, c.sr), c.sr, f"{c.name}:{name}")
                    for i, name in enumerate(net.sources)}
        except ImportError:
            if method == "demucs":
                raise ImportError("method='demucs' needs: pip install demucs") from None
    if method == "hpss":
        h, p = hpss(c)
        return {"harmonic": h, "percussive": p}
    from sklearn.decomposition import NMF
    S = stft(c.x, 1024, 256)
    mag = np.abs(S)
    nmf = NMF(n_components=n_sources, init="nndsvda", random_state=seed, max_iter=400)
    W = nmf.fit_transform(mag)
    H = nmf.components_
    total = W @ H + 1e-12
    return {f"source_{k}": Clip(istft(S * (np.outer(W[:, k], H[k]) / total), 1024, 256, len(c.x)), c.sr, f"{c.name}:{k}")
            for k in range(n_sources)}


def enhance_speech(audio, *, method: str = "auto") -> Clip:
    """Improve noisy speech. ``"deepfilternet"`` (``pip install deepfilternet``) when installed, else a
    DSP chain: high-pass 80 Hz, hum notch, spectral noise gating, gentle compression, loudness normalization."""
    c = _clip(audio)
    if method in ("auto", "deepfilternet"):
        try:
            from df.enhance import enhance, init_df   # type: ignore[import-not-found]
            import torch
            from ..media.audio import resample
            model, state, _ = init_df()
            x = resample(c.x, c.sr, state.sr())
            out = enhance(model, state, torch.tensor(x)[None]).numpy()[0]
            return Clip(resample(out, state.sr(), c.sr), c.sr, c.name)
        except ImportError:
            if method == "deepfilternet":
                raise ImportError("method='deepfilternet' needs: pip install deepfilternet") from None
    y = highpass(c, 80)
    hum = detect_hum(y)
    if hum:
        y = notch(y, hum)
    y = reduce_noise(y, strength=0.8)
    y = compress(y, threshold_db=-24, ratio=2.5)
    return normalize(y, target_dbfs=-20)


def detect_hum(audio) -> float | None:
    """50 or 60 Hz mains hum (returns the frequency) when its peak stands out in the spectrum."""
    c = _clip(audio)
    n = min(len(c.x), c.sr * 10)
    if n < c.sr // 2:
        return None
    spec = np.abs(np.fft.rfft(c.x[:n] * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, 1 / c.sr)
    best = None
    for f in (50.0, 60.0):
        band = (freqs > f - 1.5) & (freqs < f + 1.5)
        around = (freqs > f - 15) & (freqs < f + 15) & ~band
        if band.any() and around.any():
            ratio = spec[band].max() / (np.median(spec[around]) + 1e-12)
            audible = spec[band].max() >= 0.02 * spec.max()       # not just a peak over silence
            if ratio > 8 and audible and (best is None or ratio > best[1]):
                best = (f, ratio)
    return best[0] if best else None
