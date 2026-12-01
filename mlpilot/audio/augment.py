"""Audio augmentation for training: reproducible, NumPy / SciPy only.

Waveform: ``time_stretch`` (phase vocoder, pitch kept), ``pitch_shift`` (duration kept),
``speed_perturb`` (both change, like Kaldi's 0.9 / 1.1), ``add_noise`` (white / pink / brown or
a recorded noise at a target SNR), ``add_reverb`` (synthetic or recorded room impulse response),
``synthetic_rir``, ``mix`` (overlay two clips at an SNR), ``gain``, ``time_shift``, ``random_crop``.
Spectrogram: ``spec_augment`` (time and frequency masking, time warping).

``AudioAugmenter([...])`` chains them with probabilities; ``audiomentations_pipeline`` and
``pedalboard_pipeline`` wrap those libraries when installed.
"""

from __future__ import annotations

import numpy as np

from ._io import Clip, istft, load, rms, stft
from ..media.audio import resample


def _clip(x) -> Clip:
    return x if isinstance(x, Clip) else load(x, sr=None)


def time_stretch(audio, rate: float, *, n_fft: int = 1024, hop: int = 256) -> Clip:
    """Faster (``rate > 1``) or slower without changing pitch (phase vocoder)."""
    c = _clip(audio)
    S = stft(c.x, n_fft, hop).T                         # (bins, frames)
    steps = np.arange(0, S.shape[1] - 1, rate)
    phase_adv = np.linspace(0, np.pi * hop, S.shape[0])
    phase = np.angle(S[:, 0])
    out = np.zeros((S.shape[0], len(steps)), dtype=np.complex128)
    for k, t in enumerate(steps):
        i = int(t)
        frac = t - i
        mag = (1 - frac) * np.abs(S[:, i]) + frac * np.abs(S[:, i + 1])
        out[:, k] = mag * np.exp(1j * phase)
        dphi = np.angle(S[:, i + 1]) - np.angle(S[:, i]) - phase_adv
        dphi -= 2 * np.pi * np.round(dphi / (2 * np.pi))
        phase = phase + phase_adv + dphi
    y = istft(out.T, n_fft, hop, int(round(len(c.x) / rate)))
    return Clip(y, c.sr, c.name)


def pitch_shift(audio, semitones: float) -> Clip:
    """Raise or lower the pitch by ``semitones`` keeping the duration."""
    c = _clip(audio)
    factor = 2 ** (semitones / 12)
    stretched = time_stretch(c, 1 / factor)
    y = resample(stretched.x, int(round(c.sr * factor)), c.sr)
    y = y[:len(c.x)] if len(y) >= len(c.x) else np.pad(y, (0, len(c.x) - len(y)))
    return Clip(y, c.sr, c.name)


def speed_perturb(audio, factor: float) -> Clip:
    """Play ``factor`` times faster (pitch and tempo both change)."""
    c = _clip(audio)
    return Clip(resample(c.x, int(round(c.sr * factor)), c.sr), c.sr, c.name)


def colored_noise(n: int, color: str = "white", rng=None) -> np.ndarray:
    rng = rng or np.random.default_rng(0)
    white = rng.standard_normal(n)
    if color == "white":
        return white
    f = np.fft.rfftfreq(n)
    f[0] = f[1] if len(f) > 1 else 1
    scale = {"pink": 1 / np.sqrt(f), "brown": 1 / f, "blue": np.sqrt(f), "violet": f}[color]
    y = np.fft.irfft(np.fft.rfft(white) * scale, n)
    return y / (np.std(y) or 1)


def add_noise(audio, *, snr_db: float = 10.0, noise=None, color: str = "white", seed: int = 0) -> Clip:
    """Add noise at a signal-to-noise ratio. ``noise``: a recording (looped / cropped), or ``color``."""
    c = _clip(audio)
    rng = np.random.default_rng(seed)
    if noise is not None:
        nz = _clip(noise)
        n = resample(nz.x, nz.sr, c.sr) if nz.sr != c.sr else nz.x
        reps = int(np.ceil(len(c.x) / max(1, len(n))))
        start = int(rng.integers(0, max(1, len(n) * reps - len(c.x) + 1)))
        n = np.tile(n, reps + 1)[start:start + len(c.x)]
    else:
        n = colored_noise(len(c.x), color, rng)
    s, p = rms(c.x), rms(n)
    if s == 0 or p == 0:
        return c
    n = n * (s / p) / (10 ** (snr_db / 20))
    return Clip(np.clip(c.x + n, -1, 1), c.sr, c.name)


def synthetic_rir(sr: int, *, rt60: float = 0.5, room: str | None = None, seed: int = 0) -> np.ndarray:
    """A room impulse response: direct path, sparse early reflections and an exponentially decaying
    diffuse tail. ``room`` presets: ``small`` (0.25 s), ``office`` (0.5 s), ``hall`` (1.5 s), ``church`` (3 s)."""
    rt60 = {"small": 0.25, "office": 0.5, "hall": 1.5, "church": 3.0}.get(room or "", rt60)
    rng = np.random.default_rng(seed)
    n = int(sr * min(rt60 * 1.2, 4.0)) + 1
    t = np.arange(n) / sr
    tail = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    h = 0.3 * tail
    h[0] = 1.0
    for _ in range(8):
        d = int(rng.uniform(0.002, 0.03) * sr)
        h[d] += rng.uniform(0.2, 0.6) * rng.choice([-1, 1])
    return (h / np.abs(h).max()).astype(np.float32)


def add_reverb(audio, *, rir=None, rt60: float = 0.5, room: str | None = None, wet: float = 1.0, seed: int = 0) -> Clip:
    """Convolve with a room impulse response (``rir``: array or clip; else ``synthetic_rir``)."""
    from scipy.signal import fftconvolve
    c = _clip(audio)
    h = (_clip(rir).x if isinstance(rir, (str, Clip, tuple)) else np.asarray(rir)) if rir is not None else \
        synthetic_rir(c.sr, rt60=rt60, room=room, seed=seed)
    y = fftconvolve(c.x, h)[:len(c.x)]
    y = (1 - wet) * c.x + wet * y * (rms(c.x) / (rms(y) or 1))
    return Clip(np.clip(y, -1, 1), c.sr, c.name)


def mix(a, b, *, snr_db: float = 0.0, offset: float = 0.0) -> Clip:
    """Overlay ``b`` on ``a`` (starting ``offset`` seconds in) at ``snr_db`` (a relative to b)."""
    ca, cb = _clip(a), _clip(b)
    y = resample(cb.x, cb.sr, ca.sr) if cb.sr != ca.sr else cb.x
    start = int(offset * ca.sr)
    seg = np.zeros_like(ca.x)
    end = min(len(ca.x), start + len(y))
    seg[start:end] = y[:end - start]
    s, p = rms(ca.x), rms(seg)
    if p > 0 and s > 0:
        seg = seg * (s / p) / (10 ** (snr_db / 20))
    return Clip(np.clip(ca.x + seg, -1, 1), ca.sr, ca.name)


def gain(audio, db_change: float) -> Clip:
    c = _clip(audio)
    return Clip(np.clip(c.x * 10 ** (db_change / 20), -1, 1), c.sr, c.name)


def time_shift(audio, seconds: float, *, roll: bool = True) -> Clip:
    c = _clip(audio)
    k = int(seconds * c.sr)
    if roll:
        return Clip(np.roll(c.x, k), c.sr, c.name)
    y = np.zeros_like(c.x)
    if k >= 0:
        y[k:] = c.x[:len(c.x) - k]
    else:
        y[:k] = c.x[-k:]
    return Clip(y, c.sr, c.name)


def random_crop(audio, seconds: float, *, seed: int = 0) -> Clip:
    c = _clip(audio)
    n = int(seconds * c.sr)
    if len(c.x) <= n:
        return Clip(np.pad(c.x, (0, n - len(c.x))), c.sr, c.name)
    s = int(np.random.default_rng(seed).integers(0, len(c.x) - n + 1))
    return Clip(c.x[s:s + n], c.sr, c.name)


def spec_augment(spec, *, freq_masks: int = 2, freq_width: int = 8, time_masks: int = 2, time_width: float = 0.1,
                 time_warp: int = 0, fill: str = "mean", seed: int = 0) -> np.ndarray:
    """SpecAugment on a ``(freq, time)`` spectrogram: frequency masks, time masks, optional time warp."""
    rng = np.random.default_rng(seed)
    s = np.array(spec, dtype=np.float32, copy=True)
    F, T = s.shape
    value = float(s.mean()) if fill == "mean" else 0.0
    if time_warp and T > 2 * time_warp + 2:
        c = int(rng.integers(time_warp + 1, T - time_warp - 1))
        w = int(rng.integers(-time_warp, time_warp + 1))
        left = np.linspace(0, c, c + w, endpoint=False)
        right = np.linspace(c, T - 1, T - c - w)
        src = np.concatenate([left, right])
        s = np.stack([np.interp(src, np.arange(T), row) for row in s])
    for _ in range(freq_masks):
        w = int(rng.integers(0, freq_width + 1))
        f0 = int(rng.integers(0, max(1, F - w)))
        s[f0:f0 + w] = value
    for _ in range(time_masks):
        w = int(rng.integers(0, max(1, int(time_width * T)) + 1))
        t0 = int(rng.integers(0, max(1, T - w)))
        s[:, t0:t0 + w] = value
    return s


class AudioAugmenter:
    """Random chain of augmentations, each applied with its probability.

    >>> aug = AudioAugmenter([("add_noise", {"snr_db": (5, 20)}, 0.5), ("pitch_shift", {"semitones": (-2, 2)}, 0.3),
    ...                       ("add_reverb", {"rt60": (0.2, 0.8)}, 0.3), ("gain", {"db_change": (-6, 6)}, 0.5)])
    >>> aug(clip, seed=7)
    Tuple parameters are sampled uniformly from (low, high)."""

    OPS = {"add_noise": add_noise, "pitch_shift": pitch_shift, "time_stretch": time_stretch, "speed_perturb": speed_perturb,
           "add_reverb": add_reverb, "gain": gain, "time_shift": time_shift}

    def __init__(self, steps=None):
        self.steps = steps if steps is not None else [
            ("gain", {"db_change": (-6, 6)}, 0.5), ("add_noise", {"snr_db": (10, 30), "color": "pink"}, 0.5),
            ("time_shift", {"seconds": (-0.1, 0.1)}, 0.5), ("pitch_shift", {"semitones": (-1.5, 1.5)}, 0.2),
            ("add_reverb", {"rt60": (0.2, 0.7)}, 0.2)]

    def __call__(self, audio, *, seed: int = 0) -> Clip:
        rng = np.random.default_rng(seed)
        c = _clip(audio)
        for name, params, p in self.steps:
            if rng.random() >= p:
                continue
            kw = {k: (float(rng.uniform(*v)) if isinstance(v, tuple) else v) for k, v in params.items()}
            if name in ("add_noise", "add_reverb"):
                kw.setdefault("seed", int(rng.integers(1 << 30)))
            if name == "time_stretch":
                kw = {"rate": kw.get("rate", 1.0)}
            c = self.OPS[name](c, **kw)
        return c


def audiomentations_pipeline(transforms):
    """Wrap an audiomentations ``Compose`` list as ``fn(clip) -> clip`` (``pip install audiomentations``)."""
    try:
        from audiomentations import Compose   # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError("audiomentations_pipeline needs: pip install audiomentations") from exc
    comp = Compose(list(transforms))

    def apply(audio):
        c = _clip(audio)
        return Clip(comp(samples=c.x.astype(np.float32), sample_rate=c.sr), c.sr, c.name)
    return apply


def pedalboard_pipeline(plugins):
    """Wrap Spotify pedalboard effects (reverb, compressor, chorus, EQ ...) (``pip install pedalboard``)."""
    try:
        from pedalboard import Pedalboard   # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError("pedalboard_pipeline needs: pip install pedalboard") from exc
    board = Pedalboard(list(plugins))

    def apply(audio):
        c = _clip(audio)
        return Clip(board(c.x.astype(np.float32), c.sr), c.sr, c.name)
    return apply
