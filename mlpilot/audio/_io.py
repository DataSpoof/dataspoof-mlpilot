"""Audio input / output and spectral building blocks (NumPy / SciPy only)."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np

from ..media.audio import AUDIO_EXTS, _paths, mel_filterbank, read_audio, resample

DEFAULT_SR = 16000


class Clip:
    """A mono signal with its sample rate and an optional name (path)."""

    __slots__ = ("x", "sr", "name")

    def __init__(self, x, sr: int, name: str | None = None):
        self.x = np.asarray(x, dtype=np.float32)
        self.sr = int(sr)
        self.name = name

    @property
    def duration(self) -> float:
        return len(self.x) / self.sr if self.sr else 0.0

    def __repr__(self) -> str:
        return f"Clip({self.name or 'audio'}, {self.duration:.2f}s @ {self.sr} Hz)"


def is_url(x) -> bool:
    return isinstance(x, str) and x.lower().startswith(("http://", "https://"))


def fetch(url: str, cache_dir=None) -> str:
    import urllib.request
    cache = Path(cache_dir or Path.home() / ".cache" / "mlpilot" / "audio")
    cache.mkdir(parents=True, exist_ok=True)
    suffix = Path(url.split("?")[0]).suffix.lower()
    path = cache / (hashlib.sha1(url.encode("utf-8")).hexdigest() + (suffix if suffix in AUDIO_EXTS else ".wav"))
    if not path.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "mlpilot-audio"})
        with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - the caller passed this URL
            tmp = path.with_suffix(".partial")
            tmp.write_bytes(resp.read())
            tmp.replace(path)
    return str(path)


def load(source, sr: int | None = DEFAULT_SR, *, mono: bool = True) -> Clip:
    """A ``Clip`` from a path, URL, ``Clip``, ``(signal, sr)`` tuple or bytes, resampled to ``sr`` (None keeps it)."""
    if isinstance(source, Clip):
        x, rate, name = source.x, source.sr, source.name
    elif isinstance(source, tuple) and len(source) == 2:
        x, rate, name = np.asarray(source[0], dtype=np.float32), int(source[1]), None
    elif isinstance(source, (bytes, bytearray)):
        from scipy.io import wavfile
        rate, data = wavfile.read(io.BytesIO(bytes(source)))
        x, name = _to_float(data), None
    else:
        path = fetch(str(source)) if is_url(source) else str(source)
        data, rate = read_audio(path)
        x, name = np.asarray(data, dtype=np.float32), str(source)
    if mono and x.ndim == 2:
        x = x.mean(axis=1)
    if sr and rate != sr:
        x = resample(x, rate, sr)
        rate = sr
    return Clip(x, rate, name)


def _to_float(data) -> np.ndarray:
    if data.dtype.kind == "i":
        return data.astype(np.float32) / float(np.iinfo(data.dtype).max)
    if data.dtype.kind == "u":
        return (data.astype(np.float32) - 128) / 128.0
    return data.astype(np.float32)


def save(clip_or_signal, path, sr: int | None = None) -> Path:
    """Write 16-bit PCM WAV (any length, mono or multi-channel)."""
    from scipy.io import wavfile
    x, rate = (clip_or_signal.x, clip_or_signal.sr) if isinstance(clip_or_signal, Clip) else (np.asarray(clip_or_signal), sr)
    if rate is None:
        raise ValueError("pass sr= when saving a raw signal")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, int(rate), (np.clip(x, -1, 1) * 32767).astype(np.int16))
    return path


def wav_bytes(x, sr: int) -> bytes:
    from scipy.io import wavfile
    buf = io.BytesIO()
    wavfile.write(buf, int(sr), (np.clip(np.asarray(x), -1, 1) * 32767).astype(np.int16))
    return buf.getvalue()


def audio_list(source) -> list:
    """Folder / glob / list of paths, URLs, Clips or (signal, sr) tuples -> a flat list."""
    if isinstance(source, (Clip, tuple)) or (isinstance(source, np.ndarray)):
        return [source]
    if isinstance(source, (str, Path)):
        return [str(source)] if is_url(source) else _paths(source)
    return [str(s) if isinstance(s, Path) else s for s in source]


def name_of(item, i: int) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, Clip) and item.name:
        return item.name
    return f"<clip {i}>"


def frames(x: np.ndarray, size: int, hop: int) -> np.ndarray:
    if len(x) < size:
        x = np.pad(x, (0, size - len(x)))
    n = 1 + (len(x) - size) // hop
    idx = np.arange(size)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def stft(x: np.ndarray, n_fft: int = 512, hop: int = 128, window: str = "hann") -> np.ndarray:
    """Complex STFT, shape ``(frames, n_fft // 2 + 1)``."""
    win = np.hanning(n_fft).astype(np.float32) if window == "hann" else np.ones(n_fft, np.float32)
    fr = frames(np.pad(x, (n_fft // 2, n_fft // 2), mode="reflect") if len(x) > n_fft // 2 else x, n_fft, hop)
    return np.fft.rfft(fr * win, axis=1)


def istft(S: np.ndarray, n_fft: int = 512, hop: int = 128, length: int | None = None) -> np.ndarray:
    """Inverse of ``stft`` (overlap-add with window-square normalization)."""
    win = np.hanning(n_fft).astype(np.float32)
    fr = np.fft.irfft(S, n=n_fft, axis=1) * win
    n = n_fft + hop * (len(fr) - 1)
    out = np.zeros(n, np.float64)
    norm = np.zeros(n, np.float64)
    for i, f in enumerate(fr):
        out[i * hop:i * hop + n_fft] += f
        norm[i * hop:i * hop + n_fft] += win ** 2
    out = out / np.maximum(norm, 1e-8)
    out = out[n_fft // 2:]
    if length is not None:
        out = out[:length] if len(out) >= length else np.pad(out, (0, length - len(out)))
    return out.astype(np.float32)


def melspectrogram(x: np.ndarray, sr: int, *, n_fft: int = 512, hop: int = 160, n_mels: int = 64,
                   log: bool = True) -> np.ndarray:
    """(Log-)mel spectrogram, shape ``(n_mels, frames)``."""
    S = np.abs(stft(x, n_fft, hop)) ** 2
    m = S @ mel_filterbank(sr, n_fft, n_mels).T
    return (10 * np.log10(np.maximum(m, 1e-10))).T if log else m.T


def db(x, floor: float = 1e-10):
    return 20 * np.log10(np.maximum(np.abs(x), floor))


def rms(x) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


__all__ = ["Clip", "load", "save", "audio_list", "stft", "istft", "melspectrogram", "frames", "AUDIO_EXTS", "DEFAULT_SR"]
