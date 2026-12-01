"""Audio generation and synthesis (optional models, explicit downloads).

* ``synthesize_speech(text)`` - text-to-speech (default ``facebook/mms-tts-eng``; MMS-TTS covers 1,100+
  languages: ``facebook/mms-tts-hin``, ``-ara``, ``-cmn`` ...; or any transformers TTS model).
* ``generate_audio(prompt)`` - text-to-music / sound with MusicGen (``facebook/musicgen-small``).
* ``tone`` / ``chirp`` / ``noise`` - deterministic test signals (no model).
"""

from __future__ import annotations

import numpy as np

from ._io import Clip


def synthesize_speech(text: str, *, model: str = "facebook/mms-tts-eng", revision: str | None = None) -> Clip:
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise ImportError("synthesize_speech needs: pip install transformers torch") from exc
    out = pipeline("text-to-speech", model=model, revision=revision)(text)
    return Clip(np.asarray(out["audio"]).reshape(-1), int(out["sampling_rate"]), "tts")


def generate_audio(prompt: str, *, seconds: float = 5.0, model: str = "facebook/musicgen-small", revision: str | None = None) -> Clip:
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise ImportError("generate_audio needs: pip install transformers torch") from exc
    pipe = pipeline("text-to-audio", model=model, revision=revision)
    out = pipe(prompt, forward_params={"max_new_tokens": int(seconds * 50)})
    return Clip(np.asarray(out["audio"]).reshape(-1), int(out["sampling_rate"]), "generated")


def tone(freq: float = 440.0, seconds: float = 1.0, *, sr: int = 16000, amplitude: float = 0.5, harmonics: int = 1) -> Clip:
    t = np.arange(int(seconds * sr)) / sr
    x = sum(amplitude / k * np.sin(2 * np.pi * freq * k * t) for k in range(1, harmonics + 1))
    return Clip(np.asarray(x, dtype=np.float32), sr, f"tone {freq:g} Hz")


def chirp(f0: float = 100.0, f1: float = 4000.0, seconds: float = 1.0, *, sr: int = 16000, amplitude: float = 0.5) -> Clip:
    from scipy.signal import chirp as _chirp
    t = np.arange(int(seconds * sr)) / sr
    return Clip((amplitude * _chirp(t, f0, seconds, f1)).astype(np.float32), sr, "chirp")


def noise(seconds: float = 1.0, *, sr: int = 16000, color: str = "white", level_db: float = -30.0, seed: int = 0) -> Clip:
    from .augment import colored_noise
    x = colored_noise(int(seconds * sr), color, np.random.default_rng(seed)) * 10 ** (level_db / 20)
    return Clip(x.astype(np.float32), sr, f"{color} noise")
