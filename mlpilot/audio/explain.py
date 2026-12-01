"""Audio explanations and error review.

* ``occlusion_saliency(model, clip)`` - model-agnostic: silence time-frequency patches (band-stop
  filtered time slices) and measure the drop in the predicted class -> a ``(freq_bands, time)`` map.
  Works with any model that has ``predict_proba`` (CPU AutoML included).
* ``gradient_saliency(model, clip)`` - input-gradient saliency on the log-mel for an ``AudioClassifier`` CNN.
* ``render_spectrogram(clip, saliency=None)`` - a PNG-ready PIL image of the log-mel with the saliency overlaid.
* ``error_gallery(...)`` - an HTML page of misclassified clips with players, spectrograms, true / predicted
  labels and confidences, grouped by confusion (a single shareable file).
"""

from __future__ import annotations

import base64
import dataclasses
import html
import io
from pathlib import Path

import numpy as np

from ._io import Clip, audio_list, load, melspectrogram, name_of, wav_bytes


@dataclasses.dataclass
class AudioExplanation:
    clip: Clip
    saliency: np.ndarray            # (bands, time) in [0, 1]
    label: str
    score: float
    method: str

    def image(self):
        return render_spectrogram(self.clip, self.saliency)

    def save(self, path):
        self.image().save(path)
        return path

    def top_regions(self, n: int = 3) -> list:
        """The most influential (start_s, end_s, low_hz, high_hz) regions."""
        bands, T = self.saliency.shape
        edges = np.geomspace(60, self.clip.sr / 2, bands + 1)
        flat = np.argsort(-self.saliency, axis=None)[:n]
        out = []
        for f in flat:
            b, t = divmod(int(f), T)
            out.append((round(t * self.clip.duration / T, 2), round((t + 1) * self.clip.duration / T, 2),
                        round(float(edges[b])), round(float(edges[b + 1]))))
        return out


def _probs(model, clips):
    import polars as pl
    p = model.predict_proba(clips)
    if isinstance(p, pl.DataFrame):
        return list(p.columns), p.to_numpy()
    return list(getattr(model, "classes_", range(np.asarray(p).shape[1]))), np.asarray(p)


def occlusion_saliency(model, audio, *, label=None, bands: int = 8, time_steps: int = 16, sr: int = 16000) -> AudioExplanation:
    """Bright = removing this time-frequency region lowers the prediction the most."""
    from scipy.signal import butter, sosfiltfilt
    c = load(audio, sr=sr)
    classes, base = _probs(model, [c])
    classes = [str(k) for k in classes]
    k = classes.index(str(label)) if label is not None else int(np.argmax(base[0]))
    edges = np.geomspace(60, c.sr / 2 * 0.98, bands + 1)
    seg = int(np.ceil(len(c.x) / time_steps))
    variants, where = [], []
    for b in range(bands):
        sos = butter(4, [edges[b] / (c.sr / 2), min(0.999, edges[b + 1] / (c.sr / 2))], btype="bandstop", output="sos")
        filtered = sosfiltfilt(sos, c.x)
        for t in range(time_steps):
            x = c.x.copy()
            x[t * seg:(t + 1) * seg] = filtered[t * seg:(t + 1) * seg]
            variants.append(Clip(x, c.sr, c.name))
            where.append((b, t))
    _, P = _probs(model, variants)
    sal = np.zeros((bands, time_steps))
    for (b, t), p in zip(where, P[:, k]):
        sal[b, t] = max(0.0, float(base[0, k] - p))
    sal = sal / (sal.max() or 1.0)
    return AudioExplanation(c, sal, classes[k], round(float(base[0, k]), 4), "occlusion")


def gradient_saliency(model, audio, *, label=None) -> AudioExplanation:
    """|d class score / d log-mel| for an ``AudioClassifier`` with the CNN backbone."""
    import torch

    from .models import _fix_length, logmel
    c = load(audio, sr=model.sr)
    x = _fix_length(c.x, int(model.duration * model.sr))
    m = torch.from_numpy(logmel(x, model.sr, model.n_mels))[None, None].to(model.device_).requires_grad_(True)
    logits = model.net_(m)
    k = model.classes_.index(str(label)) if label is not None else int(logits.argmax(1))
    grad, = torch.autograd.grad(logits[0, k], m)
    sal = grad.abs()[0, 0].cpu().numpy()
    sal = sal / (sal.max() or 1.0)
    return AudioExplanation(Clip(x, c.sr, c.name), sal, model.classes_[k],
                            round(float(torch.softmax(logits.detach(), 1)[0, k]), 4), "gradient")


def explain(model, audio, *, method: str = "auto", **options) -> list:
    from .models import AudioClassifier
    out = []
    for it in audio_list(audio):
        use = method
        if method == "auto":
            use = "gradient" if isinstance(model, AudioClassifier) and getattr(model, "kind_", "") == "cnn" else "occlusion"
        out.append(gradient_saliency(model, it, **options) if use == "gradient" else occlusion_saliency(model, it, **options))
    return out


def render_spectrogram(audio, saliency=None, *, height: int = 128, width: int = 512, alpha: float = 0.5):
    """Log-mel spectrogram image (low frequencies at the bottom), with an optional saliency overlay."""
    from PIL import Image
    c = load(audio, sr=None)
    m = melspectrogram(c.x, c.sr, n_fft=1024, hop=max(1, len(c.x) // width), n_mels=96)
    m = (m - m.min()) / (np.ptp(m) or 1)
    base = np.asarray(Image.fromarray((m[::-1] * 255).astype(np.uint8)).resize((width, height)), dtype=np.float32) / 255
    rgb: np.ndarray = np.stack([base * 0.55, base * 0.75, base], axis=2)
    if saliency is not None:
        raw = np.asarray(saliency, dtype=np.float32)
        s: np.ndarray = np.asarray(Image.fromarray((raw[::-1] * 255).astype(np.uint8)).resize(
            (width, height), Image.Resampling.BILINEAR), dtype=np.float32) / 255
        heat = np.stack([np.ones_like(s), 0.35 * np.ones_like(s), np.zeros_like(s)], axis=2)
        rgb = rgb * (1 - alpha * s[..., None]) + heat * alpha * s[..., None]
    return Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))


def error_gallery(audio, y_true, y_pred, path, *, confidence=None, max_per_pair: int = 8, title: str = "Audio error gallery",
                  max_seconds: float = 10.0) -> Path:
    items = audio_list(audio)
    conf = list(confidence) if confidence is not None else [None] * len(items)
    groups: dict = {}
    for i, (t, p) in enumerate(zip(y_true, y_pred)):
        if str(t) != str(p):
            groups.setdefault((str(t), str(p)), []).append(i)
    parts = [f"<!doctype html><meta charset='utf-8'><title>{html.escape(title)}</title><style>body{{font-family:system-ui;"
             "margin:24px}}.c{{display:inline-block;width:280px;margin:6px;font-size:12px;vertical-align:top}}img{{width:280px;"
             "border-radius:4px}}audio{{width:280px}}</style>",
             f"<h1>{html.escape(title)}</h1><p>{sum(len(v) for v in groups.values())} errors in {len(items)} clips</p>"]
    for (t, p), idx in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        parts.append(f"<h2>true <b>{html.escape(t)}</b> &rarr; predicted <b>{html.escape(p)}</b> ({len(idx)})</h2>")
        for i in sorted(idx, key=lambda i: -(conf[i] or 0))[:max_per_pair]:
            c = load(items[i], sr=16000)
            c = Clip(c.x[: int(max_seconds * c.sr)], c.sr, c.name)
            buf = io.BytesIO()
            render_spectrogram(c, width=280, height=90).save(buf, format="PNG")
            img = base64.b64encode(buf.getvalue()).decode("ascii")
            snd = base64.b64encode(wav_bytes(c.x, c.sr)).decode("ascii")
            cf = f" &middot; {conf[i]:.2f}" if conf[i] is not None else ""
            parts.append(f"<div class='c'><img src='data:image/png;base64,{img}'><audio controls src='data:audio/wav;base64,{snd}'>"
                         f"</audio><br>{html.escape(name_of(items[i], i))}{cf}</div>")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")
    return path
