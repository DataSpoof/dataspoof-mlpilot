"""Audio embeddings behind one interface, plus CLAP text-audio search and EnCodec compression.

``AudioEncoder(model)``:

* ``"handcrafted"`` (``"auto"``; pretrained models are only used when you name one) - MFCC / delta / spectral / pitch / loudness
  statistics, standardized; CPU, no download;
* ``"wav2vec2"``, ``"hubert"``, ``"wavlm"``, ``"whisper"`` (encoder), ``"ast"`` (Audio Spectrogram
  Transformer, AudioSet), ``"clap"``, ``"beats"`` (when available as a Hugging Face repo),
  ``"xlsr"`` (multilingual wav2vec2), or any ``"hf:<repo>"``; mean-pooled hidden states (``layer=`` picks
  a layer: middle layers carry more speaker / paralinguistic information);
* ``"onnx:<path>"`` - any ONNX audio encoder (input: float32 waveform ``(batch, samples)``).

Batches, ``device="auto"`` (CUDA / MPS / CPU), ``half=True`` on GPU, L2 normalization, and an on-disk cache.

Model downloads are explicit: ``prefetch(["wav2vec2", "clap"], cache_dir=...)`` downloads (optionally a
pinned ``revision``); ``offline=True`` (or ``HF_HUB_OFFLINE=1``) never touches the network.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from ..vision.backbones import as_tensor
from ._io import Clip, audio_list, load

PRESETS = {
    "wav2vec2": "facebook/wav2vec2-base", "wav2vec2-large": "facebook/wav2vec2-large-960h-lv60-self",
    "xlsr": "facebook/wav2vec2-xls-r-300m", "hubert": "facebook/hubert-base-ls960", "hubert-large": "facebook/hubert-large-ll60k",
    "wavlm": "microsoft/wavlm-base-plus", "wavlm-large": "microsoft/wavlm-large", "whisper": "openai/whisper-base",
    "whisper-small": "openai/whisper-small", "ast": "MIT/ast-finetuned-audioset-10-10-0.4593",
    "clap": "laion/clap-htsat-unfused", "clap-music": "laion/larger_clap_music_and_speech",
    "beats": "microsoft/BEATs-iter3", "encodec": "facebook/encodec_24khz",
}


def _has(m: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(m) is not None


def _device(device="auto") -> str:
    if device not in (None, "auto"):
        return str(device)
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def prefetch(models, *, cache_dir=None, revision: str | None = None) -> dict:
    """Download model files now (so later runs can be offline). Returns ``{model: local_path}``."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError("prefetch needs: pip install huggingface_hub") from exc
    out = {}
    for m in ([models] if isinstance(models, str) else models):
        repo = PRESETS.get(m, m.removeprefix("hf:"))
        out[m] = snapshot_download(repo, revision=revision, cache_dir=cache_dir)
    return out


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n == 0, 1, n)


def handcrafted_vector(c: Clip) -> np.ndarray:
    """Clip statistics: MFCC mean / std, delta std, spectral centroid / bandwidth / rolloff / flatness,
    zero-crossing rate, loudness, pitch."""
    from ..media.audio import spectral_features
    feats = spectral_features(c.x, c.sr, n_mfcc=20)
    vec = [v for k, v in sorted(feats.items()) if k != "duration"]
    from .speech import pitch_track
    f0 = pitch_track(c, hop=0.02) if c.duration >= 0.1 else np.zeros(1)
    v = f0[f0 > 0]
    vec += [float(np.log(v.mean())) if len(v) else 0.0, float(len(v) / max(1, len(f0))),
            float(np.log1p(c.duration))]
    return np.nan_to_num(np.asarray(vec, dtype=np.float64))


class _Cache:
    def __init__(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path / "audio_embeddings_f64.sqlite", check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS vec (key TEXT PRIMARY KEY, data BLOB)")

    def get(self, key):
        row = self.db.execute("SELECT data FROM vec WHERE key=?", (key,)).fetchone()
        return np.frombuffer(row[0], dtype=np.float64).copy() if row else None

    def put(self, key, v):
        self.db.execute("INSERT OR REPLACE INTO vec VALUES (?, ?)", (key, np.asarray(v, np.float64).tobytes()))
        self.db.commit()


class AudioEncoder:
    def __init__(self, model: str = "auto", *, layer: int | None = None, device="auto", batch_size: int = 8,
                 normalize: bool = True, half: bool = False, cache_dir=None, revision: str | None = None,
                 offline: bool | None = None, max_seconds: float = 30.0):
        if model == "auto":          # never an implicit download: name a model to use one
            model = "handcrafted"
        self.model, self.layer, self.device, self.batch_size = model, layer, device, batch_size
        self.normalize, self.half, self.revision, self.max_seconds = normalize, half, revision, max_seconds
        self.offline = offline if offline is not None else os.environ.get("HF_HUB_OFFLINE") == "1"
        self._cache = _Cache(Path(cache_dir)) if cache_dir else None
        self._net: Any = None
        self._fe: Any = None
        self._scaler: Any = None
        self.dim: int | None = None

    def __repr__(self) -> str:
        return f"AudioEncoder({self.model!r})"

    @property
    def sr(self) -> int:
        name = self.model.lower()
        return 48000 if "clap" in name else (24000 if "encodec" in name else 16000)

    def _load(self):
        if self.model.startswith("onnx:"):
            import onnxruntime as ort
            self._net = ort.InferenceSession(self.model[5:], providers=ort.get_available_providers())
            return
        try:
            import torch  # noqa: F401
            from transformers import AutoFeatureExtractor, AutoModel
        except ImportError as exc:
            raise ImportError(f"AudioEncoder('{self.model}') needs: pip install transformers torch "
                              "(or use 'handcrafted')") from exc
        repo = PRESETS.get(self.model, self.model.removeprefix("hf:"))
        kw = {"revision": self.revision, "local_files_only": self.offline}
        self._dev = _device(self.device)
        if "clap" in repo.lower():
            from transformers import ClapModel as HFClap
            from transformers import ClapProcessor
            self._fe = ClapProcessor.from_pretrained(repo, **kw)
            self._net = HFClap.from_pretrained(repo, **kw).to(self._dev).eval()
            self._kind = "clap"
        elif "whisper" in repo.lower():
            from transformers import WhisperFeatureExtractor, WhisperModel
            self._fe = WhisperFeatureExtractor.from_pretrained(repo, **kw)
            self._net = WhisperModel.from_pretrained(repo, **kw).get_encoder().to(self._dev).eval()
            self._kind = "whisper"
        else:
            self._fe = AutoFeatureExtractor.from_pretrained(repo, **kw)
            self._net = AutoModel.from_pretrained(repo, **kw).to(self._dev).eval()
            self._kind = "hf"
        if self.half and self._dev == "cuda":
            self._net = self._net.half()

    def _encode_one(self, c: Clip) -> np.ndarray:
        if self.model == "handcrafted":
            return handcrafted_vector(c)
        if self._net is None:
            self._load()
        x = c.x[: int(self.max_seconds * c.sr)]
        if self.model.startswith("onnx:"):
            name = self._net.get_inputs()[0].name
            out = self._net.run(None, {name: x[None].astype(np.float32)})[0]
            return np.asarray(out, dtype=np.float64).reshape(-1) if out.ndim <= 2 else out.mean(axis=1).reshape(-1)
        import torch
        with torch.no_grad():
            if self._kind == "clap":
                try:                                    # transformers >= 5 renamed audios= to audio=
                    inp = self._fe(audio=[x], sampling_rate=c.sr, return_tensors="pt").to(self._dev)
                except (TypeError, ValueError):
                    inp = self._fe(audios=[x], sampling_rate=c.sr, return_tensors="pt").to(self._dev)
                return as_tensor(self._net.get_audio_features(**inp))[0].float().cpu().numpy().astype(np.float64)
            inp = self._fe(x, sampling_rate=c.sr, return_tensors="pt").to(self._dev)
            if self._kind == "whisper":                 # the encoder expects exactly 2 x max_source_positions frames
                n_frames = 2 * int(self._net.config.max_source_positions)
                feats = inp["input_features"][..., :n_frames]
                if feats.shape[-1] < n_frames:
                    feats = torch.nn.functional.pad(feats, (0, n_frames - feats.shape[-1]))
                inp = {"input_features": feats}
            if self.half and self._dev == "cuda":
                inp = {k: v.half() if v.dtype == torch.float32 else v for k, v in inp.items()}
            out = self._net(**inp, output_hidden_states=self.layer is not None)
            h = out.hidden_states[self.layer] if self.layer is not None else out.last_hidden_state
            if self._kind == "whisper":                 # 30 s padded input: keep the frames that hold audio
                n = max(1, int(np.ceil(len(x) / c.sr * 50)))
                h = h[:, :n]
            return h.mean(dim=1)[0].float().cpu().numpy().astype(np.float64)

    def encode(self, audio) -> np.ndarray:
        """``(n, dim)`` vectors for a folder / glob / list of clips (or one clip -> ``(dim,)``)."""
        single = isinstance(audio, (Clip, tuple)) or (isinstance(audio, str) and Path(audio).is_file())
        items = audio_list(audio)
        rows = []
        for it in items:
            key = None
            if self._cache is not None:
                h = hashlib.sha1(self.model.encode())
                if isinstance(it, str) and Path(it).exists():
                    st = Path(it).stat()
                    h.update(f"{Path(it).resolve()}|{st.st_size}|{st.st_mtime_ns}".encode())
                else:
                    h.update(load(it, sr=self.sr).x.tobytes())
                key = h.hexdigest()
                hit = self._cache.get(key)
                if hit is not None:
                    rows.append(hit)
                    continue
            v = self._encode_one(load(it, sr=self.sr))
            if key is not None:
                self._cache.put(key, v)
            rows.append(v)
        if not rows:
            return np.zeros((0, self.dim or 1))
        X = np.vstack(rows)
        if self.model == "handcrafted":
            if self._scaler is None:
                mu, sd = X.mean(axis=0), X.std(axis=0)
                self._scaler = (mu, np.where(sd < 1e-9, 1.0, sd))
            X = (X - self._scaler[0]) / self._scaler[1]
        self.dim = X.shape[1]
        if self.normalize:
            X = _l2(X)
        return X[0] if single else X

    def fit(self, audio) -> "AudioEncoder":
        self._scaler = None
        self.encode(audio)
        return self


def embed_audio(audio, model: str = "auto", **options) -> np.ndarray:
    return AudioEncoder(model, **options).encode(audio)


class ClapModel:
    """CLAP (contrastive language-audio pre-training): zero-shot audio classification with any labels and
    text-to-audio search. ``ClapModel().zero_shot(clip, ["dog barking", "rain", "engine"])``."""

    def __init__(self, model: str = "laion/clap-htsat-unfused", *, device="auto", revision: str | None = None,
                 offline: bool | None = None):
        self.enc = AudioEncoder(model if model.startswith(("hf:", "laion")) else PRESETS.get(model, model), device=device,
                                revision=revision, offline=offline)
        self.enc.model = PRESETS.get(model, model)
        self.enc._load()

    def audio_embeddings(self, audio) -> np.ndarray:
        return np.atleast_2d(self.enc.encode(audio))

    def text_embeddings(self, texts) -> np.ndarray:
        import torch
        inp = self.enc._fe(text=list(texts), return_tensors="pt", padding=True).to(self.enc._dev)
        with torch.no_grad():
            e = as_tensor(self.enc._net.get_text_features(**inp)).float().cpu().numpy()
        return _l2(e.astype(np.float64))

    def zero_shot(self, audio, labels) -> dict:
        a = self.audio_embeddings([audio])[0]
        t = self.text_embeddings(labels)
        logits = 100 * t @ a
        p = np.exp(logits - logits.max())
        p /= p.sum()
        return {lab: float(v) for lab, v in zip(labels, p)}


class AudioIndex:
    """Similarity search over audio (any ``AudioEncoder``); with a ``ClapModel`` also text queries."""

    def __init__(self, audio, *, encoder=None):
        from ._io import name_of
        self.items = audio_list(audio)
        self.names = [name_of(it, i) for i, it in enumerate(self.items)]
        self.encoder = encoder if encoder is not None else AudioEncoder("handcrafted")
        if isinstance(self.encoder, str):
            self.encoder = AudioEncoder(self.encoder)
        self.vectors = (self.encoder.audio_embeddings(self.items) if isinstance(self.encoder, ClapModel)
                        else self.encoder.encode(self.items))

    def search(self, query, k: int = 5) -> list:
        """Most similar items to a clip (or, with CLAP, a text such as "glass breaking")."""
        if isinstance(query, str) and isinstance(self.encoder, ClapModel) and not Path(query).exists():
            q = self.encoder.text_embeddings([query])[0]
        elif isinstance(self.encoder, ClapModel):
            q = self.encoder.audio_embeddings([query])[0]
        else:
            q = np.atleast_2d(self.encoder.encode([query]))[0]
        sims = self.vectors @ q
        return [(self.names[i], round(float(sims[i]), 4)) for i in np.argsort(-sims)[:k]]

    def duplicates(self, threshold: float = 0.98) -> list:
        sims = self.vectors @ self.vectors.T
        iu = np.triu_indices(len(self.names), 1)
        return [(self.names[i], self.names[j], round(float(sims[i, j]), 4)) for i, j in zip(*iu) if sims[i, j] >= threshold]


def encodec_compress(audio, *, bandwidth: float = 6.0, model: str = "facebook/encodec_24khz", revision: str | None = None):
    """Neural audio compression with EnCodec: returns ``(codes, reconstructed Clip)`` at ``bandwidth`` kbps
    (1.5 / 3 / 6 / 12 / 24)."""
    try:
        import torch
        from transformers import AutoProcessor, EncodecModel
    except ImportError as exc:
        raise ImportError("encodec_compress needs: pip install transformers torch") from exc
    proc = AutoProcessor.from_pretrained(model, revision=revision or "main")
    net = EncodecModel.from_pretrained(model, revision=revision or "main").eval()
    c = load(audio, sr=proc.sampling_rate)
    inp = proc(raw_audio=c.x, sampling_rate=c.sr, return_tensors="pt")
    with torch.no_grad():
        enc = net.encode(inp["input_values"], inp["padding_mask"], bandwidth=bandwidth)
        dec = net.decode(enc.audio_codes, enc.audio_scales, inp["padding_mask"])[0]
    return enc.audio_codes.numpy(), Clip(dec[0, 0].numpy()[:len(c.x)], c.sr, c.name)
