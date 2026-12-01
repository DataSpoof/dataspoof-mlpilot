"""Image embeddings: one encoder over hand-crafted features, PyTorch backbones and ONNX models.

``ImageEncoder(model)``:

* ``"handcrafted"`` (default without PyTorch) - colour, texture, edge and HOG statistics,
  standardized; CPU-only, no download, good for duplicates, clustering and drift;
* any backbone from ``mlpilot.vision.backbones`` - ``"resnet50"``, ``"efficientnet_b0"``,
  ``"convnext_tiny"``, ``"vit_b_16"``, ``"swin_t"``, ``"dinov2"``, ``"clip"``, ``"siglip"``, ``"mae"``,
  ``"timm:<name>"``, ``"hf:<repo>"``; ``"auto"`` picks a light one on CPU and a stronger one on GPU;
* ``"onnx:<path>"`` - any ONNX image encoder run with ONNX Runtime (no PyTorch needed).

Batching, ``device="auto"`` (CUDA / Apple MPS / CPU), ``half=True`` mixed precision on GPU,
L2 normalization and an on-disk cache (``cache_dir=``) keyed by file content.
"""

from __future__ import annotations

from typing import Any

import hashlib
import sqlite3
from pathlib import Path

import numpy as np

from ._io import image_list, is_single, to_pil
from .backbones import IMAGENET_MEAN, IMAGENET_STD, create_backbone, device_of, preprocess_batch


def _has(module: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(module) is not None


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n == 0, 1.0, n)


def _key(model: str, item) -> str:
    h = hashlib.sha1(model.encode("utf-8"))
    if isinstance(item, str) and Path(item).exists():
        st = Path(item).stat()
        h.update(f"{Path(item).resolve()}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8"))
    else:
        h.update(np.asarray(to_pil(item).resize((64, 64))).tobytes())
    return h.hexdigest()


class _Cache:
    def __init__(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path / "image_embeddings.sqlite", check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS vec (key TEXT PRIMARY KEY, data BLOB)")

    def get(self, keys):
        out = {}
        for i in range(0, len(keys), 500):
            chunk = keys[i:i + 500]
            q = f"SELECT key, data FROM vec WHERE key IN ({','.join('?' * len(chunk))})"
            out.update({k: np.frombuffer(d, dtype=np.float32) for k, d in self.db.execute(q, chunk)})
        return out

    def put(self, items):
        self.db.executemany("INSERT OR REPLACE INTO vec VALUES (?, ?)",
                            [(k, np.asarray(v, dtype=np.float32).tobytes()) for k, v in items])
        self.db.commit()


def handcrafted_vectors(items, size: int = 64) -> np.ndarray:
    """Hand-crafted feature vectors (no deep learning) for a list of images."""
    from ..media.image import _hog, sharpness
    out = []
    for it in items:
        im = to_pil(it).resize((size, size))
        a = np.asarray(im, dtype=np.float32) / 255.0
        g = a @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        feats = [g.mean(), g.std(), sharpness(g * 255) / 1000.0]
        for c in range(3):
            ch = a[..., c]
            hist, _ = np.histogram(ch, bins=8, range=(0, 1))
            feats += [ch.mean(), ch.std(), *(hist / max(1, hist.sum()))]
        mx, mn = a.max(axis=2), a.min(axis=2)
        feats.append(float(np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0).mean()))
        gy, gx = np.gradient(g)
        feats.append(float((np.hypot(gx, gy) > 0.1).mean()))
        # coarse spatial layout: a 4x4 grid of mean colours
        grid = a.reshape(4, size // 4, 4, size // 4, 3).mean(axis=(1, 3)).ravel()
        feats += list(grid)
        feats += list(_hog(g, cells=4))
        out.append(np.asarray(feats, dtype=np.float64))
    return np.vstack(out) if out else np.zeros((0, 1))


class ImageEncoder:
    def __init__(self, model: str = "auto", *, pretrained: bool = True, device="auto", batch_size: int = 32,
                 normalize: bool = True, half: bool = False, cache_dir=None):
        if model == "auto" and not _has("torch"):
            model = "handcrafted"
        self.model, self.pretrained, self.device = model, pretrained, device
        self.batch_size, self.normalize, self.half = batch_size, normalize, half
        self._cache = _Cache(Path(cache_dir)) if cache_dir else None
        self._net: Any = None
        self._cfg: dict = {}
        self._session: Any = None
        self._scaler: Any = None
        self.dim: int | None = None

    def __repr__(self) -> str:
        return f"ImageEncoder({self.model!r})"

    @property
    def is_local(self) -> bool:
        return self.model == "handcrafted"

    def _load(self):
        if self.model.startswith("onnx:"):
            import onnxruntime as ort
            self._session = ort.InferenceSession(self.model[5:], providers=ort.get_available_providers())
            shape = self._session.get_inputs()[0].shape
            size = shape[-1] if isinstance(shape[-1], int) else 224
            self._cfg = {"size": size, "mean": IMAGENET_MEAN, "std": IMAGENET_STD}
            return
        import torch
        self._dev = device_of(self.device)
        net, dim, cfg = create_backbone(self.model, pretrained=self.pretrained, device=self.device)
        net = net.to(self._dev).eval()
        if self.half and self._dev == "cuda":
            net = net.half()
        self._net, self.dim, self._cfg = net, dim, cfg
        self._torch = torch

    def _encode_batch(self, items) -> np.ndarray:
        if self.model == "handcrafted":
            return handcrafted_vectors(items)
        if self._net is None and self._session is None:
            self._load()
        if self._session is not None:
            x = preprocess_batch(items, self._cfg).numpy() if _has("torch") else _np_preprocess(items, self._cfg)
            name = self._session.get_inputs()[0].name
            out = self._session.run(None, {name: x.astype(np.float32)})[0]
            return np.asarray(out, dtype=np.float64).reshape(len(items), -1)
        torch = self._torch
        x = preprocess_batch(items, self._cfg).to(self._dev)
        if self.half and self._dev == "cuda":
            x = x.half()
        with torch.no_grad():
            out = self._net(x)
        return out.float().cpu().numpy().astype(np.float64).reshape(len(items), -1)

    def encode(self, images) -> np.ndarray:
        """``(n, dim)`` vectors for a folder, glob, list of paths/URLs/PIL images, or one image."""
        single = is_single(images)
        items = image_list(images)
        if not items:
            return np.zeros((0, self.dim or 1))
        keys = [_key(self.model, it) for it in items] if self._cache else None
        cached = self._cache.get(list(set(keys))) if self._cache and keys else {}
        todo = [i for i in range(len(items)) if not keys or keys[i] not in cached]
        fresh: dict = {}
        for s in range(0, len(todo), self.batch_size):
            idx = todo[s:s + self.batch_size]
            vecs = self._encode_batch([items[i] for i in idx])
            for j, i in enumerate(idx):
                fresh[i] = vecs[j]
        if self._cache and keys:
            self._cache.put([(keys[i], v) for i, v in fresh.items()])
        rows = [fresh[i] if i in fresh else np.asarray(cached[keys[i]], dtype=np.float64) for i in range(len(items))]  # type: ignore[index]
        x = np.vstack(rows)
        if self.model == "handcrafted":
            # standardize with the statistics of the first call, so later calls are comparable
            if self._scaler is None:
                mu, sd = x.mean(axis=0), x.std(axis=0)
                self._scaler = (mu, np.where(sd < 1e-9, 1.0, sd))
            x = (x - self._scaler[0]) / self._scaler[1]
        self.dim = x.shape[1]
        if self.normalize:
            x = _l2(x)
        return x[0] if single and len(items) == 1 else x

    def fit(self, images) -> "ImageEncoder":
        """For ``handcrafted``: learn the standardization from a reference set (optional)."""
        self._scaler = None
        self.encode(images)
        return self


def _np_preprocess(items, cfg) -> np.ndarray:
    from PIL import ImageOps
    size = int(cfg.get("size", 224))
    arr = np.stack([np.asarray(ImageOps.fit(to_pil(i), (size, size)), dtype=np.float32) / 255.0 for i in items])
    arr = (arr - np.asarray(cfg["mean"], np.float32)) / np.asarray(cfg["std"], np.float32)
    return arr.transpose(0, 3, 1, 2)


def embed_images(images, model: str = "auto", **options) -> np.ndarray:
    """One-shot ``ImageEncoder(model).encode(images)``."""
    return ImageEncoder(model, **options).encode(images)
