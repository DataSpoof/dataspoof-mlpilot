"""Image input helpers: paths, URLs, PIL images and arrays all become RGB PIL images."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from ..media.image import IMAGE_EXTS, _paths, _pil, open_image


def is_url(x) -> bool:
    return isinstance(x, str) and x.lower().startswith(("http://", "https://"))


def fetch(url: str, cache_dir=None) -> str:
    """Download an image URL once into a local cache and return the file path."""
    import urllib.request
    cache = Path(cache_dir or Path.home() / ".cache" / "mlpilot" / "images")
    cache.mkdir(parents=True, exist_ok=True)
    suffix = Path(url.split("?")[0]).suffix.lower()
    path = cache / (hashlib.sha1(url.encode("utf-8")).hexdigest() + (suffix if suffix in IMAGE_EXTS else ".img"))
    if not path.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "mlpilot-vision"})
        with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 - the caller passed this URL
            tmp = path.with_suffix(".partial")
            tmp.write_bytes(resp.read())
            tmp.replace(path)
    return str(path)


def to_pil(image, mode: str = "RGB"):
    """PIL image, path, URL or HxW(xC) array (uint8 or 0-1 float) -> PIL image in ``mode``."""
    Image, _ = _pil()
    if isinstance(image, Image.Image):
        return image.convert(mode) if mode and image.mode != mode else image
    if isinstance(image, (str, Path)):
        path = fetch(str(image)) if is_url(image) else image
        return open_image(path, mode)
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[..., 0]
    return Image.fromarray(arr).convert(mode) if mode else Image.fromarray(arr)


def to_array(image, size=None, mode: str = "RGB") -> np.ndarray:
    """Float RGB array in [0, 1], optionally resized to ``size=(w, h)``."""
    Image, _ = _pil()
    im = to_pil(image, mode)
    if size is not None:
        im = im.resize(tuple(size), Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


def gray(image, size=None) -> np.ndarray:
    a = to_array(image, size)
    return a @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def image_list(source) -> list:
    """Paths (folders, globs, lists, URLs) or in-memory images -> a flat list of items."""
    Image, _ = _pil()
    if isinstance(source, np.ndarray):
        return list(source) if source.ndim == 4 else [source]
    if isinstance(source, Image.Image):
        return [source]
    if isinstance(source, (str, Path)):
        if is_url(source):
            return [str(source)]
        return _paths(source)
    out = []
    for x in source:
        out.append(str(x) if isinstance(x, Path) else x)
    return out


def name_of(item, i: int) -> str:
    return item if isinstance(item, str) else f"<image {i}>"


def is_single(x) -> bool:
    """True for one image (a file path, URL, PIL image or HxW(xC) array), False for collections."""
    if isinstance(x, (list, tuple)):
        return False
    if isinstance(x, np.ndarray):
        return x.ndim in (2, 3)
    if isinstance(x, (str, Path)):
        return is_url(str(x)) or Path(str(x)).is_file()
    return True


def readable(items) -> list:
    """The items that open as images (unreadable files are skipped; the quality report lists them)."""
    out = []
    for it in items:
        try:
            to_pil(it).size
            out.append(it)
        except Exception:      # noqa: BLE001
            continue
    return out


def thumb_signature(item, size: int = 16) -> np.ndarray:
    """A small normalized grey thumbnail used to confirm near-duplicates found by hashing."""
    g = gray(item, (size, size)).ravel().astype(np.float64)
    g = g - g.mean()
    return g / (np.linalg.norm(g) or 1.0)
