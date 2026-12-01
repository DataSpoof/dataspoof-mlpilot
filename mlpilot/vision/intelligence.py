"""Visual content intelligence: what is in the images, how they are composed, how they group.

Per image (CPU, no model needed):

* ``complexity_score`` - edge density, gradient entropy, colourfulness, compressibility -> 0..1
* ``estimate_object_count`` - salient connected regions after background suppression
* ``background_analysis`` - border vs centre colour, background uniformity, foreground share
* ``composition_analysis`` - subject centroid, rule-of-thirds distance, subject cut off at an edge,
  empty headroom, tilted horizon
* ``detect_watermark`` - semi-transparent overlays and logos in corners / centre, text-like strokes
* ``detect_orientation`` - EXIF orientation, plus a heuristic for images stored rotated
  (bright sky at the side, vertical horizon); with CLIP, a zero-shot vote
* ``synthetic_likelihood`` - an *estimate* that an image is AI-generated (generator metadata,
  missing camera EXIF, spectral regularities); never proof

Across a dataset (with any ``ImageEncoder``): ``cluster_images`` (k chosen by silhouette),
``find_outliers`` (k-NN distance + isolation forest), ``ImageIndex`` (similarity search),
``semantic_tags`` (zero-shot concepts with CLIP).
"""

from __future__ import annotations

from typing import Any

import dataclasses
import io
import math

import numpy as np
import polars as pl

from ._io import gray, image_list, name_of, to_array, to_pil

_SIZE = 128


def _grad(g):
    gy, gx = np.gradient(g)
    return np.hypot(gx, gy), np.arctan2(gy, gx)


def complexity_score(image) -> dict:
    """Visual complexity (0 = flat, 1 = very busy) and the measures behind it."""
    a = to_array(image, (_SIZE, _SIZE))
    g = a @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    mag, ang = _grad(g)
    edges = float((mag > 0.08).mean())
    hist, _ = np.histogram(ang[mag > 0.05], bins=16, range=(-math.pi, math.pi))
    p = hist / max(1, hist.sum())
    orient_entropy = float(-(p[p > 0] * np.log2(p[p > 0])).sum() / 4.0) if hist.sum() else 0.0
    rg, yb = a[..., 0] - a[..., 1], 0.5 * (a[..., 0] + a[..., 1]) - a[..., 2]
    colourful = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))
    buf = io.BytesIO()
    to_pil(image).resize((_SIZE, _SIZE)).save(buf, format="JPEG", quality=75)
    compress = buf.tell() / (_SIZE * _SIZE * 3)
    score = 0.35 * min(1.0, edges / 0.35) + 0.25 * orient_entropy + 0.15 * min(1.0, colourful / 0.4) + \
        0.25 * min(1.0, compress / 0.15)
    return {"complexity": round(float(min(1.0, score)), 4), "edge_density": round(edges, 4),
            "orientation_entropy": round(orient_entropy, 4), "colourfulness": round(colourful, 4),
            "compressed_ratio": round(float(compress), 4)}


def saliency_map(image, size: int = _SIZE) -> np.ndarray:
    """Spectral-residual saliency (Hou & Zhang 2007): bright where something stands out."""
    g = gray(image, (size, size)).astype(np.float64)
    f = np.fft.fft2(g)
    log_amp = np.log(np.abs(f) + 1e-9)
    phase = np.angle(f)
    k = np.ones((3, 3)) / 9.0
    padded = np.pad(log_amp, 1, mode="wrap")
    smooth = sum(padded[i:i + size, j:j + size] * k[i, j] for i in range(3) for j in range(3))
    sal = np.abs(np.fft.ifft2(np.exp(log_amp - smooth + 1j * phase))) ** 2
    # blur and normalise
    for _ in range(3):
        sal = (np.roll(sal, 1, 0) + np.roll(sal, -1, 0) + np.roll(sal, 1, 1) + np.roll(sal, -1, 1) + sal) / 5
    sal -= sal.min()
    return sal / (sal.max() or 1.0)


def _foreground_mask(image, size: int = _SIZE) -> np.ndarray:
    """Pixels that differ from the border colour, or are salient."""
    a = to_array(image, (size, size))
    border = np.concatenate([a[:4].reshape(-1, 3), a[-4:].reshape(-1, 3), a[:, :4].reshape(-1, 3), a[:, -4:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    spread = float(np.median(np.abs(border - bg))) + 0.04
    dist = np.abs(a - bg).max(axis=2)
    sal = saliency_map(image, size)
    return (dist > 3 * spread) | (sal > 0.5)


def _components(mask: np.ndarray, min_size: int):
    """Connected components (4-neighbour) of a boolean mask: list of (size, (y0, x0, y1, x1), centroid)."""
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    out = []
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or seen[y, x]:
                continue
            stack, pix = [(y, x)], []
            seen[y, x] = True
            while stack:
                cy, cx = stack.pop()
                pix.append((cy, cx))
                for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            if len(pix) >= min_size:
                ys, xs = np.array(pix).T
                out.append((len(pix), (int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max())),
                            (float(ys.mean()), float(xs.mean()))))
    return out


def _cleanup(mask: np.ndarray) -> np.ndarray:
    """Morphological opening then closing with a 3x3 cross (removes specks, fills gaps)."""
    def erode(m):
        return m & np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1)

    def dilate(m):
        return m | np.roll(m, 1, 0) | np.roll(m, -1, 0) | np.roll(m, 1, 1) | np.roll(m, -1, 1)
    return erode(dilate(dilate(erode(mask))))


def estimate_object_count(image, *, min_share: float = 0.004) -> int:
    """Roughly how many distinct objects stand out from the background (0 for an empty scene).

    A heuristic (foreground connected components); use ``detect_objects`` for real counts."""
    size = 96
    mask = _cleanup(_foreground_mask(image, size))
    return len(_components(mask, max(4, int(min_share * size * size))))


def background_analysis(image) -> dict:
    """Background colour, uniformity (1 = plain studio background) and the foreground share."""
    a = to_array(image, (_SIZE, _SIZE))
    border = np.concatenate([a[:6].reshape(-1, 3), a[-6:].reshape(-1, 3), a[:, :6].reshape(-1, 3), a[:, -6:].reshape(-1, 3)])
    bg = border.mean(axis=0)
    uniformity = float(max(0.0, 1.0 - border.std(axis=0).mean() / 0.25))
    fg = _cleanup(_foreground_mask(image))
    centre = a[_SIZE // 4: 3 * _SIZE // 4, _SIZE // 4: 3 * _SIZE // 4].reshape(-1, 3).mean(axis=0)
    kind = "plain" if uniformity > 0.8 else ("simple" if uniformity > 0.55 else "cluttered")
    return {"background_rgb": [round(float(v), 3) for v in bg], "background_uniformity": round(uniformity, 4),
            "background": kind, "foreground_share": round(float(fg.mean()), 4),
            "subject_contrast": round(float(np.abs(centre - bg).mean()), 4)}


def composition_analysis(image) -> dict:
    """Where the subject is and common framing problems."""
    sal = saliency_map(image)
    fg = _cleanup(_foreground_mask(image))
    weight = sal * (0.5 + fg)
    total = float(weight.sum()) or 1.0
    ys, xs = np.mgrid[0:_SIZE, 0:_SIZE]
    cy, cx = float((weight * ys).sum() / total / _SIZE), float((weight * xs).sum() / total / _SIZE)
    thirds = min(math.hypot(cx - tx, cy - ty) for tx in (1 / 3, 2 / 3) for ty in (1 / 3, 2 / 3))
    issues = []
    edge = 3
    touching = [side for side, region in (("top", fg[:edge]), ("bottom", fg[-edge:]), ("left", fg[:, :edge]),
                                          ("right", fg[:, -edge:])) if region.mean() > 0.35]
    if touching and fg.mean() < 0.6:
        issues.append(f"subject cut off at the {'/'.join(touching)}")
    if math.hypot(cx - 0.5, cy - 0.5) > 0.3:
        issues.append("subject far from the centre")
    if fg.mean() < 0.03:
        issues.append("no clear subject")
    elif fg.mean() > 0.9:
        issues.append("subject fills the frame (too tight)")
    rows = np.where(fg.any(axis=1))[0]
    if rows.size and rows[0] > 0.35 * _SIZE:
        issues.append("large empty space above the subject")
    tilt = horizon_tilt(image)
    if tilt is not None and 2.0 < abs(tilt) < 20:
        issues.append(f"horizon tilted {tilt:+.1f} degrees")
    return {"subject_x": round(cx, 3), "subject_y": round(cy, 3), "rule_of_thirds_distance": round(thirds, 3),
            "subject_share": round(float(fg.mean()), 4), "horizon_tilt": tilt, "issues": issues}


def horizon_tilt(image) -> float | None:
    """Angle (degrees) of the dominant long straight edge near horizontal, or None (needs OpenCV)."""
    try:
        import cv2
    except ImportError:
        return None
    g = (gray(image, (256, 256)) * 255).astype(np.uint8)
    edges = cv2.Canny(g, 60, 160)
    lines = cv2.HoughLines(edges, 1, np.pi / 360, 110)
    if lines is None:
        return None
    angles = [90 - math.degrees(theta) for rho, theta in lines[:, 0] if abs(90 - math.degrees(theta)) < 25]
    return round(float(np.median(angles)), 2) if angles else None


# ── watermarks, orientation, synthetic images ───────────────────────────────

def detect_watermark(image) -> dict:
    """Likelihood (0..1) of a watermark / logo / caption overlay and where it is.

    Looks for compact clusters of thin, high-contrast strokes (text, logos) in the corners, along the
    bottom and at the centre, on top of otherwise smoother content."""
    g = gray(image, (256, 256))
    mag, _ = _grad(g)
    lap = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
    strokes = lap > 0.25
    base = float(strokes.mean()) + 1e-4
    regions = {"top_left": (slice(0, 64), slice(0, 96)), "top_right": (slice(0, 64), slice(158, 254)),
               "bottom_left": (slice(190, 254), slice(0, 96)), "bottom_right": (slice(190, 254), slice(158, 254)),
               "bottom": (slice(214, 254), slice(40, 214)), "centre": (slice(96, 158), slice(64, 190))}
    best, where = 0.0, None
    for name, (ys, xs) in regions.items():
        r = strokes[ys, xs]
        density = float(r.mean())
        rows = r.mean(axis=1)
        textlike = float((rows > 0.08).mean())            # text: many rows with strokes, in a band
        ratio = density / base
        score = min(1.0, max(0.0, (ratio - 1.8) / 4.0)) * (0.5 + 0.5 * min(1.0, textlike * 2))
        if name == "centre":
            score *= 0.6
        if score > best:
            best, where = score, name
    return {"watermark_score": round(best, 4), "location": where if best >= 0.3 else None,
            "watermark": best >= 0.5}


def repeated_overlay(images, *, sample: int = 200, threshold: float = 0.6) -> dict:
    """A watermark stamped on many images: pixels with the same strong edge in the same place.

    Returns ``{"found", "share_of_pixels", "bbox"}`` (bbox in 0..1 coordinates)."""
    items = image_list(images)[:sample]
    if len(items) < 5:
        return {"found": False, "share_of_pixels": 0.0, "bbox": None}
    acc = None
    for it in items:
        g = gray(it, (128, 128))
        e = _grad(g)[0] > 0.1
        acc = e.astype(np.float32) if acc is None else acc + e
    freq = acc / len(items)
    mask = freq >= threshold
    share = float(mask.mean())
    if share < 0.002:
        return {"found": False, "share_of_pixels": round(share, 5), "bbox": None}
    ys, xs = np.where(mask)
    return {"found": True, "share_of_pixels": round(share, 5),
            "bbox": [round(float(xs.min()) / 128, 3), round(float(ys.min()) / 128, 3),
                     round(float(xs.max() + 1) / 128, 3), round(float(ys.max() + 1) / 128, 3)]}


def detect_orientation(image, *, encoder=None) -> dict:
    """Is the image upright? ``{"exif_rotation", "suggested_rotation", "confidence"}``.

    ``exif_rotation``: what the camera recorded (``open_image`` already applies it).
    ``suggested_rotation`` (0/90/180/270, counter-clockwise to fix): from a CLIP zero-shot vote when
    ``encoder`` is a CLIP ``ZeroShotClassifier``, otherwise from sky / ground brightness."""
    from PIL import Image
    exif_rot = 0
    if isinstance(image, str):
        try:
            with Image.open(image) as im:
                o = im.getexif().get(274, 1)
            exif_rot = {3: 180, 6: 270, 8: 90}.get(o, 0)
        except Exception:     # noqa: BLE001
            exif_rot = 0
    if encoder is not None:
        pil = to_pil(image)
        cands = {r: pil.rotate(r, expand=True) for r in (0, 90, 180, 270)}
        scores = {r: encoder.score(im, ["an upright photo"])[0] for r, im in cands.items()}
        best = max(scores, key=lambda r: scores[r])
        conf = scores[best] - sorted(scores.values())[-2]
        return {"exif_rotation": exif_rot, "suggested_rotation": int(best), "confidence": round(float(conf), 4)}
    a = to_array(image, (96, 96))
    lum = a.mean(axis=2)
    blue = a[..., 2] - a[..., 0]
    sides = {0: (lum[:24].mean() + blue[:24].mean()), 180: (lum[-24:].mean() + blue[-24:].mean()),
             90: (lum[:, -24:].mean() + blue[:, -24:].mean()), 270: (lum[:, :24].mean() + blue[:, :24].mean())}
    best = max(sides, key=lambda k: sides[k])
    margin = float(sides[best] - sorted(sides.values())[-2])
    # only suggest a rotation when one side is clearly the "sky"
    suggestion = best if margin > 0.12 else 0
    return {"exif_rotation": exif_rot, "suggested_rotation": int(suggestion), "confidence": round(min(1.0, margin * 3), 4)}


_GENERATOR_MARKERS = ("stable diffusion", "midjourney", "dall-e", "dall·e", "novelai", "comfyui", "automatic1111",
                      "invokeai", "firefly", "imagen", "flux", "sdxl", "c2pa", "trainedalgorithmicmedia",
                      "made with ai", "ai generated", "parameters")


def synthetic_likelihood(image) -> dict:
    """An estimate (0..1) that an image is AI-generated, with the evidence. Not proof: heuristics can
    be fooled both ways; a dedicated detector model is more reliable."""
    from PIL import Image
    evidence, score = [], 0.0
    meta_text = ""
    if isinstance(image, str):
        try:
            with Image.open(image) as im:
                meta_text = " ".join(f"{k} {v if isinstance(v, str) else v[:2000].decode('latin-1')}"
                                     for k, v in (im.info or {}).items() if isinstance(v, (str, bytes)))
                exif = im.getexif()
                camera = exif.get(271) or exif.get(272)
                software = str(exif.get(305, ""))
                fmt = im.format
            meta_text += " " + software
            low = meta_text.lower()
            hits = [m for m in _GENERATOR_MARKERS if m in low]
            if hits:
                score += 0.7
                evidence.append(f"generator metadata: {', '.join(hits[:3])}")
            if not camera and fmt in ("PNG", "WEBP"):
                score += 0.1
                evidence.append("no camera make/model")
        except Exception:     # noqa: BLE001
            pass
    g = gray(image, (256, 256)).astype(np.float64)
    spec = np.log(np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean()))) + 1e-9)
    # periodic peaks away from the centre (upsampling artefacts of many generators)
    ring = spec.copy()
    ring[96:160, 96:160] = np.nan
    peaks = np.nanpercentile(ring, 99.9) - np.nanmedian(ring)
    if peaks > 7.5:
        score += 0.2
        evidence.append("periodic high-frequency peaks")
    # unusually little sensor noise for a photo
    from ..media.conditions import noise_sigma
    sigma = noise_sigma(g)
    if sigma < 0.002:
        score += 0.15
        evidence.append("almost no sensor noise")
    return {"synthetic_score": round(float(min(1.0, score)), 3), "evidence": evidence,
            "likely_synthetic": score >= 0.5}


# ── dataset level: clustering, outliers, search ──────────────────────────────

def _vectors(images, encoder):
    from .encoders import ImageEncoder
    if isinstance(images, np.ndarray) and images.ndim == 2 and encoder is None:
        return images
    enc = encoder if encoder is not None else ImageEncoder("auto")
    if isinstance(enc, str):
        enc = ImageEncoder(enc)
    return enc.encode(images if not isinstance(images, str) else image_list(images))


@dataclasses.dataclass
class ClusterResult:
    labels: np.ndarray
    k: int
    silhouette: float | None
    centers: np.ndarray
    representatives: list          # index of the image closest to each centre
    names: list

    def to_frame(self) -> pl.DataFrame:
        return pl.DataFrame({"image": self.names, "cluster": self.labels.tolist()})

    def sizes(self) -> dict:
        return dict(zip(*np.unique(self.labels, return_counts=True))) if len(self.labels) else {}

    def summary(self) -> str:
        sil = f", silhouette {self.silhouette:.3f}" if self.silhouette is not None else ""
        parts = ", ".join(f"#{int(k)}: {int(v)}" for k, v in self.sizes().items())
        return f"{self.k} visual clusters{sil} ({parts})"


def cluster_images(images, *, k: int | None = None, max_k: int = 12, encoder=None, seed: int = 0) -> ClusterResult:
    """Group images by visual content. ``k=None`` picks the number of clusters by silhouette."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    items = images if isinstance(images, np.ndarray) else image_list(images)
    x = _vectors(items, encoder)
    names = [name_of(it, i) for i, it in enumerate(items)] if not isinstance(items, np.ndarray) else list(range(len(x)))
    n = len(x)
    if n < 3:
        return ClusterResult(np.zeros(n, dtype=int), 1, None, x[:1], [0] if n else [], names)
    best: Any = None
    for kk in ([k] if k else range(2, max(3, min(max_k, n - 1)) + 1)):
        km = KMeans(n_clusters=kk, n_init=4, random_state=seed).fit(x)
        sil = float(silhouette_score(x, km.labels_)) if 1 < kk < n else None
        if best is None or (sil is not None and sil > (best[1] or -1)):
            best = (km, sil)
    km, sil = best
    reps = [int(np.argmin(np.linalg.norm(x - c, axis=1) + (km.labels_ != j) * 1e9)) for j, c in enumerate(km.cluster_centers_)]
    return ClusterResult(km.labels_, int(km.n_clusters), sil, km.cluster_centers_, reps, names)


def find_outliers(images, *, encoder=None, contamination: float = 0.02, k: int = 5, z_threshold: float = 2.5,
                  seed: int = 0) -> pl.DataFrame:
    """Images that look unlike the rest: ``image, outlier_score (0..1), distance_z, outlier`` sorted by score.

    An image is an outlier when its mean distance to its ``k`` nearest neighbours is ``z_threshold``
    robust standard deviations above the median (and in the top ``contamination`` share when that is stricter)."""
    from sklearn.ensemble import IsolationForest
    items = images if isinstance(images, np.ndarray) else image_list(images)
    x = _vectors(items, encoder)
    names = [name_of(it, i) for i, it in enumerate(items)] if not isinstance(items, np.ndarray) else list(range(len(x)))
    n = len(x)
    if n < 4:
        return pl.DataFrame({"image": names, "outlier_score": [0.0] * n, "outlier": [False] * n})
    d = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=2) if n <= 3000 else None
    if d is not None:
        np.fill_diagonal(d, np.inf)
        knn = np.sort(d, axis=1)[:, :min(k, n - 1)].mean(axis=1)
    else:
        from sklearn.neighbors import NearestNeighbors
        nn = NearestNeighbors(n_neighbors=min(k + 1, n)).fit(x)
        knn = nn.kneighbors(x)[0][:, 1:].mean(axis=1)
    iso = -IsolationForest(random_state=seed, contamination="auto").fit(x).score_samples(x)
    rank = lambda v: (np.argsort(np.argsort(v)) + 1) / len(v)  # noqa: E731
    score = 0.6 * rank(knn) + 0.4 * rank(iso)
    # robust z-score of the k-NN distance decides who is an outlier
    med = np.median(knn)
    mad = np.median(np.abs(knn - med)) or 1e-9
    z = (knn - med) / (1.4826 * mad)
    cut = max(z_threshold, min(float(np.quantile(z, 1 - contamination)), 2 * z_threshold))
    flag = z >= cut
    return pl.DataFrame({"image": names, "outlier_score": np.round(score, 4), "distance_z": np.round(z, 3),
                         "outlier": flag}).sort("outlier_score", descending=True)


class ImageIndex:
    """Visual similarity search over a collection (cosine on embeddings; FAISS used when installed)."""

    def __init__(self, images, *, encoder=None, ids=None):
        from .encoders import ImageEncoder
        self.items = image_list(images)
        self.encoder = encoder if encoder is not None else ImageEncoder("auto")
        if isinstance(self.encoder, str):
            self.encoder = ImageEncoder(self.encoder)
        self.vectors = self.encoder.encode(self.items)
        self.ids = list(ids) if ids is not None else [name_of(it, i) for i, it in enumerate(self.items)]
        self._faiss = None
        try:
            import faiss   # type: ignore[import-not-found]
            self._faiss = faiss.IndexFlatIP(self.vectors.shape[1])
            self._faiss.add(self.vectors.astype(np.float32))
        except ImportError:
            pass

    def search(self, query, k: int = 5) -> list:
        """``[(id, similarity)]`` of the ``k`` most similar images to a query image (or a vector)."""
        q = np.asarray(query, dtype=np.float64) if isinstance(query, np.ndarray) and query.ndim == 1 else \
            np.atleast_2d(self.encoder.encode([query]))[0]
        q = q / (np.linalg.norm(q) or 1.0)
        if self._faiss is not None:
            sims, idx = self._faiss.search(q[None].astype(np.float32), min(k, len(self.ids)))
            return [(self.ids[i], round(float(s), 4)) for s, i in zip(sims[0], idx[0])]
        sims = self.vectors @ q
        top = np.argsort(-sims)[:k]
        return [(self.ids[i], round(float(sims[i]), 4)) for i in top]

    def duplicates(self, threshold: float = 0.95) -> pl.DataFrame:
        """Pairs of visually near-identical images (cosine >= threshold)."""
        sims = self.vectors @ self.vectors.T
        iu = np.triu_indices(len(self.ids), 1)
        mask = sims[iu] >= threshold
        return pl.DataFrame({"a": [self.ids[i] for i in iu[0][mask]], "b": [self.ids[j] for j in iu[1][mask]],
                             "similarity": np.round(sims[iu][mask], 4)}).sort("similarity", descending=True)


def analyze_content(images, *, watermark: bool = True, synthetic: bool = True) -> pl.DataFrame:
    """Per-image content analysis: complexity, object estimate, background, composition, orientation,
    watermark and synthetic likelihood - one row per image."""
    rows = []
    for i, it in enumerate(image_list(images)):
        row: dict = {"image": name_of(it, i)}
        try:
            row.update(complexity_score(it))
            row["object_estimate"] = estimate_object_count(it)
            bg = background_analysis(it)
            row.update({k: bg[k] for k in ("background", "background_uniformity", "foreground_share")})
            comp = composition_analysis(it)
            row.update({"subject_x": comp["subject_x"], "subject_y": comp["subject_y"],
                        "composition_issues": "; ".join(comp["issues"]) or None})
            ori = detect_orientation(it)
            row["suggested_rotation"] = ori["suggested_rotation"]
            if watermark:
                row["watermark_score"] = detect_watermark(it)["watermark_score"]
            if synthetic:
                row["synthetic_score"] = synthetic_likelihood(it)["synthetic_score"]
            row["error"] = None
        except Exception as exc:      # noqa: BLE001 - unreadable file
            row["error"] = f"{type(exc).__name__}: {exc}"[:200]
        rows.append(row)
    return pl.DataFrame(rows)
