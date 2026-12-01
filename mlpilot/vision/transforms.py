"""Advanced image preparation and augmentation.

Restoration: ``super_resolve`` (OpenCV DNN super-resolution models when given, else Lanczos +
detail enhancement), ``deblur`` (Wiener / Richardson-Lucy deconvolution with an estimated or given
blur), ``inpaint`` (fill a masked region), ``remove_background`` (rembg when installed, else
OpenCV GrabCut), ``alpha_matte`` (soft foreground alpha), ``correct_perspective`` (find a document /
sign quadrilateral and flatten it), ``undistort`` (radial lens distortion).

Normalization and domain adaptation: ``normalize_color`` (grey-world, Reinhard colour transfer to a
reference, histogram matching), ``fourier_domain_adaptation`` (swap low-frequency amplitude with a
target-domain image).

Training augmentation (numpy / PIL, framework-free): ``mixup``, ``cutmix``, ``random_erasing``,
``mosaic`` (4 images, boxes moved with them); ``tta_predict`` for test-time augmentation; and
``albumentations_pipeline`` / ``kornia_pipeline`` adapters when those libraries are installed.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._io import to_array, to_pil


def _cv2():
    try:
        import cv2
    except ImportError as exc:
        raise ImportError('This operation needs OpenCV: pip install "dataspoof-mlpilot[vision]"') from exc
    return cv2


def _u8(a):
    from PIL import Image
    return Image.fromarray(np.clip(np.asarray(a) * (255 if np.asarray(a).max() <= 1.0 else 1), 0, 255).astype(np.uint8))


# ── restoration ──────────────────────────────────────────────────────────────

def super_resolve(image, *, scale: int = 2, model_path: str | None = None, model: str = "espcn"):
    """Upscale ``scale`` times. With ``model_path`` (an OpenCV dnn_superres ``.pb`` such as ESPCN_x2.pb or
    EDSR_x4.pb) a learned model is used; otherwise Lanczos resampling plus edge-aware sharpening."""
    from PIL import Image, ImageFilter
    im = to_pil(image)
    if model_path:
        cv2 = _cv2()
        sr = cv2.dnn_superres.DnnSuperResImpl_create()
        sr.readModel(model_path)
        sr.setModel(model, scale)
        out = sr.upsample(np.asarray(im)[:, :, ::-1])
        return Image.fromarray(out[:, :, ::-1])
    up = im.resize((im.width * scale, im.height * scale), Image.Resampling.LANCZOS)
    return up.filter(ImageFilter.UnsharpMask(radius=1.2 * scale, percent=60, threshold=2))


def _psf_motion(length: int, angle: float, size: int) -> np.ndarray:
    k = np.zeros((size, size))
    c = size // 2
    t = np.deg2rad(angle)
    for s in np.linspace(-length / 2, length / 2, max(2, length * 2)):
        x, y = int(round(c + s * np.cos(t))), int(round(c - s * np.sin(t)))
        if 0 <= x < size and 0 <= y < size:
            k[y, x] = 1
    return k / k.sum()


def _psf_gauss(sigma: float, size: int) -> np.ndarray:
    ax = np.arange(size) - size // 2
    g = np.exp(-(ax[:, None] ** 2 + ax[None, :] ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def deblur(image, *, kind: str = "gaussian", sigma: float = 1.5, length: int = 9, angle: float = 0.0,
           method: str = "wiener", balance: float = 0.01, iterations: int = 20):
    """Deconvolve a blurred image. ``kind``: ``gaussian`` (out of focus, ``sigma``) or ``motion`` (``length``
    pixels at ``angle`` degrees). ``method``: ``wiener`` (fast) or ``richardson_lucy`` (iterative)."""
    a = to_array(image).astype(np.float64)
    size = int(max(3, (6 * sigma if kind == "gaussian" else length + 2)) // 2 * 2 + 1)
    psf = _psf_gauss(sigma, size) if kind == "gaussian" else _psf_motion(length, angle, size)
    h, w = a.shape[:2]
    pad = np.zeros((h, w))
    pad[:size, :size] = psf
    pad = np.roll(pad, (-(size // 2), -(size // 2)), axis=(0, 1))
    H = np.fft.fft2(pad)
    out = np.empty_like(a)
    for c in range(a.shape[2]):
        ch = a[..., c]
        if method == "wiener":
            G = np.fft.fft2(ch)
            out[..., c] = np.real(np.fft.ifft2(G * np.conj(H) / (np.abs(H) ** 2 + balance)))
        else:
            est = np.full_like(ch, 0.5)
            for _ in range(iterations):
                conv = np.real(np.fft.ifft2(np.fft.fft2(est) * H))
                ratio = ch / np.maximum(conv, 1e-6)
                est = est * np.real(np.fft.ifft2(np.fft.fft2(ratio) * np.conj(H)))
            out[..., c] = est
    return _u8(np.clip(out, 0, 1))


def inpaint(image, mask, *, radius: int = 5, method: str = "telea"):
    """Fill the pixels where ``mask`` is true (damage, scratches, removed objects or watermarks)."""
    cv2 = _cv2()
    from PIL import Image
    im = np.asarray(to_pil(image))[:, :, ::-1].copy()
    m = (np.asarray(mask) > 0).astype(np.uint8) * 255
    if m.shape != im.shape[:2]:
        m = np.asarray(Image.fromarray(m).resize((im.shape[1], im.shape[0]), Image.Resampling.NEAREST))
    flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
    return Image.fromarray(cv2.inpaint(im, m, radius, flag)[:, :, ::-1])


def remove_background(image, *, method: str = "auto", rect=None, iterations: int = 5):
    """The subject on a transparent background (RGBA). ``method``: ``rembg`` (U^2-Net, best; needs
    ``pip install rembg``), ``grabcut`` (OpenCV, no download) or ``auto``."""
    from PIL import Image
    im = to_pil(image)
    if method in ("auto", "rembg"):
        try:
            import rembg   # type: ignore[import-not-found]
            return rembg.remove(im)
        except ImportError:
            if method == "rembg":
                raise ImportError("method='rembg' needs: pip install rembg") from None
    alpha = alpha_matte(im, rect=rect, iterations=iterations)
    rgba = im.convert("RGBA")
    rgba.putalpha(Image.fromarray((alpha * 255).astype(np.uint8)))
    return rgba


def alpha_matte(image, *, rect=None, iterations: int = 5, feather: int = 4) -> np.ndarray:
    """Soft foreground alpha (0..1, HxW): GrabCut segmentation refined with a guided filter at the edges."""
    cv2 = _cv2()
    im = np.asarray(to_pil(image))[:, :, ::-1].copy()
    h, w = im.shape[:2]
    rect = tuple(rect) if rect is not None else (max(1, w // 20), max(1, h // 20), w - 2 * max(1, w // 20), h - 2 * max(1, h // 20))
    mask = np.zeros((h, w), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(im, mask, rect, bgd, fgd, iterations, cv2.GC_INIT_WITH_RECT)
    hard = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
    guide = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    r, eps = max(1, feather), 1e-3
    mean = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1))  # noqa: E731
    mi, mp = mean(guide), mean(hard)
    a = (mean(guide * hard) - mi * mp) / (mean(guide * guide) - mi * mi + eps)
    b = mp - a * mi
    return np.clip(mean(a) * guide + mean(b), 0, 1)


def find_quadrilateral(image):
    """Corners (tl, tr, br, bl) of the largest four-sided shape (a document, screen, sign), or None."""
    cv2 = _cv2()
    im = np.asarray(to_pil(image))
    g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(g, 50, 150), np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    area = im.shape[0] * im.shape[1]
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.contourArea(approx) > 0.1 * area:
            pts = approx.reshape(4, 2).astype(np.float32)
            s, d = pts.sum(axis=1), np.diff(pts, axis=1)[:, 0]
            return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]])
    return None


def correct_perspective(image, corners=None):
    """Flatten a photographed document / sign / screen to a front-on view (corners found automatically)."""
    cv2 = _cv2()
    from PIL import Image
    im = np.asarray(to_pil(image))
    q = np.asarray(corners, dtype=np.float32) if corners is not None else find_quadrilateral(im)
    if q is None:
        return to_pil(image)
    tl, tr, br, bl = q
    w = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(q.astype(np.float32), dst)
    return Image.fromarray(cv2.warpPerspective(im, M, (w, h)))


def undistort(image, *, k1: float = -0.2, k2: float = 0.0, camera_matrix=None, dist_coeffs=None):
    """Remove radial lens distortion (barrel ``k1 < 0``, pincushion ``k1 > 0``); pass a calibrated
    ``camera_matrix`` and ``dist_coeffs`` (from ``cv2.calibrateCamera``) when you have them."""
    cv2 = _cv2()
    from PIL import Image
    im = np.asarray(to_pil(image))
    h, w = im.shape[:2]
    K = np.asarray(camera_matrix, float) if camera_matrix is not None else np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], float)
    D = np.asarray(dist_coeffs, float) if dist_coeffs is not None else np.array([k1, k2, 0, 0, 0], float)
    return Image.fromarray(cv2.undistort(im, K, D))


# ── colour normalization and domain adaptation ───────────────────────────────

def _lab(a):
    cv2 = _cv2()
    return cv2.cvtColor((np.clip(a, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)


def normalize_color(image, *, method: str = "grayworld", reference=None):
    """``grayworld`` (remove colour casts), ``reinhard`` (match the colour statistics of ``reference`` in
    Lab space - for stain / camera normalization) or ``histogram`` (match each channel's histogram)."""
    a = to_array(image)
    if method == "grayworld":
        means = a.reshape(-1, 3).mean(axis=0)
        return _u8(np.clip(a * (means.mean() / np.maximum(means, 1e-6)), 0, 1))
    if reference is None:
        raise ValueError(f"method='{method}' needs a reference image")
    r = to_array(reference)
    if method == "reinhard":
        cv2 = _cv2()
        src, ref = _lab(a), _lab(r)
        out = (src - src.reshape(-1, 3).mean(0)) / (src.reshape(-1, 3).std(0) + 1e-6) * ref.reshape(-1, 3).std(0) + ref.reshape(-1, 3).mean(0)
        rgb = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
        return to_pil(rgb)
    if method == "histogram":
        out = np.empty_like(a)
        for c in range(3):
            s, rr = a[..., c].ravel(), r[..., c].ravel()
            s_vals, s_idx, s_cnt = np.unique(s, return_inverse=True, return_counts=True)
            r_vals, r_cnt = np.unique(rr, return_counts=True)
            s_q, r_q = np.cumsum(s_cnt) / s.size, np.cumsum(r_cnt) / rr.size
            out[..., c] = np.interp(s_q, r_q, r_vals)[s_idx].reshape(a.shape[:2])
        return _u8(out)
    raise ValueError("method must be grayworld, reinhard or histogram")


def fourier_domain_adaptation(image, target, *, beta: float = 0.01):
    """FDA (Yang & Soatto 2020): give ``image`` the low-frequency "style" (lighting, colour, texture
    statistics) of a ``target``-domain image while keeping its content."""
    a = to_array(image)
    t = to_array(target, size=to_pil(image).size)
    out = np.empty_like(a)
    h, w = a.shape[:2]
    b = max(1, int(min(h, w) * beta))
    for c in range(3):
        fa, ft = np.fft.fftshift(np.fft.fft2(a[..., c])), np.fft.fftshift(np.fft.fft2(t[..., c]))
        amp, pha = np.abs(fa), np.angle(fa)
        cy, cx = h // 2, w // 2
        amp[cy - b:cy + b, cx - b:cx + b] = np.abs(ft)[cy - b:cy + b, cx - b:cx + b]
        out[..., c] = np.real(np.fft.ifft2(np.fft.ifftshift(amp * np.exp(1j * pha))))
    return _u8(np.clip(out, 0, 1))


# ── training augmentation ────────────────────────────────────────────────────

def mixup(a, b, *, alpha: float = 0.4, label_a=None, label_b=None, seed: int = 0):
    """Blend two images; returns ``(image, lam)`` or ``(image, mixed_label_vector)`` when labels are vectors."""
    rng = np.random.default_rng(seed)
    lam = float(rng.beta(alpha, alpha))
    x = lam * to_array(a) + (1 - lam) * to_array(b, size=to_pil(a).size)
    if label_a is not None and label_b is not None:
        return _u8(x), lam * np.asarray(label_a, float) + (1 - lam) * np.asarray(label_b, float)
    return _u8(x), lam


def cutmix(a, b, *, alpha: float = 1.0, label_a=None, label_b=None, seed: int = 0):
    """Paste a random box of ``b`` into ``a``; the label weight follows the pasted area."""
    rng = np.random.default_rng(seed)
    lam = float(rng.beta(alpha, alpha))
    x, y = to_array(a).copy(), to_array(b, size=to_pil(a).size)
    h, w = x.shape[:2]
    rh, rw = int(h * np.sqrt(1 - lam)), int(w * np.sqrt(1 - lam))
    cy, cx = int(rng.integers(0, h)), int(rng.integers(0, w))
    y0, y1, x0, x1 = max(0, cy - rh // 2), min(h, cy + rh // 2), max(0, cx - rw // 2), min(w, cx + rw // 2)
    x[y0:y1, x0:x1] = y[y0:y1, x0:x1]
    lam = 1 - (y1 - y0) * (x1 - x0) / (h * w)
    if label_a is not None and label_b is not None:
        return _u8(x), lam * np.asarray(label_a, float) + (1 - lam) * np.asarray(label_b, float)
    return _u8(x), lam


def random_erasing(image, *, area=(0.02, 0.25), aspect=(0.3, 3.3), value: str = "random", seed: int = 0):
    """Erase a random rectangle (noise, mean colour or black): trains robustness to occlusion."""
    rng = np.random.default_rng(seed)
    x = to_array(image).copy()
    h, w = x.shape[:2]
    for _ in range(10):
        s = rng.uniform(*area) * h * w
        r = np.exp(rng.uniform(np.log(aspect[0]), np.log(aspect[1])))
        eh, ew = int(np.sqrt(s * r)), int(np.sqrt(s / r))
        if 0 < eh < h and 0 < ew < w:
            y0, x0 = int(rng.integers(0, h - eh)), int(rng.integers(0, w - ew))
            fill = rng.random((eh, ew, 3)) if value == "random" else (x.reshape(-1, 3).mean(0) if value == "mean" else 0)
            x[y0:y0 + eh, x0:x0 + ew] = fill
            break
    return _u8(x)


def mosaic(images, boxes=None, *, size: int = 640, seed: int = 0):
    """Four images in a 2x2 mosaic around a random centre (YOLO-style). ``boxes``: per image a list of
    ``{"box": [x1,y1,x2,y2], "label"}``; returned shifted, scaled and clipped to the mosaic."""
    from PIL import Image
    rng = np.random.default_rng(seed)
    ims = [to_pil(i) for i in list(images)[:4]]
    while len(ims) < 4:
        ims.append(ims[len(ims) % max(1, len(ims))])
    cx, cy = int(rng.uniform(0.3, 0.7) * size), int(rng.uniform(0.3, 0.7) * size)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    regions = [(0, 0, cx, cy), (cx, 0, size, cy), (0, cy, cx, size), (cx, cy, size, size)]
    out_boxes: list = []
    for k, (im, (x0, y0, x1, y1)) in enumerate(zip(ims, regions)):
        rw, rh = x1 - x0, y1 - y0
        if rw <= 0 or rh <= 0:
            continue
        scale = max(rw / im.width, rh / im.height)
        nw, nh = int(im.width * scale) + 1, int(im.height * scale) + 1
        resized = im.resize((nw, nh), Image.Resampling.BILINEAR)
        ox, oy = (nw - rw) // 2, (nh - rh) // 2
        canvas.paste(resized.crop((ox, oy, ox + rw, oy + rh)), (x0, y0))
        for d in (boxes[k] if boxes is not None and k < len(boxes) else []):
            bx = [d["box"][0] * scale - ox + x0, d["box"][1] * scale - oy + y0, d["box"][2] * scale - ox + x0,
                  d["box"][3] * scale - oy + y0]
            cb = [max(x0, bx[0]), max(y0, bx[1]), min(x1, bx[2]), min(y1, bx[3])]
            if cb[2] - cb[0] > 2 and cb[3] - cb[1] > 2:
                out_boxes.append({"box": [round(v, 1) for v in cb], "label": d["label"]})
    return canvas, out_boxes


def tta_predict(predict_proba, images, *, transforms=("identity", "hflip", "crop")) -> np.ndarray:
    """Test-time augmentation: average ``predict_proba`` over flipped / cropped / brightened copies."""
    from PIL import Image, ImageEnhance, ImageOps

    from ._io import image_list
    items = [to_pil(i) for i in image_list(images)]
    ops = {"identity": lambda im: im, "hflip": lambda im: im.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
           "vflip": lambda im: im.transpose(Image.Transpose.FLIP_TOP_BOTTOM),
           "crop": lambda im: ImageOps.crop(im, border=(im.width // 12)).resize(im.size),
           "bright": lambda im: ImageEnhance.Brightness(im).enhance(1.15),
           "dark": lambda im: ImageEnhance.Brightness(im).enhance(0.85)}
    total: Any = None
    for t in transforms:
        p = predict_proba([ops[t](im) for im in items])
        p = p.to_numpy() if hasattr(p, "to_numpy") else np.asarray(p)
        total = p if total is None else total + p
    return np.asarray(total) / len(transforms)


def albumentations_pipeline(transforms, **compose_kw):
    """Wrap an Albumentations transform list as ``fn(PIL image) -> PIL image`` (``pip install albumentations``)."""
    try:
        import albumentations as A   # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError("albumentations_pipeline needs: pip install albumentations") from exc
    comp = A.Compose(list(transforms), **compose_kw)

    def apply(image, **targets):
        out = comp(image=np.asarray(to_pil(image)), **targets)
        return (to_pil(out["image"]), out) if targets else to_pil(out["image"])
    return apply


def kornia_pipeline(*augmentations):
    """Wrap Kornia GPU augmentations as ``fn(tensor batch) -> tensor batch`` (``pip install kornia``)."""
    try:
        import kornia.augmentation as K   # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError("kornia_pipeline needs: pip install kornia") from exc
    return K.AugmentationSequential(*augmentations)
