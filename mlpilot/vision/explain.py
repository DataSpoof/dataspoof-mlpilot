"""Visual explanations: which image regions drove a prediction.

* ``gradcam(model, image)`` - Grad-CAM on the last convolutional layer of a ``VisionClassifier``
  (CNNs: ResNet, EfficientNet, MobileNet, ConvNeXt ...);
* ``saliency(model, image)`` - input-gradient saliency (any PyTorch classifier, ViTs included),
  optionally SmoothGrad (``samples=``);
* ``occlusion_map(predict_proba, image)`` - model-agnostic: slide a grey patch and measure the drop
  in the predicted class's probability; works with *any* model, including CPU AutoML pipelines;
* ``overlay(image, heatmap)`` - the heatmap blended on the image (a PIL image to save or show);
* ``explain(model, images, method=...)`` - batches of the above, returning ``Explanation`` objects.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from ._io import image_list, to_pil


@dataclasses.dataclass
class Explanation:
    image: object
    heatmap: np.ndarray            # HxW in [0, 1], same size as the image
    label: str
    score: float
    method: str

    def overlay(self, alpha: float = 0.45):
        return overlay(self.image, self.heatmap, alpha=alpha)

    def save(self, path, alpha: float = 0.45):
        self.overlay(alpha).save(path)
        return path


def _resize_map(m: np.ndarray, size) -> np.ndarray:
    from PIL import Image
    m = np.asarray(m, dtype=np.float32)
    m = m - m.min()
    m = m / (m.max() or 1.0)
    return np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize(size, Image.Resampling.BILINEAR),
                      dtype=np.float32) / 255.0


def overlay(image, heatmap, *, alpha: float = 0.45):
    """Blend a [0, 1] heatmap (jet-like colours) over the image."""
    from PIL import Image
    im = to_pil(image)
    h = _resize_map(heatmap, im.size)
    r = np.clip(1.5 - np.abs(4 * h - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * h - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * h - 1), 0, 1)
    colour = (np.stack([r, g, b], axis=2) * 255).astype(np.float32)
    base = np.asarray(im, dtype=np.float32)
    return Image.fromarray(np.clip((1 - alpha) * base + alpha * colour, 0, 255).astype(np.uint8))


def _target_layer(net):
    import torch
    convs = [m for m in net.modules() if isinstance(m, torch.nn.Conv2d)]
    if not convs:
        raise ValueError("Grad-CAM needs a convolutional backbone; use saliency() or occlusion_map() for transformers")
    return convs[-1]


def _class_index(model, label):
    if label is None:
        return None
    return model.classes_.index(str(label)) if not isinstance(label, int) else label


def gradcam(model, image, *, label=None, layer=None) -> Explanation:
    """Grad-CAM heatmap for ``label`` (default: the predicted class)."""
    import torch

    from .backbones import preprocess_batch
    net = model.net_.eval()
    target = layer or _target_layer(net)
    acts: dict = {}
    grads: dict = {}
    h1 = target.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = target.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    try:
        x = preprocess_batch([image], model.cfg_).to(model.device_)
        logits = net(x)
        cls = _class_index(model, label)
        cls = int(logits.argmax(1)) if cls is None else cls
        net.zero_grad()
        logits[0, cls].backward()
        a, g = acts["a"][0], grads["g"][0]
        weights = g.mean(dim=(1, 2))
        cam = torch.relu((weights[:, None, None] * a).sum(0)).detach().cpu().numpy()
        score = float(torch.softmax(logits, 1)[0, cls])
    finally:
        h1.remove()
        h2.remove()
    im = to_pil(image)
    return Explanation(im, _resize_map(cam, im.size), model.classes_[cls], round(score, 4), "gradcam")


def saliency(model, image, *, label=None, samples: int = 0, noise: float = 0.15, seed: int = 0) -> Explanation:
    """Gradient of the class score w.r.t. the input pixels; ``samples > 0`` averages noisy copies (SmoothGrad)."""
    import torch

    from .backbones import preprocess_batch
    net = model.net_.eval()
    x0 = preprocess_batch([image], model.cfg_).to(model.device_)
    with torch.no_grad():
        logits = net(x0)
    cls = _class_index(model, label)
    cls = int(logits.argmax(1)) if cls is None else cls
    gen = torch.Generator().manual_seed(seed)
    total = torch.zeros_like(x0)
    for k in range(max(1, samples)):
        x = x0 + (noise * torch.randn(x0.shape, generator=gen).to(x0.device) if samples else 0)
        x = x.clone().requires_grad_(True)
        out = net(x)
        grad, = torch.autograd.grad(out[0, cls], x)
        total += grad.abs()
    sal = total[0].max(dim=0).values.cpu().numpy()
    im = to_pil(image)
    return Explanation(im, _resize_map(sal, im.size), model.classes_[cls],
                       round(float(torch.softmax(logits, 1)[0, cls]), 4), "smoothgrad" if samples else "saliency")


def occlusion_map(predict_proba, image, *, label=None, classes=None, patch: float = 0.2, stride: float = 0.1,
                  size: int = 128) -> Explanation:
    """Model-agnostic occlusion sensitivity. ``predict_proba(list_of_images)`` -> probabilities
    (array or DataFrame); ``classes`` names its columns. Bright = covering this region hurts the prediction."""
    import polars as pl
    from PIL import Image
    im = to_pil(image).resize((size, size))

    def probs(imgs):
        p = predict_proba(imgs)
        return (list(p.columns), p.to_numpy()) if isinstance(p, pl.DataFrame) else (None, np.asarray(p))
    cols, first = probs([im])
    base = first[0]
    names = [str(c) for c in classes] if classes is not None else (cols or [str(i) for i in range(len(base))])
    cls = names.index(str(label)) if label is not None else int(np.argmax(base))
    p, s = max(4, int(patch * size)), max(2, int(stride * size))
    arr = np.asarray(im).copy()
    fill = arr.reshape(-1, 3).mean(axis=0).astype(np.uint8)
    variants, boxes = [], []
    for y in range(0, size - p + 1, s):
        for x in range(0, size - p + 1, s):
            v = arr.copy()
            v[y:y + p, x:x + p] = fill
            variants.append(Image.fromarray(v))
            boxes.append((y, x))
    out = probs(variants)[1][:, cls]
    heat: np.ndarray = np.zeros((size, size), np.float32)
    count = np.zeros((size, size), np.float32)
    for (y, x), val in zip(boxes, out):
        heat[y:y + p, x:x + p] += max(0.0, float(base[cls] - val))
        count[y:y + p, x:x + p] += 1
    heat = heat / np.maximum(count, 1)
    full = to_pil(image)
    return Explanation(full, _resize_map(heat, full.size), names[cls], round(float(base[cls]), 4), "occlusion")


def explain(model, images, *, method: str = "auto", **options) -> list:
    """Explanations for several images. ``method``: gradcam, saliency, smoothgrad, occlusion or auto
    (Grad-CAM for CNNs, saliency for transformers, occlusion for non-PyTorch models)."""
    from .models import VisionClassifier
    items = image_list(images)
    if method == "auto":
        if isinstance(model, VisionClassifier):
            try:
                _target_layer(model.net_)
                method = "gradcam"
            except ValueError:
                method = "saliency"
        else:
            method = "occlusion"
    out = []
    for it in items:
        if method == "gradcam":
            out.append(gradcam(model, it, **options))
        elif method in ("saliency", "smoothgrad"):
            out.append(saliency(model, it, samples=options.pop("samples", 8 if method == "smoothgrad" else 0), **options))
        elif method == "occlusion":
            fn = model.predict_proba if hasattr(model, "predict_proba") else model
            out.append(occlusion_map(fn, it, classes=getattr(model, "classes_", None), **options))
        else:
            raise ValueError("method must be gradcam, saliency, smoothgrad, occlusion or auto")
    return out
