"""Computer-vision tasks behind one interface: detection, segmentation, pose, OCR, vision-language.

Every class takes ``model=`` (a short name or any model id) and ``device="auto"``. Pretrained
weights are downloaded on first use by the underlying library.

==========================  =====================================================================
``ObjectDetector``          torchvision ``fasterrcnn`` / ``fasterrcnn_mobilenet`` / ``retinanet`` /
                            ``ssdlite``, Ultralytics ``yolo11n`` ... (any ``yolo*``), Hugging Face
                            ``rtdetr`` / ``detr`` / any ``hf:<repo>``; open-vocabulary ``owlv2`` /
                            ``owlvit`` / ``grounding-dino`` with ``classes=["red car", ...]``
``Segmenter``               semantic: ``deeplabv3``, ``lraspp``, ``fcn``, ``segformer``, ``unet``
                            (trainable, from scratch); instance: ``maskrcnn``, ``yolo11n-seg``;
                            promptable: ``sam`` / ``sam2`` (points or boxes)
``PoseEstimator``           ``keypointrcnn`` (17 COCO keypoints), ``yolo11n-pose``
``read_text``               OCR with layout: lines -> blocks in reading order, tables, handwriting (TrOCR)
``ZeroShotClassifier``      CLIP / SigLIP: classify into any text labels, multi-label too
``ImageTextIndex``          text-to-image and image-to-image search with CLIP / SigLIP
``caption`` / ``ask``       image captioning (BLIP) and visual question answering (BLIP-VQA)
==========================  =====================================================================

Training: ``train_detector`` (torchvision Faster R-CNN / RetinaNet / SSD fine-tuning on COCO-style
annotations; YOLO via Ultralytics) and ``train_segmenter`` (DeepLab / LR-ASPP / U-Net on masks).
"""

from __future__ import annotations

from typing import Any

import dataclasses
import math

import numpy as np
import polars as pl

from ._io import image_list, name_of, to_pil
from .backbones import as_tensor, device_of, require_torch

COCO_KEYPOINTS = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
                  "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
                  "right_knee", "left_ankle", "right_ankle"]


@dataclasses.dataclass
class Detection:
    box: list                      # x1, y1, x2, y2 in pixels
    label: str
    score: float
    mask: np.ndarray | None = None
    keypoints: list | None = None  # [(name, x, y, score)]

    def to_dict(self) -> dict:
        d = {"box": [round(float(v), 2) for v in self.box], "label": self.label, "score": round(float(self.score), 4)}
        if self.keypoints is not None:
            d["keypoints"] = self.keypoints
        return d


def detections_frame(results, images=None) -> pl.DataFrame:
    """Detections of many images as one table: ``image, label, score, x1, y1, x2, y2``."""
    rows = []
    for i, dets in enumerate(results):
        name = name_of(images[i], i) if images is not None else i
        for d in dets:
            rows.append({"image": str(name), "label": d.label, "score": d.score, "x1": d.box[0], "y1": d.box[1],
                         "x2": d.box[2], "y2": d.box[3]})
    return pl.DataFrame(rows, schema={"image": pl.String, "label": pl.String, "score": pl.Float64, "x1": pl.Float64,
                                      "y1": pl.Float64, "x2": pl.Float64, "y2": pl.Float64})


def draw_detections(image, detections, *, width: int = 2):
    """A copy of the image with boxes, labels, masks and keypoints drawn."""
    from PIL import ImageDraw
    im = to_pil(image).copy()
    over = np.asarray(im, dtype=np.float32)
    palette = [(230, 57, 70), (29, 120, 220), (42, 157, 143), (244, 162, 97), (131, 56, 236), (255, 190, 11)]
    for k, d in enumerate(detections):
        if d.mask is not None:
            col = np.array(palette[k % len(palette)], dtype=np.float32)
            m = np.asarray(d.mask, bool)
            over[m] = 0.55 * over[m] + 0.45 * col
    from PIL import Image
    im = Image.fromarray(over.astype(np.uint8))
    draw = ImageDraw.Draw(im)
    for k, d in enumerate(detections):
        colour = palette[k % len(palette)]
        draw.rectangle(d.box, outline=colour, width=width)
        draw.text((d.box[0] + 3, d.box[1] + 2), f"{d.label} {d.score:.2f}", fill=colour)
        for _, x, y, s in d.keypoints or []:
            if s > 0.3:
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=colour)
    return im


def _tv_weights(builder_name: str):
    import torchvision
    return torchvision.models.get_model_weights(builder_name).DEFAULT


_TV_DETECTORS = {"fasterrcnn": "fasterrcnn_resnet50_fpn_v2", "fasterrcnn_mobilenet": "fasterrcnn_mobilenet_v3_large_fpn",
                 "retinanet": "retinanet_resnet50_fpn_v2", "ssdlite": "ssdlite320_mobilenet_v3_large",
                 "fcos": "fcos_resnet50_fpn"}
_HF_DETECTORS = {"rtdetr": "PekingU/rtdetr_r50vd", "detr": "facebook/detr-resnet-50",
                 "owlv2": "google/owlv2-base-patch16-ensemble", "owlvit": "google/owlvit-base-patch32",
                 "grounding-dino": "IDEA-Research/grounding-dino-tiny"}


class ObjectDetector:
    def __init__(self, model: str = "fasterrcnn_mobilenet", *, classes=None, device="auto", pretrained: bool = True,
                 num_classes: int | None = None):
        """``classes``: text queries for open-vocabulary models (owlv2, owlvit, grounding-dino), or the class
        names of a custom-trained torchvision detector. ``num_classes`` builds an untrained detector to fine-tune."""
        self.model_name, self.classes, self.device, self.pretrained = model, list(classes or []), device, pretrained
        self.num_classes = num_classes
        self._net: Any = None
        self.kind = ("yolo" if model.lower().startswith("yolo") else
                     "hf" if model in _HF_DETECTORS or model.startswith("hf:") else "torchvision")
        self.open_vocab = model in ("owlv2", "owlvit", "grounding-dino")

    def _load(self):
        if self.kind == "yolo":
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise ImportError("YOLO models need: pip install ultralytics") from exc
            self._net = YOLO(self.model_name if self.model_name.endswith(".pt") else self.model_name + ".pt")
            return
        if self.kind == "hf":
            try:
                import transformers  # noqa: F401
            except ImportError as exc:
                raise ImportError(f"model '{self.model_name}' needs: pip install transformers torch") from exc
            from transformers import pipeline
            repo = _HF_DETECTORS.get(self.model_name, self.model_name.removeprefix("hf:"))
            task = "zero-shot-object-detection" if self.open_vocab else "object-detection"
            dev = device_of(self.device)
            self._net = pipeline(task, model=repo, device=0 if dev == "cuda" else -1)
            return
        require_torch()
        import torchvision
        name = _TV_DETECTORS.get(self.model_name, self.model_name)
        if self.num_classes:
            self._net = torchvision.models.get_model(name, weights=None, weights_backbone=None, num_classes=self.num_classes + 1)
            self._categories = ["__background__"] + (self.classes or [str(i) for i in range(1, self.num_classes + 1)])
        else:
            weights = _tv_weights(name) if self.pretrained else None
            self._net = torchvision.models.get_model(name, weights=weights)
            self._categories = list(weights.meta["categories"]) if weights is not None else \
                [str(i) for i in range(self._net.roi_heads.box_predictor.cls_score.out_features)] \
                if hasattr(getattr(self._net, "roi_heads", None), "box_predictor") else []
        self._dev = device_of(self.device)
        self._net = self._net.to(self._dev).eval()

    def detect(self, image, *, threshold: float = 0.4, classes=None) -> list:
        """Objects in one image: a list of ``Detection`` (box, label, score; masks / keypoints for those models)."""
        if self._net is None:
            self._load()
        im = to_pil(image)
        if self.kind == "yolo":
            res = self._net.predict(im, conf=threshold, verbose=False)[0]
            names = res.names
            out = []
            for k, (b, c, s) in enumerate(zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist())):
                mask = None
                if getattr(res, "masks", None) is not None:
                    mask = res.masks.data[k].cpu().numpy() > 0.5
                kps = None
                if getattr(res, "keypoints", None) is not None and res.keypoints is not None:
                    pts = res.keypoints.data[k].tolist()
                    kps = [(COCO_KEYPOINTS[j] if j < 17 else str(j), p[0], p[1], p[2] if len(p) > 2 else 1.0)
                           for j, p in enumerate(pts)]
                out.append(Detection(b, names[int(c)], float(s), mask, kps))
            return out
        if self.kind == "hf":
            if self.open_vocab:
                queries = list(classes or self.classes)
                if not queries:
                    raise ValueError(f"'{self.model_name}' is open-vocabulary: pass classes=['a cat', ...]")
                res = self._net(im, candidate_labels=queries, threshold=threshold)
            else:
                res = self._net(im, threshold=threshold)
            return [Detection([r["box"]["xmin"], r["box"]["ymin"], r["box"]["xmax"], r["box"]["ymax"]], r["label"],
                              float(r["score"])) for r in res]
        import torch
        from torchvision.transforms.functional import to_tensor
        with torch.no_grad():
            out = self._net([to_tensor(im).to(self._dev)])[0]
        dets = []
        for k in range(len(out["boxes"])):
            s = float(out["scores"][k])
            if s < threshold:
                continue
            lab = int(out["labels"][k])
            name = self._categories[lab] if lab < len(self._categories) else str(lab)
            mask = out["masks"][k, 0].cpu().numpy() > 0.5 if "masks" in out else None
            kps = None
            if "keypoints" in out:
                pts = out["keypoints"][k].cpu().numpy()
                sc = out.get("keypoints_scores")
                kps = [(COCO_KEYPOINTS[j], float(pts[j, 0]), float(pts[j, 1]),
                        float(1 / (1 + math.exp(-float(sc[k][j])))) if sc is not None else 1.0) for j in range(len(pts))]
            dets.append(Detection(out["boxes"][k].tolist(), name, s, mask, kps))
        return dets

    def detect_many(self, images, **options) -> list:
        return [self.detect(it, **options) for it in image_list(images)]

    def count(self, images, **options) -> pl.DataFrame:
        """Objects per image and label."""
        items = image_list(images)
        df = detections_frame(self.detect_many(items, **options), items)
        return df.group_by("image", "label").len().rename({"len": "count"}).sort("image", "label")


class PoseEstimator(ObjectDetector):
    """Human keypoints (17 COCO joints). ``model="keypointrcnn"`` (torchvision) or ``"yolo11n-pose"``."""

    def __init__(self, model: str = "keypointrcnn", **kw):
        super().__init__("keypointrcnn_resnet50_fpn" if model == "keypointrcnn" else model, **kw)


# ── segmentation ─────────────────────────────────────────────────────────────

_TV_SEG = {"deeplabv3": "deeplabv3_mobilenet_v3_large", "deeplabv3_resnet50": "deeplabv3_resnet50",
           "lraspp": "lraspp_mobilenet_v3_large", "fcn": "fcn_resnet50"}
_HF_SEG = {"segformer": "nvidia/segformer-b0-finetuned-ade-512-512", "mask2former": "facebook/mask2former-swin-tiny-ade-semantic"}


def unet(num_classes: int, *, in_channels: int = 3, base: int = 16, depth: int = 4):
    """A compact U-Net (encoder-decoder with skip connections) for semantic segmentation."""
    require_torch()
    import torch
    import torch.nn as nn

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            chans = [base * 2 ** i for i in range(depth)]
            self.down = nn.ModuleList()
            c = in_channels
            for ch in chans:
                self.down.append(block(c, ch))
                c = ch
            self.mid = block(c, c * 2)
            self.up, self.dec = nn.ModuleList(), nn.ModuleList()
            c = c * 2
            for ch in reversed(chans):
                self.up.append(nn.ConvTranspose2d(c, ch, 2, stride=2))
                self.dec.append(block(ch * 2, ch))
                c = ch
            self.out = nn.Conv2d(c, num_classes, 1)

        def forward(self, x):
            skips = []
            for d in self.down:
                x = d(x)
                skips.append(x)
                x = nn.functional.max_pool2d(x, 2)
            x = self.mid(x)
            for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
                x = up(x)
                if x.shape[-2:] != skip.shape[-2:]:
                    x = nn.functional.interpolate(x, size=skip.shape[-2:])
                x = dec(torch.cat([x, skip], dim=1))
            return {"out": self.out(x)}
    return UNet()


class Segmenter:
    def __init__(self, model: str = "deeplabv3", *, device="auto", pretrained: bool = True, num_classes: int | None = None,
                 classes=None, size: int = 512):
        """Semantic (``deeplabv3``, ``lraspp``, ``fcn``, ``segformer``, ``unet``), instance (``maskrcnn``,
        ``yolo*-seg``) or promptable (``sam``, ``sam2``) segmentation."""
        self.model_name, self.device, self.pretrained = model, device, pretrained
        self.num_classes, self.classes, self.size = num_classes, list(classes or []), size
        self._net: Any = None
        self.kind = ("instance" if model in ("maskrcnn",) or model.endswith("-seg") else
                     "sam" if model.startswith("sam") else "hf" if model in _HF_SEG or model.startswith("hf:") else "semantic")

    def _load(self):
        if self.kind == "instance":
            self._det = ObjectDetector("maskrcnn_resnet50_fpn_v2" if self.model_name == "maskrcnn" else self.model_name,
                                       device=self.device, pretrained=self.pretrained, num_classes=self.num_classes,
                                       classes=self.classes)
            self._net = self._det
            return
        if self.kind in ("hf", "sam"):
            try:
                import transformers  # noqa: F401
            except ImportError as exc:
                raise ImportError(f"'{self.model_name}' needs: pip install transformers torch") from exc
            if self.kind == "sam":
                from transformers import pipeline
                repo = {"sam": "facebook/sam-vit-base", "sam2": "facebook/sam2.1-hiera-tiny"}.get(self.model_name, self.model_name)
                self._net = pipeline("mask-generation", model=repo, device=0 if device_of(self.device) == "cuda" else -1)
            else:
                from transformers import pipeline
                repo = _HF_SEG.get(self.model_name, self.model_name.removeprefix("hf:"))
                self._net = pipeline("image-segmentation", model=repo, device=0 if device_of(self.device) == "cuda" else -1)
            return
        require_torch()
        import torchvision
        self._dev = device_of(self.device)
        if self.model_name == "unet":
            self._net = unet(self.num_classes or 2)
            self._categories = self.classes or [str(i) for i in range(self.num_classes or 2)]
        else:
            name = _TV_SEG.get(self.model_name, self.model_name)
            if self.num_classes:
                self._net = torchvision.models.get_model(name, weights=None, weights_backbone=None, num_classes=self.num_classes)
                self._categories = self.classes or [str(i) for i in range(self.num_classes)]
            else:
                w = _tv_weights(name) if self.pretrained else None
                self._net = torchvision.models.get_model(name, weights=w)
                self._categories = list(w.meta["categories"]) if w is not None else []
        self._net = self._net.to(self._dev).eval()

    def _tensor(self, im):
        from .backbones import IMAGENET_MEAN, IMAGENET_STD, preprocess_batch
        return preprocess_batch([im.resize((self.size, self.size))], {"size": self.size, "mean": IMAGENET_MEAN, "std": IMAGENET_STD})

    def segment(self, image, *, points=None, boxes=None, threshold: float = 0.5):
        """Semantic models: an HxW integer mask (class index per pixel, original size).
        Instance models: a list of ``Detection`` with masks. SAM: a list of boolean masks."""
        if self._net is None:
            self._load()
        im = to_pil(image)
        if self.kind == "instance":
            return self._det.detect(im, threshold=threshold)
        if self.kind == "sam":
            kw = {}
            if points is not None:
                kw["input_points"] = [points]
            if boxes is not None:
                kw["input_boxes"] = [boxes]
            res = self._net(im, points_per_batch=64, **kw)
            return [np.asarray(m, bool) for m in res["masks"]]
        if self.kind == "hf":
            res = self._net(im)
            mask = np.zeros(im.size[::-1], dtype=np.int32)
            self._categories = [r["label"] for r in res]
            for k, r in enumerate(res):
                mask[np.asarray(r["mask"]) > 0] = k
            return mask
        import torch
        from PIL import Image
        x = self._tensor(im).to(self._dev)
        with torch.no_grad():
            out = self._net(x)["out"][0]
        small = out.argmax(0).cpu().numpy().astype(np.uint8)
        return np.asarray(Image.fromarray(small).resize(im.size, Image.Resampling.NEAREST), dtype=np.int32)

    @property
    def categories(self) -> list:
        return getattr(self, "_categories", [])


def mask_overlay(image, mask, *, alpha: float = 0.5):
    """Colour each class of an integer mask over the image."""
    from PIL import Image
    im = np.asarray(to_pil(image), dtype=np.float32)
    rng = np.random.default_rng(3)
    colours = rng.integers(40, 255, size=(int(np.max(mask)) + 1, 3)).astype(np.float32)
    col = colours[np.asarray(mask)]
    return Image.fromarray(np.clip((1 - alpha) * im + alpha * col, 0, 255).astype(np.uint8))


# ── training detection and segmentation ──────────────────────────────────────

def train_detector(images, annotations, *, model: str = "fasterrcnn_mobilenet", classes=None, epochs: int = 10,
                   lr: float = 5e-3, batch_size: int = 2, pretrained_backbone: bool = True, device="auto",
                   verbose: bool = True) -> ObjectDetector:
    """Fine-tune a torchvision detector. ``annotations``: per image, a list of ``{"box": [x1,y1,x2,y2], "label"}``
    (an ``AnnotationSet`` works too). For YOLO, use ``AnnotationSet.to_yolo`` and Ultralytics' trainer."""
    require_torch()
    import torch
    import torchvision
    from torchvision.transforms.functional import to_tensor

    from .annotations import AnnotationSet
    if isinstance(annotations, AnnotationSet):
        classes = classes or annotations.categories
        items = [a.image for a in annotations.images]
        annotations = [[{"box": b.box, "label": b.label} for b in a.boxes] for a in annotations.images]
    else:
        items = image_list(images)
    classes = list(classes or sorted({str(d["label"]) for img in annotations for d in img}))
    idx = {c: i + 1 for i, c in enumerate(classes)}
    name = _TV_DETECTORS.get(model, model)
    wb = "DEFAULT" if pretrained_backbone else None
    try:
        net = torchvision.models.get_model(name, weights=None, weights_backbone=wb, num_classes=len(classes) + 1)
    except TypeError:
        net = torchvision.models.get_model(name, weights=None, num_classes=len(classes) + 1)
    dev = device_of(device)
    net = net.to(dev).train()
    opt = torch.optim.SGD([p for p in net.parameters() if p.requires_grad], lr=lr, momentum=0.9, weight_decay=1e-4)
    data = []
    for it, anns in zip(items, annotations):
        boxes = torch.tensor([d["box"] for d in anns], dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor([idx[str(d["label"])] for d in anns], dtype=torch.int64)
        data.append((to_tensor(to_pil(it)), {"boxes": boxes, "labels": labels}))
    for epoch in range(epochs):
        total = 0.0
        for s in range(0, len(data), batch_size):
            batch = data[s:s + batch_size]
            losses = net([x.to(dev) for x, _ in batch], [{k: v.to(dev) for k, v in t.items()} for _, t in batch])
            loss = sum(losses.values())
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss)
        if verbose:
            print(f"epoch {epoch + 1}: loss {total / max(1, math.ceil(len(data) / batch_size)):.4f}")
    det = ObjectDetector(model, classes=classes, device=device, num_classes=len(classes))
    det._net, det._dev, det._categories = net.eval(), dev, ["__background__"] + classes
    return det


def train_segmenter(images, masks, *, model: str = "unet", num_classes: int | None = None, classes=None, epochs: int = 10,
                    lr: float = 1e-3, batch_size: int = 4, size: int = 256, device="auto", verbose: bool = True) -> Segmenter:
    """Train a semantic segmenter on integer masks (``unet``, ``deeplabv3``, ``lraspp``, ``fcn``)."""
    require_torch()
    import torch
    from PIL import Image
    items = image_list(images)
    ms = [np.asarray(m if isinstance(m, np.ndarray) else Image.open(m)) for m in masks]
    k = num_classes or int(max(int(m.max()) for m in ms) + 1)
    seg = Segmenter(model, device=device, num_classes=k, classes=classes, size=size, pretrained=False)
    seg._load()
    net = seg._net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    xs = torch.cat([seg._tensor(to_pil(it)) for it in items])
    ys = torch.from_numpy(np.stack([np.asarray(Image.fromarray(m.astype(np.uint8)).resize((size, size), Image.Resampling.NEAREST),
                                               dtype=np.int64) for m in ms]))
    for epoch in range(epochs):
        perm = torch.randperm(len(xs))
        total = 0.0
        for s in range(0, len(xs), batch_size):
            b = perm[s:s + batch_size]
            out = net(xs[b].to(seg._dev))["out"]
            loss = torch.nn.functional.cross_entropy(out, ys[b].to(seg._dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss)
        if verbose:
            print(f"epoch {epoch + 1}: loss {total:.4f}")
    seg._net = net.eval()
    return seg


# ── OCR with layout ──────────────────────────────────────────────────────────

@dataclasses.dataclass
class TextLine:
    text: str
    box: tuple                    # x, y, w, h
    confidence: float
    block: int = 0


def _group_lines(lines: list) -> list:
    """Assign lines to blocks (paragraphs / columns) and sort into reading order."""
    if not lines:
        return []
    heights = np.median([ln.box[3] for ln in lines]) or 10
    lines = sorted(lines, key=lambda ln: (ln.box[1], ln.box[0]))
    blocks: list = []
    for ln in lines:
        x, y, w, h = ln.box
        placed = False
        for b in blocks:
            bx0, bx1, by1 = b["x0"], b["x1"], b["y1"]
            overlap = min(bx1, x + w) - max(bx0, x)
            if overlap > 0.3 * min(bx1 - bx0, w) and 0 <= y - by1 < 1.6 * heights:
                b["lines"].append(ln)
                b["x0"], b["x1"], b["y1"] = min(bx0, x), max(bx1, x + w), y + h
                placed = True
                break
        if not placed:
            blocks.append({"x0": x, "x1": x + w, "y1": y + h, "y0": y, "lines": [ln]})
    blocks.sort(key=lambda b: (round(b["y0"] / (3 * heights)), b["x0"]))
    for k, b in enumerate(blocks):
        for ln in b["lines"]:
            ln.block = k
    return [ln for b in blocks for ln in b["lines"]]


def read_text(image, *, layout: bool = True, handwriting: bool = False, model: str | None = None) -> dict:
    """OCR an image: ``{"text", "lines", "blocks"}``.

    Printed text uses RapidOCR (``pip install "dataspoof-mlpilot[ocr]"``) with line detection, then lines
    are grouped into blocks in reading order. ``handwriting=True`` uses TrOCR (``transformers``) on each
    detected line (or the whole image when no lines are found)."""
    im = to_pil(image)
    lines: list = []
    try:
        from ..media.plates import ocr_text
        lines = [TextLine(t, b, c) for b, t, c in ocr_text(im)]
    except ImportError:
        if not handwriting:
            raise
    if handwriting:
        try:
            from transformers import pipeline
        except ImportError as exc:
            raise ImportError("handwriting=True needs: pip install transformers torch") from exc
        pipe = pipeline("image-to-text", model=model or "microsoft/trocr-base-handwritten")
        crops = [im.crop((x, y, x + w, y + h)) for (x, y, w, h) in (ln.box for ln in lines)] or [im]
        texts = [pipe(c)[0]["generated_text"] for c in crops]
        lines = [TextLine(t, ln.box, ln.confidence) for t, ln in zip(texts, lines)] if lines else \
            [TextLine(texts[0], (0, 0, im.width, im.height), 1.0)]
    if layout:
        lines = _group_lines(lines)
    blocks: dict = {}
    for ln in lines:
        blocks.setdefault(ln.block, []).append(ln.text)
    return {"text": "\n\n".join("\n".join(v) for v in blocks.values()), "lines": lines,
            "blocks": [" ".join(v) for v in blocks.values()]}


def ocr_table(image_or_lines, *, row_tolerance: float = 0.6) -> pl.DataFrame:
    """Rebuild a table from OCR'd words: rows by vertical position, columns by horizontal gaps."""
    lines = image_or_lines if isinstance(image_or_lines, list) else read_text(image_or_lines, layout=False)["lines"]
    if not lines:
        return pl.DataFrame()
    h = float(np.median([ln.box[3] for ln in lines]) or 10)
    rows: list = []
    for ln in sorted(lines, key=lambda ln: ln.box[1] + ln.box[3] / 2):
        cy = ln.box[1] + ln.box[3] / 2
        if rows and abs(rows[-1]["cy"] - cy) < row_tolerance * h:
            rows[-1]["cells"].append(ln)
        else:
            rows.append({"cy": cy, "cells": [ln]})
    starts = sorted({round(ln.box[0] / (2 * h)) for ln in lines})
    col_of = {s: i for i, s in enumerate(starts)}
    width = len(starts)
    table = []
    for r in rows:
        cells: list = [""] * width
        for ln in sorted(r["cells"], key=lambda ln: ln.box[0]):
            c = col_of[round(ln.box[0] / (2 * h))]
            cells[c] = (cells[c] + " " + ln.text).strip()
        table.append(list(cells))
    header = [str(c) or f"column_{i}" for i, c in enumerate(table[0])]
    seen: set = set()
    uniq: list = []
    for i, name in enumerate(header):
        uniq.append(name if name not in seen else f"{name}_{i}")
        seen.add(name)
    return pl.DataFrame(table[1:], schema=uniq, orient="row") if len(table) > 1 else pl.DataFrame({c: [] for c in uniq})


# ── vision-language ──────────────────────────────────────────────────────────

_VL = {"clip": "openai/clip-vit-base-patch32", "clip-large": "openai/clip-vit-large-patch14",
       "siglip": "google/siglip-base-patch16-224", "siglip2": "google/siglip2-base-patch16-224"}


class ZeroShotClassifier:
    """Classify images into any text labels with CLIP / SigLIP - no training data.

    >>> zs = ZeroShotClassifier("clip")
    >>> zs.classify(images, ["a cat", "a dog", "a car"])
    """

    def __init__(self, model: str = "clip", *, device="auto", template: str = "a photo of {}"):
        try:
            import torch  # noqa: F401
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:
            raise ImportError("Vision-language models need: pip install transformers torch") from exc
        self.repo = _VL.get(model, model)
        self.dev = device_of(device)
        self.model = AutoModel.from_pretrained(self.repo).to(self.dev).eval()
        self.processor = AutoProcessor.from_pretrained(self.repo)
        self.template = template
        self.sigmoid = "siglip" in self.repo

    def image_embeddings(self, images) -> np.ndarray:
        import torch
        ims = [to_pil(i) for i in image_list(images)]
        out = []
        for s in range(0, len(ims), 32):
            batch = self.processor(images=ims[s:s + 32], return_tensors="pt").to(self.dev)
            with torch.no_grad():
                e = as_tensor(self.model.get_image_features(**batch))
            out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
        return np.vstack(out)

    def text_embeddings(self, texts) -> np.ndarray:
        import torch
        batch = self.processor(text=list(texts), return_tensors="pt", padding="max_length" if self.sigmoid else True).to(self.dev)
        with torch.no_grad():
            e = as_tensor(self.model.get_text_features(**batch))
        return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()

    def score(self, image, labels) -> list:
        img = self.image_embeddings([image])
        txt = self.text_embeddings([self.template.format(lab) for lab in labels])
        return (img @ txt.T)[0].tolist()

    def classify(self, images, labels, *, multi_label: bool = False, threshold: float = 0.5) -> pl.DataFrame:
        items = image_list(images)
        img = self.image_embeddings(items)
        txt = self.text_embeddings([self.template.format(lab) for lab in labels])
        logits = 100.0 * img @ txt.T
        if multi_label or self.sigmoid:
            probs = 1 / (1 + np.exp(-(logits - 100.0 * 0.25) / 10))
        else:
            e = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs = e / e.sum(axis=1, keepdims=True)
        out = {"image": [name_of(it, i) for i, it in enumerate(items)], "label": [labels[j] for j in probs.argmax(axis=1)],
               "score": np.round(probs.max(axis=1), 4)}
        if multi_label:
            out["labels"] = [[labels[j] for j in np.nonzero(r >= threshold)[0]] for r in probs]
        for j, lab in enumerate(labels):
            out[f"p_{lab}"] = np.round(probs[:, j], 4)
        return pl.DataFrame(out)


class ImageTextIndex:
    """Search images with text ("a red car at night") or with another image, via CLIP / SigLIP."""

    def __init__(self, images, *, model: str = "clip", device="auto"):
        self.items = image_list(images)
        self.zs = model if isinstance(model, ZeroShotClassifier) else ZeroShotClassifier(model, device=device)
        self.vectors = self.zs.image_embeddings(self.items)

    def search(self, query, k: int = 5) -> list:
        q = self.zs.text_embeddings([query])[0] if isinstance(query, str) and not query.lower().endswith(
            (".jpg", ".jpeg", ".png", ".webp", ".bmp")) else self.zs.image_embeddings([query])[0]
        sims = self.vectors @ q
        top = np.argsort(-sims)[:k]
        return [(name_of(self.items[i], int(i)), round(float(sims[i]), 4)) for i in top]


def caption(images, *, model: str = "Salesforce/blip-image-captioning-base", device="auto", max_new_tokens: int = 30) -> list:
    """A short caption per image (BLIP by default; any Hugging Face image-to-text model)."""
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise ImportError("caption needs: pip install transformers torch") from exc
    pipe = pipeline("image-to-text", model=model, device=0 if device_of(device) == "cuda" else -1)
    return [pipe(to_pil(i), max_new_tokens=max_new_tokens)[0]["generated_text"].strip() for i in image_list(images)]


def ask(image, question: str, *, model: str = "Salesforce/blip-vqa-base", device="auto") -> str:
    """Visual question answering: ``ask(photo, "how many people are there?")``."""
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise ImportError("ask needs: pip install transformers torch") from exc
    pipe = pipeline("visual-question-answering", model=model, device=0 if device_of(device) == "cuda" else -1)
    return str(pipe(image=to_pil(image), question=question)[0]["answer"])
