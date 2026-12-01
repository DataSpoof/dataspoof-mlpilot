"""Annotations: one data model, every common format, validation, consensus and labelling workflows.

* ``AnnotationSet`` - images with class labels, boxes and polygons. Read / write **COCO**, **YOLO**
  (txt + data.yaml), **Pascal VOC** (xml) and **LabelMe** (json): ``AnnotationSet.from_coco(path)``,
  ``.to_yolo(folder)`` ...
* ``validate_annotations`` - boxes outside the image, zero / tiny area, extreme aspect, unknown
  classes, duplicate boxes, overlapping boxes of different classes, polygons with < 3 points,
  images without annotations, class imbalance.
* ``label_consensus`` - several annotators: majority labels and agreement (Fleiss' kappa) for
  classification; IoU-matched, score-averaged boxes for detection.
* ``select_for_labeling`` - active learning: uncertainty (entropy / margin / least confidence),
  diversity (k-center greedy on embeddings) or both.
* ``pseudo_label`` / ``auto_label`` - confident model predictions (any classifier, detector or
  zero-shot model) as draft labels, marked ``source="model"``.
* ``ReviewQueue`` - human-in-the-loop: approve / correct / reject drafts, persisted as JSON.
* ``annotation_tool`` - a self-contained HTML page to draw boxes and polygons and assign labels;
  it exports COCO JSON that ``AnnotationSet.from_coco`` reads back.
"""

from __future__ import annotations

import dataclasses
import html
import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

from ._io import image_list, name_of, to_pil


@dataclasses.dataclass
class Box:
    box: list                       # x1, y1, x2, y2 (pixels)
    label: str
    score: float | None = None
    source: str = "human"           # human / model / consensus
    attributes: dict = dataclasses.field(default_factory=dict)

    @property
    def area(self) -> float:
        return max(0.0, self.box[2] - self.box[0]) * max(0.0, self.box[3] - self.box[1])


@dataclasses.dataclass
class Polygon:
    points: list                    # [[x, y], ...]
    label: str
    score: float | None = None
    source: str = "human"

    @property
    def area(self) -> float:
        p = np.asarray(self.points, dtype=float)
        if len(p) < 3:
            return 0.0
        return float(0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1))))

    def bbox(self) -> list:
        p = np.asarray(self.points, dtype=float)
        return [float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())]

    def to_mask(self, width: int, height: int) -> np.ndarray:
        from PIL import Image, ImageDraw
        m = Image.new("L", (width, height), 0)
        ImageDraw.Draw(m).polygon([tuple(pt) for pt in self.points], fill=1)
        return np.asarray(m, bool)


@dataclasses.dataclass
class ImageAnnotation:
    image: str
    width: int | None = None
    height: int | None = None
    labels: list = dataclasses.field(default_factory=list)      # image-level class labels
    boxes: list = dataclasses.field(default_factory=list)
    polygons: list = dataclasses.field(default_factory=list)


class AnnotationSet:
    def __init__(self, images=None, categories=None):
        self.images: list = list(images or [])
        cats = list(categories or [])
        if not cats:
            seen: dict = {}
            for a in self.images:
                for lab in [*a.labels, *(b.label for b in a.boxes), *(p.label for p in a.polygons)]:
                    seen.setdefault(str(lab), None)
            cats = list(seen)
        self.categories = [str(c) for c in cats]

    def __len__(self) -> int:
        return len(self.images)

    def __repr__(self) -> str:
        nb = sum(len(a.boxes) for a in self.images)
        npoly = sum(len(a.polygons) for a in self.images)
        return f"AnnotationSet({len(self.images)} images, {nb} boxes, {npoly} polygons, {len(self.categories)} classes)"

    def get(self, image: str) -> ImageAnnotation:
        for a in self.images:
            if a.image == image or Path(a.image).name == Path(image).name:
                return a
        a = ImageAnnotation(image)
        self.images.append(a)
        return a

    def add_box(self, image, box, label, **kw):
        self.get(image).boxes.append(Box(list(map(float, box)), str(label), **kw))
        if str(label) not in self.categories:
            self.categories.append(str(label))
        return self

    def add_polygon(self, image, points, label, **kw):
        self.get(image).polygons.append(Polygon([list(map(float, p)) for p in points], str(label), **kw))
        if str(label) not in self.categories:
            self.categories.append(str(label))
        return self

    def set_label(self, image, label):
        labels = [label] if isinstance(label, str) else list(label)
        self.get(image).labels = [str(v) for v in labels]
        for v in labels:
            if str(v) not in self.categories:
                self.categories.append(str(v))
        return self

    def _fill_sizes(self, root=None):
        for a in self.images:
            if a.width is None or a.height is None:
                p = Path(root) / a.image if root and not Path(a.image).is_absolute() else Path(a.image)
                try:
                    from PIL import Image
                    with Image.open(p) as im:
                        a.width, a.height = im.size
                except Exception:      # noqa: BLE001 - size stays unknown
                    pass

    def to_frame(self) -> pl.DataFrame:
        rows = []
        for a in self.images:
            for lab in a.labels:
                rows.append({"image": a.image, "kind": "label", "label": lab, "x1": None, "y1": None, "x2": None, "y2": None,
                             "score": None, "source": "human"})
            for b in a.boxes:
                rows.append({"image": a.image, "kind": "box", "label": b.label, "x1": b.box[0], "y1": b.box[1],
                             "x2": b.box[2], "y2": b.box[3], "score": b.score, "source": b.source})
            for p in a.polygons:
                x1, y1, x2, y2 = p.bbox()
                rows.append({"image": a.image, "kind": "polygon", "label": p.label, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                             "score": p.score, "source": p.source})
        return pl.DataFrame(rows, schema={"image": pl.String, "kind": pl.String, "label": pl.String, "x1": pl.Float64,
                                          "y1": pl.Float64, "x2": pl.Float64, "y2": pl.Float64, "score": pl.Float64,
                                          "source": pl.String})

    def class_counts(self) -> dict:
        c: Counter = Counter()
        for a in self.images:
            c.update(a.labels)
            c.update(b.label for b in a.boxes)
            c.update(p.label for p in a.polygons)
        return dict(c.most_common())

    # ── COCO ──────────────────────────────────────────────────────────────────
    def _sync_categories(self):
        for a in self.images:
            for lab in [*a.labels, *(b.label for b in a.boxes), *(p.label for p in a.polygons)]:
                if str(lab) not in self.categories:
                    self.categories.append(str(lab))

    def to_coco(self, path=None, *, root=None) -> dict:
        self._fill_sizes(root)
        self._sync_categories()
        cat_id = {c: i + 1 for i, c in enumerate(self.categories)}
        images: list = []
        anns: list = []
        for i, a in enumerate(self.images, start=1):
            images.append({"id": i, "file_name": a.image, "width": a.width, "height": a.height,
                           **({"labels": a.labels} if a.labels else {})})
            for b in a.boxes:
                x1, y1, x2, y2 = b.box
                anns.append({"id": len(anns) + 1, "image_id": i, "category_id": cat_id[b.label], "bbox": [x1, y1, x2 - x1, y2 - y1],
                             "area": b.area, "iscrowd": 0, **({"score": b.score} if b.score is not None else {}),
                             **({"source": b.source} if b.source != "human" else {})})
            for p in a.polygons:
                x1, y1, x2, y2 = p.bbox()
                anns.append({"id": len(anns) + 1, "image_id": i, "category_id": cat_id[p.label],
                             "segmentation": [[v for pt in p.points for v in pt]], "bbox": [x1, y1, x2 - x1, y2 - y1],
                             "area": p.area, "iscrowd": 0})
        data = {"images": images, "annotations": anns,
                "categories": [{"id": i, "name": c} for c, i in cat_id.items()]}
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(json.dumps(data, indent=1), encoding="utf-8")
        return data

    @classmethod
    def from_coco(cls, source) -> "AnnotationSet":
        data = source if isinstance(source, dict) else json.loads(Path(source).read_text(encoding="utf-8"))
        cats = {c["id"]: str(c["name"]) for c in data.get("categories", [])}
        by_id = {}
        for im in data.get("images", []):
            by_id[im["id"]] = ImageAnnotation(im["file_name"], im.get("width"), im.get("height"),
                                              [str(v) for v in im.get("labels", [])])
        for a in data.get("annotations", []):
            target = by_id.get(a["image_id"])
            if target is None:
                continue
            label = cats.get(a["category_id"], str(a["category_id"]))
            seg = a.get("segmentation")
            if isinstance(seg, list) and seg and isinstance(seg[0], list) and len(seg[0]) >= 6:
                pts = seg[0]
                target.polygons.append(Polygon([[pts[k], pts[k + 1]] for k in range(0, len(pts) - 1, 2)], label,
                                               a.get("score"), a.get("source", "human")))
            else:
                x, y, w, h = a["bbox"]
                target.boxes.append(Box([x, y, x + w, y + h], label, a.get("score"), a.get("source", "human")))
        return cls(list(by_id.values()), [cats[k] for k in sorted(cats)])

    # ── YOLO ──────────────────────────────────────────────────────────────────
    def to_yolo(self, folder, *, root=None, segmentation: bool = False) -> Path:
        """``labels/<image>.txt`` (class cx cy w h, normalized) plus ``data.yaml`` with the class names."""
        self._fill_sizes(root)
        folder = Path(folder)
        (folder / "labels").mkdir(parents=True, exist_ok=True)
        self._sync_categories()
        idx = {c: i for i, c in enumerate(self.categories)}
        for a in self.images:
            if not a.width or not a.height:
                raise ValueError(f"image size unknown for {a.image}: pass root= so the file can be opened")
            lines = []
            for b in a.boxes:
                x1, y1, x2, y2 = b.box
                lines.append(f"{idx[b.label]} {(x1 + x2) / 2 / a.width:.6f} {(y1 + y2) / 2 / a.height:.6f} "
                             f"{(x2 - x1) / a.width:.6f} {(y2 - y1) / a.height:.6f}")
            for p in a.polygons:
                if segmentation:
                    lines.append(f"{idx[p.label]} " + " ".join(f"{x / a.width:.6f} {y / a.height:.6f}" for x, y in p.points))
                else:
                    x1, y1, x2, y2 = p.bbox()
                    lines.append(f"{idx[p.label]} {(x1 + x2) / 2 / a.width:.6f} {(y1 + y2) / 2 / a.height:.6f} "
                                 f"{(x2 - x1) / a.width:.6f} {(y2 - y1) / a.height:.6f}")
            (folder / "labels" / (Path(a.image).stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
        yaml = ["path: " + str(folder.resolve()).replace("\\", "/"), "train: images", "val: images",
                f"nc: {len(self.categories)}", "names:"] + [f"  {i}: {json.dumps(c)}" for i, c in enumerate(self.categories)]
        (folder / "data.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")
        return folder

    @classmethod
    def from_yolo(cls, labels_dir, images, *, classes=None) -> "AnnotationSet":
        """``images``: the image files (folder / glob / list); each ``<stem>.txt`` in ``labels_dir`` is read."""
        labels_dir = Path(labels_dir)
        if classes is None and (labels_dir.parent / "data.yaml").exists():
            classes = _yaml_names(labels_dir.parent / "data.yaml")
        out = []
        for img in image_list(images):
            w, h = to_pil(img).size
            a = ImageAnnotation(str(img), w, h)
            f = labels_dir / (Path(str(img)).stem + ".txt")
            if f.exists():
                for line in f.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    c = int(parts[0])
                    name = classes[c] if classes and c < len(classes) else str(c)
                    vals = list(map(float, parts[1:]))
                    if len(vals) == 4:
                        cx, cy, bw, bh = vals
                        a.boxes.append(Box([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], name))
                    else:
                        a.polygons.append(Polygon([[vals[k] * w, vals[k + 1] * h] for k in range(0, len(vals) - 1, 2)], name))
            out.append(a)
        return cls(out, classes)

    # ── Pascal VOC ────────────────────────────────────────────────────────────
    def to_voc(self, folder, *, root=None) -> Path:
        self._fill_sizes(root)
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for a in self.images:
            ann = ET.Element("annotation")
            ET.SubElement(ann, "filename").text = Path(a.image).name
            size = ET.SubElement(ann, "size")
            for k, v in (("width", a.width), ("height", a.height), ("depth", 3)):
                ET.SubElement(size, k).text = str(v or 0)
            for b in a.boxes + [Box(p.bbox(), p.label) for p in a.polygons]:
                obj = ET.SubElement(ann, "object")
                ET.SubElement(obj, "name").text = b.label
                ET.SubElement(obj, "difficult").text = "0"
                bb = ET.SubElement(obj, "bndbox")
                for k, v in zip(("xmin", "ymin", "xmax", "ymax"), b.box):
                    ET.SubElement(bb, k).text = str(int(round(v)))
            ET.ElementTree(ann).write(folder / (Path(a.image).stem + ".xml"), encoding="utf-8")
        return folder

    @classmethod
    def from_voc(cls, folder) -> "AnnotationSet":
        out = []
        for f in sorted(Path(folder).glob("*.xml")):
            root = ET.parse(f).getroot()
            size = root.find("size")
            w = int(size.findtext("width", "0")) if size is not None else None
            h = int(size.findtext("height", "0")) if size is not None else None
            a = ImageAnnotation(root.findtext("filename", f.stem), w or None, h or None)
            for obj in root.findall("object"):
                bb = obj.find("bndbox")
                if bb is None:
                    continue
                a.boxes.append(Box([float(bb.findtext(k, "0")) for k in ("xmin", "ymin", "xmax", "ymax")],
                                   obj.findtext("name", "object")))
            out.append(a)
        return cls(out)

    # ── LabelMe ───────────────────────────────────────────────────────────────
    def to_labelme(self, folder, *, root=None) -> Path:
        self._fill_sizes(root)
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for a in self.images:
            shapes = [{"label": b.label, "points": [b.box[:2], b.box[2:]], "shape_type": "rectangle", "flags": {}}
                      for b in a.boxes]
            shapes += [{"label": p.label, "points": p.points, "shape_type": "polygon", "flags": {}} for p in a.polygons]
            data = {"version": "5.0.0", "flags": {lab: True for lab in a.labels}, "shapes": shapes,
                    "imagePath": Path(a.image).name, "imageData": None, "imageHeight": a.height, "imageWidth": a.width}
            (folder / (Path(a.image).stem + ".json")).write_text(json.dumps(data, indent=1), encoding="utf-8")
        return folder

    @classmethod
    def from_labelme(cls, folder) -> "AnnotationSet":
        out = []
        for f in sorted(Path(folder).glob("*.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            a = ImageAnnotation(d.get("imagePath", f.stem), d.get("imageWidth"), d.get("imageHeight"),
                                [k for k, v in (d.get("flags") or {}).items() if v])
            for s in d.get("shapes", []):
                pts = s.get("points", [])
                if s.get("shape_type") == "rectangle" and len(pts) == 2:
                    (x1, y1), (x2, y2) = pts
                    a.boxes.append(Box([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)], s["label"]))
                elif len(pts) >= 3:
                    a.polygons.append(Polygon(pts, s["label"]))
            out.append(a)
        return cls(out)


def _yaml_names(path) -> list:
    import yaml
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    names = data.get("names", [])
    return [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)


# ── validation ───────────────────────────────────────────────────────────────

def validate_annotations(ann: AnnotationSet, *, classes=None, root=None, min_box: float = 4.0, max_aspect: float = 15.0,
                         duplicate_iou: float = 0.9, conflict_iou: float = 0.85) -> pl.DataFrame:
    """Every annotation problem as a row: ``image, issue, severity, label, detail``."""
    from .evaluation import box_iou
    ann._fill_sizes(root)
    allowed = set(map(str, classes)) if classes is not None else None
    rows = []

    def add(img, issue, sev, label=None, detail=""):
        rows.append({"image": img, "issue": issue, "severity": sev, "label": label, "detail": detail})
    for a in ann.images:
        if not a.labels and not a.boxes and not a.polygons:
            add(a.image, "unlabelled", "medium", detail="no labels, boxes or polygons")
        for b in a.boxes:
            x1, y1, x2, y2 = b.box
            if allowed is not None and b.label not in allowed:
                add(a.image, "unknown_class", "high", b.label, f"'{b.label}' is not in the class list")
            if x2 <= x1 or y2 <= y1:
                add(a.image, "invalid_box", "high", b.label, f"box {b.box} has no area")
                continue
            if a.width and a.height and (x1 < -1 or y1 < -1 or x2 > a.width + 1 or y2 > a.height + 1):
                add(a.image, "out_of_bounds", "high", b.label, f"box {b.box} outside {a.width}x{a.height}")
            if min(x2 - x1, y2 - y1) < min_box:
                add(a.image, "tiny_box", "low", b.label, f"{x2 - x1:.0f}x{y2 - y1:.0f} px")
            if max((x2 - x1) / max(y2 - y1, 1e-6), (y2 - y1) / max(x2 - x1, 1e-6)) > max_aspect:
                add(a.image, "extreme_aspect", "low", b.label, "very thin box")
        boxes = [b for b in a.boxes if b.box[2] > b.box[0] and b.box[3] > b.box[1]]
        if len(boxes) > 1:
            iou = box_iou([b.box for b in boxes], [b.box for b in boxes])
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    if boxes[i].label == boxes[j].label and iou[i, j] >= duplicate_iou:
                        add(a.image, "duplicate_box", "medium", boxes[i].label, f"IoU {iou[i, j]:.2f}")
                    elif boxes[i].label != boxes[j].label and iou[i, j] >= conflict_iou:
                        add(a.image, "conflicting_labels", "high", f"{boxes[i].label}/{boxes[j].label}",
                            f"same object labelled twice (IoU {iou[i, j]:.2f})")
        for p in a.polygons:
            if len(p.points) < 3:
                add(a.image, "invalid_polygon", "high", p.label, f"{len(p.points)} points")
            elif p.area < min_box ** 2:
                add(a.image, "tiny_polygon", "low", p.label, f"area {p.area:.0f}")
            if allowed is not None and p.label not in allowed:
                add(a.image, "unknown_class", "high", p.label, f"'{p.label}' is not in the class list")
        for lab in a.labels:
            if allowed is not None and lab not in allowed:
                add(a.image, "unknown_class", "high", lab, f"'{lab}' is not in the class list")
    counts = ann.class_counts()
    if len(counts) >= 2:
        hi, lo = max(counts.values()), min(counts.values())
        if hi >= 10 * lo:
            rare = [c for c, n in counts.items() if n == lo]
            add("*", "class_imbalance", "medium", ",".join(rare[:5]), f"most common class {hi}, rarest {lo}")
    return pl.DataFrame(rows, schema={"image": pl.String, "issue": pl.String, "severity": pl.String, "label": pl.String,
                                      "detail": pl.String})


# ── consensus ────────────────────────────────────────────────────────────────

def fleiss_kappa(ratings: list) -> float:
    """Agreement of several raters (each item: list of labels from the raters), -1..1."""
    cats = sorted({r for item in ratings for r in item})
    if len(cats) < 2:
        return 1.0
    idx = {c: i for i, c in enumerate(cats)}
    M = np.zeros((len(ratings), len(cats)))
    for i, item in enumerate(ratings):
        for r in item:
            M[i, idx[r]] += 1
    n = M.sum(axis=1)
    keep = n >= 2
    M, n = M[keep], n[keep]
    if not len(M):
        return float("nan")
    P_i = ((M * (M - 1)).sum(axis=1)) / (n * (n - 1))
    p_j = M.sum(axis=0) / M.sum()
    Pe = (p_j ** 2).sum()
    return float((P_i.mean() - Pe) / (1 - Pe)) if Pe < 1 else 1.0


def label_consensus(annotators: dict, *, iou: float = 0.5, min_votes: int | None = None) -> tuple:
    """Merge several annotators' work. ``annotators``: ``{name: AnnotationSet}`` or, for classification,
    ``{name: {image: label}}``. Returns ``(merged, report)``: majority labels / boxes agreed by at least
    ``min_votes`` annotators (default: a majority), and per-image agreement."""
    from .evaluation import box_iou
    names = list(annotators)
    k = len(names)
    need = min_votes or (k // 2 + 1)
    first = annotators[names[0]]
    if isinstance(first, dict):           # classification
        images = sorted({img for d in annotators.values() for img in d})
        merged, rows, ratings = {}, [], []
        for img in images:
            votes = [str(annotators[n][img]) for n in names if img in annotators[n]]
            top, cnt = Counter(votes).most_common(1)[0]
            ratings.append(votes)
            if cnt >= need:
                merged[img] = top
            rows.append({"image": img, "consensus": top if cnt >= need else None, "agreement": round(cnt / len(votes), 3),
                         "votes": len(votes)})
        report = pl.DataFrame(rows)
        return merged, {"fleiss_kappa": round(fleiss_kappa(ratings), 4), "per_image": report,
                        "disputed": report.filter(pl.col("consensus").is_null())["image"].to_list()}
    images = sorted({a.image for s in annotators.values() for a in s.images})
    out = AnnotationSet(categories=sorted({c for s in annotators.values() for c in s.categories}))
    rows = []
    for img in images:
        all_boxes = []
        for n in names:
            for b in annotators[n].get(img).boxes:
                all_boxes.append((n, b))
        used = [False] * len(all_boxes)
        agreed = 0
        for i, (ni, bi) in enumerate(all_boxes):
            if used[i]:
                continue
            group = [(ni, bi)]
            used[i] = True
            for j in range(i + 1, len(all_boxes)):
                nj, bj = all_boxes[j]
                if used[j] or nj in {g[0] for g in group}:
                    continue
                if box_iou([bi.box], [bj.box])[0, 0] >= iou:
                    group.append((nj, bj))
                    used[j] = True
            label, cnt = Counter(b.label for _, b in group).most_common(1)[0]
            if len(group) >= need:
                box = np.mean([b.box for _, b in group], axis=0).tolist()
                out.add_box(img, box, label, score=len(group) / k, source="consensus")
                agreed += 1
        rows.append({"image": img, "boxes_agreed": agreed, "boxes_total": len(all_boxes)})
    return out, {"per_image": pl.DataFrame(rows)}


# ── active learning, pseudo-labels, auto-labels ──────────────────────────────

def uncertainty(probs, method: str = "entropy") -> np.ndarray:
    P = probs.to_numpy() if isinstance(probs, pl.DataFrame) else np.asarray(probs, dtype=float)
    if method == "entropy":
        return -(P * np.log(np.clip(P, 1e-12, 1))).sum(axis=1) / np.log(max(2, P.shape[1]))
    s = np.sort(P, axis=1)
    if method == "margin":
        return 1 - (s[:, -1] - s[:, -2]) if P.shape[1] > 1 else 1 - s[:, -1]
    if method == "least_confidence":
        return 1 - s[:, -1]
    raise ValueError("method must be entropy, margin or least_confidence")


def k_center_greedy(vectors, n: int, *, already=None, seed: int = 0) -> list:
    """Pick ``n`` points that cover the embedding space (each far from those already chosen)."""
    x = np.asarray(vectors, dtype=float)
    rng = np.random.default_rng(seed)
    chosen = list(already or [])
    dist = np.full(len(x), np.inf)
    for c in chosen:
        dist = np.minimum(dist, np.linalg.norm(x - x[c], axis=1))
    if not chosen:
        first = int(rng.integers(len(x)))
        chosen_new = [first]
        dist = np.linalg.norm(x - x[first], axis=1)
    else:
        chosen_new = []
    while len(chosen_new) < n and len(chosen_new) + len(chosen) < len(x):
        nxt = int(np.argmax(dist))
        chosen_new.append(nxt)
        dist = np.minimum(dist, np.linalg.norm(x - x[nxt], axis=1))
    return chosen_new[:n]


def select_for_labeling(images, n: int = 50, *, probs=None, embeddings=None, strategy: str = "hybrid",
                        method: str = "entropy", labeled=None, seed: int = 0) -> pl.DataFrame:
    """Active learning: which unlabelled images to label next.

    ``strategy``: ``uncertainty`` (needs ``probs`` from the current model), ``diversity`` (needs
    ``embeddings``), ``hybrid`` (the most uncertain 3n, then the most diverse n of those) or ``random``."""
    items = image_list(images)
    names = [name_of(it, i) for i, it in enumerate(items)]
    rng = np.random.default_rng(seed)
    unc = uncertainty(probs, method) if probs is not None else None
    if strategy == "random":
        pick = list(rng.choice(len(items), size=min(n, len(items)), replace=False))
    elif strategy == "uncertainty":
        if unc is None:
            raise ValueError("strategy='uncertainty' needs probs=")
        pick = list(np.argsort(-unc)[:n])
    elif strategy == "diversity":
        if embeddings is None:
            raise ValueError("strategy='diversity' needs embeddings=")
        pick = k_center_greedy(embeddings, n, already=labeled, seed=seed)
    elif strategy == "hybrid":
        if unc is None or embeddings is None:
            raise ValueError("strategy='hybrid' needs probs= and embeddings=")
        pool = np.argsort(-unc)[:min(len(items), 3 * n)]
        sub = k_center_greedy(np.asarray(embeddings)[pool], n, seed=seed)
        pick = [int(pool[i]) for i in sub]
    else:
        raise ValueError("strategy must be uncertainty, diversity, hybrid or random")
    return pl.DataFrame({"rank": list(range(1, len(pick) + 1)), "image": [names[int(i)] for i in pick],
                         "uncertainty": [None if unc is None else round(float(unc[int(i)]), 4) for i in pick]})


def pseudo_label(images, model, *, threshold: float = 0.9, classes=None) -> AnnotationSet:
    """Image-level labels where a classifier is confident. ``model``: anything with ``predict_proba``
    (a ``VisionClassifier``, an MLPilot ``AutoML`` on image features ...) or a probability matrix."""
    items = image_list(images)
    P = model if isinstance(model, (np.ndarray, pl.DataFrame)) else model.predict_proba(items)
    cols = list(P.columns) if isinstance(P, pl.DataFrame) else list(classes or getattr(model, "classes_", range(np.asarray(P).shape[1])))
    P = P.to_numpy() if isinstance(P, pl.DataFrame) else np.asarray(P)
    out = AnnotationSet(categories=[str(c) for c in cols])
    for i, row in enumerate(P):
        j = int(np.argmax(row))
        if row[j] >= threshold:
            a = out.get(name_of(items[i], i))
            a.labels = [str(cols[j])]
    return out


def auto_label(images, detector, *, threshold: float = 0.5, classes=None) -> AnnotationSet:
    """Draft boxes (and masks as polygons) from any detector (``ObjectDetector``, open-vocabulary
    ``ObjectDetector("owlv2", classes=[...])``, ``Segmenter("maskrcnn")``); ``source="model"`` for review."""
    out = AnnotationSet()
    for i, it in enumerate(image_list(images)):
        name = name_of(it, i)
        im = to_pil(it)
        a = out.get(name)
        a.width, a.height = im.size
        dets = detector.detect(im, threshold=threshold, **({"classes": classes} if classes else {})) \
            if hasattr(detector, "detect") else detector.segment(im, threshold=threshold)
        for d in dets:
            if d.mask is not None:
                poly = mask_to_polygon(d.mask)
                if poly:
                    out.add_polygon(name, poly, d.label, score=d.score, source="model")
                    continue
            out.add_box(name, d.box, d.label, score=d.score, source="model")
    return out


def mask_to_polygon(mask, *, tolerance: float = 1.5) -> list:
    """The outline of the largest region in a boolean mask as ``[[x, y], ...]`` (needs OpenCV)."""
    import cv2
    m = (np.asarray(mask) > 0).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    c = max(contours, key=cv2.contourArea)
    approx = cv2.approxPolyDP(c, tolerance, True).reshape(-1, 2)
    return approx.tolist() if len(approx) >= 3 else []


class ReviewQueue:
    """Human-in-the-loop review of model-drafted annotations, saved to a JSON file after every decision.

    >>> q = ReviewQueue("review.json", auto_label(images, detector))
    >>> for item in q.pending(): ...            # show item, then:
    >>> q.approve(image); q.correct(image, boxes=[...]); q.reject(image)
    >>> final = q.approved()                    # an AnnotationSet of accepted work
    """

    def __init__(self, path, drafts: AnnotationSet | None = None):
        self.path = Path(path)
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.drafts = AnnotationSet.from_coco(data["drafts"])
            self.decisions = data["decisions"]
        else:
            self.drafts = drafts or AnnotationSet()
            self.decisions = {}
        if drafts is not None and self.path.exists():
            for a in drafts.images:
                if a.image not in {x.image for x in self.drafts.images}:
                    self.drafts.images.append(a)
        self._save()

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"drafts": self.drafts.to_coco(), "decisions": self.decisions}, indent=1),
                             encoding="utf-8")

    def pending(self) -> list:
        return [a for a in self.drafts.images if a.image not in self.decisions]

    def approve(self, image: str, reviewer: str | None = None):
        self.decisions[image] = {"status": "approved", "reviewer": reviewer}
        self._save()

    def reject(self, image: str, reason: str = "", reviewer: str | None = None):
        self.decisions[image] = {"status": "rejected", "reason": reason, "reviewer": reviewer}
        self._save()

    def correct(self, image: str, *, boxes=None, labels=None, reviewer: str | None = None):
        a = self.drafts.get(image)
        if boxes is not None:
            a.boxes = [Box(list(map(float, b["box"])), str(b["label"])) for b in boxes]
        if labels is not None:
            a.labels = [str(v) for v in ([labels] if isinstance(labels, str) else labels)]
        self.decisions[image] = {"status": "corrected", "reviewer": reviewer}
        self._save()

    def approved(self) -> AnnotationSet:
        keep = {k for k, v in self.decisions.items() if v["status"] in ("approved", "corrected")}
        out = AnnotationSet([a for a in self.drafts.images if a.image in keep], self.drafts.categories)
        for a in out.images:
            for b in a.boxes:
                b.source = "human"
        return out

    def progress(self) -> dict:
        c = Counter(v["status"] for v in self.decisions.values())
        return {"total": len(self.drafts.images), "pending": len(self.pending()), **dict(c)}


# ── a self-contained annotation tool ─────────────────────────────────────────

_TOOL_JS = r"""
const S={i:0,tool:'box',label:CLASSES[0]||'object',pts:[],drag:null};
const cv=document.getElementById('c'),ctx=cv.getContext('2d'),img=new Image();
function cur(){return DATA.images[S.i]}
function load(){img.onload=()=>{const a=cur();a.width=img.naturalWidth;a.height=img.naturalHeight;
 const sc=Math.min(6,900/img.naturalWidth,620/img.naturalHeight);cv.width=img.naturalWidth*sc;cv.height=img.naturalHeight*sc;S.sc=sc;draw();};
 img.src=cur().src;document.getElementById('name').textContent=(S.i+1)+' / '+DATA.images.length+'  '+cur().file;
 document.getElementById('lab').value=(cur().labels||[]).join(', ');}
function draw(){ctx.drawImage(img,0,0,cv.width,cv.height);const a=cur(),k=S.sc;ctx.lineWidth=2;ctx.font='13px sans-serif';
 (a.boxes||[]).forEach((b,j)=>{ctx.strokeStyle=b.source==='model'?'#f4a261':'#e63946';ctx.strokeRect(b.box[0]*k,b.box[1]*k,(b.box[2]-b.box[0])*k,(b.box[3]-b.box[1])*k);ctx.fillStyle=ctx.strokeStyle;ctx.fillText(b.label,b.box[0]*k+3,b.box[1]*k+14);});
 (a.polygons||[]).forEach(p=>{ctx.strokeStyle='#2a9d8f';ctx.beginPath();p.points.forEach((q,j)=>j?ctx.lineTo(q[0]*k,q[1]*k):ctx.moveTo(q[0]*k,q[1]*k));ctx.closePath();ctx.stroke();ctx.fillStyle='#2a9d8f';ctx.fillText(p.label,p.points[0][0]*k+3,p.points[0][1]*k+14);});
 if(S.pts.length){ctx.strokeStyle='#2a9d8f';ctx.beginPath();S.pts.forEach((q,j)=>j?ctx.lineTo(q[0]*k,q[1]*k):ctx.moveTo(q[0]*k,q[1]*k));ctx.stroke();}
 if(S.drag){const d=S.drag;ctx.strokeStyle='#e63946';ctx.strokeRect(d.x0*k,d.y0*k,(d.x1-d.x0)*k,(d.y1-d.y0)*k);}}
function xy(e){const r=cv.getBoundingClientRect();return[(e.clientX-r.left)/S.sc,(e.clientY-r.top)/S.sc]}
cv.onmousedown=e=>{const[x,y]=xy(e);if(S.tool==='box')S.drag={x0:x,y0:y,x1:x,y1:y};else{S.pts.push([x,y]);draw();}};
cv.onmousemove=e=>{if(S.drag){const[x,y]=xy(e);S.drag.x1=x;S.drag.y1=y;draw();}};
cv.onmouseup=()=>{if(S.drag){const d=S.drag,b=[Math.min(d.x0,d.x1),Math.min(d.y0,d.y1),Math.max(d.x0,d.x1),Math.max(d.y0,d.y1)];
 if(b[2]-b[0]>3&&b[3]-b[1]>3){(cur().boxes=cur().boxes||[]).push({box:b,label:S.label,source:'human'});}S.drag=null;draw();}};
cv.ondblclick=()=>{if(S.tool==='polygon'&&S.pts.length>=3){(cur().polygons=cur().polygons||[]).push({points:S.pts.slice(0,-1),label:S.label});S.pts=[];draw();}};
function setTool(t){S.tool=t;S.pts=[];document.querySelectorAll('.tool').forEach(b=>b.classList.toggle('on',b.dataset.t===t));}
function undo(){const a=cur();if(S.pts.length){S.pts.pop()}else if(S.tool==='polygon'&&(a.polygons||[]).length){a.polygons.pop()}else if((a.boxes||[]).length){a.boxes.pop()}draw();}
function go(d){cur().labels=document.getElementById('lab').value.split(',').map(s=>s.trim()).filter(Boolean);S.i=Math.max(0,Math.min(DATA.images.length-1,S.i+d));S.pts=[];load();}
function exportCoco(){go(0);const cats=[...new Set([...CLASSES,...DATA.images.flatMap(a=>[...(a.labels||[]),...(a.boxes||[]).map(b=>b.label),...(a.polygons||[]).map(p=>p.label)])])];
 const cid=Object.fromEntries(cats.map((c,i)=>[c,i+1]));let anns=[],n=1;
 const ims=DATA.images.map((a,i)=>{(a.boxes||[]).forEach(b=>anns.push({id:n++,image_id:i+1,category_id:cid[b.label],bbox:[b.box[0],b.box[1],b.box[2]-b.box[0],b.box[3]-b.box[1]],iscrowd:0}));
 (a.polygons||[]).forEach(p=>{const xs=p.points.map(q=>q[0]),ys=p.points.map(q=>q[1]);anns.push({id:n++,image_id:i+1,category_id:cid[p.label],segmentation:[p.points.flat()],bbox:[Math.min(...xs),Math.min(...ys),Math.max(...xs)-Math.min(...xs),Math.max(...ys)-Math.min(...ys)],iscrowd:0});});
 return{id:i+1,file_name:a.file,width:a.width,height:a.height,labels:a.labels||[]};});
 const blob=new Blob([JSON.stringify({images:ims,annotations:anns,categories:cats.map(c=>({id:cid[c],name:c}))},null,1)],{type:'application/json'});
 const u=document.createElement('a');u.href=URL.createObjectURL(blob);u.download='annotations.coco.json';u.click();}
document.getElementById('cls').innerHTML=CLASSES.map(c=>`<option>${c}</option>`).join('');
document.getElementById('cls').onchange=e=>S.label=e.target.value;
document.addEventListener('keydown',e=>{if(e.target.tagName==='INPUT')return;if(e.key==='ArrowRight')go(1);if(e.key==='ArrowLeft')go(-1);if(e.key==='z')undo();if(e.key==='b')setTool('box');if(e.key==='p')setTool('polygon');});
load();
"""


def annotation_tool(images, path, *, classes=None, drafts: AnnotationSet | None = None, embed: bool = False,
                    title: str = "MLPilot annotation") -> Path:
    """Write an HTML annotation tool: draw boxes (drag) and polygons (click points, double-click to close),
    set image-level labels, review model drafts (orange), then **Export COCO**. Open the file in a browser.

    Images are referenced by relative path (put the page next to them) or embedded with ``embed=True``."""
    import base64
    import io
    path = Path(path)
    items = image_list(images)
    entries = []
    for i, it in enumerate(items):
        name = name_of(it, i)
        if embed or not isinstance(it, str):
            im = to_pil(it)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=88)
            src = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        else:
            try:
                src = Path(it).resolve().relative_to(path.parent.resolve()).as_posix()
            except ValueError:
                src = Path(it).resolve().as_uri()
        e: dict = {"file": name, "src": src, "labels": [], "boxes": [], "polygons": []}
        if drafts is not None:
            d = drafts.get(name)
            e["labels"] = d.labels
            e["boxes"] = [{"box": b.box, "label": b.label, "source": b.source} for b in d.boxes]
            e["polygons"] = [{"points": p.points, "label": p.label} for p in d.polygons]
        entries.append(e)
    cls = list(classes or (drafts.categories if drafts is not None else []) or ["object"])
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px;color:#222}}#bar{{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:8px}}
button{{padding:6px 10px;border:1px solid #bbb;border-radius:6px;background:#fafafa;cursor:pointer}}button.on{{background:#222;color:#fff}}
canvas{{border:1px solid #ddd;cursor:crosshair}}#name{{font-size:13px;color:#555}}</style></head><body>
<h3>{html.escape(title)}</h3><div id="bar">
<button class="tool on" data-t="box" onclick="setTool('box')">Box (b)</button><button class="tool" data-t="polygon" onclick="setTool('polygon')">Polygon (p)</button>
<select id="cls"></select><button onclick="undo()">Undo (z)</button><button onclick="go(-1)">&larr; Prev</button><button onclick="go(1)">Next &rarr;</button>
<label>Image labels <input id="lab" size="24" placeholder="cat, outdoor"></label><button onclick="exportCoco()">Export COCO</button>
<span id="name"></span></div><canvas id="c"></canvas>
<p style="font-size:12px;color:#666">Box: drag. Polygon: click points, double-click to close. Orange boxes are model drafts.</p>
<script>const DATA={{images:{json.dumps(entries)}}};const CLASSES={json.dumps(cls)};{_TOOL_JS}</script></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path
