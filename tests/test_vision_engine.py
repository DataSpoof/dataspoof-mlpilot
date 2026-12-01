"""mlpilot.vision: dataset intelligence, annotations, transforms, evaluation, drift, leakage, deep models."""

import importlib.util
import json
import shutil
import zlib

import numpy as np
import polars as pl
import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image, ImageDraw, ImageFilter  # noqa: E402

import mlpilot  # noqa: E402

V = mlpilot.vision
HAS_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torchvision") is not None
HAS_CV2 = importlib.util.find_spec("cv2") is not None
COLOURS = {"circle": (220, 40, 40), "square": (40, 60, 220), "triangle": (30, 170, 60)}


def _shape(kind, seed, size=64):
    rng = np.random.default_rng(seed)
    im = Image.new("RGB", (size, size), tuple(int(v) for v in rng.integers(200, 255, 3)))
    d = ImageDraw.Draw(im)
    cx, cy = (int(v) for v in rng.integers(22, 42, 2))
    r = int(rng.integers(10, 18))
    col = tuple(int(np.clip(c + rng.integers(-25, 25), 0, 255)) for c in COLOURS[kind])
    if kind == "circle":
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=col)
    elif kind == "square":
        d.rectangle((cx - r, cy - r, cx + r, cy + r), fill=col)
    else:
        d.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=col)
    arr = np.asarray(im).astype(np.int16) + rng.integers(-8, 8, (size, size, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), [cx - r, cy - r, cx + r, cy + r]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("shapes")
    boxes = {}
    for split, n in (("train", 16), ("test", 5)):
        for kind in COLOURS:
            (root / split / kind).mkdir(parents=True)
            for i in range(n):
                im, box = _shape(kind, zlib.crc32(f"{split}{kind}{i}".encode()))
                p = root / split / kind / f"{kind}_{split}_{i:03d}.png"
                im.save(p)
                boxes[str(p)] = (kind, box)
    src = root / "train" / "circle" / "circle_train_000.png"
    shutil.copy(src, root / "train" / "circle" / "circle_train_dup.png")
    shutil.copy(src, root / "test" / "circle" / "circle_test_leak.png")
    _shape("square", 999)[0].save(root / "train" / "triangle" / "triangle_train_wrong.png")
    Image.fromarray(np.random.default_rng(5).integers(0, 255, (64, 64, 3)).astype(np.uint8)).save(
        root / "train" / "square" / "square_noise.png")
    (root / "train" / "square" / "square_corrupt.png").write_bytes(b"not an image")
    return root, boxes


@pytest.fixture(scope="module")
def ds(data):
    return V.load(data[0])


@pytest.fixture(scope="module")
def report(ds):
    return ds.analyze(encoder="handcrafted")


# ── loading and dataset intelligence ─────────────────────────────────────────

def test_load_layouts(data, ds, tmp_path):
    root, _ = data
    assert len(ds) == 3 * 21 + 5 and set(ds.splits) == {"train", "test"}
    assert set(ds.labels) == {"circle", "square", "triangle"}
    train = ds.split("train")
    assert all("train" in p for p in train.items)
    flat = V.load(root / "train")
    assert flat.splits is None and "circle" in set(flat.labels)
    frame = pl.DataFrame({"image": train.items[:3], "label": ["a", "b", "c"]})
    assert V.load(frame).labels == ["a", "b", "c"]
    frame.write_csv(tmp_path / "list.csv")
    assert len(V.load(tmp_path / "list.csv")) == 3
    assert "label" in ds.frame().columns and "split" in ds.frame().columns


def test_readiness_report(report):
    kinds = {k for _, k, _ in report.issues}
    assert {"unreadable", "exact_duplicates", "label_issues", "split_leakage", "visual_outliers"} <= kinds
    assert 0 < report.readiness < 100 and report.clusters.k >= 2
    assert any("triangle_train_wrong" in p for p in report.label_issues["image"].to_list())
    assert report.label_issues.filter(pl.col("image").str.contains("triangle_train_wrong"))["suggested"][0] == "square"
    assert any("square_noise" in p for p in report.outliers.filter(pl.col("outlier"))["image"].to_list())
    assert report.recommendation["task"] == "classification"
    assert "readiness" in report.summary() and report.to_dict()["n_images"] == report.n_images
    assert {"complexity", "object_estimate", "background", "watermark_score", "synthetic_score"} <= set(report.content.columns)


def test_report_html(report, tmp_path):
    page = report.save_html(tmp_path / "r.html").read_text(encoding="utf-8")
    assert "readiness" in page and "label_issues" in page


def test_content_analysis(data):
    img = next(iter(data[1]))
    c = V.complexity_score(img)
    assert 0 <= c["complexity"] <= 1
    assert V.estimate_object_count(img) >= 1
    bg = V.background_analysis(img)
    assert bg["background"] == "plain" and 0 < bg["foreground_share"] < 0.6
    comp = V.composition_analysis(img)
    assert 0 <= comp["subject_x"] <= 1 and isinstance(comp["issues"], list)
    assert not V.detect_watermark(img)["watermark"]
    assert V.detect_orientation(img)["suggested_rotation"] in (0, 90, 180, 270)
    syn = V.synthetic_likelihood(img)
    assert 0 <= syn["synthetic_score"] <= 1 and isinstance(syn["evidence"], list)
    busy = Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64, 3)).astype(np.uint8))
    assert V.complexity_score(busy)["complexity"] > c["complexity"]


def test_watermark_detection():
    base = Image.new("RGB", (256, 256), (120, 160, 200))
    marked = base.copy()
    d = ImageDraw.Draw(marked)
    for k in range(4):
        d.text((168, 200 + 12 * k), "(c) STOCKPHOTO", fill=(255, 255, 255))
    assert V.detect_watermark(marked)["watermark_score"] > V.detect_watermark(base)["watermark_score"]
    stamped = []
    for s in range(8):
        im = Image.fromarray(np.random.default_rng(s).integers(60, 200, (128, 128, 3)).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(4))
        ImageDraw.Draw(im).rectangle((90, 100, 124, 124), outline=(255, 255, 255), width=2)
        stamped.append(im)
    assert V.repeated_overlay(stamped, threshold=0.8)["found"]


def test_synthetic_metadata(tmp_path):
    from PIL import PngImagePlugin
    info = PngImagePlugin.PngInfo()
    info.add_text("parameters", "a cat, Steps: 30, Sampler: Euler, Model: sdxl")
    path = tmp_path / "gen.png"
    Image.new("RGB", (64, 64), (128, 128, 128)).save(path, pnginfo=info)
    assert V.synthetic_likelihood(str(path))["likely_synthetic"]


def test_clusters_outliers_index(ds):
    items = [ds.items[i] for i in ds.readable_indices()]
    cl = V.cluster_images(items, encoder="handcrafted", k=3)
    assert cl.k == 3 and cl.to_frame().height == len(items) and len(cl.representatives) == 3
    out = V.find_outliers(items, encoder="handcrafted")
    assert "square_noise" in out["image"][0]
    idx = V.ImageIndex(items, encoder="handcrafted")
    hits = idx.search(items[0], 3)
    assert hits[0][0] == items[0] and hits[0][1] == pytest.approx(1.0)
    assert idx.duplicates(0.999).height >= 1


def test_encoder_handcrafted_and_cache(ds, tmp_path):
    items = [ds.items[i] for i in ds.readable_indices()][:6]
    enc = V.ImageEncoder("handcrafted", cache_dir=tmp_path)
    a = enc.encode(items)
    assert a.shape[0] == 6 and np.allclose(np.linalg.norm(a, axis=1), 1)
    assert np.allclose(enc.encode(items), a)
    assert enc.encode(items[0]).ndim == 1
    assert V.embed_images(items, "handcrafted").shape == a.shape


# ── leakage, curation, versioning, drift ─────────────────────────────────────

def test_leakage(ds):
    lk = ds.leakage()
    assert lk.leaked and "exact_duplicate" in set(lk.findings["kind"])
    assert all("leak" in a or "leak" in b for a, b in lk.findings.filter(pl.col("kind") == "exact_duplicate")
               .select("image_a", "image_b").iter_rows())
    split = V.leakage_safe_split(ds.items, test_size=0.25)
    groups = V.leakage_groups(ds.items)
    train_groups = {groups[i] for i in split["train"]}
    assert not any(groups[i] in train_groups for i in split["test"])
    assert len(split["test"]) >= 5


def test_video_frame_and_subject_leakage(tmp_path):
    frames = []
    for i in range(6):
        p = tmp_path / f"clip7_frame_{i:04d}.png"
        _shape("circle", 100 + i)[0].save(p)
        frames.append(str(p))
    lk = V.detect_leakage({"train": frames[:3], "test": frames[3:]}, subjects={"train": ["p1"] * 3, "test": ["p1", "p2", "p3"]})
    assert {"same_video_clip", "same_subject"} <= set(lk.findings["kind"])


def test_curation_requires_approval(ds, report, tmp_path):
    plan = ds.curate(report)
    actions = plan.to_frame()
    assert {"remove", "relabel"} <= set(actions["action"])
    with pytest.raises(PermissionError):
        plan.apply(out=tmp_path / "c")
    cur = plan.apply(approved=True, out=tmp_path / "c", relabel=True)
    assert len(cur) < len(ds) and (tmp_path / "c" / "curation_log.csv").exists()
    assert any("triangle_train_wrong" in p for p in (tmp_path / "c" / "square").iterdir().__iter__().__class__ and
               [str(x) for x in (tmp_path / "c" / "square").iterdir()])
    assert ds.items[0] in ds.items                                   # originals untouched
    from pathlib import Path
    assert all(Path(p).exists() for p in ds.items)


def test_curation_balance(data, tmp_path):
    root, _ = data
    ds = V.load(root / "train")
    keep = [i for i, (it, lab) in enumerate(zip(ds.items, ds.labels)) if lab != "triangle" or "000" in it or "001" in it]
    small = ds.subset(keep)
    small.embeddings("handcrafted")
    plan = small.curate(small.analyze(encoder="handcrafted", content=False, conditions=False), max_ratio=2.0)
    bal = {r["label"]: r for r in plan.balance.iter_rows(named=True)}
    assert bal["triangle"]["change"] > 0
    out = plan.apply(approved=True, out=tmp_path / "bal")
    assert sum(1 for p in out.items if "aug_" in p) == bal["triangle"]["change"]


def test_versioning(ds, tmp_path):
    ds.commit(tmp_path / "repo", "shapes", message="v1")
    changed = V.ImageDataset(ds.items[1:], ["x"] + ds.labels[2:], splits=ds.splits[1:])
    changed.commit(tmp_path / "repo", "shapes", message="v2")
    diff = V.diff_versions(tmp_path / "repo", "shapes", 1, 2)
    assert diff["removed"] == [ds.items[0]] and diff["changed_label"] == [ds.items[1]]


def test_image_drift(ds):
    from mlpilot.media import apply_condition
    from mlpilot.vision._io import to_pil
    train, test = ds.split("train").items, ds.split("test").items
    mon = V.ImageDriftMonitor(train, encoder="handcrafted")
    same = mon.check(test)
    assert not any(c.drift for c in same.checks if c.name.endswith("_psi"))
    dark = mon.check([apply_condition(to_pil(i), "low_light", severity=4) for i in test])
    assert dark.drift and {c.name for c in dark.checks if c.drift} >= {"brightness_psi", "embedding_auc"}
    assert "Image drift" in dark.summary() and dark.to_dict()["drift"]


# ── annotations ──────────────────────────────────────────────────────────────

@pytest.fixture()
def ann(data):
    a = V.AnnotationSet()
    for path, (kind, box) in list(data[1].items())[:12]:
        a.add_box(path, box, kind)
    first = list(data[1])[0]
    a.add_polygon(first, [[5, 5], [30, 5], [18, 30]], "triangle")
    a.set_label(first, ["circle", "outdoor"])
    return a


def test_annotation_formats_roundtrip(ann, data, tmp_path):
    coco = ann.to_coco(tmp_path / "c.json")
    assert len(coco["images"]) == 12 and len(coco["annotations"]) == 13
    back = V.AnnotationSet.from_coco(tmp_path / "c.json")
    assert sum(len(a.boxes) for a in back.images) == 12 and sum(len(a.polygons) for a in back.images) == 1
    assert back.get(list(data[1])[0]).labels == ["circle", "outdoor"]
    ann.to_yolo(tmp_path / "yolo", segmentation=True)
    y = V.AnnotationSet.from_yolo(tmp_path / "yolo" / "labels", [a.image for a in ann.images])
    b0, y0 = ann.images[1].boxes[0].box, y.images[1].boxes[0].box
    assert np.allclose(b0, y0, atol=0.01) and y.images[1].boxes[0].label == ann.images[1].boxes[0].label
    ann.to_voc(tmp_path / "voc")
    assert sum(len(a.boxes) for a in V.AnnotationSet.from_voc(tmp_path / "voc").images) == 13
    ann.to_labelme(tmp_path / "lm")
    lm = V.AnnotationSet.from_labelme(tmp_path / "lm")
    assert sum(len(a.polygons) for a in lm.images) == 1 and sum(len(a.boxes) for a in lm.images) == 12
    assert ann.to_frame().height == 15 and ann.class_counts()["circle"] >= 1
    mask = ann.images[0].polygons[0].to_mask(64, 64)
    assert mask.sum() > 50


def test_validate_annotations(ann):
    img = ann.images[1].image
    ann.add_box(img, [500, 500, 600, 600], "circle")
    ann.add_box(img, [10, 10, 10, 20], "circle")
    ann.add_box(img, ann.images[1].boxes[0].box, "square")
    ann.add_box(img, [1, 1, 3, 3], "dog")
    issues = V.validate_annotations(ann, classes=list(COLOURS))
    kinds = set(issues["issue"])
    assert {"out_of_bounds", "invalid_box", "conflicting_labels", "tiny_box", "unknown_class"} <= kinds


def test_consensus_and_kappa():
    merged, rep = V.label_consensus({"a": {"x": "cat", "y": "dog"}, "b": {"x": "cat", "y": "cat"}, "c": {"x": "cat", "y": "dog"}})
    assert merged == {"x": "cat", "y": "dog"} and -1 <= rep["fleiss_kappa"] <= 1
    assert V.fleiss_kappa([["a", "a"], ["b", "b"]]) == pytest.approx(1.0)
    s1, s2, s3 = V.AnnotationSet(), V.AnnotationSet(), V.AnnotationSet()
    s1.add_box("i", [0, 0, 10, 10], "car")
    s2.add_box("i", [1, 1, 11, 11], "car")
    s3.add_box("i", [50, 50, 60, 60], "car")
    out, rep2 = V.label_consensus({"a": s1, "b": s2, "c": s3})
    assert len(out.get("i").boxes) == 1 and out.get("i").boxes[0].source == "consensus"


def test_active_learning_and_pseudo_labels(ds):
    items = [ds.items[i] for i in ds.readable_indices()][:30]
    rng = np.random.default_rng(0)
    probs = rng.dirichlet([1, 1, 1], size=len(items))
    probs[3] = [0.34, 0.33, 0.33]
    emb = V.ImageEncoder("handcrafted").encode(items)
    unc = V.select_for_labeling(items, 5, probs=probs, strategy="uncertainty")
    assert unc["image"][0] == items[3]
    div = V.select_for_labeling(items, 5, embeddings=emb, strategy="diversity")
    assert div.height == 5 and div["image"].n_unique() == 5
    assert V.select_for_labeling(items, 5, probs=probs, embeddings=emb).height == 5
    with pytest.raises(ValueError):
        V.select_for_labeling(items, 5, strategy="uncertainty")
    pl_set = V.pseudo_label(items, probs, threshold=0.8, classes=["a", "b", "c"])
    assert all(a.labels for a in pl_set.images) and len(pl_set.images) == int((probs.max(axis=1) >= 0.8).sum())


def test_review_queue_persists(ann, tmp_path):
    q = V.ReviewQueue(tmp_path / "rq.json", ann)
    first, second = ann.images[0].image, ann.images[1].image
    q.approve(first, reviewer="ana")
    q.correct(second, boxes=[{"box": [1, 2, 30, 40], "label": "square"}])
    q.reject(ann.images[2].image, reason="blurry")
    again = V.ReviewQueue(tmp_path / "rq.json")
    assert again.progress() == {"total": 12, "pending": 9, "approved": 1, "corrected": 1, "rejected": 1}
    approved = again.approved()
    assert len(approved) == 2 and approved.get(second).boxes[0].label == "square"


def test_annotation_tool_page(ann, tmp_path):
    page = V.annotation_tool([a.image for a in ann.images[:3]], tmp_path / "tool.html", classes=list(COLOURS),
                             drafts=ann, embed=True).read_text(encoding="utf-8")
    assert "exportCoco" in page and "data:image/jpeg;base64," in page
    data = json.loads(page.split("const DATA={images:")[1].split("};const CLASSES")[0])
    assert len(data) == 3 and data[0]["boxes"]


# ── transforms ───────────────────────────────────────────────────────────────

def test_transforms(data):
    img = list(data[1])[0]
    other = list(data[1])[30]
    assert V.super_resolve(img, scale=2).size == (128, 128)
    for out in (V.deblur(img), V.deblur(img, kind="motion", method="richardson_lucy", iterations=3),
                V.normalize_color(img), V.normalize_color(img, method="histogram", reference=other),
                V.fourier_domain_adaptation(img, other), V.random_erasing(img), V.mixup(img, other)[0], V.cutmix(img, other)[0]):
        assert out.size == (64, 64)
    _, mixed = V.mixup(img, other, label_a=[1, 0], label_b=[0, 1])
    assert mixed.sum() == pytest.approx(1.0)
    canvas, boxes = V.mosaic([img, other, img, other], [[{"box": data[1][img][1], "label": "c"}]] * 4, size=128)
    assert canvas.size == (128, 128) and boxes and all(b["box"][2] <= 128 for b in boxes)
    tta = V.tta_predict(lambda ims: np.full((len(ims), 2), 0.5), [img, other])
    assert tta.shape == (2, 2)


@pytest.mark.skipif(not HAS_CV2, reason="needs OpenCV")
def test_opencv_transforms(data):
    img = list(data[1])[0]
    mask = np.zeros((64, 64), bool)
    mask[10:20, 10:20] = True
    assert V.inpaint(img, mask).size == (64, 64)
    rgba = V.remove_background(img, method="grabcut")
    assert rgba.mode == "RGBA"
    alpha = np.asarray(rgba)[..., 3]
    x1, y1, x2, y2 = data[1][img][1]
    assert alpha[(y1 + y2) // 2, (x1 + x2) // 2] > alpha[2, 2]
    assert V.undistort(img).size == (64, 64)
    assert V.normalize_color(img, method="reinhard", reference=list(data[1])[30]).size == (64, 64)
    doc = Image.new("RGB", (200, 200), (40, 40, 40))
    ImageDraw.Draw(doc).polygon([(30, 40), (170, 30), (180, 170), (20, 160)], fill=(250, 250, 250))
    assert V.find_quadrilateral(doc) is not None
    flat = V.correct_perspective(doc)
    assert np.asarray(flat).mean() > 200


# ── evaluation ───────────────────────────────────────────────────────────────

def test_classification_report_and_calibration():
    y = ["a", "b", "a", "c"]
    P = np.array([[.8, .1, .1], [.2, .7, .1], [.4, .5, .1], [.1, .1, .8]])
    rep = V.classification_report(y, P, ["a", "b", "c"])
    assert rep.metrics["accuracy"] == 0.75 and rep.metrics["top_k_accuracy"] == 1.0 and rep.metrics["roc_auc"] == 1.0
    assert rep.confusion.filter(pl.col("true") == "a")["b"][0] == 1
    assert rep.per_class.height == 3 and "macro F1" in rep.summary()
    assert V.classification_report(y, ["a", "b", "b", "c"]).metrics["accuracy"] == 0.75
    over = np.array([[0.99, 0.01]] * 50 + [[0.01, 0.99]] * 50)
    yi = np.array([0] * 30 + [1] * 20 + [1] * 30 + [0] * 20)
    t = V.fit_temperature(over, yi)
    assert t > 1.5
    calibrated = V.apply_temperature(over, t)
    assert V.expected_calibration_error(yi, calibrated)[0] < V.expected_calibration_error(yi, over)[0]


def test_detection_and_segmentation_metrics():
    gt = [[{"box": [0, 0, 10, 10], "label": "car"}, {"box": [20, 20, 30, 30], "label": "car"}]]
    perfect = [[{"box": [0, 0, 10, 10], "label": "car", "score": .9}, {"box": [20, 20, 30, 30], "label": "car", "score": .8}]]
    assert V.detection_metrics(perfect, gt)["mAP@0.5"] == 1.0
    half = [[{"box": [0, 0, 10, 10], "label": "car", "score": .9}, {"box": [50, 50, 60, 60], "label": "car", "score": .8}]]
    m = V.detection_metrics(half, gt)
    assert 0.4 < m["mAP@0.5"] < 0.6 and m["per_class"]["car"]["recall"] == 0.5
    assert V.box_iou([[0, 0, 10, 10]], [[5, 0, 15, 10]])[0, 0] == pytest.approx(1 / 3)
    a = np.zeros((10, 10), int)
    a[:5] = 1
    b = np.zeros((10, 10), int)
    b[:4] = 1
    s = V.segmentation_metrics([b], [a])
    assert s["pixel_accuracy"] == 0.9 and s["per_class_iou"][1] == 0.8 and 0 < s["mean_dice"] < 1
    assert V.mask_iou(a, a) == 1.0


def test_ood_slices_bias_gallery(ds, tmp_path):
    rng = np.random.default_rng(0)
    tr = rng.normal(size=(100, 4))
    od = V.ood_scores(probs=np.array([[0.9, 0.1], [0.5, 0.5]]), logits=np.array([[3.0, 0.0], [0.1, 0.1]]),
                      train_embeddings=tr, embeddings=np.vstack([tr[:1], tr[:1] + 20]))
    assert od["msp"][1] > od["msp"][0] and od["energy"][1] > od["energy"][0] and od["mahalanobis"][1] > od["mahalanobis"][0]
    assert V.ood_threshold(od["knn"]) >= 0
    sl = V.slice_metrics(["a"] * 10 + ["b"] * 10, ["a"] * 10 + ["a"] * 5 + ["b"] * 5, ["day"] * 10 + ["night"] * 10)
    assert sl["slice"][0] == "night" and sl["accuracy"][0] == 0.5
    br = V.bias_report(["a"] * 10, ["a"] * 6 + ["b"] * 4, {"camera": ["x"] * 5 + ["y"] * 5})
    assert br["max_gap"][0] == pytest.approx(0.8)
    items = [ds.items[i] for i in ds.readable_indices()][:6]
    page = V.error_gallery(items, ["a"] * 6, ["a", "b", "a", "b", "c", "a"], tmp_path / "g.html", confidence=[.9] * 6)
    text = page.read_text(encoding="utf-8")
    assert "true <b>a</b> &rarr; predicted <b>b</b> (2)" in text and text.count("<img") == 3


def test_occlusion_explanation_model_agnostic(data):
    img = list(data[1])[0]
    x1, y1, x2, y2 = data[1][img][1]

    def red_detector(images):                     # "probability" = amount of red in the image
        out = []
        for im in images:
            a = np.asarray(im.convert("RGB"), dtype=float) / 255
            red = float(((a[..., 0] > 0.6) & (a[..., 1] < 0.4)).mean()) * 5
            out.append([min(1, red), 1 - min(1, red)])
        return np.array(out)
    e = V.occlusion_map(red_detector, img, classes=["red", "other"], label="red")
    h = e.heatmap
    assert h[(y1 + y2) // 2, (x1 + x2) // 2] > h[2, 2]
    assert e.overlay().size == (64, 64)


# ── recommendation and CPU AutoCV ────────────────────────────────────────────

def test_recommend_tasks(ds, ann):
    assert V.recommend(ds)["task"] == "classification"
    assert V.recommend(V.ImageDataset(ds.items[:5]))["task"] == "retrieval"
    det = V.ImageDataset([a.image for a in ann.images], annotations=V.AnnotationSet(
        [V.ImageAnnotation(a.image, boxes=a.boxes) for a in ann.images]))
    assert V.recommend(det)["task"] == "detection"
    assert V.recommend(V.ImageDataset([a.image for a in ann.images], annotations=ann))["task"] == "segmentation"
    assert V.recommend(V.ImageDataset(ds.items[:4], [["a", "b"]] * 4))["task"] == "multilabel_classification"


def test_autocv_cpu(ds):
    pytest.importorskip("sklearn")
    tr = ds.split("train")
    tr = tr.subset([i for i, it in enumerate(tr.items) if "corrupt" not in it])
    auto = V.AutoCV(candidates=["features+automl"], time_budget=20, verbose=False).fit(tr)
    assert auto.best_name_ == "features+automl"
    te = ds.split("test")
    assert auto.evaluate(te.items, te.labels).metrics["accuracy"] >= 0.8
    assert auto.explain(te.items[:1], method="occlusion")[0].heatmap.shape == (64, 64)
    assert "AutoCV" in auto.summary()


def test_missing_backends_explain_themselves():
    if importlib.util.find_spec("transformers") is None:
        for call in (lambda: V.ZeroShotClassifier("clip"), lambda: V.caption(Image.new("RGB", (8, 8))),
                     lambda: V.ObjectDetector("owlv2", classes=["x"]).detect(Image.new("RGB", (8, 8)))):
            with pytest.raises(ImportError, match="transformers"):
                call()
    if importlib.util.find_spec("ultralytics") is None:
        with pytest.raises(ImportError, match="ultralytics"):
            V.ObjectDetector("yolo11n").detect(Image.new("RGB", (8, 8)))
    if not HAS_TORCH:
        with pytest.raises(ImportError, match="PyTorch"):
            V.VisionClassifier("resnet18").fit([Image.new("RGB", (8, 8))] * 2, ["a", "b"])


# ── deep learning (PyTorch, small randomly initialised networks: no downloads) ─

torch_only = pytest.mark.skipif(not HAS_TORCH, reason="needs torch + torchvision")


@pytest.fixture(scope="module")
def trained(ds, tmp_path_factory):
    if not HAS_TORCH:
        pytest.skip("needs torch + torchvision")
    tr = ds.split("train")
    tr = tr.subset([i for i, it in enumerate(tr.items) if "corrupt" not in it and "noise" not in it])
    ck = tmp_path_factory.mktemp("ckpt")
    clf = V.VisionClassifier("resnet18", pretrained=False, epochs=3, image_size=48, batch_size=16, lr=3e-3, backbone_lr=1.0,
                             mixup=0.2, cutmix=1.0, random_erasing=0.25, layer_decay=0.8, freeze_epochs=1,
                             checkpoint_dir=ck, patience=None, verbose=False).fit(tr.items, tr.labels)
    return clf, tr, ck


@torch_only
def test_vision_classifier_train_save_export(trained, ds, tmp_path):
    clf, tr, ck = trained
    te = ds.split("test")
    assert len(clf.history_) == 3 and (ck / "last.pt").exists()
    assert set(clf.predict(te.items)) <= set(clf.classes_)
    probs = clf.predict_proba(te.items[:3])
    assert probs.columns == clf.classes_ and np.allclose(probs.to_numpy().sum(axis=1), 1, atol=1e-4)
    assert len(clf.predict(te.items[:3], tta=True)) == 3
    assert clf.embed(te.items[:2]).shape == (2, 512)
    assert "accuracy" in clf.evaluate(te.items, te.labels)
    clf.save(tmp_path / "m")
    back = V.VisionClassifier.load(tmp_path / "m")
    assert back.predict(te.items) == clf.predict(te.items)
    onnx_path = clf.export(tmp_path / "m.onnx")
    if importlib.util.find_spec("onnxruntime"):
        assert V.OnnxClassifier(onnx_path).predict(te.items) == clf.predict(te.items)
        assert V.ImageEncoder(f"onnx:{onnx_path}").encode(te.items[:2]).shape == (2, 3)
    clf.export(tmp_path / "m.ts", format="torchscript")
    assert V.VisionClassifier.load(tmp_path / "m").quantize().predict(te.items[:2])


@torch_only
def test_resume_from_checkpoint(trained):
    clf, tr, ck = trained
    more = V.VisionClassifier("resnet18", pretrained=False, epochs=4, image_size=48, batch_size=16, checkpoint_dir=ck,
                              resume=True, patience=None, verbose=False)
    with pytest.warns(UserWarning, match="fresh optimizer"):
        more.fit(tr.items, tr.labels)
    assert len(more.history_) == 4


@torch_only
def test_explanations_and_attacks(trained, ds):
    clf, _, _ = trained
    te = ds.split("test")
    for method in ("gradcam", "saliency", "smoothgrad", "occlusion", "auto"):
        e = V.explain(clf, te.items[:1], method=method)[0]
        assert e.heatmap.shape == (64, 64) and 0 <= e.heatmap.min() and e.heatmap.max() <= 1 and e.label in clf.classes_
    adv = V.adversarial_robustness(clf, te.items[:6], te.labels[:6], epsilons=(8 / 255,), method="fgsm")
    assert adv["accuracy"][1] <= adv["accuracy"][0] + 1e-9


@torch_only
def test_multilabel_distill_tune(trained, ds):
    pytest.importorskip("optuna")
    clf, tr, _ = trained
    te = ds.split("test")
    ml = V.VisionClassifier("resnet18", pretrained=False, epochs=1, image_size=32, verbose=False).fit(
        tr.items, [[lab, "shape"] for lab in tr.labels])
    assert ml.multilabel_ and all(isinstance(p, list) for p in ml.predict(te.items[:2]))
    st = V.distill(clf, tr.items[:20], student="mobilenet_v3_small", pretrained=False, epochs=1, labels=tr.labels[:20])
    assert st.classes_ == clf.classes_ and len(st.predict(te.items[:2])) == 2
    best, study = V.tune_classifier(tr.items[:24], tr.labels[:24], n_trials=2, backbones=("resnet18",), epochs=1,
                                    pretrained=False, image_size=32)
    assert len(study.trials) == 2 and best.classes_


@torch_only
def test_encoders_torch(ds, tmp_path):
    items = [ds.items[i] for i in ds.readable_indices()][:4]
    enc = V.ImageEncoder("resnet18", pretrained=False, cache_dir=tmp_path)
    v = enc.encode(items)
    assert v.shape == (4, 512) and np.allclose(enc.encode(items), v)
    assert V.create_backbone("mobilenet_v3_small", pretrained=False)[1] == 1024     # penultimate features
    assert "self-supervised" in V.list_backbones()


@torch_only
def test_detector_and_segmenter_training(data):
    boxes = data[1]
    ann = V.AnnotationSet()
    for p, (k, b) in list(boxes.items())[:8]:
        ann.add_box(p, b, k)
    det = V.train_detector(None, ann, model="fasterrcnn_mobilenet", epochs=1, pretrained_backbone=False, batch_size=4,
                           verbose=False)
    out = det.detect(ann.images[0].image, threshold=0.0)
    assert all(d.label in ann.categories for d in out)
    assert V.detections_frame([out], [ann.images[0].image]).height == len(out)
    assert V.draw_detections(ann.images[0].image, out[:2]).size == (64, 64)
    drafts = V.auto_label([a.image for a in ann.images[:2]], det, threshold=0.0)
    assert all(b.source == "model" for a in drafts.images for b in a.boxes)
    imgs, masks = [], []
    for p, (k, b) in list(boxes.items())[:8]:
        m = np.zeros((64, 64), np.uint8)
        m[b[1]:b[3], b[0]:b[2]] = list(COLOURS).index(k) + 1
        imgs.append(p)
        masks.append(m)
    seg = V.train_segmenter(imgs, masks, model="unet", num_classes=4, epochs=2, size=32, verbose=False)
    pred = seg.segment(imgs[0])
    assert pred.shape == (64, 64) and pred.max() < 4
    assert "mean_iou" in V.segmentation_metrics([pred], [masks[0]], num_classes=4)
    assert V.mask_overlay(imgs[0], pred).size == (64, 64)
