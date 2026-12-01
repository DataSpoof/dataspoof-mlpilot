"""AutoCV: recommend the task and the model, train candidates, compare, explain and export.

``recommend(dataset)`` reads what the data supports - folder labels -> classification, multi-labels ->
multi-label classification, boxes -> detection, polygons / masks -> segmentation, no labels ->
retrieval / clustering (or zero-shot / auto-labelling) - and suggests candidate models for the
dataset size and the hardware (CPU-only suggestions avoid fine-tuning large networks).

``AutoCV(task="auto", backbone="auto", accelerator="auto").fit(dataset)`` trains the candidates:

* ``"features+automl"`` - hand-crafted features + MLPilot AutoML (CPU, no deep learning);
* ``"embeddings+linear:<backbone>"`` - a frozen pretrained backbone + logistic regression (fast, strong);
* ``"finetune:<backbone>"`` - a fine-tuned ``VisionClassifier`` (when a GPU is present, or forced);

and keeps the best on a held-out split. ``explain(images, method="gradcam")`` and ``export("onnx")``
work on the winner. Detection / segmentation datasets train the corresponding torchvision models.
"""

from __future__ import annotations

from typing import Any

import time

import numpy as np
import polars as pl

from .backbones import device_of


def _has(m: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(m) is not None


def recommend(dataset, *, report=None, accelerator: str = "auto") -> dict:
    """``{"task", "model", "candidates", "why", "notes"}`` for an ``ImageDataset``."""
    ds = dataset
    n = len(ds.items)
    gpu = device_of(accelerator) in ("cuda", "mps")
    torch_ok = _has("torch")
    ann = ds.annotations
    notes = []
    if ann is not None and any(a.polygons for a in ann.images):
        task = "segmentation"
        model = "maskrcnn" if gpu else "unet"
        cands = ["maskrcnn", "yolo11n-seg", "unet"]
        why = "polygon / mask annotations"
    elif ann is not None and any(a.boxes for a in ann.images):
        task = "detection"
        model = "yolo11n" if _has("ultralytics") else "fasterrcnn_mobilenet"
        cands = ["yolo11n", "fasterrcnn_mobilenet", "rtdetr"]
        why = "bounding-box annotations"
    elif ds.labels is not None and any(isinstance(v, (list, tuple, set)) for v in ds.labels):
        task = "multilabel_classification"
        model = "finetune:convnext_tiny" if gpu else ("embeddings+linear:mobilenet_v3_small" if torch_ok else "features+automl")
        cands = ["embeddings+linear:dinov2", "finetune:efficientnet_b0", "features+automl"]
        why = "several labels per image"
    elif ds.labels is not None and sum(v is not None for v in ds.labels) >= 0.5 * n:
        task = "classification"
        k = len({str(v) for v in ds.labels if v is not None})
        if not torch_ok:
            model = "features+automl"
            notes.append("install PyTorch for pretrained backbones: much higher accuracy on natural images")
        elif gpu and n >= 2000:
            model = "finetune:convnext_tiny"
        elif n >= 5000:
            model = "finetune:efficientnet_b0"
        else:
            model = "embeddings+linear:mobilenet_v3_small" if not gpu else "embeddings+linear:dinov2"
        cands = ["features+automl"] + (["embeddings+linear:mobilenet_v3_small", "embeddings+linear:dinov2",
                                        "finetune:efficientnet_b0"] if torch_ok else [])
        why = f"{k} classes from labels, {n} images" + ("" if gpu else ", CPU only")
        if report is not None and report.stats.get("classes") and n / max(1, report.stats["classes"]) < 30:
            notes.append("few images per class: prefer frozen embeddings or few-shot / zero-shot over fine-tuning")
    else:
        task = "retrieval"
        model = "embeddings:clip" if _has("transformers") else "embeddings:handcrafted"
        cands = ["clip zero-shot labels", "auto_label + review", "cluster_images"]
        why = "no labels: explore with clusters / search, or draft labels with zero-shot and review them"
    if report is not None:
        if any(k == "split_leakage" for _, k, _ in report.issues):
            notes.append("fix split leakage first (leakage_safe_split)")
        if any(k == "label_issues" for _, k, _ in report.issues):
            notes.append("review suspected label errors before training")
        if report.stats.get("complexity", 0) > 0.6:
            notes.append("complex scenes: detection may beat whole-image classification")
    return {"task": task, "model": model, "candidates": cands, "why": why, "notes": notes,
            "accelerator": "gpu" if gpu else "cpu"}


class AutoCV:
    def __init__(self, task: str = "auto", *, backbone: str = "auto", accelerator: str = "auto", candidates=None,
                 time_budget: float = 120, epochs: int = 5, test_size: float = 0.2, pretrained: bool = True, seed: int = 0,
                 verbose: bool = True):
        self.task, self.backbone, self.accelerator = task, backbone, accelerator
        self.candidates, self.time_budget, self.epochs = candidates, time_budget, epochs
        self.test_size, self.pretrained, self.seed, self.verbose = test_size, pretrained, seed, verbose
        self.leaderboard_: pl.DataFrame | None = None
        self.best_: Any = None
        self.best_name_: str | None = None

    def _candidates(self, ds):
        if self.candidates:
            return list(self.candidates)
        torch_ok = _has("torch")
        gpu = device_of(self.accelerator) in ("cuda", "mps")
        bb = self.backbone if self.backbone != "auto" else ("convnext_tiny" if gpu else "mobilenet_v3_small")
        out = ["features+automl"]
        if torch_ok:
            out.append(f"embeddings+linear:{bb}")
            if gpu or self.candidates == "all":
                out.append(f"finetune:{bb}")
        return out

    def fit(self, dataset, labels=None):
        from sklearn.model_selection import train_test_split

        from ._io import image_list
        from .dataset import ImageDataset
        ds = dataset if isinstance(dataset, ImageDataset) else ImageDataset(image_list(dataset), labels)
        rec = recommend(ds, accelerator=self.accelerator)
        task = rec["task"] if self.task == "auto" else self.task
        self.task_ = task
        if task not in ("classification", "multilabel_classification"):
            return self._fit_other(ds, task)
        idx = [i for i in ds.readable_indices() if ds.labels[i] is not None]
        y = [ds.labels[i] for i in idx]
        strat = [str(v) for v in y] if task == "classification" and min(np.unique([str(v) for v in y], return_counts=True)[1]) >= 2 else None
        tr, te = train_test_split(idx, test_size=self.test_size, random_state=self.seed, stratify=strat)
        tr_items, te_items = [ds.items[i] for i in tr], [ds.items[i] for i in te]
        tr_y, te_y = [ds.labels[i] for i in tr], [ds.labels[i] for i in te]
        rows, models = [], {}
        start = time.perf_counter()
        for cand in self._candidates(ds):
            if time.perf_counter() - start > self.time_budget and models:
                rows.append({"candidate": cand, "status": "skipped: time budget"})
                continue
            t0 = time.perf_counter()
            try:
                model = self._train(cand, tr_items, tr_y)
                pred = model.predict(te_items)
                if task == "classification":
                    acc = float(np.mean([str(a) == str(b) for a, b in zip(pred, te_y)]))
                    from sklearn.metrics import f1_score
                    f1 = float(f1_score([str(v) for v in te_y], [str(v) for v in pred], average="macro", zero_division=0))
                else:
                    acc = float(np.mean([set(map(str, a)) == set(map(str, b)) for a, b in zip(pred, te_y)]))
                    f1 = acc
                models[cand] = model
                rows.append({"candidate": cand, "status": "ok", "accuracy": round(acc, 4), "f1_macro": round(f1, 4),
                             "seconds": round(time.perf_counter() - t0, 2)})
            except ImportError as exc:
                rows.append({"candidate": cand, "status": f"skipped: {exc}"})
            if self.verbose:
                print(rows[-1])
        ok = [r for r in rows if r["status"] == "ok"]
        if not ok:
            raise RuntimeError("no candidate could be trained: " + "; ".join(r["status"] for r in rows))
        best = max(ok, key=lambda r: (r["f1_macro"], r["accuracy"]))
        self.leaderboard_ = pl.DataFrame(rows)
        self.best_name_, self.best_ = best["candidate"], models[best["candidate"]]
        self.test_ = (te_items, te_y)
        return self

    def _train(self, cand: str, items, y):
        if cand == "features+automl":
            return _FeatureAutoML(self.time_budget / 3, self.seed).fit(items, y)
        kind, _, bb = cand.partition(":")
        if kind == "embeddings+linear":
            return _EmbeddingLinear(bb or "auto", self.pretrained, self.accelerator).fit(items, y)
        if kind == "finetune":
            from .models import VisionClassifier
            return VisionClassifier(bb or "auto", pretrained=self.pretrained, epochs=self.epochs, device=self.accelerator,
                                    seed=self.seed, verbose=False).fit(items, y)
        raise ValueError(f"unknown candidate {cand!r}")

    def _fit_other(self, ds, task):
        from .tasks import train_detector
        if task == "detection":
            self.best_ = train_detector([a.image for a in ds.annotations.images], ds.annotations, epochs=self.epochs,
                                        pretrained_backbone=self.pretrained, device=self.accelerator, verbose=self.verbose)
            self.best_name_ = "fasterrcnn_mobilenet"
        else:
            raise NotImplementedError(f"AutoCV task '{task}': use Segmenter / train_segmenter or the retrieval tools")
        self.leaderboard_ = pl.DataFrame([{"candidate": self.best_name_, "status": "ok"}])
        return self

    # -- after fitting ----------------------------------------------------------
    def predict(self, images):
        return self.best_.predict(images)

    def predict_proba(self, images):
        return self.best_.predict_proba(images)

    def evaluate(self, images=None, labels=None):
        from .evaluation import classification_report
        images, labels = (images, labels) if images is not None else self.test_
        p = self.best_.predict_proba(images)
        P = p.to_numpy() if isinstance(p, pl.DataFrame) else np.asarray(p)
        return classification_report([str(v) for v in labels], P, list(self.best_.classes_))

    def explain(self, images, *, method: str = "auto", **options):
        from .explain import explain
        return explain(self.best_, images, method=method, **options)

    def export(self, path, *, format: str = "onnx"):
        from .models import VisionClassifier
        if isinstance(self.best_, VisionClassifier):
            return self.best_.export(path, format=format)
        if hasattr(self.best_, "export"):
            return self.best_.export(path, format=format)
        raise NotImplementedError(f"export for {self.best_name_}")

    def summary(self) -> str:
        lines = [f"AutoCV ({self.task_}): best = {self.best_name_}"]
        if self.leaderboard_ is not None:
            for r in self.leaderboard_.iter_rows(named=True):
                lines.append("  " + ", ".join(f"{k}={v}" for k, v in r.items() if v is not None))
        return "\n".join(lines)


class _FeatureAutoML:
    """Hand-crafted image features + MLPilot AutoML (CPU)."""

    def __init__(self, budget, seed):
        self.budget, self.seed = budget, seed

    def fit(self, items, y):
        from ..automl import AutoML
        from .encoders import handcrafted_vectors
        x = handcrafted_vectors(items)
        self.cols = [f"f{i}" for i in range(x.shape[1])]
        df = pl.DataFrame(x, schema=self.cols).with_columns(pl.Series("label", [str(v) for v in y]))
        self.model = AutoML("label", time_budget=max(10, self.budget), verbose=False, seed=self.seed).fit(df)
        self.classes_ = sorted({str(v) for v in y})
        return self

    def _frame(self, items):
        from ._io import image_list
        from .encoders import handcrafted_vectors
        return pl.DataFrame(handcrafted_vectors(image_list(items)), schema=self.cols)

    def predict(self, items):
        return [str(v) for v in self.model.predict(self._frame(items)).to_list()]

    def predict_proba(self, items):
        p = self.model.predict_proba(self._frame(items))         # columns proba_<class>
        return pl.DataFrame({c: p[f"proba_{c}"] if f"proba_{c}" in p.columns else pl.Series([0.0] * p.height)
                             for c in self.classes_})


class _EmbeddingLinear:
    """Frozen pretrained backbone + logistic regression."""

    def __init__(self, backbone, pretrained, device):
        from .encoders import ImageEncoder
        self.encoder = ImageEncoder(backbone, pretrained=pretrained, device=device)

    def fit(self, items, y):
        from sklearn.linear_model import LogisticRegression
        x = self.encoder.encode(list(items))
        self.clf = LogisticRegression(max_iter=3000, C=2.0).fit(x, [str(v) for v in y])
        self.classes_ = [str(c) for c in self.clf.classes_]
        return self

    def predict(self, items):
        from ._io import image_list
        return [str(v) for v in self.clf.predict(self.encoder.encode(image_list(items)))]

    def predict_proba(self, items):
        from ._io import image_list
        p = self.clf.predict_proba(self.encoder.encode(image_list(items)))
        return pl.DataFrame({c: p[:, j] for j, c in enumerate(self.classes_)})
