"""Evaluation for vision models: classification, detection, segmentation, calibration, OOD, slices.

Classification (``classification_report``): accuracy, balanced accuracy, macro / weighted F1,
per-class precision / recall / F1 / support, confusion matrix, ROC-AUC and PR-AUC (one-vs-rest),
top-k accuracy, expected calibration error with a reliability table, and ``fit_temperature`` for
calibrating confidences.

Detection (``detection_metrics``): IoU matching per class, AP at any IoU threshold (101-point COCO
interpolation), mAP@0.5 and mAP@[.5:.95], precision / recall. Segmentation (``segmentation_metrics``):
per-class IoU, mIoU, Dice, pixel accuracy.

Also: ``slice_metrics`` (performance by image condition or any column), ``bias_report`` (gaps between
subgroups), ``ood_scores`` (max-softmax, energy, k-NN and Mahalanobis on embeddings),
``error_gallery`` (an HTML page of the worst mistakes), ``adversarial_robustness`` (FGSM / PGD for
PyTorch models, random-perturbation search for any model).
"""

from __future__ import annotations

import base64
import dataclasses
import html
import io
from pathlib import Path

import numpy as np
import polars as pl

from ._io import image_list, name_of, to_pil

# ── classification ───────────────────────────────────────────────────────────


@dataclasses.dataclass
class ClassificationReport:
    metrics: dict
    per_class: pl.DataFrame
    confusion: pl.DataFrame
    reliability: pl.DataFrame

    def summary(self) -> str:
        m = self.metrics
        lines = [f"accuracy {m['accuracy']:.3f} | balanced {m['balanced_accuracy']:.3f} | macro F1 {m['f1_macro']:.3f}"
                 + (f" | ROC-AUC {m['roc_auc']:.3f}" if m.get("roc_auc") is not None else "")
                 + (f" | top-{m['top_k']} {m['top_k_accuracy']:.3f}" if m.get("top_k_accuracy") is not None else "")
                 + (f" | ECE {m['ece']:.3f}" if m.get("ece") is not None else "")]
        for r in self.per_class.iter_rows(named=True):
            lines.append(f"  {r['class']:<16} P {r['precision']:.3f}  R {r['recall']:.3f}  F1 {r['f1']:.3f}  n={r['support']}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def expected_calibration_error(y_true_idx, probs, bins: int = 15) -> tuple:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true_idx).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece, rows = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            gap = abs(correct[m].mean() - conf[m].mean())
            ece += m.mean() * gap
            rows.append({"bin": f"{lo:.2f}-{hi:.2f}", "count": int(m.sum()), "confidence": round(float(conf[m].mean()), 4),
                         "accuracy": round(float(correct[m].mean()), 4)})
    return float(ece), pl.DataFrame(rows, schema={"bin": pl.String, "count": pl.Int64, "confidence": pl.Float64,
                                                  "accuracy": pl.Float64})


def classification_report(y_true, probs, classes=None, *, top_k: int = 3) -> ClassificationReport:
    """Full classification evaluation from true labels and a probability matrix (or predicted labels)."""
    from sklearn.metrics import (average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score,
                                 precision_recall_fscore_support, roc_auc_score)
    y_true = [str(v) for v in y_true]
    probs = probs.to_numpy() if isinstance(probs, pl.DataFrame) else probs
    labels_given = isinstance(probs, (list, tuple)) or (isinstance(probs, np.ndarray) and probs.ndim == 1)
    if labels_given:
        pred = [str(v) for v in probs]
        classes = sorted(set(y_true) | set(pred))
        P = None
    else:
        P = np.asarray(probs, dtype=float)
        classes = [str(c) for c in (classes if classes is not None else range(P.shape[1]))]
        pred = [classes[i] for i in P.argmax(axis=1)]
    idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([idx.get(v, -1) for v in y_true])
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, pred, labels=classes, zero_division=0)
    metrics: dict = {"accuracy": round(float(np.mean(np.array(pred) == np.array(y_true))), 4),
                     "balanced_accuracy": round(float(balanced_accuracy_score(y_true, pred)), 4),
                     "f1_macro": round(float(f1_score(y_true, pred, average="macro", zero_division=0)), 4),
                     "f1_weighted": round(float(f1_score(y_true, pred, average="weighted", zero_division=0)), 4)}
    reliability = pl.DataFrame()
    if P is not None:
        present = y_idx >= 0
        onehot = np.eye(len(classes))[y_idx[present]]
        try:
            if len(classes) == 2:
                metrics["roc_auc"] = round(float(roc_auc_score(onehot[:, 1], P[present, 1])), 4)
                metrics["pr_auc"] = round(float(average_precision_score(onehot[:, 1], P[present, 1])), 4)
            else:
                keep = onehot.sum(axis=0) > 0
                metrics["roc_auc"] = round(float(roc_auc_score(onehot[:, keep], P[present][:, keep], average="macro")), 4)
                metrics["pr_auc"] = round(float(average_precision_score(onehot[:, keep], P[present][:, keep], average="macro")), 4)
        except ValueError:
            metrics["roc_auc"] = metrics["pr_auc"] = None
        k = min(top_k, len(classes))
        topk = np.argsort(-P, axis=1)[:, :k]
        metrics["top_k"] = k
        metrics["top_k_accuracy"] = round(float(np.mean([y in row for y, row in zip(y_idx, topk)])), 4)
        ece, reliability = expected_calibration_error(y_idx, P)
        metrics["ece"] = round(ece, 4)
        metrics["mean_confidence"] = round(float(P.max(axis=1).mean()), 4)
    per = pl.DataFrame({"class": classes, "precision": np.round(prec, 4), "recall": np.round(rec, 4),
                        "f1": np.round(f1, 4), "support": sup.astype(int)})
    cm = confusion_matrix(y_true, pred, labels=classes)
    confusion = pl.DataFrame({"true": classes, **{c: cm[:, j].tolist() for j, c in enumerate(classes)}})
    return ClassificationReport(metrics, per, confusion, reliability)


def fit_temperature(logits_or_probs, y_true_idx, *, from_probs: bool = True) -> float:
    """Temperature that minimizes the negative log-likelihood (calibration); divide logits by it."""
    from scipy.optimize import minimize_scalar
    z = np.log(np.clip(logits_or_probs, 1e-12, 1)) if from_probs else np.asarray(logits_or_probs, dtype=float)
    y = np.asarray(y_true_idx)

    def nll(t):
        s = z / t
        s = s - s.max(axis=1, keepdims=True)
        logp = s - np.log(np.exp(s).sum(axis=1, keepdims=True))
        return -float(logp[np.arange(len(y)), y].mean())
    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


def apply_temperature(probs, temperature: float) -> np.ndarray:
    z = np.log(np.clip(probs, 1e-12, 1)) / temperature
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


# ── detection and segmentation ───────────────────────────────────────────────

def box_iou(a, b) -> np.ndarray:
    """IoU matrix between boxes ``(x1, y1, x2, y2)``: shape ``(len(a), len(b))``."""
    a, b = np.asarray(a, dtype=float).reshape(-1, 4), np.asarray(b, dtype=float).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-12)


def _ap(tp, conf, n_gt) -> float:
    if n_gt == 0:
        return float("nan")
    if not len(tp):
        return 0.0
    order = np.argsort(-np.asarray(conf))
    tp = np.asarray(tp, dtype=float)[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    grid = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, grid, side="left")
    return float(np.mean([precision[i] if i < len(precision) else 0.0 for i in idx]))


def detection_metrics(predictions, ground_truth, *, iou_thresholds=None) -> dict:
    """COCO-style detection metrics.

    Each argument: one entry per image, a list of dicts ``{"box": [x1, y1, x2, y2], "label": ..., "score": ...}``
    (``score`` only for predictions). Returns mAP@0.5, mAP@[.5:.95], per-class AP@0.5, precision and recall at 0.5.
    """
    ths = list(iou_thresholds) if iou_thresholds is not None else [round(0.5 + 0.05 * i, 2) for i in range(10)]
    classes = sorted({str(d["label"]) for img in ground_truth for d in img} | {str(d["label"]) for img in predictions for d in img})
    ap: dict = {t: {} for t in ths}
    pr: dict = {}
    for c in classes:
        n_gt = sum(1 for img in ground_truth for d in img if str(d["label"]) == c)
        for t in ths:
            tps, confs = [], []
            for preds, gts in zip(predictions, ground_truth):
                p = sorted([d for d in preds if str(d["label"]) == c], key=lambda d: -float(d.get("score", 1.0)))
                g = [d["box"] for d in gts if str(d["label"]) == c]
                iou = box_iou([d["box"] for d in p], g)
                free = np.ones(len(g), dtype=bool)
                for i, d in enumerate(p):           # greedy, highest score first, best unmatched box
                    cand = np.where(free, iou[i], -1.0) if len(g) else np.array([])
                    j = int(np.argmax(cand)) if len(cand) else -1
                    if j >= 0 and cand[j] >= t:
                        free[j] = False
                        tps.append(1)
                    else:
                        tps.append(0)
                    confs.append(float(d.get("score", 1.0)))
            ap[t][c] = _ap(tps, confs, n_gt)
            if t == ths[0]:
                tp = sum(tps)
                pr[c] = {"precision": round(tp / max(1, len(tps)), 4), "recall": round(tp / max(1, n_gt), 4) if n_gt else None,
                         "ground_truth": n_gt, "predictions": len(tps)}

    def mean(d):
        vals = [v for v in d.values() if not np.isnan(v)]
        return round(float(np.mean(vals)), 4) if vals else 0.0
    out = {f"mAP@{ths[0]}": mean(ap[ths[0]]), "per_class_ap": {c: round(v, 4) for c, v in ap[ths[0]].items() if not np.isnan(v)},
           "per_class": pr}
    if len(ths) > 1:
        out[f"mAP@[{ths[0]}:{ths[-1]}]"] = round(float(np.mean([mean(ap[t]) for t in ths])), 4)
    return out


def segmentation_metrics(pred_masks, true_masks, *, num_classes: int | None = None, ignore_index: int | None = 255) -> dict:
    """Per-class IoU, mean IoU, Dice, pixel accuracy over integer label masks (lists of HxW arrays)."""
    pred = [np.asarray(m) for m in (pred_masks if isinstance(pred_masks, (list, tuple)) else [pred_masks])]
    true = [np.asarray(m) for m in (true_masks if isinstance(true_masks, (list, tuple)) else [true_masks])]
    k = num_classes or int(max(max(int(p.max()) for p in pred), max(int(t[t != ignore_index].max()) if (t != ignore_index).any() else 0 for t in true)) + 1)
    inter, union, psum, tsum = np.zeros(k), np.zeros(k), np.zeros(k), np.zeros(k)
    correct = total = 0
    for p, t in zip(pred, true):
        valid = t != ignore_index if ignore_index is not None else np.ones_like(t, dtype=bool)
        p, t = p[valid].astype(int), t[valid].astype(int)
        correct += int((p == t).sum())
        total += t.size
        for c in range(k):
            pc, tc = p == c, t == c
            inter[c] += np.logical_and(pc, tc).sum()
            union[c] += np.logical_or(pc, tc).sum()
            psum[c] += pc.sum()
            tsum[c] += tc.sum()
    present = (tsum + psum) > 0
    iou = np.where(union > 0, inter / np.maximum(union, 1), np.nan)
    dice = np.where(present, 2 * inter / np.maximum(psum + tsum, 1), np.nan)
    return {"pixel_accuracy": round(correct / max(1, total), 4), "mean_iou": round(float(np.nanmean(iou[present])), 4),
            "mean_dice": round(float(np.nanmean(dice[present])), 4),
            "per_class_iou": {c: round(float(iou[c]), 4) for c in range(k) if present[c]},
            "per_class_dice": {c: round(float(dice[c]), 4) for c in range(k) if present[c]}}


def mask_iou(a, b) -> float:
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


# ── slices, bias, OOD ────────────────────────────────────────────────────────

def slice_metrics(y_true, y_pred, slices, *, min_size: int = 5) -> pl.DataFrame:
    """Accuracy and macro F1 per slice (e.g. ``slices=condition_column`` or camera / source / lighting)."""
    from sklearn.metrics import f1_score
    y_true, y_pred = [str(v) for v in y_true], [str(v) for v in y_pred]
    slices = [str(s) for s in slices]
    overall = float(np.mean(np.array(y_true) == np.array(y_pred)))
    rows = []
    for s in sorted(set(slices)):
        idx = [i for i, v in enumerate(slices) if v == s]
        if len(idx) < min_size:
            continue
        t, p = [y_true[i] for i in idx], [y_pred[i] for i in idx]
        acc = float(np.mean(np.array(t) == np.array(p)))
        rows.append({"slice": s, "n": len(idx), "accuracy": round(acc, 4),
                     "f1_macro": round(float(f1_score(t, p, average="macro", zero_division=0)), 4),
                     "gap_vs_overall": round(acc - overall, 4)})
    return pl.DataFrame(rows, schema={"slice": pl.String, "n": pl.Int64, "accuracy": pl.Float64, "f1_macro": pl.Float64,
                                      "gap_vs_overall": pl.Float64}).sort("accuracy")


def condition_slices(images) -> list:
    """The dominant capture condition of each image (``clear``, ``fog``, ``low_light`` ...), for ``slice_metrics``."""
    from ..media.conditions import detect_conditions
    out = []
    for it in image_list(images):
        r = detect_conditions(to_pil(it))
        out.append(r.tags[0] if r.tags else "clear")
    return out


def bias_report(y_true, y_pred, groups: dict, *, min_size: int = 5) -> pl.DataFrame:
    """Accuracy, recall-style hit rate and the largest gap per subgroup attribute.

    ``groups``: ``{attribute: values per image}``, e.g. ``{"skin_tone": [...], "camera": [...]}``."""
    rows = []
    for attr, values in groups.items():
        sl = slice_metrics(y_true, y_pred, values, min_size=min_size)
        if sl.height:
            gap = float(sl["accuracy"].max()) - float(sl["accuracy"].min())  # type: ignore[arg-type]
            for r in sl.iter_rows(named=True):
                rows.append({"attribute": attr, "group": r["slice"], "n": r["n"], "accuracy": r["accuracy"],
                             "f1_macro": r["f1_macro"], "max_gap": round(gap, 4)})
    return pl.DataFrame(rows, schema={"attribute": pl.String, "group": pl.String, "n": pl.Int64, "accuracy": pl.Float64,
                                      "f1_macro": pl.Float64, "max_gap": pl.Float64})


def ood_scores(*, probs=None, logits=None, train_embeddings=None, embeddings=None, k: int = 5) -> pl.DataFrame:
    """Out-of-distribution scores (higher = more unusual). Give what you have:

    * ``probs`` -> ``msp`` (1 - max softmax probability); ``logits`` -> ``energy``;
    * ``train_embeddings`` + ``embeddings`` -> ``knn`` (distance to the k-th nearest training image) and
      ``mahalanobis`` (distance to the training distribution)."""
    out: dict = {}
    if probs is not None:
        P = probs.to_numpy() if isinstance(probs, pl.DataFrame) else np.asarray(probs)
        out["msp"] = np.round(1 - P.max(axis=1), 5)
    if logits is not None:
        L = np.asarray(logits, dtype=float)
        m = L.max(axis=1, keepdims=True)
        out["energy"] = np.round(-(m[:, 0] + np.log(np.exp(L - m).sum(axis=1))), 5)
    if train_embeddings is not None and embeddings is not None:
        tr, x = np.asarray(train_embeddings, float), np.asarray(embeddings, float)
        from sklearn.neighbors import NearestNeighbors
        nn = NearestNeighbors(n_neighbors=min(k, len(tr))).fit(tr)
        out["knn"] = np.round(nn.kneighbors(x)[0][:, -1], 5)
        mu = tr.mean(axis=0)
        cov = np.cov(tr - mu, rowvar=False) + 1e-3 * np.eye(tr.shape[1])
        inv = np.linalg.pinv(cov)
        d = x - mu
        out["mahalanobis"] = np.round(np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", d, inv, d), 0)), 5)
    if not out:
        raise ValueError("pass probs, logits, or train_embeddings + embeddings")
    return pl.DataFrame(out)


def ood_threshold(train_scores, *, quantile: float = 0.95) -> float:
    """Threshold above which a score is out-of-distribution (``quantile`` of in-distribution scores)."""
    return float(np.quantile(np.asarray(train_scores, dtype=float), quantile))


# ── error gallery ────────────────────────────────────────────────────────────

def _thumb(item, size: int = 160) -> str:
    im = to_pil(item)
    im.thumbnail((size, size))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def error_gallery(images, y_true, y_pred, path, *, confidence=None, max_per_pair: int = 12, title: str = "Error gallery") -> Path:
    """An HTML page of misclassified images grouped by (true -> predicted), most confident mistakes first.

    Thumbnails are embedded, so the page is a single shareable file."""
    items = image_list(images)
    conf = list(confidence) if confidence is not None else [None] * len(items)
    groups: dict = {}
    for i, (t, p) in enumerate(zip(y_true, y_pred)):
        if str(t) != str(p):
            groups.setdefault((str(t), str(p)), []).append(i)
    parts = [f"<!doctype html><meta charset='utf-8'><title>{html.escape(title)}</title>",
             "<style>body{font-family:system-ui,sans-serif;margin:24px;color:#222}h2{font-size:16px;margin:24px 0 8px}"
             ".g{display:flex;flex-wrap:wrap;gap:8px}.c{width:160px;font-size:11px;word-break:break-all}"
             "img{width:160px;height:160px;object-fit:contain;background:#f3f3f3;border-radius:4px}</style>",
             f"<h1>{html.escape(title)}</h1><p>{sum(len(v) for v in groups.values())} errors in {len(items)} images</p>"]
    for (t, p), idx in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        idx = sorted(idx, key=lambda i: -(conf[i] or 0))[:max_per_pair]
        parts.append(f"<h2>true <b>{html.escape(t)}</b> &rarr; predicted <b>{html.escape(p)}</b> ({len(groups[(t, p)])})</h2><div class='g'>")
        for i in idx:
            c = f" &middot; {conf[i]:.2f}" if conf[i] is not None else ""
            parts.append(f"<div class='c'><img src='{_thumb(items[i])}'><br>{html.escape(name_of(items[i], i))}{c}</div>")
        parts.append("</div>")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


# ── adversarial robustness ───────────────────────────────────────────────────

def adversarial_robustness(model, images, labels, *, epsilons=(1 / 255, 4 / 255, 8 / 255), method: str = "fgsm",
                           steps: int = 5, trials: int = 8, seed: int = 0) -> pl.DataFrame:
    """Accuracy under attack at each perturbation size ``epsilon`` (pixel scale 0..1).

    A ``VisionClassifier`` is attacked with gradients (``"fgsm"`` or ``"pgd"``). Any other model with
    ``predict(images)`` gets a black-box test: the worst of ``trials`` random sign perturbations."""
    items = image_list(images)
    labels = [str(v) for v in labels]
    from .models import VisionClassifier
    rows = []
    clean = model.predict(items)
    base = float(np.mean([a == b for a, b in zip(clean, labels)]))
    rows.append({"epsilon": 0.0, "accuracy": round(base, 4), "method": "clean"})
    if isinstance(model, VisionClassifier):
        import torch

        from .backbones import preprocess_batch
        cfg = model.cfg_
        std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)
        idx = {c: i for i, c in enumerate(model.classes_)}
        y = torch.tensor([idx.get(v, 0) for v in labels])
        x0 = preprocess_batch(items, cfg)
        net = model.net_.cpu().eval()
        for eps in epsilons:
            e = eps / std                                 # epsilon in normalized units
            x = x0.clone()
            for _ in range(steps if method == "pgd" else 1):
                x.requires_grad_(True)
                loss = torch.nn.functional.cross_entropy(net(x), y)
                grad, = torch.autograd.grad(loss, x)
                step = e if method == "fgsm" else e / steps * 2.5
                x = (x.detach() + step * grad.sign())
                x = torch.max(torch.min(x, x0 + e), x0 - e)
            with torch.no_grad():
                pred = net(x).argmax(1)
            rows.append({"epsilon": float(eps), "accuracy": round(float((pred == y).float().mean()), 4), "method": method})
        model.net_ = model.net_.to(model.device_)
    else:
        rng = np.random.default_rng(seed)
        arrays = [np.asarray(to_pil(it), dtype=np.float32) / 255.0 for it in items]
        for eps in epsilons:
            ok = np.ones(len(items), dtype=bool)
            for _ in range(trials):
                pert = [np.clip(a + eps * np.sign(rng.standard_normal(a.shape)), 0, 1) for a in arrays]
                pred = model.predict([to_pil((p * 255).astype(np.uint8)) for p in pert])
                ok &= np.array([a == b for a, b in zip(pred, labels)])
            rows.append({"epsilon": float(eps), "accuracy": round(float(ok.mean()), 4), "method": "random-sign"})
    return pl.DataFrame(rows)
