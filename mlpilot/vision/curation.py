"""Image dataset auto-curation: a reviewable plan first, changes only after approval.

``plan = ds.curate()`` proposes:

* **remove**: unreadable files, exact duplicates, near / semantic duplicates (keeping the sharpest,
  largest copy), optionally extreme outliers;
* **relabel**: images whose label looks wrong (suggested label shown, never applied silently);
* **balance**: per class, how many images to drop (down-sampling the largest classes, keeping the most
  diverse ones) or to add with augmentation (up-sampling the smallest).

``plan.summary()`` / ``plan.to_frame()`` show every proposed action with its reason.
``plan.apply(approved=True, out="curated")`` copies the kept images into a new folder (originals are
never touched), writes augmented copies for small classes and a ``curation_log.csv``.
"""

from __future__ import annotations

from typing import Any

import dataclasses
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl


@dataclasses.dataclass
class CurationPlan:
    dataset: Any
    actions: pl.DataFrame              # image, action, reason, suggestion
    balance: pl.DataFrame              # label, current, target, change

    def summary(self) -> str:
        counts = self.actions.group_by("action").len().sort("len", descending=True) if self.actions.height else None
        lines = [f"Curation plan for {len(self.dataset.items)} images (nothing changes until apply(approved=True))"]
        if counts is not None:
            lines += [f"  {r['action']}: {r['len']}" for r in counts.iter_rows(named=True)]
        if self.balance.height:
            lines.append("  balance: " + ", ".join(f"{r['label']} {r['current']}->{r['target']}" for r in self.balance.iter_rows(named=True)
                                                   if r["change"]))
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def to_frame(self) -> pl.DataFrame:
        return self.actions

    def kept_indices(self, *, include_outliers: bool = False) -> list:
        drop_kinds = {"remove"} | ({"remove_outlier"} if include_outliers else set())
        drop = set(self.actions.filter(pl.col("action").is_in(list(drop_kinds)))["image"].to_list())
        down = set(self.actions.filter(pl.col("action") == "downsample")["image"].to_list())
        return [i for i, n in enumerate(self.dataset.names) if n not in drop and n not in down]

    def apply(self, *, approved: bool = False, out=None, relabel: bool = False, remove_outliers: bool = False,
              augment: bool = True, seed: int = 0):
        """Execute the plan into ``out`` (a new folder). Requires ``approved=True``: review the plan first.
        ``relabel=True`` applies the suggested labels; ``remove_outliers=True`` also drops flagged outliers."""
        if not approved:
            raise PermissionError("Review the plan (plan.summary(), plan.to_frame()) and call apply(approved=True, out=...)")
        if out is None:
            raise ValueError("pass out= : curated images are copied to a new folder, originals are never changed")
        import shutil

        from ..media.image import augment as aug
        from ._io import to_pil
        from .dataset import ImageDataset
        ds = self.dataset
        out = Path(out)
        keep = self.kept_indices(include_outliers=remove_outliers)
        fixes = {r["image"]: r["suggestion"] for r in self.actions.filter(pl.col("action") == "relabel").iter_rows(named=True)}
        log, new_items, new_labels = [], [], []
        for i in keep:
            it, name = ds.items[i], ds.names[i]
            lab = ds.labels[i] if ds.labels is not None else None
            if relabel and name in fixes:
                log.append({"image": name, "action": "relabel", "detail": f"{lab} -> {fixes[name]}"})
                lab = fixes[name]
            dest = out / (str(lab) if lab is not None and not isinstance(lab, (list, tuple, set)) else "")
            dest.mkdir(parents=True, exist_ok=True)
            target = dest / (Path(it).name if isinstance(it, str) else f"image_{i}.png")
            if isinstance(it, str) and Path(it).exists():
                shutil.copy2(it, target)
            else:
                to_pil(it).save(target)
            new_items.append(str(target))
            new_labels.append(lab)
        if augment and self.balance.height and ds.labels is not None:
            for r in self.balance.filter(pl.col("change") > 0).iter_rows(named=True):
                pool = [i for i in keep if str(ds.labels[i]) == r["label"]]
                for k in range(int(r["change"])):
                    src = ds.items[pool[k % len(pool)]]
                    im = aug(to_pil(src), seed=seed + k)
                    target = out / r["label"] / f"aug_{k:05d}_{Path(str(src)).stem}.png"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    im.save(target)
                    new_items.append(str(target))
                    new_labels.append(r["label"])
                    log.append({"image": str(target), "action": "augmented", "detail": f"from {Path(str(src)).name}"})
        for a in self.actions.filter(pl.col("action").is_in(["remove", "downsample"] + (["remove_outlier"] if remove_outliers else []))).iter_rows(named=True):
            log.append({"image": a["image"], "action": a["action"], "detail": a["reason"]})
        out.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(log, schema={"image": pl.String, "action": pl.String, "detail": pl.String}).write_csv(out / "curation_log.csv")
        return ImageDataset(new_items, new_labels if ds.labels is not None else None, root=str(out))


def plan_curation(ds, report, *, balance: str | None = "auto", max_ratio: float = 3.0, include_outliers: bool = True,
                  seed: int = 0) -> CurationPlan:
    """Build a ``CurationPlan`` from a dataset and its ``DatasetReport``."""
    names = ds.names
    rows: list = []
    removed: set = set()
    scan = ds.scan()
    sharp = dict(zip(scan["path"].to_list(), (scan["sharpness"].fill_null(0) * scan["width"].fill_null(0)).to_list())) if scan.height else {}
    if scan.height:
        for r in scan.filter(pl.col("error").is_not_null()).iter_rows(named=True):
            rows.append({"image": r["path"], "action": "remove", "reason": f"unreadable: {r['error']}", "suggestion": None})
            removed.add(r["path"])
        for _, grp in scan.filter(pl.col("error").is_null() & pl.col("sha256").is_duplicated()).group_by("sha256"):
            for p in grp["path"].to_list()[1:]:
                if p not in removed:
                    rows.append({"image": p, "action": "remove", "reason": "exact duplicate", "suggestion": None})
                    removed.add(p)
    if report.duplicates is not None:
        for r in report.duplicates.iter_rows(named=True):
            a, b = r["a"], r["b"]
            if a in removed or b in removed:
                continue
            worse = a if sharp.get(a, 0) < sharp.get(b, 0) else b
            better = b if worse == a else a
            rows.append({"image": worse, "action": "remove", "reason": f"near duplicate of {Path(better).name} (kept the sharper / larger copy)",
                         "suggestion": None})
            removed.add(worse)
    if include_outliers and report.outliers is not None:
        for r in report.outliers.filter(pl.col("outlier")).iter_rows(named=True):
            if r["image"] not in removed:
                rows.append({"image": r["image"], "action": "remove_outlier", "reason": f"visual outlier (z={r['distance_z']})",
                             "suggestion": None})
    if report.label_issues is not None:
        for r in report.label_issues.iter_rows(named=True):
            if r["image"] not in removed:
                rows.append({"image": r["image"], "action": "relabel", "reason": r["reason"], "suggestion": r["suggested"]})
    bal_rows = []
    if balance and ds.labels is not None:
        flat = [(i, str(v)) for i, v in enumerate(ds.labels) if v is not None and not isinstance(v, (list, tuple, set))
                and names[i] not in removed]
        counts = Counter(v for _, v in flat)
        if counts:
            lo, hi = min(counts.values()), max(counts.values())
            if hi > max_ratio * lo:
                target_hi = int(max_ratio * lo) if balance in ("auto", "down") else hi
                target_lo = int(hi / max_ratio) if balance in ("auto", "up") else lo
                vec = ds.embeddings() if ds._vectors is not None else None
                for lab, n in counts.items():
                    target = n
                    if n > target_hi and balance in ("auto", "down"):
                        target = max(target_hi, int(np.median(list(counts.values()))))
                        if target < n:
                            idx = [i for i, v in flat if v == lab]
                            keep = _diverse(vec[idx] if vec is not None else None, target, seed)
                            for k, i in enumerate(idx):
                                if k not in keep:
                                    rows.append({"image": names[i], "action": "downsample",
                                                 "reason": f"class '{lab}' has {n} images (keeping the {target} most diverse)",
                                                 "suggestion": None})
                    elif n < target_lo and balance in ("auto", "up"):
                        target = target_lo
                    bal_rows.append({"label": lab, "current": n, "target": target, "change": target - n})
    actions = pl.DataFrame(rows, schema={"image": pl.String, "action": pl.String, "reason": pl.String, "suggestion": pl.String})
    bal = pl.DataFrame(bal_rows, schema={"label": pl.String, "current": pl.Int64, "target": pl.Int64, "change": pl.Int64})
    return CurationPlan(ds, actions, bal)


def _diverse(vectors, n: int, seed: int) -> set:
    if vectors is None:
        return set(range(n))
    from .annotations import k_center_greedy
    return set(k_center_greedy(vectors, n, seed=seed))
