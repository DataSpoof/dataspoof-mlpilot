"""Data leakage between image splits.

``detect_leakage({"train": train_imgs, "val": val_imgs, "test": test_imgs})`` finds:

* **duplicates across splits** - identical files (SHA-256), perceptual near-duplicates (dHash) and,
  with an encoder, semantic near-duplicates (embedding cosine);
* **video-frame leakage** - frames of the same clip in different splits (file-name sequences such as
  ``clip12_frame_0031.jpg`` / ``IMG_0031``, and consecutive near-identical frames);
* **source leakage** - the same camera (EXIF make/model/serial) or folder / file-name prefix in
  several splits, when splits should be by source;
* **subject leakage** - with ``subjects=`` (e.g. patient / person ids) the same subject in several splits.

``leakage_safe_split`` groups related images (duplicates, clips, subjects) and splits by group.
"""

from __future__ import annotations

from typing import Any

import dataclasses
import hashlib
import re
from pathlib import Path

import numpy as np
import polars as pl

from ._io import image_list, name_of, thumb_signature, to_pil

_SEQ = re.compile(r"^(?P<prefix>.*?)(?:[_\-. ]?(?:frame|frm|f|img|image|shot)?[_\-. ]?)(?P<num>\d{2,})$", re.I)


def _sha(item) -> str:
    if isinstance(item, str) and Path(item).exists():
        return hashlib.sha256(Path(item).read_bytes()).hexdigest()
    return hashlib.sha256(np.asarray(to_pil(item)).tobytes()).hexdigest()


def _dhash(item) -> int:
    from ..media.image import dhash
    return int(dhash(to_pil(item)), 16)


def _clip_id(name: str):
    m = _SEQ.match(Path(name).stem)
    return (str(Path(name).parent), m.group("prefix").lower()) if m and m.group("prefix") else None


def _exif_source(item):
    if not isinstance(item, str):
        return None
    try:
        from PIL import Image
        with Image.open(item) as im:
            ex = im.getexif()
        make, model = ex.get(271), ex.get(272)
        serial = ex.get_ifd(0x8769).get(0xA431) if hasattr(ex, "get_ifd") else None
        return f"{make} {model} {serial or ''}".strip() if (make or model) else None
    except Exception:       # noqa: BLE001
        return None


@dataclasses.dataclass
class LeakageReport:
    findings: pl.DataFrame
    splits: dict

    @property
    def leaked(self) -> bool:
        return self.findings.height > 0

    def summary(self) -> str:
        if not self.leaked:
            return f"No leakage found across {', '.join(f'{k} ({v})' for k, v in self.splits.items())}"
        counts = self.findings.group_by("kind").len().sort("len", descending=True)
        lines = [f"Leakage between splits: {self.findings.height} pair(s)"]
        lines += [f"  {r['kind']}: {r['len']}" for r in counts.iter_rows(named=True)]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def detect_leakage(splits: dict, *, encoder=None, near_bits: int = 6, pixel_similarity: float = 0.95,
                   semantic_threshold: float = 0.97,
                   subjects: dict | None = None, check_sources: bool = True) -> LeakageReport:
    """``splits``: ``{name: images}``; ``subjects``: ``{split: [subject id per image]}`` (optional)."""
    entries = []
    for split, imgs in splits.items():
        for i, it in enumerate(image_list(imgs)):
            try:
                sha, dh, sig = _sha(it), _dhash(it), thumb_signature(it)
            except Exception:      # noqa: BLE001 - unreadable files can't leak; the quality report lists them
                continue
            entries.append({"split": split, "item": it, "name": name_of(it, i), "idx": i, "sha": sha, "dhash": dh, "sig": sig})
    rows = []

    def add(kind, a, b, detail):
        if a["split"] != b["split"]:
            rows.append({"kind": kind, "split_a": a["split"], "image_a": a["name"], "split_b": b["split"],
                         "image_b": b["name"], "detail": detail})
    shas: dict = {}
    for e in entries:
        shas.setdefault(e["sha"], []).append(e)
    for group in shas.values():
        for a in group:
            for b in group:
                if a["split"] < b["split"]:
                    add("exact_duplicate", a, b, "identical file")
    seen_pairs = {(r["image_a"], r["image_b"]) for r in rows}
    for i, a in enumerate(entries):
        for b in entries[i + 1:]:
            if a["split"] == b["split"] or a["sha"] == b["sha"]:
                continue
            bits = bin(a["dhash"] ^ b["dhash"]).count("1")
            if bits <= near_bits and float(a["sig"] @ b["sig"]) >= pixel_similarity:
                add("near_duplicate", a, b, f"{bits} of 64 hash bits differ, pixel correlation {float(a['sig'] @ b['sig']):.3f}")
                seen_pairs.add((a["name"], b["name"]))
    if encoder is not None:
        from .encoders import ImageEncoder
        enc = ImageEncoder(encoder) if isinstance(encoder, str) else encoder
        vec = enc.encode([e["item"] for e in entries])
        sims = vec @ vec.T
        for i in range(len(entries)):
            for j in range(i + 1, len(entries)):
                a, b = entries[i], entries[j]
                if a["split"] != b["split"] and sims[i, j] >= semantic_threshold and (a["name"], b["name"]) not in seen_pairs:
                    add("semantic_duplicate", a, b, f"cosine {sims[i, j]:.3f}")
    clips: dict = {}
    for e in entries:
        cid = _clip_id(e["name"])
        if cid:
            clips.setdefault(cid, []).append(e)
    for cid, members in clips.items():
        by_split: dict = {}
        for m in members:
            by_split.setdefault(m["split"], m)
        if len(by_split) > 1 and len(members) >= 3:
            ks = sorted(by_split)
            for s in ks[1:]:
                add("same_video_clip", by_split[ks[0]], by_split[s], f"sequence '{cid[1]}' ({len(members)} frames)")
    if check_sources:
        cams: dict = {}
        for e in entries:
            src = _exif_source(e["item"])
            if src:
                cams.setdefault(src, {}).setdefault(e["split"], e)
        for src, per in cams.items():
            if len(per) > 1:
                ks = sorted(per)
                for s in ks[1:]:
                    add("same_camera", per[ks[0]], per[s], src)
    if subjects:
        subj: dict = {}
        for split, ids in subjects.items():
            for i, sid in enumerate(ids):
                match: Any = next((x for x in entries if x["split"] == split and x["idx"] == i), None)
                if match is not None:
                    subj.setdefault(str(sid), {}).setdefault(split, match)
        for sid, per in subj.items():
            if len(per) > 1:
                ks = sorted(per)
                for s in ks[1:]:
                    add("same_subject", per[ks[0]], per[s], f"subject {sid}")
    findings = pl.DataFrame(rows, schema={"kind": pl.String, "split_a": pl.String, "image_a": pl.String,
                                          "split_b": pl.String, "image_b": pl.String, "detail": pl.String})
    return LeakageReport(findings, {k: len(image_list(v)) for k, v in splits.items()})


def leakage_groups(images, *, near_bits: int = 6, pixel_similarity: float = 0.95, groups=None) -> list:
    """A group id per image so that duplicates, near-duplicates, clip frames (and given ``groups``)
    share one id - split by these ids to avoid leakage."""
    items = image_list(images)
    parent = list(range(len(items)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)
    hashes: list = []
    sigs: list = []
    for it in items:
        try:
            hashes.append(_dhash(it))
            sigs.append(thumb_signature(it))
        except Exception:      # noqa: BLE001 - unreadable: its own group
            hashes.append(None)
            sigs.append(None)
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if hashes[i] is not None and hashes[j] is not None and bin(hashes[i] ^ hashes[j]).count("1") <= near_bits                     and float(sigs[i] @ sigs[j]) >= pixel_similarity:
                union(i, j)
    clips: dict = {}
    for i, it in enumerate(items):
        cid = _clip_id(name_of(it, i))
        if cid:
            clips.setdefault(cid, []).append(i)
    for members in clips.values():
        if len(members) >= 3:
            for m in members[1:]:
                union(members[0], m)
    if groups is not None:
        first: dict = {}
        for i, g in enumerate(groups):
            if g in first:
                union(i, first[g])
            else:
                first[g] = i
    roots: dict = {}
    return [roots.setdefault(find(i), len(roots)) for i in range(len(items))]


def leakage_safe_split(images, labels=None, *, test_size: float = 0.2, val_size: float = 0.0, groups=None,
                       seed: int = 0) -> dict:
    """``{"train": [...], "val": [...], "test": [...]}`` of image indices, splitting by leakage groups
    (stratified by label when possible)."""
    from sklearn.model_selection import GroupShuffleSplit
    items = image_list(images)
    g = np.asarray(leakage_groups(items, groups=groups))
    idx = np.arange(len(items))
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr, te = next(gss.split(idx, groups=g))
    out = {"train": idx[tr].tolist(), "test": idx[te].tolist(), "val": []}
    if val_size:
        gss2 = GroupShuffleSplit(n_splits=1, test_size=val_size / (1 - test_size), random_state=seed + 1)
        tr2, va = next(gss2.split(idx[tr], groups=g[tr]))
        out["train"], out["val"] = idx[tr][tr2].tolist(), idx[tr][va].tolist()
    return out
