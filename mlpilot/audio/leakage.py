"""Leakage between audio splits: identical files, re-encoded / trimmed copies (fingerprints), the same
speaker (given speaker ids, or voice similarity), and segments of the same long recording.

``leakage_safe_split`` groups clips by speaker / recording / duplicates and splits by group.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ._io import audio_list, load, name_of

_SEGMENT = re.compile(r"^(?P<base>.+?)[_\-. ](?:seg|segment|chunk|part|utt)?[_\-. ]?\d{1,5}$", re.I)


@dataclasses.dataclass
class AudioLeakageReport:
    findings: pl.DataFrame
    splits: dict

    @property
    def leaked(self) -> bool:
        return self.findings.height > 0

    def summary(self) -> str:
        if not self.leaked:
            return f"No leakage found across {', '.join(f'{k} ({v})' for k, v in self.splits.items())}"
        counts = self.findings.group_by("kind").len().sort("len", descending=True)
        return "\n".join([f"Leakage between splits: {self.findings.height} pair(s)"] +
                         [f"  {r['kind']}: {r['len']}" for r in counts.iter_rows(named=True)])

    def __repr__(self) -> str:
        return self.summary()


def _recording_id(name: str):
    m = _SEGMENT.match(Path(name).stem)
    return (str(Path(name).parent), m.group("base").lower()) if m else None


def detect_leakage(splits: dict, *, speakers: dict | None = None, voice_threshold: float | None = None,
                   fingerprint_votes: int = 8) -> AudioLeakageReport:
    """``splits``: ``{name: clips}``; ``speakers``: ``{split: [speaker id per clip]}``. ``voice_threshold``
    (e.g. 0.85) also compares voiceprints across splits when speaker ids are unknown."""
    from .music import FingerprintIndex
    entries = []
    for split, items in splits.items():
        for i, it in enumerate(audio_list(items)):
            try:
                c = load(it, sr=16000)
            except Exception:      # noqa: BLE001
                continue
            sha = hashlib.sha256(Path(it).read_bytes()).hexdigest() if isinstance(it, str) and Path(it).exists() else \
                hashlib.sha256(c.x.tobytes()).hexdigest()
            entries.append({"split": split, "clip": c, "name": name_of(it, i), "idx": i, "sha": sha})
    rows = []

    def add(kind, a, b, detail):
        if a["split"] != b["split"]:
            rows.append({"kind": kind, "split_a": a["split"], "audio_a": a["name"], "split_b": b["split"],
                         "audio_b": b["name"], "detail": detail})
    for i, a in enumerate(entries):
        for b in entries[i + 1:]:
            if a["split"] != b["split"] and a["sha"] == b["sha"]:
                add("exact_duplicate", a, b, "identical file")
    names_by_split: dict = {}
    for e in entries:
        names_by_split.setdefault(e["split"], []).append(e)
    split_names = list(names_by_split)
    for si, s1 in enumerate(split_names):
        idx = FingerprintIndex()
        for e in names_by_split[s1]:
            idx.add(e["clip"], name=e["name"])
        for s2 in split_names[si + 1:]:
            for e in names_by_split[s2]:
                for m in idx.match(e["clip"], top=1):
                    other = next(x for x in names_by_split[s1] if x["name"] == m["name"])
                    if m["score"] >= fingerprint_votes and other["sha"] != e["sha"]:
                        add("audio_copy", other, e, f"{m['score']} fingerprint matches, offset {m['offset_s']}s")
    recs: dict = {}
    for e in entries:
        rid = _recording_id(e["name"])
        if rid:
            recs.setdefault(rid, {}).setdefault(e["split"], e)
    for rid, per in recs.items():
        if len(per) > 1:
            ks = sorted(per)
            for s in ks[1:]:
                add("same_recording", per[ks[0]], per[s], f"segments of '{rid[1]}'")
    if speakers:
        seen: dict = {}
        for split, ids in speakers.items():
            for i, sid in enumerate(ids):
                match: Any = next((x for x in entries if x["split"] == split and x["idx"] == i), None)
                if match is not None and sid is not None:
                    seen.setdefault(str(sid), {}).setdefault(split, match)
        for sid, per in seen.items():
            if len(per) > 1:
                ks = sorted(per)
                for s in ks[1:]:
                    add("same_speaker", per[ks[0]], per[s], f"speaker {sid}")
    elif voice_threshold is not None and len(entries) > 2:
        from .speech import _standardize, speaker_embedding
        z = _standardize(np.stack([speaker_embedding(e["clip"]) for e in entries]))
        sims = z @ z.T
        for i in range(len(entries)):
            for j in range(i + 1, len(entries)):
                if sims[i, j] >= voice_threshold:
                    add("similar_voice", entries[i], entries[j], f"voice similarity {sims[i, j]:.3f}")
    findings = pl.DataFrame(rows, schema={"kind": pl.String, "split_a": pl.String, "audio_a": pl.String, "split_b": pl.String,
                                          "audio_b": pl.String, "detail": pl.String})
    return AudioLeakageReport(findings, {k: len(audio_list(v)) for k, v in splits.items()})


def leakage_safe_split(audio, *, speakers=None, test_size: float = 0.2, val_size: float = 0.0, seed: int = 0) -> dict:
    """Index splits where no speaker, recording or identical file spans two splits."""
    from sklearn.model_selection import GroupShuffleSplit
    items = audio_list(audio)
    groups = []
    for i, it in enumerate(items):
        if speakers is not None and speakers[i] is not None:
            groups.append(f"spk:{speakers[i]}")
            continue
        rid = _recording_id(name_of(it, i))
        groups.append(f"rec:{rid}" if rid else (hashlib.sha256(Path(it).read_bytes()).hexdigest()
                                                if isinstance(it, str) and Path(it).exists() else f"clip:{i}"))
    g = np.asarray(groups)
    idx = np.arange(len(items))
    tr, te = next(GroupShuffleSplit(1, test_size=test_size, random_state=seed).split(idx, groups=g))
    out = {"train": idx[tr].tolist(), "test": idx[te].tolist(), "val": []}
    if val_size:
        tr2, va = next(GroupShuffleSplit(1, test_size=val_size / (1 - test_size), random_state=seed + 1).split(idx[tr], groups=g[tr]))
        out["train"], out["val"] = idx[tr][tr2].tolist(), idx[tr][va].tolist()
    return out
