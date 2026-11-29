"""Video data: audit a folder of videos, sample frames, find scene cuts, measure motion, and turn
each clip into features the tabular AutoML can learn from (no GPU or deep-learning dependency).

Needs OpenCV and Pillow: ``pip install "dataspoof-mlpilot[video]"``.

* ``scan_videos("clips/**/*.mp4")``        one row per file: resolution, fps, frames, duration,
                                             codec, size, hashes, readable or not
* ``video_quality_report(scan)``           unreadable / empty / too short / low-resolution files,
                                             mixed frame rates, exact and near-duplicate clips,
                                             dark, blurry and frozen videos, label imbalance
* ``read_frames(path, n=8)``               decoded RGB frames (uniform, every N seconds, or one
                                             per scene) with their timestamps
* ``detect_scenes(path)``                  shot boundaries from colour-histogram changes
* ``motion_features(frames)``              optical-flow motion statistics and direction histogram
* ``video_features(paths)``                per-clip features (frame appearance aggregated over time,
                                             motion, scene rate, duration) -> a DataFrame for AutoML
* ``extract_frames(path, "frames/")``      write sampled frames as JPEG files for the image tools
"""

from __future__ import annotations

import glob as _glob
import hashlib
from pathlib import Path

import numpy as np
import polars as pl

from .image import MediaIssue, MediaQualityReport, _hamming, sharpness

VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv")


def _cv2():
    import os
    os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")      # corrupt files: our error, not FFmpeg's log spam
    try:
        import cv2
    except ImportError as exc:
        raise ImportError('Video support needs OpenCV: pip install "dataspoof-mlpilot[video]"') from exc
    return cv2


def _paths(source) -> list:
    if isinstance(source, (str, Path)):
        s = str(source)
        if Path(s).is_dir():
            return sorted(str(p) for p in Path(s).rglob("*") if p.suffix.lower() in VIDEO_EXTS)
        if Path(s).is_file():
            return [s]
        return sorted(p for p in _glob.glob(s, recursive=True) if Path(p).suffix.lower() in VIDEO_EXTS)
    return [str(p) for p in source]


class _Capture:
    """``cv2.VideoCapture`` as a context manager that raises on files it can't open."""

    def __init__(self, path):
        cv2 = _cv2()
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            self.cap.release()
            raise ValueError(f"can't decode video: {path}")

    def __enter__(self):
        return self.cap

    def __exit__(self, *exc):
        self.cap.release()


def _props(cap) -> dict:
    cv2 = _cv2()
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    code = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
    codec = code.to_bytes(4, "little").decode("ascii", "replace").strip("\x00 ") if code else None
    return {"width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
            "fps": fps, "frames": frames, "duration_s": frames / fps if fps > 0 else None, "codec": codec}


def _gray_small(rgb: np.ndarray, side: int = 64) -> np.ndarray:
    cv2 = _cv2()
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = g.shape
    scale = side / max(h, w)
    return cv2.resize(g, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)


def _dhash_frame(rgb: np.ndarray, size: int = 8) -> str:
    cv2 = _cv2()
    g = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (size + 1, size), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):0{size * size // 4}x}"


def _read_at(cap, indices) -> list:
    """Decode the frames at the given indices (sequential read; seeking is unreliable on many codecs)."""
    cv2 = _cv2()
    wanted, out, i = sorted(set(int(k) for k in indices)), [], 0
    pos = 0
    while pos < len(wanted):
        ok = cap.grab()
        if not ok:
            break
        if i == wanted[pos]:
            ok, frame = cap.retrieve()
            if ok:
                out.append((i, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            pos += 1
        i += 1
    return out


def read_frames(path, *, n: int | None = 8, every_seconds: float | None = None, method: str = "uniform",
                max_frames: int = 64, size: int | None = None) -> list:
    """Decoded RGB frames ``[(timestamp_seconds, array HxWx3 uint8)]``.

    ``method="uniform"`` takes ``n`` evenly spaced frames, ``every_seconds`` one frame per interval,
    ``method="scene"`` the first frame of every detected scene. ``size`` resizes the longer side."""
    cv2 = _cv2()
    if method not in ("uniform", "scene"):
        raise ValueError("method must be 'uniform' or 'scene'")
    with _Capture(path) as cap:
        p = _props(cap)
        total, fps = p["frames"], p["fps"] or 25.0
        if total <= 0:                                   # some containers don't report a count: read all
            total = 10**9
        if method == "scene":
            starts = [0.0] + [b["time_s"] for b in detect_scenes(path)]
            idx = [int(round(t * fps)) for t in starts][:max_frames]
        elif every_seconds:
            step = max(1, int(round(every_seconds * fps)))
            idx = list(range(0, total if total < 10**9 else max_frames * step, step))[:max_frames]
        else:
            k = max(1, min(n or 8, max_frames, total))
            idx = sorted({int(round(x)) for x in np.linspace(0, max(total - 1, 0), k)}) if total < 10**9 else list(range(k))
        frames = _read_at(cap, idx)
    out = []
    for i, f in frames:
        if size:
            h, w = f.shape[:2]
            s = size / max(h, w)
            f = cv2.resize(f, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        out.append((i / fps, f))
    return out


def detect_scenes(path, *, threshold: float = 0.45, sample_fps: float = 6.0, min_scene_s: float = 0.5) -> list:
    """Shot boundaries ``[{"time_s", "frame", "score"}]``: a cut is where the HSV histogram of
    consecutive sampled frames changes by more than ``threshold`` (Bhattacharyya distance, 0..1)."""
    cv2 = _cv2()
    cuts: list = []
    with _Capture(path) as cap:
        fps = _props(cap)["fps"] or 25.0
        step = max(1, int(round(fps / sample_fps)))
        prev, i = None, 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            if i % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                hsv = cv2.cvtColor(cv2.resize(frame, (96, 54)), cv2.COLOR_BGR2HSV)
                # hue, saturation and value: cuts between scenes of similar colour but different light count too
                hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 6, 6], [0, 180, 0, 256, 0, 256])
                cv2.normalize(hist, hist)
                if prev is not None:
                    d = float(cv2.compareHist(prev, hist, cv2.HISTCMP_BHATTACHARYYA))
                    t = i / fps
                    if d > threshold and (not cuts or t - cuts[-1]["time_s"] >= min_scene_s) and t >= min_scene_s:
                        cuts.append({"time_s": round(t, 3), "frame": i, "score": round(d, 4)})
                prev = hist
            i += 1
    return cuts


def motion_features(frames, *, side: int = 96) -> dict:
    """Dense optical-flow (Farneback) statistics over consecutive frames: mean / std / max motion
    (pixels per frame at ``side`` resolution), the share of moving pixels, frame-difference energy and
    an 8-bin motion-direction histogram. ``frames``: arrays or ``(t, array)`` pairs from :func:`read_frames`."""
    cv2 = _cv2()
    arrays = [f[1] if isinstance(f, tuple) else f for f in frames]
    grays = [_gray_small(a, side) for a in arrays]
    out = {"motion_mean": 0.0, "motion_std": 0.0, "motion_max": 0.0, "moving_share": 0.0, "frame_diff": 0.0}
    out.update({f"motion_dir_{k}": 0.0 for k in range(8)})
    if len(grays) < 2:
        return out
    mags, moving, diffs, dirs = [], [], [], np.zeros(8)
    for a, b in zip(grays, grays[1:]):
        if a.shape != b.shape:
            b = cv2.resize(b, (a.shape[1], a.shape[0]))
        flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 2, 9, 2, 5, 1.1, 0)
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        mags.append(float(mag.mean()))
        moving.append(float((mag > 0.5).mean()))
        diffs.append(float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean() / 255.0))
        sel = mag > 0.5
        if sel.any():
            hist, _ = np.histogram(ang[sel], bins=8, range=(0, 2 * np.pi), weights=mag[sel])
            dirs += hist
    out.update({"motion_mean": float(np.mean(mags)), "motion_std": float(np.std(mags)), "motion_max": float(np.max(mags)),
                "moving_share": float(np.mean(moving)), "frame_diff": float(np.mean(diffs))})
    if dirs.sum() > 0:
        out.update({f"motion_dir_{k}": float(v) for k, v in enumerate(dirs / dirs.sum())})
    return out


def scan_videos(source, *, labels: dict | None = None, label_from_folder: bool = False, sample: int = 8) -> pl.DataFrame:
    """Inspect every video (files that can't be decoded are kept, with ``error`` set).

    Besides container properties it samples ``sample`` frames for brightness, sharpness, a
    perceptual hash of the clip and the share of near-identical consecutive frames (frozen video)."""
    rows = []
    for path in _paths(source):
        row = {"path": path, "label": None, "error": None, "width": None, "height": None, "fps": None, "frames": None,
               "duration_s": None, "codec": None, "bytes": None, "sha256": None, "dhash": None, "brightness": None,
               "sharpness": None, "frozen_share": None}
        if labels is not None:
            row["label"] = labels.get(path)
        elif label_from_folder:
            row["label"] = Path(path).parent.name
        try:
            data = Path(path).read_bytes()
            row["bytes"], row["sha256"] = len(data), hashlib.sha256(data).hexdigest()
            with _Capture(path) as cap:
                props = _props(cap)
                row.update(props)
                n = props["frames"]
                idx = sorted({int(round(x)) for x in np.linspace(0, max(n - 1, 0), max(1, min(sample, n or 1)))})
                frames = _read_at(cap, idx)
            if not frames:
                raise ValueError("no decodable frames")
            grays = [_gray_small(f, 128).astype(np.float32) for _, f in frames]
            row["brightness"] = float(np.mean([g.mean() for g in grays]))
            row["sharpness"] = float(np.median([sharpness(g) for g in grays]))
            same = [float(np.abs(a - b).mean()) < 1.0 for a, b in zip(grays, grays[1:]) if a.shape == b.shape]
            row["frozen_share"] = float(np.mean(same)) if same else 0.0
            row["dhash"] = "".join(_dhash_frame(f) for _, f in frames[:: max(1, len(frames) // 4)][:4])
        except Exception as exc:                   # corrupt / truncated / not a video
            row["error"] = f"{type(exc).__name__}: {exc}"[:200]
        rows.append(row)
    schema = {"path": pl.String, "label": pl.String, "error": pl.String, "width": pl.Int64, "height": pl.Int64,
              "fps": pl.Float64, "frames": pl.Int64, "duration_s": pl.Float64, "codec": pl.String, "bytes": pl.Int64,
              "sha256": pl.String, "dhash": pl.String, "brightness": pl.Float64, "sharpness": pl.Float64,
              "frozen_share": pl.Float64}
    return pl.DataFrame(rows, schema=schema)


def video_quality_report(scan: pl.DataFrame, *, min_duration: float = 1.0, min_side: int = 64, dark: float = 20,
                         blur_ratio: float = 0.1, frozen_share: float = 0.95, near_duplicate_bits: int = 10) -> MediaQualityReport:
    """Problems that hurt video models, from a :func:`scan_videos` result."""
    issues = []
    bad = scan.filter(pl.col("error").is_not_null())
    if bad.height:
        issues.append(MediaIssue("unreadable", "high", f"{bad.height} file(s) can't be decoded", bad["path"].to_list()))
    ok = scan.filter(pl.col("error").is_null())
    empty = ok.filter(pl.col("frames").fill_null(0) <= 1)
    if empty.height:
        issues.append(MediaIssue("empty", "high", f"{empty.height} video(s) have at most one frame", empty["path"].to_list()))
    short = ok.filter(pl.col("duration_s").fill_null(0) < min_duration)
    if short.height:
        issues.append(MediaIssue("too_short", "medium", f"{short.height} video(s) shorter than {min_duration}s",
                                 short["path"].to_list()))
    small = ok.filter((pl.col("width") < min_side) | (pl.col("height") < min_side))
    if small.height:
        issues.append(MediaIssue("low_resolution", "medium", f"{small.height} video(s) smaller than {min_side}px",
                                 small["path"].to_list()))
    rates = ok.filter(pl.col("fps") > 0)["fps"].round(1).value_counts(sort=True)
    if rates.height > 1:
        issues.append(MediaIssue("mixed_frame_rates", "low", "mixed frame rates "
                                 + ", ".join(f"{r:g} fps x{n}" for r, n in rates.iter_rows())
                                 + " - sample frames by time (every_seconds), not by index", []))
    dup = ok.filter(pl.col("sha256").is_duplicated()).sort("sha256")
    if dup.height:
        issues.append(MediaIssue("exact_duplicates", "medium",
                                 f"{dup.height} files are byte-identical copies ({dup['sha256'].n_unique()} groups)",
                                 dup["path"].to_list()))
    near = []
    # flat frames (one colour) all hash to zeros, so they say nothing about duplication
    hashes = [(p, h, s) for p, h, s in ok.select("path", "dhash", "sha256").iter_rows() if h and h.strip("0")]
    for i in range(len(hashes)):
        for j in range(i + 1, min(len(hashes), i + 2000)):
            a, b = hashes[i][1], hashes[j][1]
            if hashes[i][2] != hashes[j][2] and len(a) == len(b) and _hamming(a, b) <= near_duplicate_bits:
                near += [hashes[i][0], hashes[j][0]]
    if near:
        issues.append(MediaIssue("near_duplicates", "medium",
                                 f"{len(set(near))} clips look like re-encoded copies of another", sorted(set(near))))
    sel = ok.filter(pl.col("brightness") < dark)
    if sel.height:
        issues.append(MediaIssue("too_dark", "low", f"{sel.height} video(s) are nearly black", sel["path"].to_list()))
    frozen = ok.filter(pl.col("frozen_share") >= frozen_share)
    if frozen.height:
        issues.append(MediaIssue("frozen", "medium", f"{frozen.height} video(s) barely change between sampled frames "
                                                     "(a still image, a stuck camera or a black screen)",
                                 frozen["path"].to_list()))
    if ok.height >= 5:
        med = float(ok["sharpness"].median() or 0.0)  # type: ignore[arg-type]
        blurry = ok.filter(pl.col("sharpness") < blur_ratio * med)
        if blurry.height:
            issues.append(MediaIssue("blurry", "low", f"{blurry.height} video(s) far blurrier than typical",
                                     blurry["path"].to_list()))
    labels = ok.filter(pl.col("label").is_not_null())["label"].value_counts(sort=True)
    if labels.height >= 2:
        counts = labels["count"].to_list()
        if counts[0] >= 5 * counts[-1]:
            issues.append(MediaIssue("label_imbalance", "medium",
                                     f"most common label has {counts[0]} videos, rarest {counts[-1]}", []))
    stats = {"readable": ok.height, "total_duration_s": float(ok["duration_s"].sum() or 0.0),
             "median_fps": ok["fps"].median(), "codecs": dict(ok["codec"].value_counts().iter_rows()) if ok.height else {}}
    return MediaQualityReport("video", scan.height, issues, stats)


def _frame_stats(rgb: np.ndarray, side: int = 64) -> dict:
    cv2 = _cv2()
    small = cv2.resize(rgb, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    gray = small @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    mx, mn = small.max(axis=2), small.min(axis=2)
    gy, gx = np.gradient(gray)
    row = {"brightness": float(gray.mean()), "contrast": float(gray.std()), "sharpness": sharpness(gray * 255),
           "saturation": float(np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0).mean()),
           "edge_density": float((np.hypot(gx, gy) > 0.1).mean())}
    for c, name in enumerate("rgb"):
        row[f"{name}_mean"] = float(small[..., c].mean())
    hist, _ = np.histogram(gray, bins=8, range=(0, 1))
    row.update({f"luma_hist_{k}": float(v) for k, v in enumerate(hist / max(hist.sum(), 1))})
    return row


def video_features(source, *, n_frames: int = 8, size: int = 64, scenes: bool = True) -> pl.DataFrame:
    """One row of features per clip (``path`` + numeric columns) for ``AutoML``: appearance statistics
    of ``n_frames`` sampled frames (mean and spread over time), optical-flow motion, scene-cut rate,
    duration, frame rate and resolution. Unreadable files are skipped with a warning."""
    rows, skipped = [], []
    for path in _paths(source):
        try:
            frames = read_frames(path, n=n_frames)
            if not frames:
                raise ValueError("no decodable frames")
            with _Capture(path) as cap:
                props = _props(cap)
        except Exception as exc:
            skipped.append(f"{path} ({type(exc).__name__})")
            continue
        stats = [_frame_stats(f, size) for _, f in frames]
        row: dict = {"path": path, "duration_s": props["duration_s"] or 0.0, "fps": props["fps"],
                     "width": props["width"], "height": props["height"],
                     "aspect_ratio": props["width"] / props["height"] if props["height"] else 0.0}
        for key in stats[0]:
            vals = np.array([s[key] for s in stats])
            row[f"{key}_mean"], row[f"{key}_std"] = float(vals.mean()), float(vals.std())
        row.update(motion_features(frames))
        if scenes:
            cuts = detect_scenes(path)
            row["scene_cuts"] = len(cuts)
            row["scene_rate"] = len(cuts) / row["duration_s"] if row["duration_s"] else 0.0
        rows.append(row)
    if skipped:
        import warnings

        from ..core import MLPilotWarning
        warnings.warn(f"Skipped {len(skipped)} unreadable video(s): {skipped[:5]}", MLPilotWarning, stacklevel=2)
    return pl.DataFrame(rows)


def extract_frames(path, out_dir, *, every_seconds: float | None = 1.0, n: int | None = None, method: str = "uniform",
                   quality: int = 90) -> list:
    """Write sampled frames as ``<video stem>_<seconds>.jpg`` into ``out_dir`` and return their paths,
    so the image tools (quality audit, conditions, faces, plates, image_features) work on video."""
    cv2 = _cv2()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frames = read_frames(path, n=n, every_seconds=None if n else every_seconds, method=method)
    written = []
    for t, f in frames:
        p = out / f"{Path(path).stem}_{t:09.3f}.jpg"
        cv2.imwrite(str(p), cv2.cvtColor(f, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
        written.append(str(p))
    return written


__all__ = ["VIDEO_EXTS", "scan_videos", "video_quality_report", "read_frames", "detect_scenes", "motion_features",
           "video_features", "extract_frames"]
