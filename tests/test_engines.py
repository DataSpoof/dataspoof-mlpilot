"""Modality engines (tabular, text, image, audio, video, multimodal), the video module, engine
discovery / plugins and the capability packages."""

import importlib.util
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import mlpilot as ac
from mlpilot import engines as E

ROOT = Path(__file__).resolve().parent.parent
FAST = {"time_budget": 10, "max_trials": 2, "include": ["logistic_regression", "random_forest"], "cv": 3}
needs_cv2 = pytest.mark.skipif(importlib.util.find_spec("cv2") is None, reason="needs opencv ([video])")
needs_pil = pytest.mark.skipif(importlib.util.find_spec("PIL") is None, reason="needs pillow ([image])")


def _video(path, moving: bool, *, frames=20, fps=10, seed=0, flat=None):
    import cv2
    rng = np.random.default_rng(seed)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    base = int(rng.integers(30, 90))
    for k in range(frames):
        if flat is not None:
            fr = np.full((48, 64, 3), flat(k), np.uint8)
        else:
            fr = np.full((48, 64, 3), base, np.uint8)
            x = 2 + (k * 2 if moving else 10) + seed % 3
            cv2.rectangle(fr, (x, 15), (x + 10, 25), (255, 255, 255), -1)
        w.write(fr)
    w.release()
    return path


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    root = tmp_path_factory.mktemp("media")
    rng = np.random.default_rng(0)
    if importlib.util.find_spec("PIL"):
        from PIL import Image
        for cls, col in (("red", (220, 30, 30)), ("blue", (30, 30, 220))):
            (root / "img" / cls).mkdir(parents=True)
            for i in range(10):
                a = np.clip(np.array(col) + rng.normal(0, 25, (32, 32, 3)), 0, 255).astype(np.uint8)
                Image.fromarray(a).save(root / "img" / cls / f"{i}.png")
    for cls, f in (("low", 220), ("high", 1760)):
        (root / "aud" / cls).mkdir(parents=True)
        for i in range(10):
            t = np.arange(8000) / 16000
            x = 0.4 * np.sin(2 * np.pi * (f + rng.normal(0, 10)) * t) + rng.normal(0, 0.01, t.size)
            with wave.open(str(root / "aud" / cls / f"{i}.wav"), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes((x * 32767).astype(np.int16).tobytes())
    if importlib.util.find_spec("cv2"):
        for cls in ("moving", "static"):
            (root / "vid" / cls).mkdir(parents=True)
            for i in range(8):
                _video(root / "vid" / cls / f"{i}.mp4", cls == "moving", seed=i)
    return root


# ── video module ────────────────────────────────────────────────────────────
@needs_cv2
def test_video_scan_quality_scenes_motion(tmp_path):
    from mlpilot.media import video as V
    _video(tmp_path / "moving.mp4", True)
    _video(tmp_path / "frozen.mp4", False, flat=lambda k: 120)
    _video(tmp_path / "cut.mp4", False, flat=lambda k: 40 if k < 15 else 210, frames=30)
    (tmp_path / "broken.mp4").write_bytes(b"not a video")
    scan = V.scan_videos(tmp_path)
    assert scan.height == 4 and scan.filter(pl.col("error").is_not_null())["path"].str.ends_with("broken.mp4").all()
    ok = scan.filter(pl.col("error").is_null())
    assert set(ok["frames"].to_list()) >= {20, 30} and ok["fps"].to_list()[0] == 10
    rep = V.video_quality_report(scan)
    checks = {i.check for i in rep.issues}
    assert "unreadable" in checks and "frozen" in checks
    assert not any(i.check == "near_duplicates" for i in rep.issues)    # flat frames aren't "duplicates"
    cuts = V.detect_scenes(tmp_path / "cut.mp4")
    assert len(cuts) == 1 and 1.2 <= cuts[0]["time_s"] <= 1.8
    frames = V.read_frames(tmp_path / "moving.mp4", n=5)
    assert len(frames) == 5 and frames[0][1].shape == (48, 64, 3) and frames[-1][0] > frames[0][0]
    assert V.motion_features(frames)["motion_mean"] > V.motion_features(V.read_frames(tmp_path / "frozen.mp4", n=5))["motion_mean"]
    assert len(V.read_frames(tmp_path / "cut.mp4", method="scene")) == 2
    written = V.extract_frames(tmp_path / "cut.mp4", tmp_path / "frames", every_seconds=1.0)
    assert len(written) == 3 and all(Path(p).exists() for p in written)
    with pytest.warns(Warning):
        feats = V.video_features(tmp_path)                                   # broken file skipped with a warning
    assert feats.height == 3 and {"motion_mean", "scene_cuts", "brightness_mean"} <= set(feats.columns)
    with pytest.raises(ValueError):
        V.read_frames(tmp_path / "moving.mp4", method="nope")


# ── engines end to end ──────────────────────────────────────────────────────
@needs_pil
def test_vision_pipeline_fit_predict_save(media, tmp_path):
    pipe = E.VisionPipeline(automl=FAST)
    res = pipe.fit(media / "img")
    assert res.engine == "image" and res.metrics["accuracy"] >= 0.75 and res.dataset["rows"] == 20
    assert res.manifest["data_fingerprint"] and res.manifest["versions"]["python"] and res.logs
    assert {s["step"] for s in res.logs} >= {"ingest", "validate", "extract_features", "train", "evaluate"}
    preds = pipe.predict(media / "img")
    assert set(preds["prediction"].unique()) <= {"red", "blue"} and "proba_red" in preds.columns
    pipe.save(tmp_path / "vision")
    assert (tmp_path / "vision" / "manifest.json").exists() and (tmp_path / "vision" / "result.json").exists()
    again = E.EnginePipeline.load(tmp_path / "vision")
    assert again.predict(media / "img")["prediction"].to_list() == preds["prediction"].to_list()
    assert E.detect_modality(media / "img") == "image"


def test_audio_pipeline(media):
    res = E.AudioPipeline(automl=FAST).fit(media / "aud")
    assert res.metrics["roc_auc"] > 0.8 and E.detect_modality(media / "aud") == "audio"


@needs_cv2
def test_video_pipeline(media):
    res = E.VideoPipeline(automl=FAST, features={"n_frames": 5}).fit(media / "vid")
    assert res.metrics["accuracy"] >= 0.75 and res.quality is not None
    assert E.detect_modality(media / "vid") == "video"


def test_text_and_tabular_pipelines(tmp_path):
    rng = np.random.default_rng(0)
    pos = ["loved it, works great and arrived quickly", "fantastic quality and lovely design, recommended"]
    neg = ["terrible, it broke after one day and support ignored me", "awful quality, stopped working, no refund"]
    df = pl.DataFrame({"review": [f"{rng.choice(pos if i % 2 else neg)} order {i}" for i in range(40)],
                       "sentiment": ["pos" if i % 2 else "neg" for i in range(40)]})
    res = E.TextPipeline("sentiment", automl=FAST).fit(df)
    assert res.engine == "text" and res.metrics["accuracy"] >= 0.8 and E.detect_modality(df) == "text"
    # a folder of .txt files, one sub-folder per label
    for label, texts in (("pos", pos), ("neg", neg)):
        (tmp_path / "txt" / label).mkdir(parents=True)
        for i in range(10):
            (tmp_path / "txt" / label / f"{i}.txt").write_text(f"{texts[i % 2]} ticket {i}", encoding="utf-8")
    assert E.TextPipeline(automl=FAST).fit(tmp_path / "txt").metrics["accuracy"] >= 0.75
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=200, n_features=5, random_state=0)
    tab = pl.DataFrame(X, schema=list("abcde")).with_columns(pl.Series("y", y))
    tab.write_csv(tmp_path / "t.csv")
    res = E.auto_pipeline(tmp_path / "t.csv", "y", automl=FAST).fit(tmp_path / "t.csv")
    assert res.engine == "tabular" and res.metrics["roc_auc"] > 0.9
    with pytest.raises(ValueError, match="target"):
        E.TabularPipeline("nope", automl=FAST).fit(tab)
    with pytest.raises(ValueError, match="at least 8"):
        E.TabularPipeline("y", automl=FAST).fit(tab.head(5))


@needs_pil
def test_multimodal_fusion_missing_modalities_and_importance(media, tmp_path):
    rng = np.random.default_rng(1)
    imgs = sorted(str(p) for p in (media / "img").rglob("*.png"))
    lab = [1 if "red" in p else 0 for p in imgs]
    df = pl.DataFrame({"photo": [p if i % 5 else None for i, p in enumerate(imgs)],      # 20% without a photo
                       "notes": [("great product" if l else "bad product") + f" ref {i}" for i, l in enumerate(lab)],
                       "age": rng.integers(18, 70, len(imgs)).tolist(), "bought": lab})
    mods = E.detect_column_modalities(df, "bought")
    assert mods == {"photo": "image", "notes": "text", "age": "tabular"} and E.detect_modality(df) == "multimodal"
    pipe = E.MultimodalPipeline("bought", automl=FAST)
    res = pipe.fit(df)
    imp = res.extras["modality_importance"]
    assert set(imp) == {"photo", "notes", "tabular"} and imp["tabular"] <= max(imp["photo"], imp["notes"])
    assert any(i["check"].startswith("photo: missing_modality") for i in res.quality["issues"])
    preds = pipe.predict(df.head(5))
    assert preds.height == 5
    # a batch where nobody sent a photo, after save / load: same feature columns, no schema warning
    import warnings
    from mlpilot.core import PipelineWarning
    pipe.save(tmp_path / "mm")
    again = E.EnginePipeline.load(tmp_path / "mm")
    no_photo = df.head(6).with_columns(pl.lit(None, dtype=pl.String).alias("photo"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = again.predict(no_photo)
    assert out.height == 6 and not [w for w in caught if issubclass(w.category, PipelineWarning)]
    with pytest.raises(ValueError, match="Unknown modality"):
        E.MultimodalPipeline("bought", modalities={"photo": "smell"}).fit(df)


# ── discovery, plugins, packages ────────────────────────────────────────────
def test_engine_registry_and_plugins(monkeypatch):
    table = E.list_engines()
    assert set(table["engine"]) >= {"tabular", "text", "image", "audio", "video", "multimodal"}
    assert "Installed MLPilot engines" in E.engines_report()
    assert isinstance(E.get_engine("vision"), E.ImageEngine)                 # alias
    with pytest.raises(KeyError):
        E.get_engine("smell")

    @E.register_engine
    class LidarEngine(E.ModalityEngine):
        name = modality = "lidar"
        requires = ("definitely_not_installed_pkg",)
        capability = "core"
    row = E.list_engines().filter(pl.col("engine") == "lidar").row(0, named=True)
    assert row["source"] == "runtime" and not row["installed"] and "definitely_not_installed_pkg" in row["missing"]
    with pytest.raises(ImportError, match="definitely_not_installed_pkg"):
        LidarEngine().require()

    class EP:                                     # a plugin from another distribution (entry point)
        name, value = "sonar", "mlpilot.engines.builtin:AudioEngine"
    import mlpilot.engines.registry as R
    monkeypatch.setattr(R, "entry_points", lambda group: [EP()] if group == "mlpilot.engines" else [])
    assert E.list_engines().filter(pl.col("engine") == "sonar")["source"].to_list() == ["plugin"]
    assert E.engine_class("sonar") is E.AudioEngine


def test_capability_packages_are_generated_and_consistent():
    p = ac.packages
    assert p.requirement(["vision", "audio"]) == "dataspoof-mlpilot[image,vision,ocr,audio]"
    assert p.distribution("images") == "dataspoof-mlpilot-vision" and p.requirement(["core"]) == "dataspoof-mlpilot"
    assert p.install_command(["video"])[-1] == "dataspoof-mlpilot[video]"
    with pytest.raises(SystemExit):
        p.extras_for(["smell"])
    caps = p.capabilities()
    assert set(caps["capability"]) >= {"core", "vision", "audio", "video", "hub"}
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for name, spec in p.PACKAGES.items():                    # every extra a package needs exists
        for extra in spec["extras"]:
            assert f"\n{extra} = [" in pyproject, extra
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / "gen_packages.py"), "--check"], capture_output=True,
                         text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    assert '[project.entry-points."mlpilot.engines"]' in pyproject


def test_cli_engines_and_install():
    out = subprocess.run([sys.executable, "-m", "mlpilot.deploy", "engines"], capture_output=True, text=True,
                         encoding="utf-8", cwd=ROOT)
    assert out.returncode == 0 and "tabular" in out.stdout
    out = subprocess.run([sys.executable, "-m", "mlpilot.deploy", "install", "vision", "video"], capture_output=True,
                         text=True, cwd=ROOT)
    assert out.returncode == 0 and "dataspoof-mlpilot[image,vision,ocr,video]" in out.stdout    # prints, doesn't run
