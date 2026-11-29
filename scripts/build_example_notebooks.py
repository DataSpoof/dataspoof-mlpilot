"""Build the seven master example notebooks in examples/ (one per data type + autonomous ML).

Every notebook follows the same order - setup, load, inspect and profile, data quality, clean,
features, train, evaluate and explain, save, infer, deploy, monitor, troubleshoot - in three
parts: Basic (minimal configuration), Advanced (customisation) and Production (deployment,
monitoring, reproducibility, governance). They generate their own sample data, so they run
offline; outputs go to ``examples/<NN>_..._outputs/`` (git-ignored).

    python scripts/build_example_notebooks.py            # write the .ipynb files (no outputs)
    python scripts/build_example_notebooks.py --execute  # and run them (needs jupyter / nbclient)
    python scripts/build_example_notebooks.py --execute --only=07   # just one
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "examples"


def md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


SETUP = '''import os, warnings
from pathlib import Path
import numpy as np
import polars as pl
import mlpilot as ac

warnings.filterwarnings("ignore")
os.environ.setdefault("AC_USER", "analyst")        # who the audit trail names in this notebook
OUT = Path("{out}")
OUT.mkdir(exist_ok=True)
print("MLPilot", __import__("importlib.metadata").metadata.version("dataspoof-mlpilot"))'''


def header(n, title, install, what):
    return [md(f"""# {n:02d} · {title}

{what}

**Workflow:** 1 setup → 2 imports → 3 sample data → 4 inspect & profile → 5 data quality → 6 clean →
7 features → 8 train → 9 evaluate & explain → 10 save → 11 infer → 12 deploy → 13 monitor → 14 troubleshoot.

The notebook has three parts: **Basic** (works with defaults), **Advanced** (customising each stage)
and **Production** (deployment, monitoring, reproducibility and governance).

```bash
{install}
```"""), md("## Part 1 · Basic workflow\n\n### 1–2 · Setup and imports")]


def tabular():
    out = "01_tabular_outputs"
    cells = header(1, "Tabular data end to end", 'pip install "dataspoof-mlpilot[tabular]"',
                   "A telecom churn table: profile it, apply the telecom industry pack, clean, train with "
                   "AutoML, explain, save, serve and monitor - the most complete MLPilot workflow.")
    cells += [code(SETUP.format(out=out)),
              md("### 3 · Sample data\nA synthetic telecom customer table (churn depends on tenure, charges and contract)."),
              code('''rng = np.random.default_rng(0)
n = 2000
tenure = rng.integers(0, 72, n)
charges = rng.uniform(20, 115, n).round(2)
contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.2])
logit = 0.9 - 0.05 * tenure + 0.02 * charges - 1.2 * (contract != "Month-to-month")
churn = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
df = pl.DataFrame({"customerID": [f"C{i:05d}" for i in range(n)], "tenure": tenure, "MonthlyCharges": charges,
                   "TotalCharges": [f"{c * max(t, 1):,.2f}" for c, t in zip(charges, tenure)],     # numbers stored as text
                   "Contract": contract.tolist(), "PaymentMethod": rng.choice(["Card", "Bank", "Wallet"], n).tolist(),
                   "SeniorCitizen": rng.integers(0, 2, n), "Churn": churn})
df = df.with_columns(pl.when(pl.int_range(n) % 37 == 0).then(None).otherwise(pl.col("MonthlyCharges")).alias("MonthlyCharges"))
df.write_csv(OUT / "telco.csv")
df.head()'''),
              md("### 4 · Inspect and profile"),
              code('''prof = ac.profile(df)
print(prof.summary())'''),
              md("### 5 · Data quality and industry knowledge\nThe telecom pack recognises the columns, computes "
                 "KPIs (churn rate, ARPU) and checks business rules."),
              code('''print(ac.check_quality(df).summary(top=5))
report = ac.domains.analyze(df)
print(report.summary())'''),
              md("### 6–7 · Clean and engineer features\n`default_cleaning_pipeline` fixes types (the text "
                 "numbers), imputes, de-duplicates and drops ID columns; it learns on training data only."),
              code('''split = ac.split_data(df, "Churn", test_size=0.2, seed=0)
train, test = split.train, split.test
clean = ac.default_cleaning_pipeline()
train_clean = clean.fit_transform(train)
print(train_clean.schema)'''),
              md("### 8 · Train with AutoML"),
              code('''model = ac.AutoML("Churn", time_budget=40, verbose=False).fit(train)
print(model.summary())'''),
              md("### 9 · Evaluate and explain"),
              code('''print(model.evaluate(test))
model.feature_importance(test).head(8)'''),
              md("### 10–11 · Save, load and predict"),
              code('''model.save(OUT / "churn_model")
loaded = ac.load_model(OUT / "churn_model")
loaded.predict_proba(test.head(5))'''),
              md("## Part 2 · Advanced workflow\n\n### Your own pipeline, metric and model families"),
              code('''pipe = ac.Pipeline([{"step": "convert_numeric_text"}, {"step": "drop_id_like_columns"},
                    {"step": "impute_missing", "params": {"numeric_strategy": "median"}},
                    {"step": "winsorize", "params": {"lower": 0.01, "upper": 0.01}}], target="Churn")
custom = ac.AutoML("Churn", metric="f1_macro", include=["logistic_regression", "random_forest"],
                   preprocess=None, time_budget=20, verbose=False)
custom.fit(pipe.fit_transform(train))
print(custom.evaluate(pipe.transform(test)))'''),
              md("### Industry feature recipes and fairness"),
              code('''feats = ac.domains.add_domain_features(train, "telecom")
print([c for c in feats.columns if c not in train.columns])
print(model.fairness(test, "SeniorCitizen").summary())'''),
              md("### The same thing through the tabular engine\nEvery modality engine returns the same result "
                 "object: metrics, quality report, reproducibility manifest, log and lineage."),
              code('''res = ac.TabularPipeline("Churn", automl={"time_budget": 20}).fit(df)
print(res.summary())
res.manifest["data_fingerprint"], res.manifest["best_model"]'''),
              md("## Part 3 · Production workflow\n\n### 12 · Register, gate and deploy"),
              code('''reg = ac.ModelRegistry(OUT / "registry")
mv = reg.register(model, "churn", metrics={f"test_{k}": v for k, v in model.evaluate(test).items()}, stage="dev")
reg.promote("churn", mv.version, "staging")
bundle = ac.export_model(model, OUT / "churn_bundle", format="bundle")
card = model.model_card(test)
card.save(OUT / "model_card.html")
print(f"registered v{mv.version}; bundle and model card written")'''),
              md("Serve it: `mlpilot serve --model examples/01_tabular_outputs/churn_model` (REST), or build an "
                 "image with `mlpilot docker`."),
              md("### 13 · Monitor drift and decide on retraining"),
              code('''monitor = ac.Monitor(model, test)
live = test.with_columns((pl.col("MonthlyCharges") * 1.4).alias("MonthlyCharges"))      # prices went up
rep = monitor.check(live)
print(rep.summary())'''),
              md("### 14 · Troubleshooting\n- **`No usable feature columns`**: every column was dropped as an ID or "
                 "constant - check `ac.profile(df)` and pass `preprocess=None` with your own pipeline.\n"
                 "- **Text numbers like `\"1,234.50\"`** are converted by `convert_numeric_text`.\n"
                 "- **A KPI says `needs cost`**: the industry pack found no column for that concept - "
                 "`ac.domains.map_columns(df, 'telecom').confirm({'concept': 'your_column'})`.\n"
                 "- **Slow AutoML**: lower `time_budget` or set `include=[...]`.")]
    return cells


def text_nb():
    out = "02_text_outputs"
    cells = header(2, "Text data end to end", 'pip install "dataspoof-mlpilot[text]"',
                   "Customer-support tickets: clean the text, check quality, embed, classify the topic and "
                   "predict on new tickets.")
    cells += [code(SETUP.format(out=out)),
              md("### 3 · Sample data"),
              code('''rng = np.random.default_rng(1)
topics = {"billing": ["I was charged twice for my plan", "refund the extra fee on my invoice", "my bill is higher than last month"],
          "delivery": ["the parcel never arrived", "courier left the box at the wrong address", "delivery is three days late"],
          "technical": ["the app crashes when I log in", "cannot reset my password", "the router keeps disconnecting"]}
rows = []
for i in range(450):
    t = rng.choice(list(topics))
    rows.append({"ticket": f"{rng.choice(topics[t])}  -  order {i}, please help!!", "topic": t})
df = pl.DataFrame(rows)
df.head()'''),
              md("### 4–5 · Inspect and check quality"),
              code('''engine = ac.engines.TextEngine("ticket")
print(engine.validate(engine.ingest(df), target="topic").summary())
print(ac.profile(df).summary())'''),
              md("### 6 · Clean the text\nStandalone steps work on any DataFrame and inside pipelines."),
              code('''clean = ac.Pipeline([{"step": "normalize_whitespace"}, {"step": "normalize_unicode"},
                     {"step": "standardize_casing", "params": {"mapping": {"ticket": "lower"}}}])
clean_df = clean.fit_transform(df)
clean_df["ticket"].head(3).to_list()'''),
              md("### 7–9 · Embed, train and evaluate\n`TextPipeline` embeds the text (TF-IDF + SVD, no GPU) "
                 "inside the model pipeline, so new text is embedded the same way."),
              code('''pipe = ac.TextPipeline("topic", text_column="ticket", automl={"time_budget": 30})
res = pipe.fit(clean_df)
print(res.summary())'''),
              md("### 10–11 · Save and predict new tickets"),
              code('''pipe.save(OUT / "ticket_router")
router = ac.EnginePipeline.load(OUT / "ticket_router")
new = pl.DataFrame({"ticket": ["why was I charged a late fee", "package still not delivered", "app shows an error"]})
router.predict(new)'''),
              md("## Part 2 · Advanced workflow\n\nNeural sentence embeddings (needs `pip install "
                 "dataspoof-mlpilot[embeddings]`), language detection and near-duplicate detection."),
              code('''from mlpilot import steps
dups = steps.near_duplicate_text(df.head(200), "ticket", threshold=95)
print("near-duplicate tickets:", dups["ticket_near_dup"].sum())
try:
    print(steps.detect_language(df.head(5), "ticket")["ticket_lang"].to_list())
except ImportError as exc:
    print("language detection needs:", exc)
# pipe = ac.TextPipeline("topic", text_column="ticket", method="sentence_transformers")'''),
              md("## Part 3 · Production workflow\n\nRegister the router, monitor the topic mix, and mask "
                 "personal data before storing tickets."),
              code('''reg = ac.ModelRegistry(OUT / "registry")
mv = reg.register(router.model_, "ticket-router", metrics=res.metrics, stage="staging")
monitor = ac.Monitor(router.model_, clean_df.head(300))
print(monitor.check(clean_df.tail(150)).summary())
print(f"ticket-router v{mv.version} in {mv.stage}")'''),
              md("### 14 · Troubleshooting\n- **Couldn't find a free-text column**: pass `text_column=`.\n"
                 "- **Accuracy low on short texts**: raise `n_components`, or use sentence embeddings.\n"
                 "- **Personal data in text**: `ac.cleaning.detect_and_mask_pii_polars` (needs `[pii]`).")]
    return cells


def image_nb():
    out = "03_image_outputs"
    cells = header(3, "Image data end to end", 'pip install "dataspoof-mlpilot[vision]"',
                   "Product photos in class folders: audit them (corrupt, duplicate, dark, blurry), detect "
                   "weather / light conditions, extract features, train a classifier and predict.")
    cells += [code(SETUP.format(out=out)),
              md("### 3 · Sample data\nSynthetic photos of two products (round vs square), with a few problem files."),
              code('''from PIL import Image, ImageDraw, ImageFilter
rng = np.random.default_rng(2)
root = OUT / "photos"
for label in ("round", "square"):
    (root / label).mkdir(parents=True, exist_ok=True)
    for i in range(30):
        im = Image.new("RGB", (96, 96), tuple(int(x) for x in rng.integers(150, 255, 3)))
        d = ImageDraw.Draw(im)
        c = tuple(int(x) for x in rng.integers(0, 120, 3)); o = int(rng.integers(10, 30))
        (d.ellipse if label == "round" else d.rectangle)([o, o, 96 - o, 96 - o], fill=c)
        im.save(root / label / f"{i}.png")
Image.new("RGB", (96, 96), (3, 3, 3)).save(root / "round" / "dark.png")                       # too dark
Image.open(root / "square" / "0.png").filter(ImageFilter.GaussianBlur(6)).save(root / "square" / "blurry.png")
(root / "square" / "broken.png").write_bytes(b"not an image")
print(sum(1 for _ in root.rglob("*.png")), "files")'''),
              md("### 4–5 · Inspect and audit quality"),
              code('''from mlpilot import media
scan = media.scan_images(root, label_from_folder=True)
print(media.image_quality_report(scan).summary())'''),
              md("### Conditions: fog, rain, low light, glare, blur…"),
              code('''per_image, coverage = media.condition_report(scan.filter(pl.col("error").is_null())["path"].head(12).to_list())
print(coverage)
per_image.head()'''),
              md("### 6–9 · Clean, extract features, train, evaluate\n`VisionPipeline` drops unreadable files, "
                 "extracts colour / edge / texture features and trains AutoML."),
              code('''pipe = ac.VisionPipeline(automl={"time_budget": 30})
res = pipe.fit(root)
print(res.summary())'''),
              md("### 10–11 · Save and predict"),
              code('''pipe.save(OUT / "shape_model")
ac.EnginePipeline.load(OUT / "shape_model").predict(root / "round").head()'''),
              md("## Part 2 · Advanced workflow\n\nConsistent preprocessing, augmentation and a robustness "
                 "benchmark under simulated conditions."),
              code('''pre = media.ImagePreprocessor(size=(64, 64)).fit(scan.filter(pl.col("error").is_null())["path"].to_list()[:20])
arr = pre.transform(scan.filter(pl.col("error").is_null())["path"].to_list()[:4])
aug = media.augment(Image.open(root / "round" / "1.png"), seed=1)
print(arr.shape, aug.size)'''),
              md("## Part 3 · Production workflow\n\nRegister the model and keep the audit as evidence; "
                 "anonymise faces / plates before storing photos (`media.anonymize`)."),
              code('''reg = ac.ModelRegistry(OUT / "registry")
mv = reg.register(pipe.model_, "shape-classifier", metrics=res.metrics, stage="staging")
(OUT / "quality_report.json").write_text(__import__("json").dumps(res.quality, default=str))
print(f"shape-classifier v{mv.version}; quality evidence saved")'''),
              md("### 14 · Troubleshooting\n- **Unreadable files** are listed by `image_quality_report` and skipped.\n"
                 "- **Few images per class**: add augmentation, or label more.\n"
                 "- **Deep-learning backbones** are not bundled: export features and train in your DL framework.")]
    return cells


def audio_nb():
    out = "04_audio_outputs"
    cells = header(4, "Audio data end to end", 'pip install "dataspoof-mlpilot[audio]"',
                   "Machine sounds in class folders: audit (silent, clipped, short, DC offset), resample, "
                   "trim and normalise, extract MFCC / spectral features, classify and predict.")
    cells += [code(SETUP.format(out=out)),
              md("### 3 · Sample data\nSynthetic recordings: a healthy hum vs a faulty rattle, plus problem files."),
              code('''import wave
rng = np.random.default_rng(3)
root = OUT / "sounds"
def write(path, x, sr=16000):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
for label, f in (("healthy", 120), ("faulty", 900)):
    (root / label).mkdir(parents=True, exist_ok=True)
    for i in range(25):
        t = np.arange(16000) / 16000
        x = 0.3 * np.sin(2 * np.pi * (f + rng.normal(0, 15)) * t)
        if label == "faulty":
            x += 0.2 * (rng.random(t.size) < 0.01)                 # rattles
        write(root / label / f"{i}.wav", x + rng.normal(0, 0.01, t.size))
write(root / "healthy" / "silent.wav", np.zeros(16000))
write(root / "faulty" / "clipped.wav", np.sign(np.sin(np.linspace(0, 400, 16000))) * 1.2)
print(sum(1 for _ in root.rglob("*.wav")), "files")'''),
              md("### 4–5 · Inspect and audit quality"),
              code('''from mlpilot import media
scan = media.scan_audio(root, label_from_folder=True)
print(media.audio_quality_report(scan).summary())'''),
              md("### 6–9 · Preprocess, extract features, train, evaluate"),
              code('''pipe = ac.AudioPipeline(automl={"time_budget": 30})
res = pipe.fit(root)
print(res.summary())'''),
              md("### 10–11 · Save and predict"),
              code('''pipe.save(OUT / "machine_sound")
ac.EnginePipeline.load(OUT / "machine_sound").predict(root / "faulty").head()'''),
              md("## Part 2 · Advanced workflow\n\nControl the preprocessing: target sample rate, fixed "
                 "duration, silence trimming, loudness normalisation."),
              code('''pre = media.AudioPreprocessor(sr=8000, duration=1.0, trim_db=-35, normalize="peak")
feats = media.audio_features(sorted(str(p) for p in (root / "healthy").glob("*.wav"))[:5], preprocessor=pre)
feats.select(feats.columns[:6])'''),
              md("## Part 3 · Production workflow"),
              code('''reg = ac.ModelRegistry(OUT / "registry")
mv = reg.register(pipe.model_, "machine-sound", metrics=res.metrics, stage="staging")
print(f"machine-sound v{mv.version}; manifest:", list(res.manifest)[:6])'''),
              md("### 14 · Troubleshooting\n- **MP3 / FLAC / OGG** need `[audio]` (soundfile); WAV works without it.\n"
                 "- **Different sample rates** are resampled by the preprocessor.\n"
                 "- **Speech recognition / diarisation** are not built in: transcribe with your ASR service and "
                 "use the text engine.")]
    return cells


def video_nb():
    out = "05_video_outputs"
    cells = header(5, "Video data end to end", 'pip install "dataspoof-mlpilot[video]"',
                   "Short clips in class folders: decode, audit (unreadable, frozen, dark, duplicates, mixed "
                   "frame rates), find scene cuts, measure motion, extract frames, classify and predict.")
    cells += [code(SETUP.format(out=out)),
              md("### 3 · Sample data\nSynthetic CCTV-style clips: a moving object vs an empty scene."),
              code('''import cv2
rng = np.random.default_rng(4)
root = OUT / "clips"
def clip(path, moving, seed):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (96, 64))
    base = int(np.random.default_rng(seed).integers(40, 100))
    for k in range(30):
        fr = np.full((64, 96, 3), base, np.uint8)
        x = 4 + (k * 2 if moving else 20) + seed % 4
        cv2.rectangle(fr, (x, 20), (x + 14, 36), (240, 240, 240), -1)
        w.write(fr)
    w.release()
for label in ("activity", "empty"):
    (root / label).mkdir(parents=True, exist_ok=True)
    for i in range(14):
        clip(root / label / f"{i}.mp4", label == "activity", i)
(root / "empty" / "corrupt.mp4").write_bytes(b"truncated")
print(sum(1 for _ in root.rglob("*.mp4")), "clips")'''),
              md("### 4–5 · Inspect and audit quality"),
              code('''from mlpilot.media import video
scan = video.scan_videos(root, label_from_folder=True)
print(video.video_quality_report(scan).summary())
scan.select("path", "fps", "frames", "duration_s", "frozen_share").head()'''),
              md("### Scenes, motion and frames"),
              code('''sample = sorted((root / "activity").glob("*.mp4"))[0]
frames = video.read_frames(sample, n=6)
print("motion:", {k: round(v, 3) for k, v in video.motion_features(frames).items() if not k.startswith("motion_dir")})
print("scene cuts:", video.detect_scenes(sample))
print(len(video.extract_frames(sample, OUT / "frames", every_seconds=1.0)), "frames written for the image tools")'''),
              md("### 6–9 · Features, train, evaluate"),
              code('''pipe = ac.VideoPipeline(automl={"time_budget": 30}, features={"n_frames": 6})
res = pipe.fit(root)
print(res.summary())'''),
              md("### 10–11 · Save and predict"),
              code('''pipe.save(OUT / "activity_model")
ac.EnginePipeline.load(OUT / "activity_model").predict(root / "activity").head()'''),
              md("## Part 2 · Advanced workflow\n\nSample by time or by scene instead of uniformly, and run "
                 "the image tools (faces, plates, conditions) on extracted frames."),
              code('''per_scene = video.read_frames(sample, method="scene")
every_sec = video.read_frames(sample, every_seconds=0.5)
print(len(per_scene), "scene frames;", len(every_sec), "frames at 2 fps")'''),
              md("## Part 3 · Production workflow"),
              code('''reg = ac.ModelRegistry(OUT / "registry")
mv = reg.register(pipe.model_, "activity-detector", metrics=res.metrics, stage="staging")
print(f"activity-detector v{mv.version}")'''),
              md("### 14 · Troubleshooting\n- **`can't decode video`**: a codec OpenCV lacks - re-encode to H.264 MP4.\n"
                 "- **Mixed frame rates**: sample with `every_seconds` so clips are comparable.\n"
                 "- **Action recognition / tracking** with deep video models is not bundled; use extracted frames.")]
    return cells


def multimodal_nb():
    out = "06_multimodal_outputs"
    cells = header(6, "Multimodal data end to end", 'pip install "dataspoof-mlpilot[multimodal]"',
                   "Insurance claims that combine a table, the adjuster's notes and a photo per claim - some "
                   "claims have no photo. MLPilot fuses all three and tells you what each modality contributes.")
    cells += [code(SETUP.format(out=out)),
              md("### 3 · Sample data"),
              code('''from PIL import Image, ImageDraw
rng = np.random.default_rng(5)
(OUT / "photos").mkdir(exist_ok=True)
rows = []
for i in range(220):
    fraud = int(rng.random() < 0.35)
    photo = None
    if i % 6:                                                    # one claim in six has no photo
        im = Image.new("RGB", (64, 64), (200, 200, 200))
        d = ImageDraw.Draw(im)
        d.rectangle([10, 10, 54, 54], fill=(180, 30, 30) if fraud else (40, 120, 40))
        photo = str(OUT / "photos" / f"{i}.png"); im.save(photo)
    notes_pool = ["damage consistent with report", "minor scratch, photos clear",          # notes only *lean*
                  "story changed twice, no witnesses", "repair estimate far above market"]  # towards fraud
    note = notes_pool[int(rng.integers(2, 4) if rng.random() < (0.65 if fraud else 0.3) else rng.integers(0, 2))]
    rows.append({"claim_id": f"CL{i}", "amount": float(rng.gamma(2, 900) * (1.6 if fraud else 1)),
                 "policy_age_days": int(rng.integers(5, 2000)), "notes": f"{note} - ref {i}",
                 "photo": photo, "fraud": fraud})
claims = pl.DataFrame(rows)
claims.head()'''),
              md("### 4–5 · Detect each column's modality and audit"),
              code('''print(ac.engines.detect_column_modalities(claims, "fraud"))
print(ac.detect_modality(claims))'''),
              md("### 6–9 · Fuse, train, evaluate - with modality importance"),
              code('''pipe = ac.MultimodalPipeline("fraud", automl={"time_budget": 40})
res = pipe.fit(claims.drop("claim_id"))
print(res.summary())'''),
              md("### 10–11 · Save and predict (missing photos are handled)"),
              code('''pipe.save(OUT / "claims_model")
new = claims.drop("claim_id").head(6).with_columns(pl.lit(None, dtype=pl.String).alias("photo"))
ac.EnginePipeline.load(OUT / "claims_model").predict(new).select("prediction", "proba_1")'''),
              md("## Part 2 · Advanced workflow\n\nDeclare modalities explicitly and use neural text embeddings."),
              code('''explicit = ac.MultimodalPipeline("fraud", modalities={"notes": "text", "photo": "image"},
                                 text_components=8, automl={"time_budget": 20})
print(explicit.fit(claims.drop("claim_id")).extras)'''),
              md("## Part 3 · Production workflow"),
              code('''reg = ac.ModelRegistry(OUT / "registry")
mv = reg.register(pipe.model_, "claims-fraud", metrics=res.metrics, stage="staging")
print(f"claims-fraud v{mv.version}; modality importance:", res.extras["modality_importance"])'''),
              md("### 14 · Troubleshooting\n- **A media column wasn't detected**: pass `modalities={...}`.\n"
                 "- **Files not found**: paths are relative to where you run Python; the quality report lists them.\n"
                 "- **Fusion is early fusion** (concatenated features); cross-modal attention models are not bundled.")]
    return cells


def autonomous_nb():
    out = "07_autonomous_outputs"
    cells = header(7, "Autonomous ML workflow", 'pip install "dataspoof-mlpilot[tabular]"',
                   "Describe the goal in plain English; MLPilot drafts a validated goal, plans a gated "
                   "workflow (with the industry pack), runs it, stops for a second person's approval, resumes, "
                   "registers and promotes the model, and leaves an auditable record.")
    cells += [code(SETUP.format(out=out)),
              md("### 3 · Sample data\nRetail transactions with a churn label per row."),
              code('''rng = np.random.default_rng(6)
n = 1500
df = pl.DataFrame({"InvoiceNo": [f"I{i // 2}" for i in range(n)], "CustomerID": [f"K{int(x)}" for x in rng.integers(0, 400, n)],
                   "StockCode": rng.choice(["A1", "B2", "C3", "D4"], n).tolist(), "Quantity": rng.integers(1, 6, n),
                   "UnitPrice": rng.uniform(2, 40, n).round(2), "days_since_last": rng.integers(0, 200, n)})
p_churn = 1 / (1 + np.exp(-(df["days_since_last"].to_numpy() - 110) / 18))      # recency drives churn, with noise
df = df.with_columns((pl.col("Quantity") * pl.col("UnitPrice")).round(2).alias("Revenue"),
                     pl.Series("churned", (rng.random(n) < p_churn).astype(np.int8)))
df.write_parquet(OUT / "retail.parquet")
df.head()'''),
              md("### 4 · The goal, in plain English"),
              code('''from mlpilot import orchestration as orc
goal = orc.goal_from_text(f"Predict churned for our retail customers from {(OUT / 'retail.parquet').as_posix()} "
                          "with AUC above 0.8; deploy to production", use_llm=False, time_budget=30,
                          robustness=False, registry=(OUT / "registry").as_posix())
print(goal.to_yaml())'''),
              md("### 5–9 · The plan, then the run\nThe plan is made of registered tools only; gates (quality, "
                 "industry rules, metrics) stop the run; production needs an approver who isn't the requester."),
              code('''import shutil
shutil.rmtree(OUT / "run", ignore_errors=True)            # start from a clean run directory
print(orc.plan(goal).describe())
run = orc.run(goal, OUT / "run", requested_by="analyst")
print(run.summary())'''),
              md("### 10–12 · Approve (four-eyes) and resume\nThe requester can't approve their own run."),
              code('''try:
    orc.approve(OUT / "run", "promote", by="analyst")
except PermissionError as exc:
    print("refused:", exc)
orc.approve(OUT / "run", "promote", by="priya", note="metrics and domain report reviewed")
print(orc.resume(OUT / "run", requested_by="analyst").summary())'''),
              md("### What the run left behind"),
              code('''print((OUT / "run" / "artifacts" / "domain_report.md").read_text()[:800])
print(sorted(p.name for p in (OUT / "run").iterdir()))'''),
              md("## Part 2 · Advanced workflow\n\nWrite the goal as YAML (versioned with your code), add "
                 "fairness, latency and privacy gates, a compute budget, and a stricter business-rule gate."),
              code('''strict = orc.Goal.from_dict({**goal.to_dict(), "name": "churn-strict", "max_latency_ms": 50, "budget_usd": 0.05,
                              "max_rule_violations": 0.01, "deploy": "staging"})
strict.to_yaml(OUT / "churn_goal.yaml")
print(orc.plan(strict).describe())'''),
              md("## Part 3 · Production workflow\n\nThe same goal runs from CI (`mlpilot run --goal "
                 "churn_goal.yaml`), and in the **Command Center** (`mlpilot hub serve` → AutoPilot), where "
                 "datasets, approvals, the model registry, deployments, monitoring and governance live together."),
              code('''reg = ac.ModelRegistry(goal.registry)
print(reg.models())
print("reproduce with the manifest:", list(__import__("json").loads((OUT / "run" / "manifest.json").read_text()))[:8])'''),
              md("### 14 · Troubleshooting\n- **`waiting_approval`**: approve with someone other than the requester, "
                 "then `resume`.\n- **A gate failed**: the run report says which; gates are never retried away.\n"
                 "- **Industry pack picked the wrong domain**: set `domain=` on the goal.")]
    return cells


NOTEBOOKS = {"01_tabular_end_to_end.ipynb": tabular, "02_text_end_to_end.ipynb": text_nb,
             "03_image_end_to_end.ipynb": image_nb, "04_audio_end_to_end.ipynb": audio_nb,
             "05_video_end_to_end.ipynb": video_nb, "06_multimodal_end_to_end.ipynb": multimodal_nb,
             "07_autonomous_ml_workflow.ipynb": autonomous_nb}


def main(argv) -> int:
    only = [a.split("=", 1)[1] for a in argv if a.startswith("--only=")]
    for name, build in NOTEBOOKS.items():
        if only and not any(name.startswith(o) for o in only):
            continue
        nb = nbf.v4.new_notebook()
        nb.cells = build()
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        path = EX / name
        if "--execute" in argv:
            from nbclient import NotebookClient
            NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(EX)}}).execute()
            errors = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", [])
                      if o.get("output_type") == "error"]
            print(f"{name}: {len(nb.cells)} cells, {len(errors)} errors")
        nbf.write(nb, path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
