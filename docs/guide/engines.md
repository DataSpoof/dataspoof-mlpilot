# Modality engines & modular installation

MLPilot works with tables, text, images, audio, video and mixtures of them through **engines**
that share one contract, and you install only the parts you need.

## Install only what you need

The core (`pip install dataspoof-mlpilot`) is Polars, NumPy, scikit-learn and YAML. Each capability
has a slim distribution that adds exactly its dependencies:

| You work with | Install | Adds |
|---|---|---|
| Tables | `pip install dataspoof-mlpilot-tabular` | AutoML model families, SHAP, Excel / SQL connectors, EDA dashboard |
| Text | `pip install dataspoof-mlpilot-text` | language detection, spelling, profanity, PII masking |
| Images | `pip install dataspoof-mlpilot-vision` | Pillow, OpenCV, OCR |
| Audio | `pip install dataspoof-mlpilot-audio` | FLAC / OGG / MP3 decoding (WAV is built in) |
| Video | `pip install dataspoof-mlpilot-video` | OpenCV video decoding |
| Several at once | `pip install dataspoof-mlpilot-multimodal` | image + audio + video + text |
| Serving | `pip install dataspoof-mlpilot-serving` | WSGI servers, ONNX, skops, signing |
| The Command Center | `pip install dataspoof-mlpilot-hub` | FastAPI, SQLAlchemy, OIDC |
| Everything | `pip install "dataspoof-mlpilot[all]"` | |

Every slim package pins the same MLPilot version, so they combine freely
(`pip install dataspoof-mlpilot-vision dataspoof-mlpilot-audio`). The same thing from the CLI:

```bash
mlpilot engines                 # what is installed here, and how to add the rest
mlpilot install vision audio    # prints: pip install "dataspoof-mlpilot[image,vision,ocr,audio]"
mlpilot install vision --yes    # and runs it
```

Nothing heavy is imported until you use it: `import mlpilot` works with the core alone, and a
missing dependency raises an `ImportError` that names the package to install.

## One contract for every modality

```python
import mlpilot as ac

res = ac.VisionPipeline().fit("photos/")          # one sub-folder per class
res = ac.AudioPipeline().fit("recordings/")
res = ac.VideoPipeline().fit("clips/")
res = ac.TextPipeline("topic", text_column="ticket").fit(tickets_df)
res = ac.TabularPipeline("churned").fit("customers.csv")
res = ac.MultimodalPipeline("fraud").fit(claims_df)  # table + text + image / audio / video paths
res = ac.auto_pipeline("clips/", "label").fit("clips/")   # picks the engine for you

print(res.summary())
res.metrics, res.quality, res.manifest, res.logs, res.lineage
```

Each engine implements `ingest → validate → preprocess → extract_features → (AutoML) → evaluate`;
every pipeline returns the same `EngineResult`: dataset metadata, configuration, model, held-out
metrics, the engine's data-quality report, a reproducibility manifest (library versions, seed,
data fingerprint), an execution log and lineage. `pipe.save(dir)` / `EnginePipeline.load(dir)`
round-trip the whole thing; `pipe.predict(new_data)` returns predictions and class probabilities.

| Engine | Input | Quality audit | Features |
|---|---|---|---|
| tabular | file, database URL, DataFrame | `check_quality` | cleaning + feature pipelines inside AutoML |
| text | text column, or a folder of `.txt` per label | empty / short / duplicate texts, imbalance | TF-IDF + SVD or sentence embeddings, inside the model |
| image | folder, glob, list of files | corrupt, duplicates, tiny, dark, blurry, mixed modes | colour, edges (HOG-like), texture, sharpness |
| audio | folder of WAV / FLAC / OGG / MP3 | silent, clipped, short, DC offset, mixed rates | MFCC, spectral statistics |
| video | folder of MP4 / MOV / AVI / MKV … | unreadable, empty, short, low resolution, frozen, dark, duplicates, mixed frame rates | frame appearance over time, optical-flow motion, scene-cut rate |
| multimodal | one table whose columns hold values, text and media paths | per-modality coverage, missing files | each column's engine, fused (early fusion) |

Content engines (text, image, audio, video, multimodal) don't let AutoML's leakage guard drop their
features: a feature computed from an image's pixels can't leak the label, and a strongly predictive
one is the signal. The leakage report is still on `res.model.leakage_`.

## Video

```python
from mlpilot.media import video

scan = video.scan_videos("clips/", label_from_folder=True)   # fps, frames, duration, codec, hashes …
print(video.video_quality_report(scan).summary())
frames = video.read_frames("clips/a.mp4", n=8)               # or every_seconds=0.5, or method="scene"
video.detect_scenes("clips/a.mp4")                           # [{"time_s": 12.4, "frame": 310, "score": 0.71}, …]
video.motion_features(frames)                                # optical-flow motion statistics
video.extract_frames("clips/a.mp4", "frames/", every_seconds=1)   # then use the image tools on frames
```

## Multimodal

`MultimodalPipeline` detects each column's modality (paths with media extensions, long varied text,
everything else tabular) or takes `modalities={"notes": "text", "photo": "image"}`. A row without a
file, or with an unreadable one, keeps its other modalities: the missing features are imputed and a
`<column>__missing` indicator is added. `res.extras["modality_importance"]` reports how much the
held-out metric drops when each modality is shuffled across rows.

## Plugins

Other packages add engines through the `mlpilot.engines` entry-point group:

```toml
[project.entry-points."mlpilot.engines"]
lidar = "mlpilot_lidar.plugin:LidarEngine"     # a ModalityEngine subclass
```

Discovery imports only the engine class (keep that module light); its dependencies load when it
runs. `ac.engines.register_engine(MyEngine)` registers one at run time.

## Scope

The engines use engineered features and AutoML, so they train on a CPU in minutes. Deep-learning
training (CNNs / transformers on raw pixels or waveforms), speech recognition, object tracking and
LLM fine-tuning are not bundled: use your deep-learning stack for those and bring the outputs
(embeddings, transcripts, detections) back as features or text.
