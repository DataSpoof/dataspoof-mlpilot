# Modality engines & capability packages: API reference

Generated from the source docstrings. For a task-oriented introduction, read the [Modality engines & capability packages guide](../guide/engines.md).

**On this page:**

- [`mlpilot.engines`](#mlpilotengines)
- [`mlpilot.packages`](#mlpilotpackages): `distribution`, `extras_for`, `requirement`, `install_command`, `capabilities`
- [`mlpilot.engines.base`](#mlpilotenginesbase): `EngineResult`, `ModalityEngine`, `EnginePipeline`
- [`mlpilot.engines.builtin`](#mlpilotenginesbuiltin): `TabularEngine`, `TextEngine`, `ImageEngine`, `AudioEngine`, `VideoEngine`, `TabularPipeline`, `TextPipeline`, `VisionPipeline`, `AudioPipeline`, `VideoPipeline`
- [`mlpilot.engines.multimodal`](#mlpilotenginesmultimodal): `detect_column_modalities`, `MultimodalEngine`, `modality_importance`, `MultimodalPipeline`
- [`mlpilot.engines.registry`](#mlpilotenginesregistry): `register_engine`, `engine_specs`, `engine_class`, `get_engine`, `list_engines`, `engines_report`, `detect_modality`, `auto_pipeline`

---

## `mlpilot.engines`

<sub>Source: [`mlpilot/engines/__init__.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/engines/__init__.py)</sub>

Modality engines: one contract for tabular, text, image, audio, video and multimodal data.

```python
from mlpilot import engines
print(engines.engines_report())                 # what is installed here, how to add the rest
res = engines.VisionPipeline().fit("images/")   # one sub-folder per class
print(res.summary()); res.save("models/vision")
engines.auto_pipeline("clips/", "label").fit("clips/")    # picks the video engine
```

Every engine implements `ModalityEngine` (`ingest` → `validate` → `preprocess` →
`extract_features` → model → `evaluate`) and every pipeline returns the same
`EngineResult`: dataset metadata, configuration, model, metrics, quality report,
reproducibility manifest, execution log and lineage. Other distributions can add engines through
the `mlpilot.engines` entry-point group (see `mlpilot.engines.registry`).

---

## `mlpilot.packages`

<sub>Source: [`mlpilot/packages.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/packages.py)</sub>

Install only what you need: MLPilot's capability packages.

MLPilot is one code base with a lean core (Polars, NumPy, scikit-learn, YAML) and optional
dependency groups. Each capability below maps to those groups and has a slim distribution on
PyPI that installs the core plus exactly those dependencies:

```
pip install dataspoof-mlpilot-vision      # core + image / OpenCV / OCR dependencies only
pip install dataspoof-mlpilot-audio       # core + audio decoding
mlpilot install vision audio              # the same through the CLI (prints the pip command)
```

Nothing heavy is imported until it is used, so `import mlpilot` works with the core alone and a
missing dependency raises an ImportError that names the package to install.

### `distribution()`

```python
def distribution(name: str) -> str
```

The slim distribution name for a capability (`vision` -> `dataspoof-mlpilot-vision`).

### `extras_for()`

```python
def extras_for(names) -> list
```

### `requirement()`

```python
def requirement(names) -> str
```

`dataspoof-mlpilot[...]` for the given capabilities (what the slim distributions depend on).

### `install_command()`

```python
def install_command(names) -> list
```

### `capabilities()`

```python
def capabilities()
```

Which capability packages are fully installed here (a Polars DataFrame).

---

## `mlpilot.engines.base`

<sub>Source: [`mlpilot/engines/base.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/engines/base.py)</sub>

The contract every modality engine follows, and the pipeline that runs any engine end to end.

An engine turns raw data of one kind (a table, texts, images, audio, video, or a mix) into a
feature table; the shared `EnginePipeline` then validates, splits, trains with AutoML,
evaluates on a held-out set and returns a standard `EngineResult`, so every modality
produces the same artefacts (dataset metadata, configuration, model, metrics, quality report,
reproducibility manifest, execution log and lineage).

### class `EngineResult`

```python
class EngineResult:
```

What every engine pipeline returns.

| Field | Type | Default |
|---|---|---|
| `engine` | `str` | required |
| `task` | `str` | required |
| `target` | `str` | required |
| `dataset` | `dict` | required |
| `config` | `dict` | required |
| `model` | `Any` | required |
| `metrics` | `dict` | required |
| `quality` | `dict \| None` | required |
| `manifest` | `dict` | required |
| `logs` | `list` | required |
| `lineage` | `dict` | required |
| `extras` | `dict` | `dict()` |

#### `EngineResult.summary()`

```python
summary() -> str
```

#### `EngineResult.to_dict()`

```python
to_dict() -> dict
```

#### `EngineResult.save()`

```python
save(path) -> Path
```

Model (`model/`), `result.json` (everything else) and `manifest.json`.

### class `ModalityEngine`

```python
class ModalityEngine:
```

Base class for an engine. Subclasses set the class attributes and override the hooks.

`requires` lists importable module names the engine needs; `extra` is the pip extra that
provides them. Discovering an engine never imports them: only running it does.

#### `ModalityEngine.missing()` *(classmethod)*

```python
missing() -> list
```

#### `ModalityEngine.installed()` *(classmethod)*

```python
installed() -> bool
```

#### `ModalityEngine.install_hint()` *(classmethod)*

```python
install_hint() -> str
```

#### `ModalityEngine.require()`

```python
require()
```

#### `ModalityEngine.can_handle()`

```python
can_handle(source) -> float
```

How confident this engine is that it suits `source` (0..1).

#### `ModalityEngine.ingest()`

```python
ingest(source, *, labels=None, target: str='label') -> pl.DataFrame
```

#### `ModalityEngine.validate()`

```python
validate(dataset: pl.DataFrame, *, target: str='label')
```

A quality report with `to_dict()` and `summary()` (or `None`).

#### `ModalityEngine.preprocess()`

```python
preprocess(dataset: pl.DataFrame) -> pl.DataFrame
```

#### `ModalityEngine.extract_features()`

```python
extract_features(dataset: pl.DataFrame, **options) -> pl.DataFrame
```

#### `ModalityEngine.model_preprocess()`

```python
model_preprocess(target: str, features: pl.DataFrame)
```

The AutoML `preprocess` for this engine's features (`"auto"` by default).

#### `ModalityEngine.create_pipeline()`

```python
create_pipeline(config: dict | None=None, **kw) -> 'EnginePipeline'
```

#### `ModalityEngine.evaluate()`

```python
evaluate(model, features: pl.DataFrame) -> dict
```

#### `ModalityEngine.extra_results()`

```python
extra_results(model, test: pl.DataFrame, pipeline: 'EnginePipeline') -> dict
```

### class `EnginePipeline`

```python
class EnginePipeline:
```

Ingest → validate → preprocess → features → split → AutoML → evaluate, for any engine.

`automl` holds keyword arguments for `mlpilot.AutoML` (time budget, models, ...);
`features` holds keyword arguments for the engine's feature extractor.

**Constructor**

```python
EnginePipeline(engine: ModalityEngine, *, target: str='label', task: str='auto', test_size: float=0.25, seed: int=0, automl: dict | None=None, features: dict | None=None, drop_unusable: bool=True)
```

#### `EnginePipeline.config` *(property)*

```python
config: dict
```

#### `EnginePipeline.fit()`

```python
fit(source, labels=None) -> EngineResult
```

Train on `source` (a path, folder, glob, list of files or DataFrame, per engine).
Media engines take labels from `labels` ({path: label} or a DataFrame with `path` and the
target) or, by default, from each file's parent folder name.

#### `EnginePipeline.predict()`

```python
predict(source) -> pl.DataFrame
```

Predictions for new data: `path` (media) or the input rows (tables), plus `prediction`
and, for classifiers, one `proba_<class>` column per class.

#### `EnginePipeline.save()`

```python
save(path) -> Path
```

#### `EnginePipeline.load()` *(classmethod)*

```python
load(path) -> 'EnginePipeline'
```

---

## `mlpilot.engines.builtin`

<sub>Source: [`mlpilot/engines/builtin.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/engines/builtin.py)</sub>

The built-in engines: tabular, text, image, audio and video.

Each one wraps capabilities MLPilot already has (ingestion and quality checks, text embeddings,
the media feature extractors) behind the `ModalityEngine` contract.

### class `TabularEngine`

```python
class TabularEngine(ModalityEngine):
```

#### `TabularEngine.can_handle()`

```python
can_handle(source) -> float
```

#### `TabularEngine.ingest()`

```python
ingest(source, *, labels=None, target: str='label') -> pl.DataFrame
```

#### `TabularEngine.validate()`

```python
validate(dataset, *, target: str='label')
```

#### `TabularEngine.preprocess()`

```python
preprocess(dataset)
```

#### `TabularEngine.extract_features()`

```python
extract_features(dataset, **options) -> pl.DataFrame
```

### class `TextEngine`

```python
class TextEngine(ModalityEngine):
```

**Constructor**

```python
TextEngine(text_column: str | None=None, *, method: str='tfidf_svd', n_components: int=32)
```

#### `TextEngine.config()`

```python
config() -> dict
```

#### `TextEngine.can_handle()`

```python
can_handle(source) -> float
```

#### `TextEngine.ingest()`

```python
ingest(source, *, labels=None, target: str='label') -> pl.DataFrame
```

#### `TextEngine.validate()`

```python
validate(dataset, *, target: str='label')
```

#### `TextEngine.preprocess()`

```python
preprocess(dataset)
```

#### `TextEngine.extract_features()`

```python
extract_features(dataset, **options) -> pl.DataFrame
```

#### `TextEngine.model_preprocess()`

```python
model_preprocess(target, features)
```

### class `ImageEngine`

```python
class ImageEngine(_MediaEngine):
```

### class `AudioEngine`

```python
class AudioEngine(_MediaEngine):
```

### class `VideoEngine`

```python
class VideoEngine(_MediaEngine):
```

### `TabularPipeline()`

```python
def TabularPipeline(target: str, **kw) -> EnginePipeline
```

`TabularPipeline(target="churn").fit("customers.csv")`

### `TextPipeline()`

```python
def TextPipeline(target: str='label', *, text_column: str | None=None, method: str='tfidf_svd', n_components: int=32, **kw) -> EnginePipeline
```

`TextPipeline(target="sentiment", text_column="review").fit(df)` or `.fit("texts/")`
(one sub-folder per label).

### `VisionPipeline()`

```python
def VisionPipeline(target: str='label', **kw) -> EnginePipeline
```

`VisionPipeline().fit("images/")` with one sub-folder per class, or `labels={path: label}`.

### `AudioPipeline()`

```python
def AudioPipeline(target: str='label', **kw) -> EnginePipeline
```

### `VideoPipeline()`

```python
def VideoPipeline(target: str='label', **kw) -> EnginePipeline
```

---

## `mlpilot.engines.multimodal`

<sub>Source: [`mlpilot/engines/multimodal.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/engines/multimodal.py)</sub>

Multimodal engine: one table whose columns hold tabular values, free text and paths to images,
audio or video files, fused into one model.

* **Detection:** each column's modality is inferred (file extensions of its values, text length),
  or given explicitly: `modalities={"review": "text", "photo": "image", "call": "audio"}`.
* **Features:** every media column is turned into numeric features by its engine's extractor
  (prefixed `<column>__`); text columns are embedded inside the model pipeline (TF-IDF + SVD,
  or sentence embeddings); tabular columns go through the usual cleaning and features.
* **Fusion:** early fusion (concatenated features) trained with AutoML.
* **Missing modalities:** a row without a file (or with an unreadable one) keeps its other
  modalities: its features for that column are missing (imputed by the pipeline) and a
  `<column>__missing` indicator is added, so the model can learn from absence too.
* **Evaluation:** held-out metrics plus *modality importance*: how much the metric drops when a
  whole modality is shuffled across rows.

### `detect_column_modalities()`

```python
def detect_column_modalities(df: pl.DataFrame, target: str | None=None) -> dict
```

`{column: modality}` for every column but the target: `image` / `audio` / `video` when
most values are paths with that extension, `text` for long varied strings, else `tabular`.

### class `MultimodalEngine`

```python
class MultimodalEngine(ModalityEngine):
```

**Constructor**

```python
MultimodalEngine(modalities: dict | None=None, *, n_frames: int=6, text_components: int=16, feature_columns: dict | None=None)
```

#### `MultimodalEngine.config()`

```python
config() -> dict
```

#### `MultimodalEngine.can_handle()`

```python
can_handle(source) -> float
```

#### `MultimodalEngine.ingest()`

```python
ingest(source, *, labels=None, target: str='label') -> pl.DataFrame
```

#### `MultimodalEngine.validate()`

```python
validate(dataset, *, target: str='label')
```

#### `MultimodalEngine.extract_features()`

```python
extract_features(dataset, **options) -> pl.DataFrame
```

#### `MultimodalEngine.model_preprocess()`

```python
model_preprocess(target, features)
```

#### `MultimodalEngine.extra_results()`

```python
extra_results(model, test: pl.DataFrame, pipeline: EnginePipeline) -> dict
```

### `modality_importance()`

```python
def modality_importance(model, test: pl.DataFrame, groups: dict, *, target: str, n_repeats: int=3, seed: int=0) -> dict
```

Drop in the held-out metric when every column of one modality is shuffled together
(`{group: drop}`, largest first; `f1_macro` for classifiers, `r2` for regression).

### `MultimodalPipeline()`

```python
def MultimodalPipeline(target: str='label', *, modalities: dict | None=None, n_frames: int=6, text_components: int=16, **kw) -> EnginePipeline
```

`MultimodalPipeline("churned", modalities={"notes": "text", "photo": "image"}).fit(df)`

---

## `mlpilot.engines.registry`

<sub>Source: [`mlpilot/engines/registry.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/engines/registry.py)</sub>

Engine discovery: built-in engines, engines registered at run time, and plugins from other
installed distributions (Python entry points in the `mlpilot.engines` group).

A plugin distribution declares, in its `pyproject.toml`:

```
[project.entry-points."mlpilot.engines"]
lidar = "mlpilot_lidar.plugin:LidarEngine"
```

Discovery only imports the engine *class* (keep that module light); the engine's heavy
dependencies are imported when it runs. `list_engines()` reports which engines are usable here
and how to install the rest.

### `register_engine()`

```python
def register_engine(cls: type, name: str | None=None) -> type
```

Register an engine class at run time (also usable as a class decorator).

### `engine_specs()`

```python
def engine_specs() -> dict
```

`{name: (source, spec_or_class)}`: built-ins first, then plugins, then run-time engines.

### `engine_class()`

```python
def engine_class(name: str) -> type
```

### `get_engine()`

```python
def get_engine(name: str, **kw) -> ModalityEngine
```

An engine instance by name (`tabular`, `text`, `image`/`vision`, `audio`, `video`,
`multimodal` or any installed plugin).

### `list_engines()`

```python
def list_engines() -> pl.DataFrame
```

Every known engine: whether it can run here, what is missing, and how to install it.

### `engines_report()`

```python
def engines_report() -> str
```

### `detect_modality()`

```python
def detect_modality(source) -> str
```

The engine best suited to `source` (a DataFrame, file, folder, glob or list of files).

### `auto_pipeline()`

```python
def auto_pipeline(source, target: str='label', **kw) -> EnginePipeline
```

Pick the engine for `source` and return an unfitted pipeline: `auto_pipeline(src, "y").fit(src)`.
