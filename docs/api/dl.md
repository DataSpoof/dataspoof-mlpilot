# Deep learning: API reference

Generated from the source docstrings. For a task-oriented introduction, read the [Deep learning guide](../guide/deep-learning.md).

**On this page:**

- [`mlpilot.dl`](#mlpilotdl)
- [`mlpilot.dl.architectures`](#mlpilotdlarchitectures): `register_architecture`, `architectures`, `build`
- [`mlpilot.dl.data`](#mlpilotdldata): `Encoder`, `Prepared`, `prepare`
- [`mlpilot.dl.devices`](#mlpilotdldevices): `list_devices`, `select_device`, `MemoryMonitor`
- [`mlpilot.dl.hpo`](#mlpilotdlhpo): `TuneResult`, `tune`
- [`mlpilot.dl.keras_backend`](#mlpilotdlkeras_backend): `build_keras`, `train_keras`, `load_keras`
- [`mlpilot.dl.model`](#mlpilotdlmodel): `DLModel`
- [`mlpilot.dl.spec`](#mlpilotdlspec): `TrainConfig`, `Resources`, `TrainSpec`
- [`mlpilot.dl.trainer`](#mlpilotdltrainer): `StopTraining`, `TrainResult`, `metrics_for`, `train`

---

## `mlpilot.dl`

<sub>Source: [`mlpilot/dl/__init__.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/dl/__init__.py)</sub>

Deep learning under one training contract.

`train(data, spec)` takes a table (with a target) or arrays shaped as features `(N, F)`,
sequences `(N, T, F)` or images `(N, C, H, W)`, a `TrainSpec` (architecture,
hyperparameters, training config and resources), and returns a `TrainResult`: the model,
per-epoch history (metrics, learning rate, memory, throughput), the best validation metrics,
checkpoints and a reproducibility manifest. PyTorch is the first-class backend; Keras 3 runs the
same spec (`backend="keras"`). The saved model follows MLPilot's artifact contract, so it goes into
the registry, batch jobs, serving and the Hub like an AutoML model.

```python
import mlpilot.dl as dl
res = dl.train(df, target="churn", architecture="ft_transformer", epochs=30, checkpoint_dir="ckpt")
res.model.save("churn-dl")
dl.list_devices()          # GPUs with free memory, MPS, CPU
dl.tune(df, target="churn", space={"lr": ("float", 1e-4, 1e-2, "log")}, n_trials=20)
```

Multi-GPU / multi-node: launch the same script with `torchrun --nproc_per_node=N`.

---

## `mlpilot.dl.architectures`

<sub>Source: [`mlpilot/dl/architectures.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/dl/architectures.py)</sub>

PyTorch architectures by name, so a training spec can say `"lstm"` instead of shipping code.

=================  ==============  ==========================================================
name               input           notes
=================  ==============  ==========================================================
`mlp`            (F,)            dense layers, batch norm, dropout
`ft_transformer` (F,)            each feature becomes a token (Gorishniy et al., 2021)
`cnn1d`          (T, F)          temporal convolutions + global pooling
`rnn` / `lstm` (T, F)          recurrent, optionally bidirectional
`gru`            (T, F)
`transformer`    (T, F)          encoder with learned positions, mean pooling
`cnn2d`          (C, H, W)       conv blocks + global pooling
=================  ==============  ==========================================================

Register your own with `register_architecture`, or pass an `nn.Module` (or a factory
`f(input_shape, n_outputs) -> nn.Module`) as the spec's `model`.

### `register_architecture()`

```python
def register_architecture(name: str, builder: Callable) -> None
```

`builder(input_shape: tuple, n_outputs: int, **params) -> torch.nn.Module`.

### `architectures()`

```python
def architectures() -> list[str]
```

### `build()`

```python
def build(name: str, input_shape: tuple, n_outputs: int, **params)
```

---

## `mlpilot.dl.data`

<sub>Source: [`mlpilot/dl/data.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/dl/data.py)</sub>

Turn tables and arrays into training tensors, and keep the encoding to reuse at prediction time.

* A table (Polars / pandas) with a `target` column is **tabular**: numeric columns are imputed
  with the training mean and standardised; text / categorical / boolean columns are one-hot
  encoded (the 30 most frequent values, plus "other").
* Arrays (`(X, y)` or `{"x": X, "y": y}`) are typed by shape: `(N, F)` tabular,
  `(N, T, F)` **sequence** (time series, token embeddings, sensor windows) and `(N, C, H, W)`
  or `(N, H, W, C)` **image**.

### class `Encoder`

```python
class Encoder:
```

What was learned from the training data, saved with the model.

| Field | Type | Default |
|---|---|---|
| `kind` | `str` | required |
| `task` | `str` | required |
| `target` | `str \| None` | `None` |
| `numeric` | `list` | `list()` |
| `categorical` | `list` | `list()` |
| `classes` | `list \| None` | `None` |
| `y_mean` | `float` | `0.0` |
| `y_std` | `float` | `1.0` |
| `input_shape` | `list` | `list()` |
| `channels_last` | `bool` | `False` |
| `x_mean` | `float` | `0.0` |
| `x_std` | `float` | `1.0` |

#### `Encoder.columns` *(property)*

```python
columns: list[str]
```

#### `Encoder.to_dict()`

```python
to_dict() -> dict
```

#### `Encoder.from_dict()` *(classmethod)*

```python
from_dict(d: dict) -> Encoder
```

#### `Encoder.transform()`

```python
transform(data) -> np.ndarray
```

#### `Encoder.encode_y()`

```python
encode_y(y) -> np.ndarray
```

#### `Encoder.decode_y()`

```python
decode_y(out: np.ndarray)
```

### class `Prepared`

```python
class Prepared:
```

| Field | Type | Default |
|---|---|---|
| `x_train` | `np.ndarray` | required |
| `y_train` | `np.ndarray` | required |
| `x_val` | `np.ndarray` | required |
| `y_val` | `np.ndarray` | required |
| `encoder` | `Encoder` | required |
| `fingerprint` | `str` | required |
| `n_outputs` | `int` | required |

#### `Prepared.input_shape` *(property)*

```python
input_shape: tuple
```

### `prepare()`

```python
def prepare(data, target: str | None=None, *, task: str='auto', val_fraction: float=0.2, seed: int=0, validation=None) -> Prepared
```

Split `data` into train / validation tensors and learn the encoding from the training part.

---

## `mlpilot.dl.devices`

<sub>Source: [`mlpilot/dl/devices.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/dl/devices.py)</sub>

Accelerators: list them, pick one, and watch memory while training.

### `list_devices()`

```python
def list_devices() -> list[dict]
```

Every device training can use: CUDA GPUs (with free / total memory), Apple MPS, and the CPU.

### `select_device()`

```python
def select_device(preference: str='auto', *, min_free_gb: float | None=None) -> str
```

`auto`: the CUDA GPU with the most free memory (at least `min_free_gb`), else MPS, else CPU.
Under `torchrun` each process takes the GPU of its `LOCAL_RANK`.

### class `MemoryMonitor`

```python
class MemoryMonitor:
```

Peak accelerator memory and process RSS between `reset()` calls (one epoch).

**Constructor**

```python
MemoryMonitor(device: str)
```

#### `MemoryMonitor.reset()`

```python
reset()
```

#### `MemoryMonitor.rss()`

```python
rss() -> int
```

#### `MemoryMonitor.sample()`

```python
sample()
```

#### `MemoryMonitor.read()`

```python
read() -> dict
```

---

## `mlpilot.dl.hpo`

<sub>Source: [`mlpilot/dl/hpo.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/dl/hpo.py)</sub>

Hyperparameter search for deep-learning models with Optuna (TPE sampling, median pruning on the
validation metric after every epoch).

```python
best = mlpilot.dl.tune(df, target="churn", n_trials=20, space={
    "lr": ("float", 1e-4, 1e-2, "log"), "batch_size": [32, 64, 128],
    "architecture": ["mlp", "ft_transformer"], "params.dropout": ("float", 0.0, 0.4)})
best.result.model          # refit with the best settings on the full epoch budget
```

### class `TuneResult`

```python
class TuneResult:
```

| Field | Type | Default |
|---|---|---|
| `best_params` | `dict` | required |
| `best_value` | `float` | required |
| `monitor` | `str` | required |
| `trials` | `object` | required |
| `result` | `TrainResult \| None` | required |
| `seconds` | `float` | required |

### `tune()`

```python
def tune(data, spec: TrainSpec | dict | None=None, *, space: dict, n_trials: int=20, timeout: float | None=None, target: str | None=None, trial_epochs: int | None=None, refit: bool=True, seed: int=0, callbacks=(), **overrides) -> TuneResult
```

Search `space` (`{"lr": ("float", 1e-4, 1e-2, "log"), "params.hidden": [[128], [256, 128]], ...}`).

---

## `mlpilot.dl.keras_backend`

<sub>Source: [`mlpilot/dl/keras_backend.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/dl/keras_backend.py)</sub>

The Keras 3 adapter: the same spec, data handling, result and saved-model contract as the PyTorch
trainer. Keras runs on whichever backend is installed (TensorFlow, JAX or PyTorch, chosen with
`KERAS_BACKEND`). Architectures: mlp, cnn1d, rnn, lstm, gru, transformer, cnn2d.

### `build_keras()`

```python
def build_keras(arch: str, shape: tuple, out: int, task: str, **p)
```

### `train_keras()`

```python
def train_keras(data, spec, *, validation=None, checkpoint_dir=None, callbacks=(), prepared=None)
```

### `load_keras()`

```python
def load_keras(path)
```

---

## `mlpilot.dl.model`

<sub>Source: [`mlpilot/dl/model.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/dl/model.py)</sub>

A trained deep-learning model: predict, save, load (same artifact contract as AutoML models, so
the registry, batch jobs, serving and the Hub take it as is).

### class `DLModel`

```python
class DLModel:
```

**Constructor**

```python
DLModel(module, spec: TrainSpec, encoder: Encoder, *, architecture: str, params: dict, history=None, metrics=None, backend: str='torch', manifest_extra: dict | None=None)
```

#### `DLModel.target` *(property)*

```python
target
```

#### `DLModel.classes_` *(property)*

```python
classes_
```

#### `DLModel.feature_kinds_` *(property)*

```python
feature_kinds_: dict
```

#### `DLModel.predict_proba()`

```python
predict_proba(data) -> np.ndarray
```

#### `DLModel.predict()`

```python
predict(data) -> np.ndarray
```

#### `DLModel.predict_with_proba()`

```python
predict_with_proba(data)
```

#### `DLModel.save()`

```python
save(path) -> Path
```

#### `DLModel.load()` *(classmethod)*

```python
load(path, *, device: str='cpu') -> DLModel
```

---

## `mlpilot.dl.spec`

<sub>Source: [`mlpilot/dl/spec.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/dl/spec.py)</sub>

The training contract: what to train, on what, how, and with which resources. A spec is plain
data (`to_dict` / `from_dict`), so the Hub can store it, a worker can run it, and a run can be
reproduced from it.

### class `TrainConfig`

```python
class TrainConfig:
```

| Field | Type | Default |
|---|---|---|
| `epochs` | `int` | `20` |
| `batch_size` | `int` | `64` |
| `lr` | `float` | `0.001` |
| `weight_decay` | `float` | `0.0001` |
| `optimizer` | `str` | `'adamw'` |
| `scheduler` | `str` | `'cosine'` |
| `patience` | `int` | `5` |
| `monitor` | `str` | `'auto'` |
| `grad_clip` | `float \| None` | `1.0` |
| `amp` | `bool` | `True` |
| `label_smoothing` | `float` | `0.0` |
| `loss` | `str` | `'auto'` |
| `seed` | `int` | `0` |
| `val_fraction` | `float` | `0.2` |
| `num_workers` | `int` | `0` |
| `auto_batch` | `bool` | `True` |

### class `Resources`

```python
class Resources:
```

| Field | Type | Default |
|---|---|---|
| `device` | `str` | `'auto'` |
| `min_free_gb` | `float \| None` | `None` |
| `gpus` | `int` | `1` |
| `nodes` | `int` | `1` |

### class `TrainSpec`

```python
class TrainSpec:
```

| Field | Type | Default |
|---|---|---|
| `name` | `str` | `'model'` |
| `architecture` | `str` | `'auto'` |
| `params` | `dict` | `dict()` |
| `task` | `str` | `'auto'` |
| `target` | `str \| None` | `None` |
| `backend` | `str` | `'torch'` |
| `config` | `TrainConfig` | `TrainConfig()` |
| `resources` | `Resources` | `Resources()` |

#### `TrainSpec.to_dict()`

```python
to_dict() -> dict
```

#### `TrainSpec.from_dict()` *(classmethod)*

```python
from_dict(d: dict | None) -> TrainSpec
```

#### `TrainSpec.build()` *(classmethod)*

```python
build(spec=None, **overrides) -> TrainSpec
```

A spec from a spec / dict / None, with keyword overrides for any field (top level,
`config` or `resources`): `TrainSpec.build(epochs=5, architecture="gru", device="cpu")`.

---

## `mlpilot.dl.trainer`

<sub>Source: [`mlpilot/dl/trainer.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/dl/trainer.py)</sub>

Train any model on any of the supported data shapes under one contract.

```python
res = mlpilot.dl.train(df, target="churn", architecture="ft_transformer", epochs=30,
                       checkpoint_dir="ckpt", resume=True, callbacks=[print])
res.metrics          # best validation metrics
res.model.save("churn-dl")
```

* mixed precision and gradient clipping on CUDA; AdamW / Adam / SGD; cosine, plateau or one-cycle;
* early stopping on any validation metric, with the best weights restored at the end;
* a checkpoint every epoch (`last.pt`, `best.pt`: model, optimiser, scheduler, scaler, RNG and
  history), written atomically; `resume=True` continues exactly where a run stopped;
* `torchrun --nproc_per_node=N` gives DistributedDataParallel (NCCL on GPUs, Gloo on CPUs);
* per-epoch memory (peak GPU memory, process RSS), throughput and learning rate in the history;
* a manifest with everything needed to reproduce the run (spec, data fingerprint, versions, seed).

### class `StopTraining`

```python
class StopTraining(Exception):
```

Raise from a callback to stop training (e.g. an HPO pruner).

### class `TrainResult`

```python
class TrainResult:
```

| Field | Type | Default |
|---|---|---|
| `model` | `DLModel` | required |
| `history` | `list` | required |
| `metrics` | `dict` | required |
| `best_epoch` | `int` | required |
| `device` | `str` | required |
| `seconds` | `float` | required |
| `checkpoint_dir` | `str \| None` | required |
| `manifest` | `dict` | `dict()` |
| `stopped_early` | `bool` | `False` |
| `events` | `list` | `list()` |

### `metrics_for()`

```python
def metrics_for(task: str, out: np.ndarray, y: np.ndarray, encoder) -> dict
```

Validation metrics in the target's own units.

### `train()`

```python
def train(data, spec: TrainSpec | dict | None=None, *, target: str | None=None, validation=None, model=None, checkpoint_dir=None, resume: bool=False, callbacks=(), prepared: Prepared | None=None, verbose: bool=False, **overrides) -> TrainResult
```

Train a deep-learning model (see the module docstring). `data` is a table with `target`,
or arrays `(X, y)`. `model` may be an `nn.Module` or `f(input_shape, n_outputs)` instead
of a named architecture (such models train and predict, but only registered ones save).
