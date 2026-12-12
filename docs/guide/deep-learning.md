# Deep learning

`mlpilot.dl` trains neural networks under one **training contract**: you give it data and a
`TrainSpec` (architecture, hyperparameters, training settings, resources); it returns the model, the
per-epoch history, the best validation metrics, checkpoints and a reproducibility manifest. PyTorch is
the first-class backend; Keras 3 runs the same spec. The saved model follows MLPilot's artifact
contract, so the registry, batch jobs, serving and the Hub take it like an AutoML model.

```bash
pip install "dataspoof-mlpilot[dl]"          # PyTorch, Optuna, psutil
pip install "dataspoof-mlpilot[dl-keras]"    # + Keras 3 (on TensorFlow, JAX or PyTorch)
```

## Train

```python
import mlpilot.dl as dl

res = dl.train(df, target="churn", architecture="ft_transformer", epochs=30, lr=1e-3,
               checkpoint_dir="ckpt", callbacks=[print])
res.metrics            # {'accuracy': 0.96, 'auc': 0.95, 'f1': 0.94, 'loss': 0.17, ...}
res.history[0]         # train/val loss and metrics, lr, epoch seconds, samples/s, peak GPU memory, RSS
res.model.save("churn-dl")

model = mlpilot.automl.load_model("churn-dl")       # the same loader as every MLPilot model
model.predict(new_rows); model.predict_proba(new_rows)
```

Data comes as a table with a `target` column, or as arrays `(X, y)` whose shape says what they are:

| Data | Shape | Architectures (`architecture=`) | Default |
|---|---|---|---|
| Tabular | a table, or `(N, F)` | `mlp`, `ft_transformer` | `mlp` |
| Sequences (time series, sensor windows, token embeddings) | `(N, T, F)` | `lstm`, `gru`, `rnn`, `cnn1d`, `transformer` | `lstm` |
| Images | `(N, C, H, W)` or `(N, H, W, C)` | `cnn2d` | `cnn2d` |

Tables are encoded for you: numeric columns are imputed with the training mean and standardised;
text, categorical and boolean columns are one-hot encoded (30 most frequent values plus "other"). The
task (classification or regression) is detected from the target, regression targets are standardised
for training, and predictions come back in the target's own units. The encoding is saved with the
model.

Architecture hyperparameters go in `params` (for example `params={"hidden": 128, "layers": 2,
"bidirectional": True}` for an LSTM). Your own model works too: pass an `nn.Module` or a factory
`f(input_shape, n_outputs)` as `model=`, or register it by name so it can be saved and rebuilt:

```python
dl.register_architecture("my_net", lambda shape, out, **p: MyNet(shape, out, **p))
dl.train(data, architecture="my_net", params={...})
```

## The spec

Every option is a field of `TrainSpec` (`dl.TrainSpec.build(**options)`), and any of them can be passed
to `train` as a keyword. A spec is plain data (`to_dict` / `from_dict`): the Hub stores it with the
job, a worker runs it, and a run can be repeated from it.

| Group | Fields |
|---|---|
| model | `architecture`, `params`, `task`, `target`, `backend` (`torch` or `keras`) |
| `config` | `epochs`, `batch_size`, `lr`, `weight_decay`, `optimizer` (adamw, adam, sgd), `scheduler` (cosine, plateau, onecycle, none), `patience` (early stopping, 0 = off), `monitor` (val_loss, val_auc …), `grad_clip`, `amp`, `label_smoothing`, `loss`, `seed`, `val_fraction` |
| `resources` | `device` (auto, cpu, cuda, cuda:N, mps, gpu), `min_free_gb`, `gpus`, `nodes` |

## Checkpoints, resume and early stopping

With `checkpoint_dir`, every epoch writes `last.pt` (model, optimiser, scheduler, scaler, RNG states
and history) and `best.pt` when the monitored metric improves, each written atomically.
`resume=True` continues exactly where a run stopped: the test suite checks that a run stopped after
three epochs and resumed ends with the same validation loss as an uninterrupted one. At the end the
best weights are restored.

A callback can stop training by raising `dl.StopTraining` (pruners and the Hub's cancel use this).

## GPUs and memory

```python
dl.list_devices()      # CUDA GPUs with free / total memory, Apple MPS, the CPU
dl.select_device("auto", min_free_gb=8)    # the GPU with the most free memory
```

`device="auto"` picks the freest GPU, else MPS, else the CPU. Mixed precision (bf16 where supported,
else fp16 with loss scaling) is on by default on CUDA. Each epoch's history row has the peak GPU memory,
free GPU memory and process RSS.

## Several GPUs or machines

Launch the same script with `torchrun`; `train` sees `WORLD_SIZE` and uses DistributedDataParallel
(NCCL on GPUs, Gloo on CPUs), one process per GPU (each takes the GPU of its `LOCAL_RANK`), a
distributed sampler, and checkpoints written by rank 0 only:

```bash
torchrun --nproc_per_node=4 train.py
torchrun --nnodes=2 --nproc_per_node=8 --rdzv_endpoint=head:29500 train.py
```

## Hyperparameter search

```python
best = dl.tune(df, target="churn", n_trials=30, timeout=3600, space={
    "lr": ("float", 1e-4, 1e-2, "log"),
    "batch_size": [32, 64, 128],
    "architecture": ["mlp", "ft_transformer"],
    "params.dropout": ("float", 0.0, 0.4),
})
best.best_params, best.trials      # a Polars frame, one row per trial
best.result.model                  # refit with the best settings
```

Optuna samples with TPE and prunes trials whose validation metric falls behind the median after each
epoch.

## Keras

`backend="keras"` runs the same spec, data handling and result type on Keras 3 (`mlp`, `cnn1d`,
`rnn`, `lstm`, `gru`, `transformer`, `cnn2d`). Keras uses TensorFlow, JAX or PyTorch, whichever
`KERAS_BACKEND` names; MLPilot picks PyTorch when TensorFlow isn't installed. Saved Keras models load
with `safe_mode=True`.

## Safety of saved models

Weights are saved as tensors only and loaded with `torch.load(weights_only=True)`, so loading a model
runs no pickled code; the manifest's checksum is verified first (a tampered file is refused). Only
registered architectures can be saved, because the model is rebuilt from its name and parameters.
Checkpoints for `resume` hold only tensors and plain values (optimiser, scheduler and RNG state included)
and load with `weights_only=True` too, so a resumed run never executes code from a checkpoint file.

## In the Hub

**Compute → Jobs → Submit Job → Deep learning training** (or `POST /api/workspaces/{ws}/training-jobs`)
trains on a workspace dataset. On the Hub's own compute it starts at once. On another cluster it
waits for that cluster's worker (see [Compute workers](workers.md)). Either way it:

* streams epoch curves into an experiment run;
* stores the best checkpoint, the training manifest and the history as run artifacts;
* with `register_as`, registers the model as a new version.

**Restart** re-runs it with the same spec and data.
