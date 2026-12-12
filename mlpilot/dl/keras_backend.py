"""The Keras 3 adapter: the same spec, data handling, result and saved-model contract as the PyTorch
trainer. Keras runs on whichever backend is installed (TensorFlow, JAX or PyTorch, chosen with
``KERAS_BACKEND``). Architectures: mlp, cnn1d, rnn, lstm, gru, transformer, cnn2d."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .architectures import COMPATIBLE, DEFAULT_FOR
from .data import prepare
from .model import DLModel


def _keras():
    import importlib.util
    import os
    if "KERAS_BACKEND" not in os.environ and importlib.util.find_spec("tensorflow") is None and importlib.util.find_spec("torch") is not None:
        os.environ["KERAS_BACKEND"] = "torch"        # Keras 3 defaults to TensorFlow; use PyTorch when that's what is here
    try:
        import keras
    except ImportError as exc:
        raise ImportError("The Keras backend needs: pip install keras (plus TensorFlow, JAX or PyTorch)") from exc
    return keras


def build_keras(arch: str, shape: tuple, out: int, task: str, **p):
    keras = _keras()
    L = keras.layers
    inp = keras.Input(shape=shape)
    if arch == "mlp":
        x = inp
        for h in p.get("hidden", (256, 128)):
            x = L.Dense(h)(x)
            if p.get("batchnorm", True):
                x = L.BatchNormalization()(x)
            x = L.Activation(p.get("activation", "gelu"))(x)
            x = L.Dropout(p.get("dropout", 0.1))(x)
    elif arch == "cnn1d":
        x = inp
        for ch in p.get("channels", (32, 64)):
            x = L.Conv1D(ch, p.get("kernel", 5), padding="same")(x)
            x = L.BatchNormalization()(x)
            x = L.Activation("gelu")(x)
            x = L.Dropout(p.get("dropout", 0.1))(x)
        x = L.GlobalAveragePooling1D()(x)
    elif arch in ("rnn", "lstm", "gru"):
        cell = {"rnn": L.SimpleRNN, "lstm": L.LSTM, "gru": L.GRU}[arch]
        x = inp
        layers = p.get("layers", 1)
        for i in range(layers):
            rnn = cell(p.get("hidden", 64), return_sequences=i < layers - 1)
            x = L.Bidirectional(rnn)(x) if p.get("bidirectional") else rnn(x)
        x = L.Dropout(p.get("dropout", 0.1))(x)
    elif arch == "transformer":
        d = p.get("d_model", 64)
        x = L.Dense(d)(inp)
        for _ in range(p.get("layers", 2)):
            a = L.MultiHeadAttention(p.get("heads", 4), d // p.get("heads", 4), dropout=p.get("dropout", 0.1))(x, x)
            x = L.LayerNormalization()(x + a)
            f = L.Dense(p.get("ff", 128), activation="gelu")(x)
            x = L.LayerNormalization()(x + L.Dense(d)(f))
        x = L.GlobalAveragePooling1D()(x)
    elif arch == "cnn2d":
        x = L.Permute((2, 3, 1))(inp)                        # the encoder hands images over channels-first
        for ch in p.get("channels", (32, 64, 128)):
            x = L.Conv2D(ch, 3, padding="same")(x)
            x = L.BatchNormalization()(x)
            x = L.Activation("relu")(x)
            x = L.MaxPooling2D()(x)
        x = L.GlobalAveragePooling2D()(x)
        x = L.Dropout(p.get("dropout", 0.2))(x)
    else:
        raise ValueError(f"The Keras backend has no {arch!r}; use mlp, cnn1d, rnn, lstm, gru, transformer or cnn2d")
    outl = L.Dense(out, activation="softmax" if task == "classification" else None)(x)
    return keras.Model(inp, outl)


def train_keras(data, spec, *, validation=None, checkpoint_dir=None, callbacks=(), prepared=None):
    keras = _keras()
    from .trainer import StopTraining, TrainResult, _monitor, metrics_for
    cfg = spec.config
    t0 = time.time()
    keras.utils.set_random_seed(cfg.seed)
    prep = prepared or prepare(data, spec.target, task=spec.task, val_fraction=cfg.val_fraction, seed=cfg.seed, validation=validation)
    enc = prep.encoder
    arch = spec.architecture if spec.architecture != "auto" else DEFAULT_FOR[enc.kind]
    if arch not in COMPATIBLE[enc.kind]:
        raise ValueError(f"{arch!r} doesn't take {enc.kind} data")
    model = build_keras(arch, prep.input_shape, prep.n_outputs, enc.task, **spec.params)
    opt = {"adamw": lambda: keras.optimizers.AdamW(cfg.lr, weight_decay=cfg.weight_decay), "adam": lambda: keras.optimizers.Adam(cfg.lr),
           "sgd": lambda: keras.optimizers.SGD(cfg.lr, momentum=0.9, nesterov=True)}[cfg.optimizer]()
    model.compile(optimizer=opt, loss="sparse_categorical_crossentropy" if enc.task == "classification" else ("huber" if cfg.loss == "huber" else "mse"))
    mon, mode = _monitor(spec)
    history: list[dict] = []
    state = {"best": None, "epoch": -1, "weights": None, "stopped": False}
    ck = Path(checkpoint_dir) if checkpoint_dir else None
    if ck:
        ck.mkdir(parents=True, exist_ok=True)

    class Hook(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            te = time.time()
            p = np.asarray(model.predict(prep.x_val, batch_size=2048, verbose=0))
            out = np.log(np.clip(p, 1e-9, 1)) if enc.task == "classification" else p
            row = {"epoch": epoch, "train_loss": float(logs.get("loss", np.nan)), "val_loss": float(logs.get("val_loss", np.nan)),
                   **{f"val_{k}": v for k, v in metrics_for(enc.task, out, prep.y_val, enc).items()},
                   "lr": float(np.asarray(model.optimizer.learning_rate)), "epoch_seconds": round(time.time() - te, 3)}
            history.append(row)
            cur = row.get(mon)
            if cur is not None and (state["best"] is None or (cur < state["best"] if mode == "min" else cur > state["best"])):
                state.update(best=cur, epoch=epoch, weights=model.get_weights())
                if ck:
                    model.save(ck / "best.keras")
            if ck:
                model.save(ck / "last.keras")
            try:
                for cb in callbacks:
                    cb(row)
            except StopTraining:
                state["stopped"] = True
                self.model.stop_training = True
            if cfg.patience and epoch - state["epoch"] >= cfg.patience:
                state["stopped"] = True
                self.model.stop_training = True

    model.fit(prep.x_train, prep.y_train, validation_data=(prep.x_val, prep.y_val), epochs=cfg.epochs, batch_size=cfg.batch_size,
              verbose=0, callbacks=[Hook()], shuffle=True)
    if state["weights"] is not None:
        model.set_weights(state["weights"])
    best_row = next((r for r in history if r["epoch"] == state["epoch"]), history[-1] if history else {})
    metrics = {k[4:]: v for k, v in best_row.items() if k.startswith("val_")}
    dl = DLModel(model, spec, enc, architecture=arch, params=dict(spec.params), history=history, metrics=metrics, backend="keras",
                 manifest_extra={"data_fingerprint": prep.fingerprint, "device": f"keras/{keras.backend.backend()}",
                                 "seconds": round(time.time() - t0, 2), "best_epoch": state["epoch"]})
    manifest = {"spec": spec.to_dict(), "architecture": arch, "data_fingerprint": prep.fingerprint, "backend": f"keras/{keras.backend.backend()}",
                "keras": keras.__version__, "best_epoch": state["epoch"], "monitor": mon}
    return TrainResult(dl, history, metrics, state["epoch"], f"keras/{keras.backend.backend()}", round(time.time() - t0, 2),
                       str(ck) if ck else None, manifest, state["stopped"])


def load_keras(path):
    return _keras().saving.load_model(str(path), safe_mode=True, compile=False)
