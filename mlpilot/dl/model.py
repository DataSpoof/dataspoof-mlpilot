"""A trained deep-learning model: predict, save, load (same artifact contract as AutoML models, so
the registry, batch jobs, serving and the Hub take it as is)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .data import Encoder
from .spec import TrainSpec


class DLModel:
    def __init__(self, module, spec: TrainSpec, encoder: Encoder, *, architecture: str, params: dict, history=None,
                 metrics=None, backend: str = "torch", manifest_extra: dict | None = None):
        self.module, self.spec, self.encoder = module, spec, encoder
        self.architecture, self.params = architecture, params
        self.history = list(history or [])
        self.metrics = dict(metrics or {})
        self.backend = backend
        self.manifest_extra = dict(manifest_extra or {})

    # the attributes the scoring / serving code reads
    @property
    def target(self):
        return self.encoder.target

    @property
    def classes_(self):
        return self.encoder.classes

    @property
    def feature_kinds_(self) -> dict:
        return {**{c["name"]: "numeric" for c in self.encoder.numeric}, **{c["name"]: "categorical" for c in self.encoder.categorical}} \
            if self.encoder.kind == "tabular" and self.encoder.target else {}

    def _raw(self, data, batch_size: int = 1024) -> np.ndarray:
        x = self.encoder.transform(data)
        if self.backend == "keras":
            return np.asarray(self.module.predict(x, batch_size=batch_size, verbose=0))
        import torch
        self.module.eval()
        dev = next(self.module.parameters()).device
        outs = []
        with torch.no_grad():
            for i in range(0, len(x), batch_size):
                outs.append(self.module(torch.from_numpy(x[i:i + batch_size]).to(dev)).float().cpu().numpy())
        return np.concatenate(outs) if outs else np.zeros((0, len(self.classes_ or [0])), dtype=np.float32)

    def predict_proba(self, data) -> np.ndarray:
        if self.encoder.task != "classification":
            raise ValueError("predict_proba is for classifiers")
        z = self._raw(data)
        if self.backend == "keras":
            return z
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, data) -> np.ndarray:
        if self.encoder.task == "classification":
            return self.encoder.decode_y(self.predict_proba(data).argmax(axis=1))
        return self.encoder.decode_y(self._raw(data).reshape(-1))

    def predict_with_proba(self, data):
        import polars as pl
        if self.encoder.task == "classification":
            p = self.predict_proba(data)
            pred = self.encoder.decode_y(p.argmax(axis=1))
            return pl.Series("prediction", pred.tolist()), pl.DataFrame({f"proba_{c}": p[:, i] for i, c in enumerate(self.classes_)})
        return pl.Series("prediction", self.predict(data)), None

    # ── persistence ─────────────────────────────────────────────────────────
    def save(self, path) -> Path:
        from ..automl._persist import FORMAT, FORMAT_VERSION, MANIFEST_FILE, file_sha256, versions
        from ..quality.checks import jsonable
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        if self.backend == "keras":
            fname = "model.keras"
            self.module.save(path / fname)
        else:
            import torch
            from .architectures import _REGISTRY, architectures
            architectures()
            if self.architecture not in _REGISTRY:
                raise ValueError("Only registered architectures can be saved: register_architecture(name, builder) "
                                 "and pass architecture=name, so the model can be rebuilt without pickled code")
            fname = "model.pt"
            torch.save({k: v.detach().cpu() for k, v in self.module.state_dict().items()}, path / fname)
        manifest = {"format": FORMAT, "format_version": FORMAT_VERSION, "kind": "deep_learning", "backend": self.backend,
                    "architecture": self.architecture, "params": self.params, "spec": self.spec.to_dict(),
                    "encoder": self.encoder.to_dict(), "target": self.encoder.target, "task": self.encoder.task,
                    "classes": self.encoder.classes, "metrics": self.metrics, "history": self.history,
                    "versions": {**versions(), **_dl_versions()}, "model_file": fname, "model_sha256": file_sha256(path / fname),
                    **self.manifest_extra}
        (path / MANIFEST_FILE).write_text(json.dumps(jsonable(manifest), indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path, *, device: str = "cpu") -> DLModel:
        from ..automl._persist import FORMAT, MANIFEST_FILE, file_sha256
        path = Path(path)
        m = json.loads((path / MANIFEST_FILE).read_text(encoding="utf-8"))
        if m.get("format") != FORMAT or m.get("kind") != "deep_learning":
            raise ValueError(f"{path} is not a saved deep-learning model")
        f = path / m["model_file"]
        if file_sha256(f) != m["model_sha256"]:
            raise ValueError(f"{f} doesn't match the checksum in its manifest; refusing to load it")
        spec, enc = TrainSpec.from_dict(m["spec"]), Encoder.from_dict(m["encoder"])
        if m.get("backend") == "keras":
            from .keras_backend import load_keras
            module = load_keras(f)
        else:
            import torch
            from .architectures import build
            module = build(m["architecture"], tuple(enc.input_shape), len(enc.classes or []) if enc.task == "classification" else 1, **m["params"])
            module.load_state_dict(torch.load(f, map_location=device, weights_only=True))   # tensors only: no code runs
            module.to(device).eval()
        extra = {k: m[k] for k in ("data_fingerprint", "device", "seconds", "best_epoch") if k in m}
        return cls(module, spec, enc, architecture=m["architecture"], params=m["params"], history=m.get("history"),
                   metrics=m.get("metrics"), backend=m.get("backend", "torch"), manifest_extra=extra)

    def __repr__(self) -> str:
        best = ", ".join(f"{k}={v:.4g}" for k, v in list(self.metrics.items())[:3] if isinstance(v, (int, float)))
        return f"DLModel({self.architecture}, {self.encoder.task}, {self.backend}; {best})"


def _dl_versions() -> dict:
    out = {}
    for mod in ("torch", "keras"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            pass
    return out
