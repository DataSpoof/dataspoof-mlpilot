"""Deep audio classifiers (PyTorch): a log-mel CNN trainable on a CPU, and fine-tuning of
pretrained wav2vec 2.0 / HuBERT / WavLM / AST models (transformers).

``AudioClassifier(backbone="cnn").fit(clips, labels)`` covers:

* multiclass and multilabel; class weights; early stopping on a validation split;
* augmentation: waveform (``AudioAugmenter``: noise, reverb, pitch, gain, shift), SpecAugment, MixUp;
* transfer learning / fine-tuning of pretrained models (``backbone="wav2vec2"`` / ``"hubert"`` /
  ``"wavlm"`` / ``"ast"`` / ``"hf:<repo>"``), frozen feature encoders (``freeze="feature_encoder"``) or a
  frozen backbone (``freeze="backbone"``: linear probe);
* mixed precision, CPU / CUDA / MPS, DistributedDataParallel under ``torchrun``, checkpoints + resume;
* ONNX export of the CNN (``OnnxAudioClassifier`` serves it without PyTorch) and dynamic int8 quantization;
* ``pretrain_contrastive``: self-supervised SimCLR pre-training of the CNN on unlabelled audio
  (two augmented views per clip, NT-Xent loss), then ``AudioClassifier(init=...)`` fine-tunes it.

The log-mel front end is NumPy, identical in training, PyTorch inference and ONNX serving.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from ._io import Clip, audio_list, load, melspectrogram


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError('Deep audio models need PyTorch: pip install "dataspoof-mlpilot[audio-models]"') from exc
    return torch


def _device(device="auto") -> str:
    from .encoders import _device as d
    return d(device)


def logmel(x: np.ndarray, sr: int, n_mels: int = 64) -> np.ndarray:
    """The front end shared by training and serving: ``(n_mels, frames)`` log-mel, per-clip standardized."""
    m = melspectrogram(x, sr, n_fft=512, hop=int(0.01 * sr), n_mels=n_mels)
    return ((m - m.mean()) / (m.std() + 1e-6)).astype(np.float32)


def _fix_length(x: np.ndarray, n: int, rng=None) -> np.ndarray:
    if len(x) > n:
        s = int(rng.integers(0, len(x) - n + 1)) if rng is not None else (len(x) - n) // 2
        return x[s:s + n]
    return np.pad(x, (0, n - len(x)))


def mel_cnn(n_classes: int, *, n_mels: int = 64, width: int = 32, dropout: float = 0.2):
    """A compact CNN for log-mel spectrograms (4 conv blocks, global pooling): ~0.4 M parameters."""
    torch = _torch()
    nn = torch.nn

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(2))

    class MelCNN(nn.Module):  # type: ignore[name-defined]
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(block(1, width), block(width, width * 2), block(width * 2, width * 4),
                                      block(width * 4, width * 4))
            self.dim = width * 4
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.dim, n_classes))

        def embed(self, x):
            h = self.body(x)
            return torch.cat([h.mean(dim=(2, 3))], dim=1)

        def forward(self, x):
            return self.head(self.embed(x))
    return MelCNN()


PRETRAINED = {"wav2vec2": "facebook/wav2vec2-base", "hubert": "facebook/hubert-base-ls960", "wavlm": "microsoft/wavlm-base-plus",
              "ast": "MIT/ast-finetuned-audioset-10-10-0.4593", "xlsr": "facebook/wav2vec2-xls-r-300m"}


class AudioClassifier:
    def __init__(self, backbone: str = "cnn", *, epochs: int = 20, batch_size: int = 16, lr: float | None = None,
                 weight_decay: float = 1e-4, duration: float = 3.0, sr: int = 16000, n_mels: int = 64,
                 freeze: str | None = None, augment=True, spec_augment: bool = True, mixup: float = 0.0,
                 class_weights: bool = False, validation: float = 0.15, patience: int | None = 5, precision: str = "auto",
                 device="auto", checkpoint_dir=None, resume: bool = False, init=None, revision: str | None = None,
                 seed: int = 0, verbose: bool = True):
        self.backbone, self.epochs, self.batch_size = backbone, epochs, batch_size
        self.lr = lr if lr is not None else (1e-3 if backbone == "cnn" else 3e-5)
        self.weight_decay, self.duration, self.sr, self.n_mels = weight_decay, duration, sr, n_mels
        self.freeze, self.augment, self.spec_augment, self.mixup = freeze, augment, spec_augment, mixup
        self.class_weights, self.validation, self.patience, self.precision = class_weights, validation, patience, precision
        self.device, self.checkpoint_dir, self.resume, self.init = device, checkpoint_dir, resume, init
        self.revision, self.seed, self.verbose = revision, seed, verbose
        self.history_: list = []
        self.classes_: list = []
        self.multilabel_ = False
        self.net_: Any = None

    # -- labels -----------------------------------------------------------------
    def _encode_labels(self, labels):
        labels = list(labels)
        self.multilabel_ = bool(labels) and isinstance(labels[0], (list, tuple, set))
        if self.multilabel_:
            self.classes_ = sorted({str(c) for v in labels for c in v})
        else:
            self.classes_ = sorted({str(v) for v in labels})
        return self._targets(labels)

    def _targets(self, labels):
        idx = {c: i for i, c in enumerate(self.classes_)}
        if self.multilabel_:
            out = np.zeros((len(labels), len(self.classes_)), np.float32)
            for r, v in enumerate(labels):
                for c in v:
                    if str(c) in idx:
                        out[r, idx[str(c)]] = 1
            return out
        return np.array([idx.get(str(v), 0) for v in labels], dtype=np.int64)

    # -- model ------------------------------------------------------------------
    def _build(self):
        torch = _torch()
        if self.backbone == "cnn":
            net = mel_cnn(len(self.classes_), n_mels=self.n_mels)
            if self.init:
                state = torch.load(self.init, map_location="cpu", weights_only=True) if isinstance(self.init, (str, Path)) else self.init
                net.body.load_state_dict({k.removeprefix("body."): v for k, v in state.items() if k.startswith("body.")})
            if self.freeze == "backbone":
                for p in net.body.parameters():
                    p.requires_grad = False
            self.kind_ = "cnn"
            return net
        try:
            from transformers import AutoConfig, AutoFeatureExtractor, AutoModelForAudioClassification
        except ImportError as exc:
            raise ImportError(f"backbone='{self.backbone}' needs: pip install transformers") from exc
        repo = PRETRAINED.get(self.backbone, self.backbone.removeprefix("hf:"))
        self.fe_ = AutoFeatureExtractor.from_pretrained(repo, revision=self.revision)
        kw = dict(num_labels=len(self.classes_), id2label=dict(enumerate(self.classes_)),
                  label2id={c: i for i, c in enumerate(self.classes_)}, ignore_mismatched_sizes=True, revision=self.revision)
        if self.multilabel_:
            kw["problem_type"] = "multi_label_classification"
        if self.init == "random":
            cfg = AutoConfig.from_pretrained(repo, revision=self.revision, **{k: v for k, v in kw.items()
                                                                              if k in ("num_labels", "id2label", "label2id")})
            net = AutoModelForAudioClassification.from_config(cfg)
        else:
            net = AutoModelForAudioClassification.from_pretrained(repo, **kw)
        if self.freeze in ("feature_encoder", "backbone") and hasattr(net, "freeze_feature_encoder"):
            net.freeze_feature_encoder()
        if self.freeze == "backbone":
            for name, p in net.named_parameters():
                if not any(k in name for k in ("classifier", "projector")):
                    p.requires_grad = False
        self.kind_ = "hf"
        return net

    def _inputs(self, clips, train: bool, rng):
        """Batch tensor for a list of Clips (log-mel for the CNN, feature-extractor output for HF models)."""
        torch = _torch()
        n = int(self.duration * self.sr)
        xs = []
        for c in clips:
            x = c.x
            if train and self.augment:
                from .augment import AudioAugmenter
                aug = self.augment if isinstance(self.augment, AudioAugmenter) else AudioAugmenter()
                x = aug(Clip(x, c.sr), seed=int(rng.integers(1 << 30))).x
            xs.append(_fix_length(x, n, rng if train else None))
        if self.kind_ == "cnn":
            mels = []
            for x in xs:
                m = logmel(x, self.sr, self.n_mels)
                if train and self.spec_augment:
                    from .augment import spec_augment
                    m = spec_augment(m, seed=int(rng.integers(1 << 30)), fill="zero")
                mels.append(m)
            return {"x": torch.from_numpy(np.stack(mels))[:, None]}
        feats = self.fe_(xs, sampling_rate=self.sr, return_tensors="pt", padding=True)
        return dict(feats)

    def _forward(self, net, batch):
        if self.kind_ == "cnn":
            return net(batch["x"])
        return net(**batch).logits

    # -- training ---------------------------------------------------------------
    def fit(self, audio, labels=None, *, val_audio=None, val_labels=None):
        torch = _torch()
        from .dataset import AudioDataset
        if isinstance(audio, AudioDataset):
            labels = audio.labels if labels is None else labels
            audio = audio.items
        items = audio_list(audio)
        y = self._encode_labels(labels)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        clips = [load(it, sr=self.sr) for it in items]
        if val_audio is not None:
            vclips, vy = [load(it, sr=self.sr) for it in audio_list(val_audio)], self._targets(val_labels)
        elif self.validation and len(clips) >= 10:
            order = rng.permutation(len(clips))
            nv = max(1, int(len(clips) * self.validation))
            vclips, vy = [clips[i] for i in order[:nv]], y[order[:nv]]
            clips, y = [clips[i] for i in order[nv:]], y[order[nv:]]
        else:
            vclips, vy = [], y[:0]
        distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
        if distributed and not torch.distributed.is_initialized():
            torch.distributed.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        dev = _device(self.device)
        if distributed and dev == "cuda":
            dev = f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}"
        self.device_ = dev
        net = self._build().to(dev)
        model = torch.nn.parallel.DistributedDataParallel(net) if distributed else net
        params = [p for p in net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
        steps_per_epoch = max(1, math.ceil(len(clips) / self.batch_size))
        total = steps_per_epoch * self.epochs
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=max(total, 1), pct_start=0.15)
        if self.multilabel_:
            loss_fn = torch.nn.BCEWithLogitsLoss()
        else:
            w = None
            if self.class_weights:
                cnt = np.bincount(y, minlength=len(self.classes_)).astype(np.float32)
                w = torch.tensor(len(y) / np.maximum(cnt, 1) / len(self.classes_), device=dev)
            loss_fn = torch.nn.CrossEntropyLoss(weight=w)
        amp = torch.float16 if (self.precision == "auto" and dev.startswith("cuda")) or self.precision == "fp16" else \
            (torch.bfloat16 if self.precision == "bf16" else None)
        scaler = torch.amp.GradScaler("cuda", enabled=amp == torch.float16 and dev.startswith("cuda"))
        start, best, best_state, bad = 0, -math.inf, None, 0
        ck = Path(self.checkpoint_dir) if self.checkpoint_dir else None
        if ck and self.resume and (ck / "last.pt").exists():
            st = torch.load(ck / "last.pt", map_location=dev, weights_only=False)
            net.load_state_dict(st["model"])
            start, best, self.history_ = st["epoch"] + 1, st["best"], st["history"]
            try:
                opt.load_state_dict(st["optimizer"])
                sched.load_state_dict(st["scheduler"])
            except (ValueError, KeyError):
                pass
        for epoch in range(start, self.epochs):
            model.train()
            t0, tot, n = time.perf_counter(), 0.0, 0
            order = rng.permutation(len(clips))
            for s in range(0, len(order), self.batch_size):
                idx = order[s:s + self.batch_size]
                batch = {k: v.to(dev) for k, v in self._inputs([clips[i] for i in idx], True, rng).items()}
                yb = torch.as_tensor(y[idx], device=dev)
                soft = None
                if self.mixup and len(idx) > 1:
                    lam = float(rng.beta(self.mixup, self.mixup))
                    perm = torch.randperm(len(idx), device=dev)
                    key = "x" if "x" in batch else next(k for k in batch if batch[k].dtype.is_floating_point)
                    batch[key] = lam * batch[key] + (1 - lam) * batch[key][perm]
                    oh = yb.float() if self.multilabel_ else torch.nn.functional.one_hot(yb, len(self.classes_)).float()
                    soft = lam * oh + (1 - lam) * oh[perm]
                with torch.autocast(device_type=dev.split(":")[0], dtype=amp or torch.float32, enabled=amp is not None):
                    logits = self._forward(model, batch).float()
                    if soft is not None and not self.multilabel_:
                        loss = -(soft * torch.log_softmax(logits, 1)).sum(1).mean()
                    elif soft is not None:
                        loss = loss_fn(logits, soft)
                    else:
                        loss = loss_fn(logits, yb.float() if self.multilabel_ else yb)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                if sched.last_epoch + 1 < total:
                    sched.step()
                tot += float(loss.detach()) * len(idx)
                n += len(idx)
            rec = {"epoch": epoch + 1, "train_loss": round(tot / max(1, n), 5), "seconds": round(time.perf_counter() - t0, 2)}
            self.net_ = net
            if vclips:
                p = self._proba(vclips)
                if self.multilabel_:
                    from sklearn.metrics import f1_score
                    rec["val_score"] = round(float(f1_score(vy, p >= 0.5, average="macro", zero_division=0)), 4)
                else:
                    rec["val_score"] = round(float((p.argmax(1) == vy).mean()), 4)
            self.history_.append(rec)
            metric = rec.get("val_score", -rec["train_loss"])
            if metric > best:
                best, bad = metric, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
            if ck and (not distributed or torch.distributed.get_rank() == 0):
                ck.mkdir(parents=True, exist_ok=True)
                torch.save({"model": net.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                            "epoch": epoch, "best": best, "history": self.history_}, ck / "last.pt")
            if self.verbose:
                print("  ".join(f"{k}={v}" for k, v in rec.items()))
            if self.patience is not None and vclips and bad >= self.patience:
                break
        if best_state is not None:
            net.load_state_dict(best_state)
        self.net_ = net.eval()
        return self

    # -- inference ----------------------------------------------------------------
    def _proba(self, clips) -> np.ndarray:
        torch = _torch()
        self.net_.eval()
        out = []
        for s in range(0, len(clips), self.batch_size):
            batch = {k: v.to(self.device_) for k, v in self._inputs(clips[s:s + self.batch_size], False, None).items()}
            with torch.no_grad():
                logits = self._forward(self.net_, batch).float()
            out.append((torch.sigmoid(logits) if self.multilabel_ else torch.softmax(logits, 1)).cpu().numpy())
        return np.vstack(out) if out else np.zeros((0, len(self.classes_)))

    def predict_proba(self, audio, *, _raw: bool = False):
        import polars as pl
        p = self._proba([load(it, sr=self.sr) for it in audio_list(audio)])
        return p if _raw else pl.DataFrame({c: p[:, j] for j, c in enumerate(self.classes_)})

    def predict(self, audio, *, threshold: float = 0.5) -> list:
        p = self.predict_proba(audio, _raw=True)
        if self.multilabel_:
            return [[self.classes_[j] for j in np.nonzero(r >= threshold)[0]] for r in p]
        return [self.classes_[int(i)] for i in p.argmax(axis=1)]

    def embed(self, audio) -> np.ndarray:
        torch = _torch()
        clips = [load(it, sr=self.sr) for it in audio_list(audio)]
        batch = {k: v.to(self.device_) for k, v in self._inputs(clips, False, None).items()}
        with torch.no_grad():
            if self.kind_ == "cnn":
                return self.net_.embed(batch["x"]).cpu().numpy()
            out = self.net_(**batch, output_hidden_states=True)
            return out.hidden_states[-1].mean(dim=1).cpu().numpy()

    def evaluate(self, audio, labels) -> dict:
        from .metrics import audio_classification_report
        if self.multilabel_:
            from sklearn.metrics import f1_score
            p = self.predict_proba(audio, _raw=True)
            return {"f1_macro": round(float(f1_score(self._targets(labels), p >= 0.5, average="macro", zero_division=0)), 4)}
        return audio_classification_report([str(v) for v in labels], self.predict_proba(audio, _raw=True), self.classes_).metrics

    # -- persistence -------------------------------------------------------------
    def _config(self) -> dict:
        return {"backbone": self.backbone, "classes": self.classes_, "multilabel": self.multilabel_, "sr": self.sr,
                "duration": self.duration, "n_mels": self.n_mels, "kind": self.kind_}

    def save(self, path) -> Path:
        torch = _torch()
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        if self.kind_ == "hf":
            self.net_.save_pretrained(path / "hf")
            self.fe_.save_pretrained(path / "hf")
        else:
            torch.save(self.net_.state_dict(), path / "model.pt")
        (path / "config.json").write_text(json.dumps({**self._config(), "history": self.history_}, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path, *, device="auto") -> "AudioClassifier":
        torch = _torch()
        path = Path(path)
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        obj = cls(cfg["backbone"], sr=cfg["sr"], duration=cfg["duration"], n_mels=cfg["n_mels"], device=device, verbose=False)
        obj.classes_, obj.multilabel_, obj.history_ = cfg["classes"], cfg["multilabel"], cfg.get("history", [])
        obj.device_ = _device(device)
        if cfg["kind"] == "hf":
            from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
            obj.fe_ = AutoFeatureExtractor.from_pretrained(path / "hf")
            obj.net_ = AutoModelForAudioClassification.from_pretrained(path / "hf").to(obj.device_).eval()
            obj.kind_ = "hf"
        else:
            obj.kind_ = "cnn"
            obj.net_ = mel_cnn(len(obj.classes_), n_mels=obj.n_mels)
            obj.net_.load_state_dict(torch.load(path / "model.pt", map_location=obj.device_, weights_only=True))
            obj.net_ = obj.net_.to(obj.device_).eval()
        return obj

    def export(self, path, *, format: str = "onnx") -> Path:
        """ONNX export of the CNN (input: standardized log-mel ``(batch, 1, n_mels, frames)``)."""
        torch = _torch()
        if self.kind_ != "cnn":
            raise NotImplementedError("ONNX export is built in for backbone='cnn'; for transformers models use "
                                      "optimum: optimum-cli export onnx --model <saved>/hf <out>")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        frames = int(self.duration * 100) + 1
        dummy = torch.zeros(1, 1, self.n_mels, frames)
        net = self.net_.to("cpu").eval()
        if format == "onnx":
            torch.onnx.export(net, dummy, str(path), input_names=["logmel"], output_names=["logits"],
                              dynamic_axes={"logmel": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)
            path.with_suffix(".json").write_text(json.dumps(self._config(), indent=2), encoding="utf-8")
        elif format == "torchscript":
            torch.jit.trace(net, dummy).save(str(path))
        else:
            raise ValueError("format must be 'onnx' or 'torchscript'")
        self.net_ = self.net_.to(self.device_)
        return path

    def quantize(self) -> "AudioClassifier":
        torch = _torch()
        self.net_ = torch.ao.quantization.quantize_dynamic(self.net_.to("cpu"), {torch.nn.Linear}, dtype=torch.qint8)
        self.device_ = "cpu"
        return self

    def summary(self) -> str:
        last = self.history_[-1] if self.history_ else {}
        return f"AudioClassifier({self.backbone}, {len(self.classes_)} classes) epochs={len(self.history_)} {last}"


class OnnxAudioClassifier:
    """Serve an exported CNN with ONNX Runtime and the NumPy front end (no PyTorch)."""

    def __init__(self, path):
        import onnxruntime as ort
        path = Path(path)
        self.session = ort.InferenceSession(str(path), providers=ort.get_available_providers())
        self.config = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        self.classes_ = self.config["classes"]

    def predict_proba(self, audio) -> np.ndarray:
        cfg = self.config
        n = int(cfg["duration"] * cfg["sr"])
        X = np.stack([logmel(_fix_length(load(it, sr=cfg["sr"]).x, n), cfg["sr"], cfg["n_mels"]) for it in audio_list(audio)])
        logits = self.session.run(None, {"logmel": X[:, None].astype(np.float32)})[0]
        if cfg["multilabel"]:
            return 1 / (1 + np.exp(-logits))
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, audio) -> list:
        return [self.classes_[int(i)] for i in self.predict_proba(audio).argmax(axis=1)]


def pretrain_contrastive(audio, *, epochs: int = 10, batch_size: int = 32, temperature: float = 0.2, lr: float = 1e-3,
                         duration: float = 2.0, sr: int = 16000, n_mels: int = 64, device="auto", seed: int = 0,
                         verbose: bool = True) -> dict:
    """Self-supervised SimCLR pre-training of the log-mel CNN on unlabelled clips. Returns the encoder's
    ``state_dict`` (pass it as ``AudioClassifier(init=...)``; ``torch.save`` it to reuse)."""
    torch = _torch()
    from .augment import AudioAugmenter, spec_augment
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    clips = [load(it, sr=sr) for it in audio_list(audio)]
    net = mel_cnn(2, n_mels=n_mels)
    proj = torch.nn.Sequential(torch.nn.Linear(net.dim, net.dim), torch.nn.ReLU(), torch.nn.Linear(net.dim, 64))
    dev = _device(device)
    net, proj = net.to(dev), proj.to(dev)
    opt = torch.optim.AdamW(list(net.body.parameters()) + list(proj.parameters()), lr=lr)
    aug = AudioAugmenter()
    n = int(duration * sr)

    def view(c):
        x = aug(c, seed=int(rng.integers(1 << 30))).x
        return spec_augment(logmel(_fix_length(x, n, rng), sr, n_mels), seed=int(rng.integers(1 << 30)), fill="zero")
    for epoch in range(epochs):
        order = rng.permutation(len(clips))
        tot = 0.0
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            if len(idx) < 2:
                continue
            a = torch.from_numpy(np.stack([view(clips[i]) for i in idx]))[:, None].to(dev)
            b = torch.from_numpy(np.stack([view(clips[i]) for i in idx]))[:, None].to(dev)
            z = torch.nn.functional.normalize(proj(net.embed(torch.cat([a, b]))), dim=1)
            sim = z @ z.T / temperature
            sim.fill_diagonal_(-1e9)
            k = len(idx)
            target = torch.cat([torch.arange(k, 2 * k), torch.arange(0, k)]).to(dev)
            loss = torch.nn.functional.cross_entropy(sim, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
        if verbose:
            print(f"epoch {epoch + 1}: contrastive loss {tot / max(1, math.ceil(len(clips) / batch_size)):.4f}")
    return {k: v.cpu() for k, v in net.state_dict().items()}
