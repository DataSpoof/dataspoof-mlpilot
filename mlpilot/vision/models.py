"""Deep image classifiers (PyTorch): transfer learning and fine-tuning on any backbone.

``VisionClassifier(backbone="resnet50").fit(images, labels)`` covers:

* transfer learning (``freeze="backbone"``: train only the new head) and full fine-tuning;
  ``freeze_epochs=N`` trains the head first, then unfreezes;
* layer-wise learning rates (``backbone_lr`` multiplier and ``layer_decay`` from the head down);
* mixed precision (``precision="auto"``: fp16 on CUDA, bf16 on CPU), CPU / CUDA / MPS (``device``);
* multi-GPU / multi-node with ``torchrun`` (DistributedDataParallel, detected from the environment);
* checkpoints every epoch and ``resume=True``; early stopping on the validation metric;
* augmentation (flips, random resized crops, colour jitter, MixUp, CutMix, random erasing),
  label smoothing, cosine schedule with warm-up, class weights;
* multiclass and multilabel; test-time augmentation; embeddings from the trained backbone;
* ``tune_classifier``: hyperparameter search with Optuna; ``distill``: train a small student from a
  teacher; ``export`` to ONNX / TorchScript and ``quantize`` (dynamic int8).
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np

from ._io import image_list, to_pil
from .backbones import create_backbone, device_of, preprocess_batch, require_torch


def _torch():
    require_torch()
    import torch
    return torch


def _augment_pil(im, size: int, rng: np.random.Generator, strength: str):
    """Random resized crop, horizontal flip and colour jitter on a PIL image."""
    from PIL import Image, ImageEnhance
    w, h = im.size
    if strength != "none":
        scale = rng.uniform(0.6 if strength == "strong" else 0.8, 1.0)
        ratio = math.exp(rng.uniform(math.log(3 / 4), math.log(4 / 3)))
        cw = int(min(w, max(8, w * math.sqrt(scale * ratio))))
        ch = int(min(h, max(8, h * math.sqrt(scale / ratio))))
        x0, y0 = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
        im = im.crop((x0, y0, x0 + cw, y0 + ch))
        if rng.random() < 0.5:
            im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        j = 0.4 if strength == "strong" else 0.2
        im = ImageEnhance.Brightness(im).enhance(rng.uniform(1 - j, 1 + j))
        im = ImageEnhance.Contrast(im).enhance(rng.uniform(1 - j, 1 + j))
        im = ImageEnhance.Color(im).enhance(rng.uniform(1 - j, 1 + j))
    return im.resize((size, size), Image.Resampling.BILINEAR)


def _make_dataset(items, targets, cfg, train: bool, strength: str, erasing: float, seed: int):
    torch = _torch()

    class _DS(torch.utils.data.Dataset):  # type: ignore[name-defined]
        calls = 0                      # a new random draw every time an image is seen, reproducible per run

        def __len__(self):
            return len(items)

        def __getitem__(self, i):
            self.calls += 1
            rng = np.random.default_rng([seed, i, self.calls if train else 0])
            im = to_pil(items[i])
            im = _augment_pil(im, cfg["size"], rng, strength if train else "none") if train else im
            x = preprocess_batch([im], cfg)[0]
            if train and erasing and rng.random() < erasing:
                _, H, W = x.shape
                eh, ew = int(H * rng.uniform(0.1, 0.4)), int(W * rng.uniform(0.1, 0.4))
                y0, x0 = int(rng.integers(0, H - eh + 1)), int(rng.integers(0, W - ew + 1))
                x[:, y0:y0 + eh, x0:x0 + ew] = torch.randn(3, eh, ew)
            return x, torch.as_tensor(targets[i])
    return _DS()


def _mix(x, y, num_classes, multilabel, mixup: float, cutmix: float, rng):
    """MixUp / CutMix on a batch; returns mixed inputs and soft targets."""
    torch = _torch()
    y1 = y.float() if multilabel else torch.nn.functional.one_hot(y, num_classes).float()
    use_cut = cutmix > 0 and (mixup == 0 or rng.random() < 0.5)
    alpha = cutmix if use_cut else mixup
    if alpha <= 0:
        return x, y1
    lam = float(rng.beta(alpha, alpha))
    perm = torch.randperm(x.size(0))
    if use_cut:
        _, _, H, W = x.shape
        rh, rw = int(H * math.sqrt(1 - lam)), int(W * math.sqrt(1 - lam))
        cy, cx = int(rng.integers(0, H)), int(rng.integers(0, W))
        y0, y1b, x0, x1b = max(0, cy - rh // 2), min(H, cy + rh // 2), max(0, cx - rw // 2), min(W, cx + rw // 2)
        x = x.clone()
        x[:, :, y0:y1b, x0:x1b] = x[perm, :, y0:y1b, x0:x1b]
        lam = 1 - (y1b - y0) * (x1b - x0) / (H * W)
    else:
        x = lam * x + (1 - lam) * x[perm]
    return x, lam * y1 + (1 - lam) * y1[perm]


class VisionClassifier:
    def __init__(self, backbone: str = "auto", *, pretrained: bool = True, epochs: int = 10, batch_size: int = 32,
                 lr: float = 1e-3, backbone_lr: float = 0.1, layer_decay: float | None = None, weight_decay: float = 1e-4,
                 freeze: str | None = None, freeze_epochs: int = 0, precision: str = "auto", device="auto",
                 augment: str = "standard", mixup: float = 0.0, cutmix: float = 0.0, random_erasing: float = 0.0,
                 label_smoothing: float = 0.0, warmup_epochs: int = 1, patience: int | None = 5, validation: float = 0.15,
                 class_weights: bool = False, checkpoint_dir=None, resume: bool = False, num_workers: int = 0,
                 image_size: int | None = None, seed: int = 0, verbose: bool = True):
        """``freeze``: None (fine-tune everything), ``"backbone"`` (transfer learning: head only).
        ``backbone_lr``: backbone learning rate as a fraction of ``lr``; ``layer_decay``: e.g. 0.75
        gives each earlier backbone block 0.75x the rate of the next. ``augment``: none / standard / strong."""
        self.backbone, self.pretrained, self.epochs, self.batch_size = backbone, pretrained, epochs, batch_size
        self.lr, self.backbone_lr, self.layer_decay, self.weight_decay = lr, backbone_lr, layer_decay, weight_decay
        self.freeze, self.freeze_epochs, self.precision, self.device = freeze, freeze_epochs, precision, device
        self.augment, self.mixup, self.cutmix, self.random_erasing = augment, mixup, cutmix, random_erasing
        self.label_smoothing, self.warmup_epochs, self.patience, self.validation = label_smoothing, warmup_epochs, patience, validation
        self.class_weights, self.checkpoint_dir, self.resume = class_weights, checkpoint_dir, resume
        self.num_workers, self.seed, self.verbose = num_workers, seed, verbose
        self.image_size = image_size
        self.history_: list = []
        self.classes_: list = []
        self.multilabel_ = False

    # -- model ----------------------------------------------------------------
    def _build(self):
        torch = _torch()
        body, dim, cfg = create_backbone(self.backbone, pretrained=self.pretrained, device=self.device)
        if self.image_size:
            cfg["size"] = int(self.image_size)
        self.cfg_ = cfg
        self.dim_ = dim
        head = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(dim, len(self.classes_)))
        self.net_ = torch.nn.Sequential()
        self.net_.add_module("body", body)
        self.net_.add_module("head", head)
        return self.net_

    def _param_groups(self):
        body, head = self.net_.body, self.net_.head
        groups = [{"params": list(head.parameters()), "lr": self.lr}]
        if self.freeze == "backbone":
            return groups
        base = self.lr * self.backbone_lr
        blocks = [m for m in body.children() if any(p.requires_grad for p in m.parameters())]
        if self.layer_decay and len(blocks) > 1:
            n = len(blocks)
            for i, block in enumerate(blocks):
                groups.append({"params": list(block.parameters()), "lr": base * self.layer_decay ** (n - 1 - i)})
            seen = {id(p) for g in groups for p in g["params"]}
            rest = [p for p in body.parameters() if id(p) not in seen]
            if rest:
                groups.append({"params": rest, "lr": base})
        else:
            groups.append({"params": list(body.parameters()), "lr": base})
        return groups

    def _set_frozen(self, frozen: bool):
        for p in self.net_.body.parameters():
            p.requires_grad = not frozen

    # -- data -----------------------------------------------------------------
    def _encode_labels(self, labels):
        labels = list(labels)
        self.multilabel_ = bool(labels) and isinstance(labels[0], (list, tuple, set))
        if self.multilabel_:
            self.classes_ = sorted({str(c) for v in labels for c in v})
            idx = {c: i for i, c in enumerate(self.classes_)}
            out = np.zeros((len(labels), len(self.classes_)), dtype=np.float32)
            for r, v in enumerate(labels):
                for c in v:
                    out[r, idx[str(c)]] = 1.0
            return out
        self.classes_ = sorted({str(v) for v in labels})
        idx = {c: i for i, c in enumerate(self.classes_)}
        return np.array([idx[str(v)] for v in labels], dtype=np.int64)

    # -- training -------------------------------------------------------------
    def fit(self, images, labels=None, *, val_images=None, val_labels=None):
        """Train. ``images``: paths / folder / PIL images, or an ``ImageDataset`` (labels taken from it)."""
        torch = _torch()
        from .dataset import ImageDataset
        if isinstance(images, ImageDataset):
            labels = images.labels if labels is None else labels
            images = images.items
        items = image_list(images)
        y = self._encode_labels(labels)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        if val_images is None and self.validation and len(items) >= 10:
            order = rng.permutation(len(items))
            n_val = max(1, int(len(items) * self.validation))
            val_idx, tr_idx = order[:n_val], order[n_val:]
            val_items, val_y = [items[i] for i in val_idx], y[val_idx]
            items, y = [items[i] for i in tr_idx], y[tr_idx]
        elif val_images is not None:
            val_items = image_list(val_images)
            val_y = self._transform_labels(val_labels)
        else:
            val_items, val_y = [], y[:0]

        distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
        if distributed and not torch.distributed.is_initialized():
            torch.distributed.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        dev = device_of(self.device)
        if distributed and dev == "cuda":
            dev = f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}"
            torch.cuda.set_device(dev)
        self.device_ = dev
        net = self._build().to(dev)
        model = torch.nn.parallel.DistributedDataParallel(net, device_ids=[dev] if dev.startswith("cuda") else None) \
            if distributed else net
        train_ds = _make_dataset(items, y, self.cfg_, True, self.augment, self.random_erasing, self.seed)
        sampler = torch.utils.data.distributed.DistributedSampler(train_ds, shuffle=True) if distributed else None
        loader = torch.utils.data.DataLoader(train_ds, batch_size=self.batch_size, shuffle=sampler is None,
                                             sampler=sampler, num_workers=self.num_workers, drop_last=len(items) > self.batch_size)
        if self.multilabel_:
            loss_fn = torch.nn.BCEWithLogitsLoss()
        else:
            weight = None
            if self.class_weights:
                counts = np.bincount(y, minlength=len(self.classes_)).astype(np.float32)
                weight = torch.tensor(len(y) / np.maximum(counts, 1) / len(self.classes_), device=dev)
            loss_fn = torch.nn.CrossEntropyLoss(weight=weight, label_smoothing=self.label_smoothing)
        amp_dtype = None
        if self.precision == "auto":
            amp_dtype = torch.float16 if dev.startswith("cuda") else None
        elif self.precision in ("fp16", "16", "float16"):
            amp_dtype = torch.float16
        elif self.precision in ("bf16", "bfloat16"):
            amp_dtype = torch.bfloat16
        scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16 and dev.startswith("cuda"))
        if self.freeze == "backbone" or self.freeze_epochs:
            self._set_frozen(True)
        optimizer = torch.optim.AdamW(self._param_groups(), weight_decay=self.weight_decay)
        steps = max(1, len(loader)) * self.epochs
        warm = max(1, len(loader)) * self.warmup_epochs

        def schedule(step):
            if step < warm:
                return (step + 1) / warm
            return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
        start, best, best_state, bad = 0, -math.inf, None, 0
        ckpt_dir = Path(self.checkpoint_dir) if self.checkpoint_dir else None
        if ckpt_dir and self.resume and (ckpt_dir / "last.pt").exists():
            state = torch.load(ckpt_dir / "last.pt", map_location=dev, weights_only=False)
            net.load_state_dict(state["model"])
            start, best, self.history_ = state["epoch"] + 1, state["best"], state["history"]
            try:
                optimizer.load_state_dict(state["optimizer"])
                scheduler.load_state_dict(state["scheduler"])
            except (ValueError, KeyError):
                import warnings
                warnings.warn("Checkpoint optimizer doesn't match these settings (freeze / layer_decay changed): "
                              "resuming the weights with a fresh optimizer", stacklevel=2)
                for _ in range(start * max(1, len(loader))):
                    scheduler.step()
            if self.verbose:
                print(f"resumed from epoch {start}")
        step_rng = np.random.default_rng(self.seed + 1)
        for epoch in range(start, self.epochs):
            if self.freeze_epochs and epoch == self.freeze_epochs and self.freeze != "backbone":
                self._set_frozen(False)
                optimizer = torch.optim.AdamW(self._param_groups(), weight_decay=self.weight_decay)
                scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: schedule(s + epoch * len(loader)))
            if sampler is not None:
                sampler.set_epoch(epoch)
            model.train()
            t0, total, n = time.perf_counter(), 0.0, 0
            for xb, yb in loader:
                xb, yb = xb.to(dev), yb.to(dev)
                soft = None
                if self.mixup or self.cutmix:
                    xb, soft = _mix(xb, yb, len(self.classes_), self.multilabel_, self.mixup, self.cutmix, step_rng)
                with torch.autocast(device_type=dev.split(":")[0], dtype=amp_dtype or torch.float32,
                                    enabled=amp_dtype is not None):
                    logits = model(xb)
                    if soft is not None and not self.multilabel_:
                        loss = -(soft * torch.log_softmax(logits.float(), dim=1)).sum(dim=1).mean()
                    elif soft is not None:
                        loss = loss_fn(logits.float(), soft)
                    else:
                        loss = loss_fn(logits.float(), yb.float() if self.multilabel_ else yb)
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                total += float(loss.detach()) * len(xb)
                n += len(xb)
            record = {"epoch": epoch + 1, "train_loss": round(total / max(1, n), 5), "seconds": round(time.perf_counter() - t0, 2)}
            if val_items:
                record.update(self._score(val_items, val_y))
            self.history_.append(record)
            metric = record.get("val_score", -record["train_loss"])
            if metric > best:
                best, bad = metric, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
            if ckpt_dir and (not distributed or torch.distributed.get_rank() == 0):
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                torch.save({"model": net.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                            "epoch": epoch, "best": best, "history": self.history_, "config": self._config()}, ckpt_dir / "last.pt")
            if self.verbose:
                print("  ".join(f"{k}={v}" for k, v in record.items()))
            if self.patience is not None and val_items and bad >= self.patience:
                break
        if best_state is not None:
            net.load_state_dict(best_state)
        self.net_ = net.eval()
        return self

    def _transform_labels(self, labels):
        if self.multilabel_:
            idx = {c: i for i, c in enumerate(self.classes_)}
            out = np.zeros((len(labels), len(self.classes_)), dtype=np.float32)
            for r, v in enumerate(labels):
                for c in v:
                    if str(c) in idx:
                        out[r, idx[str(c)]] = 1.0
            return out
        idx = {c: i for i, c in enumerate(self.classes_)}
        return np.array([idx.get(str(v), -1) for v in labels], dtype=np.int64)

    def _score(self, items, y) -> dict:
        p = self.predict_proba(items, _raw=True)
        if self.multilabel_:
            from sklearn.metrics import f1_score
            return {"val_score": round(float(f1_score(y, p >= 0.5, average="macro", zero_division=0)), 4)}
        return {"val_score": round(float((p.argmax(axis=1) == y).mean()), 4)}

    # -- inference ------------------------------------------------------------
    def predict_proba(self, images, *, tta: bool = False, batch_size: int | None = None, _raw: bool = False):
        torch = _torch()
        items = image_list(images)
        self.net_.eval()
        outs = []
        bs = batch_size or self.batch_size
        for s in range(0, len(items), bs):
            x = preprocess_batch(items[s:s + bs], self.cfg_).to(self.device_)
            with torch.no_grad():
                logits = self.net_(x).float()
                if tta:
                    logits = (logits + self.net_(torch.flip(x, dims=[3])).float()) / 2
            probs = torch.sigmoid(logits) if self.multilabel_ else torch.softmax(logits, dim=1)
            outs.append(probs.cpu().numpy())
        p = np.vstack(outs) if outs else np.zeros((0, len(self.classes_)))
        if _raw:
            return p
        import polars as pl
        return pl.DataFrame({c: p[:, j] for j, c in enumerate(self.classes_)})

    def predict(self, images, *, tta: bool = False, threshold: float = 0.5) -> list:
        p = self.predict_proba(images, tta=tta, _raw=True)
        if self.multilabel_:
            return [[self.classes_[j] for j in np.nonzero(r >= threshold)[0]] for r in p]
        return [self.classes_[int(j)] for j in p.argmax(axis=1)]

    def embed(self, images) -> np.ndarray:
        """Features from the trained backbone (before the head)."""
        torch = _torch()
        items = image_list(images)
        out = []
        for s in range(0, len(items), self.batch_size):
            x = preprocess_batch(items[s:s + self.batch_size], self.cfg_).to(self.device_)
            with torch.no_grad():
                out.append(self.net_.body(x).float().cpu().numpy())
        return np.vstack(out)

    def evaluate(self, images, labels) -> dict:
        from .evaluation import classification_report
        probs = self.predict_proba(images, _raw=True)
        if self.multilabel_:
            from sklearn.metrics import f1_score
            y = self._transform_labels(labels)
            return {"f1_macro": round(float(f1_score(y, probs >= 0.5, average="macro", zero_division=0)), 4),
                    "subset_accuracy": round(float(((probs >= 0.5) == (y > 0.5)).all(axis=1).mean()), 4)}
        return classification_report([str(v) for v in labels], probs, self.classes_).metrics

    # -- persistence / export ---------------------------------------------------
    def _config(self) -> dict:
        return {"backbone": self.backbone, "classes": self.classes_, "multilabel": self.multilabel_,
                "cfg": {k: list(v) if isinstance(v, tuple) else v for k, v in self.cfg_.items()}}

    def save(self, path) -> Path:
        torch = _torch()
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.net_.state_dict(), path / "model.pt")
        (path / "config.json").write_text(json.dumps({**self._config(), "history": self.history_}, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path, *, device="auto") -> "VisionClassifier":
        torch = _torch()
        path = Path(path)
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        obj = cls(cfg["backbone"], pretrained=False, device=device, verbose=False)
        obj.classes_, obj.multilabel_, obj.history_ = cfg["classes"], cfg["multilabel"], cfg.get("history", [])
        obj.device_ = device_of(device)
        obj._build()
        obj.cfg_ = {k: tuple(v) if isinstance(v, list) else v for k, v in cfg["cfg"].items()}
        obj.image_size = obj.cfg_.get("size")
        obj.net_.load_state_dict(torch.load(path / "model.pt", map_location=obj.device_, weights_only=True))
        obj.net_ = obj.net_.to(obj.device_).eval()
        return obj

    def export(self, path, *, format: str = "onnx") -> Path:
        """Export to ONNX (``format="onnx"``, runs with ONNX Runtime) or TorchScript (``"torchscript"``)."""
        torch = _torch()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        net = self.net_.to("cpu").eval()
        dummy = torch.zeros(1, 3, self.cfg_["size"], self.cfg_["size"])
        if format == "onnx":
            torch.onnx.export(net, dummy, str(path), input_names=["image"], output_names=["logits"],
                              dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17,
                              dynamo=False)
            meta = path.with_suffix(".json")
            meta.write_text(json.dumps(self._config(), indent=2), encoding="utf-8")
        elif format == "torchscript":
            torch.jit.trace(net, dummy).save(str(path))
        else:
            raise ValueError("format must be 'onnx' or 'torchscript'")
        self.net_ = self.net_.to(self.device_)
        return path

    def quantize(self) -> "VisionClassifier":
        """Dynamic int8 quantization of the linear layers (CPU inference, smaller and faster)."""
        torch = _torch()
        self.net_ = torch.ao.quantization.quantize_dynamic(self.net_.to("cpu"), {torch.nn.Linear}, dtype=torch.qint8)
        self.device_ = "cpu"
        return self

    def summary(self) -> str:
        last = self.history_[-1] if self.history_ else {}
        return (f"VisionClassifier({self.backbone}, {len(self.classes_)} classes, "
                f"{'multilabel' if self.multilabel_ else 'multiclass'}) epochs={len(self.history_)} {last}")


class OnnxClassifier:
    """Run an exported classifier with ONNX Runtime only (no PyTorch needed at serving time)."""

    def __init__(self, path):
        import onnxruntime as ort
        path = Path(path)
        self.session = ort.InferenceSession(str(path), providers=ort.get_available_providers())
        self.config = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        self.classes_ = self.config["classes"]

    def predict_proba(self, images) -> np.ndarray:
        from .encoders import _np_preprocess
        x = _np_preprocess(image_list(images), self.config["cfg"]).astype(np.float32)
        logits = self.session.run(None, {"image": x})[0]
        if self.config["multilabel"]:
            return 1 / (1 + np.exp(-logits))
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, images) -> list:
        return [self.classes_[int(i)] for i in self.predict_proba(images).argmax(axis=1)]


def distill(teacher: VisionClassifier, images, *, student: str = "mobilenet_v3_small", temperature: float = 3.0,
            alpha: float = 0.7, epochs: int = 5, lr: float = 1e-3, batch_size: int = 32, pretrained: bool = True,
            labels=None, device="auto", seed: int = 0) -> VisionClassifier:
    """Knowledge distillation: a small ``student`` learns the teacher's soft predictions (plus true
    ``labels`` when given, weighted ``1 - alpha``). Unlabelled images work too."""
    torch = _torch()
    items = image_list(images)
    soft = teacher.predict_proba(items, _raw=True)
    stu = VisionClassifier(student, pretrained=pretrained, epochs=epochs, lr=lr, batch_size=batch_size, device=device,
                           seed=seed, verbose=False)
    stu.classes_, stu.multilabel_ = list(teacher.classes_), teacher.multilabel_
    stu.device_ = device_of(device)
    net = stu._build().to(stu.device_)
    hard = None if labels is None else stu._transform_labels(labels)
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    for _ in range(epochs):
        net.train()
        for s in range(0, len(items), batch_size):
            x = preprocess_batch(items[s:s + batch_size], stu.cfg_).to(stu.device_)
            t = torch.tensor(soft[s:s + batch_size], device=stu.device_)
            logits = net(x)
            loss = alpha * torch.nn.functional.kl_div(torch.log_softmax(logits / temperature, 1),
                                                      torch.softmax(torch.log(t + 1e-8) / temperature, 1),
                                                      reduction="batchmean") * temperature ** 2
            if hard is not None:
                loss = loss + (1 - alpha) * torch.nn.functional.cross_entropy(
                    logits, torch.tensor(hard[s:s + batch_size], device=stu.device_))
            opt.zero_grad()
            loss.backward()
            opt.step()
    stu.net_ = net.eval()
    return stu


def tune_classifier(images, labels, *, n_trials: int = 10, backbones=("auto",), epochs: int = 5, timeout: float | None = None,
                    seed: int = 0, **fixed) -> tuple:
    """Optuna search over learning rate, backbone LR ratio, weight decay, freezing, MixUp and label
    smoothing. Returns ``(best_classifier, study)``."""
    try:
        import optuna
    except ImportError as exc:
        raise ImportError("tune_classifier needs: pip install optuna") from exc
    items = image_list(images)
    labels = list(labels)
    best: dict = {}

    def objective(trial):
        clf = VisionClassifier(
            trial.suggest_categorical("backbone", list(backbones)), epochs=epochs, seed=seed, verbose=False,
            lr=trial.suggest_float("lr", 1e-4, 3e-2, log=True),
            backbone_lr=trial.suggest_float("backbone_lr", 0.01, 1.0, log=True),
            weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
            freeze=trial.suggest_categorical("freeze", [None, "backbone"]),
            mixup=trial.suggest_categorical("mixup", [0.0, 0.2]),
            label_smoothing=trial.suggest_categorical("label_smoothing", [0.0, 0.1]), **fixed)
        clf.fit(items, labels)
        score = max((h.get("val_score", 0.0) for h in clf.history_), default=0.0)
        if score > best.get("score", -1):
            best.update(score=score, model=clf)
        return score
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    return best["model"], study
