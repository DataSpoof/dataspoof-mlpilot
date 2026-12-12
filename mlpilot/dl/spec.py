"""The training contract: what to train, on what, how, and with which resources. A spec is plain
data (``to_dict`` / ``from_dict``), so the Hub can store it, a worker can run it, and a run can be
reproduced from it."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields


@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adamw"          # adamw | adam | sgd
    scheduler: str = "cosine"         # cosine | plateau | onecycle | none
    patience: int = 5                 # early stopping (epochs without improvement); 0 turns it off
    monitor: str = "auto"             # val_loss, val_accuracy, val_auc, val_rmse ... ("auto": val_loss)
    grad_clip: float | None = 1.0
    amp: bool = True                  # mixed precision on CUDA
    label_smoothing: float = 0.0
    loss: str = "auto"                # auto | mse | huber | cross_entropy
    seed: int = 0
    val_fraction: float = 0.2
    num_workers: int = 0
    auto_batch: bool = True           # on out-of-memory, halve the batch and retry the epoch instead of crashing


@dataclass
class Resources:
    device: str = "auto"              # auto | cpu | cuda | cuda:N | mps | gpu
    min_free_gb: float | None = None  # only GPUs with this much free memory
    gpus: int = 1                     # GPUs per node under torchrun / on a worker
    nodes: int = 1


@dataclass
class TrainSpec:
    name: str = "model"
    architecture: str = "auto"        # see mlpilot.dl.architectures; "auto" picks by data shape
    params: dict = field(default_factory=dict)
    task: str = "auto"                # auto | classification | regression
    target: str | None = None
    backend: str = "torch"            # torch | keras
    config: TrainConfig = field(default_factory=TrainConfig)
    resources: Resources = field(default_factory=Resources)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> TrainSpec:
        d = dict(d or {})
        cfg = TrainConfig(**_known(TrainConfig, d.pop("config", {}) or {}))
        res = Resources(**_known(Resources, d.pop("resources", {}) or {}))
        return cls(**_known(cls, d), config=cfg, resources=res)

    @classmethod
    def build(cls, spec=None, **overrides) -> TrainSpec:
        """A spec from a spec / dict / None, with keyword overrides for any field (top level,
        ``config`` or ``resources``): ``TrainSpec.build(epochs=5, architecture="gru", device="cpu")``."""
        s = spec if isinstance(spec, TrainSpec) else cls.from_dict(spec if isinstance(spec, dict) else None)
        s = cls.from_dict(s.to_dict())                           # never mutate the caller's spec
        top, cfg, res = {f.name for f in fields(cls)}, {f.name for f in fields(TrainConfig)}, {f.name for f in fields(Resources)}
        for k, v in overrides.items():
            if v is None:
                continue
            if k in top and k not in ("config", "resources"):
                setattr(s, k, v)
            elif k in cfg:
                setattr(s.config, k, v)
            elif k in res:
                setattr(s.resources, k, v)
            else:
                raise TypeError(f"Unknown training option {k!r}")
        return s


def _known(cls, d: dict) -> dict:
    names = {f.name for f in fields(cls)}
    unknown = set(d) - names - {"config", "resources"}
    if unknown:
        raise TypeError(f"Unknown {cls.__name__} fields: {sorted(unknown)}")
    return {k: v for k, v in d.items() if k in names}
