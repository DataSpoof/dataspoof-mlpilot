"""Deep learning under one training contract.

``train(data, spec)`` takes a table (with a target) or arrays shaped as features ``(N, F)``,
sequences ``(N, T, F)`` or images ``(N, C, H, W)``, a :class:`TrainSpec` (architecture,
hyperparameters, training config and resources), and returns a :class:`TrainResult`: the model,
per-epoch history (metrics, learning rate, memory, throughput), the best validation metrics,
checkpoints and a reproducibility manifest. PyTorch is the first-class backend; Keras 3 runs the
same spec (``backend="keras"``). The saved model follows MLPilot's artifact contract, so it goes into
the registry, batch jobs, serving and the Hub like an AutoML model.

>>> import mlpilot.dl as dl
>>> res = dl.train(df, target="churn", architecture="ft_transformer", epochs=30, checkpoint_dir="ckpt")
>>> res.model.save("churn-dl")
>>> dl.list_devices()          # GPUs with free memory, MPS, CPU
>>> dl.tune(df, target="churn", space={"lr": ("float", 1e-4, 1e-2, "log")}, n_trials=20)

Multi-GPU / multi-node: launch the same script with ``torchrun --nproc_per_node=N``.
"""

from __future__ import annotations

from .architectures import architectures, register_architecture
from .data import Encoder, Prepared, prepare
from .devices import MemoryMonitor, list_devices, select_device
from .hpo import TuneResult, tune
from .model import DLModel
from .spec import Resources, TrainConfig, TrainSpec
from .trainer import StopTraining, TrainResult, train

__all__ = ["train", "tune", "TrainSpec", "TrainConfig", "Resources", "TrainResult", "TuneResult", "DLModel", "StopTraining",
           "prepare", "Prepared", "Encoder", "architectures", "register_architecture", "list_devices", "select_device", "MemoryMonitor"]
