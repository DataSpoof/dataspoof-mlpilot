"""Pretrained vision backbones behind one interface (PyTorch: torchvision, timm, Hugging Face).

``create_backbone(name, pretrained=True)`` returns ``(module, feature_dim, config)``: a model that
maps a normalized ``(N, 3, H, W)`` batch to ``(N, feature_dim)`` features, with its classification
head removed. Names:

* torchvision: ``resnet18/34/50/101``, ``efficientnet_b0..b7``, ``efficientnet_v2_s``,
  ``mobilenet_v3_small/large``, ``convnext_tiny/small/base``, ``vit_b_16``, ``vit_b_32``,
  ``swin_t/s/b``, ``regnet_y_400mf`` ... (any ``torchvision.models`` classifier);
* ``timm:<name>`` - any of the 1000+ timm models, e.g. ``timm:efficientnet_lite0``,
  ``timm:mobilenetv4_conv_small``, ``timm:vit_small_patch14_dinov2``;
* ``hf:<repo>`` - Hugging Face vision encoders: ``hf:facebook/dinov2-small`` (self-supervised DINOv2),
  ``hf:facebook/vit-mae-base`` (MAE), ``hf:google/vit-base-patch16-224``, CLIP / SigLIP image towers.

Aliases: ``dinov2`` (hf:facebook/dinov2-small), ``mae`` (hf:facebook/vit-mae-base),
``clip`` (hf:openai/clip-vit-base-patch32), ``siglip`` (hf:google/siglip-base-patch16-224),
``efficientnet-lite`` (timm:efficientnet_lite0), ``mobilenet`` (mobilenet_v3_small).
"""

from __future__ import annotations

from typing import Any

ALIASES = {
    "dinov2": "hf:facebook/dinov2-small", "dinov2-base": "hf:facebook/dinov2-base", "mae": "hf:facebook/vit-mae-base",
    "clip": "hf:openai/clip-vit-base-patch32", "clip-large": "hf:openai/clip-vit-large-patch14",
    "siglip": "hf:google/siglip-base-patch16-224", "vit": "vit_b_16", "swin": "swin_t", "convnext": "convnext_tiny",
    "resnet": "resnet50", "efficientnet": "efficientnet_b0", "mobilenet": "mobilenet_v3_small",
    "efficientnet-lite": "timm:efficientnet_lite0",
}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# small, fast, decent: what "auto" picks on a CPU; a stronger one when a GPU is present
AUTO_CPU, AUTO_GPU = "mobilenet_v3_small", "convnext_tiny"


def as_tensor(out):
    """transformers >= 4.5x may return a ModelOutput from get_*_features: take the pooled tensor."""
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state[:, 0]
    return out


def require_torch():
    try:
        import torch  # noqa: F401
    except ImportError as exc:
        raise ImportError('Deep-learning vision needs PyTorch: pip install "dataspoof-mlpilot[vision-models]" '
                          "(or pip install torch torchvision)") from exc


def device_of(device="auto") -> str:
    if device not in (None, "auto"):
        return str(device)
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def resolve(name: str, device="auto") -> str:
    if name == "auto":
        return AUTO_GPU if device_of(device) == "cuda" else AUTO_CPU
    return ALIASES.get(name, name)


def _strip_torchvision_head(model):
    import torch.nn as nn
    for attr in ("fc", "classifier", "heads", "head"):
        head = getattr(model, attr, None)
        if head is None:
            continue
        if isinstance(head, nn.Linear):
            dim = head.in_features
            setattr(model, attr, nn.Identity())
            return model, dim
        if isinstance(head, nn.Sequential):
            linears = [i for i, m in enumerate(head) if isinstance(m, nn.Linear)]
            if linears:
                last = linears[-1]
                dim = head[last].in_features
                head[last] = nn.Identity()
                return model, dim
    raise ValueError(f"Don't know how to remove the head of {type(model).__name__}")


class _HFImageEncoder:
    """Wraps a Hugging Face vision model so it behaves like a torch module returning pooled features."""

    def __new__(cls, repo: str, pretrained: bool):
        import torch.nn as nn
        from transformers import AutoConfig, AutoModel

        class Encoder(nn.Module):
            def __init__(self):
                super().__init__()
                if pretrained:
                    model = AutoModel.from_pretrained(repo)
                else:
                    model = AutoModel.from_config(AutoConfig.from_pretrained(repo))
                cfg = model.config
                if hasattr(model, "get_image_features"):          # CLIP / SigLIP
                    self.kind = "clip"
                    self.model = model
                    self.dim = int(getattr(cfg, "projection_dim", None) or cfg.vision_config.hidden_size)
                else:
                    self.kind = "vision"
                    self.model = model
                    self.dim = int(getattr(cfg, "hidden_size", None) or cfg.hidden_sizes[-1])

            def forward(self, x):
                if self.kind == "clip":
                    return as_tensor(self.model.get_image_features(pixel_values=x))
                out = self.model(pixel_values=x)
                pooled = getattr(out, "pooler_output", None)
                if pooled is None:
                    pooled = out.last_hidden_state[:, 0]
                return pooled.flatten(1)
        return Encoder()


def create_backbone(name: str = "auto", *, pretrained: bool = True, device="auto"):
    """``(module, feature_dim, config)`` for a backbone name (see module docstring)."""
    require_torch()
    name = resolve(name, device)
    cfg = {"name": name, "size": 224, "mean": IMAGENET_MEAN, "std": IMAGENET_STD}
    if name.startswith("timm:"):
        try:
            import timm
        except ImportError as exc:
            raise ImportError("timm backbones need: pip install timm") from exc
        model = timm.create_model(name[5:], pretrained=pretrained, num_classes=0)
        data = timm.data.resolve_data_config({}, model=model)
        cfg.update(size=int(data["input_size"][-1]), mean=tuple(data["mean"]), std=tuple(data["std"]))
        return model, int(model.num_features), cfg
    if name.startswith("hf:"):
        try:
            import transformers  # noqa: F401
        except ImportError as exc:
            raise ImportError("Hugging Face backbones (DINOv2, MAE, CLIP, SigLIP) need: pip install transformers") from exc
        enc: Any = _HFImageEncoder(name[3:], pretrained)
        mcfg = enc.model.config
        size = getattr(getattr(mcfg, "vision_config", mcfg), "image_size", None)
        if isinstance(size, int):
            cfg["size"] = size
        if "siglip" in name:
            cfg.update(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        elif "clip" in name:
            cfg.update(mean=(0.4815, 0.4578, 0.4082), std=(0.2686, 0.2613, 0.2758))
        return enc, enc.dim, cfg
    try:
        import torchvision
    except ImportError as exc:
        raise ImportError("torchvision backbones need: pip install torchvision") from exc
    try:
        model = torchvision.models.get_model(name, weights="DEFAULT" if pretrained else None)
    except ValueError as exc:
        raise ValueError(f"Unknown backbone {name!r}: use a torchvision model name, 'timm:<name>' or 'hf:<repo>'") from exc
    model, dim = _strip_torchvision_head(model)
    return model, dim, cfg


def list_backbones() -> dict:
    """Backbone families and examples."""
    return {"cnn": ["resnet18", "resnet50", "efficientnet_b0", "mobilenet_v3_small", "convnext_tiny", "regnet_y_400mf"],
            "transformer": ["vit_b_16", "swin_t", "timm:deit_small_patch16_224"],
            "vision-language": ["clip", "siglip"], "self-supervised": ["dinov2", "mae"],
            "lightweight": ["mobilenet_v3_small", "efficientnet-lite", "timm:mobilenetv4_conv_small"]}


def preprocess_batch(images, cfg: dict):
    """List of images -> normalized float tensor (N, 3, S, S): resize the short side, centre crop."""
    import numpy as np
    import torch
    from PIL import ImageOps

    from ._io import to_pil
    size = int(cfg.get("size", 224))
    arrs = []
    for im in images:
        pil = ImageOps.fit(to_pil(im), (size, size))
        arrs.append(np.asarray(pil, dtype=np.float32) / 255.0)
    x = torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2)
    mean = torch.tensor(cfg.get("mean", IMAGENET_MEAN)).view(1, 3, 1, 1)
    std = torch.tensor(cfg.get("std", IMAGENET_STD)).view(1, 3, 1, 1)
    return (x - mean) / std
