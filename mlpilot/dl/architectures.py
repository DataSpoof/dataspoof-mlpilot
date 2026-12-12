"""PyTorch architectures by name, so a training spec can say ``"lstm"`` instead of shipping code.

=================  ==============  ==========================================================
name               input           notes
=================  ==============  ==========================================================
``mlp``            (F,)            dense layers, batch norm, dropout
``ft_transformer`` (F,)            each feature becomes a token (Gorishniy et al., 2021)
``cnn1d``          (T, F)          temporal convolutions + global pooling
``rnn`` / ``lstm`` (T, F)          recurrent, optionally bidirectional
``gru``            (T, F)
``transformer``    (T, F)          encoder with learned positions, mean pooling
``cnn2d``          (C, H, W)       conv blocks + global pooling
=================  ==============  ==========================================================

Register your own with :func:`register_architecture`, or pass an ``nn.Module`` (or a factory
``f(input_shape, n_outputs) -> nn.Module``) as the spec's ``model``.
"""

from __future__ import annotations

from collections.abc import Callable

DEFAULT_FOR = {"tabular": "mlp", "sequence": "lstm", "image": "cnn2d"}
_REGISTRY: dict[str, Callable] = {}


def register_architecture(name: str, builder: Callable) -> None:
    """``builder(input_shape: tuple, n_outputs: int, **params) -> torch.nn.Module``."""
    _REGISTRY[name] = builder


def architectures() -> list[str]:
    _builtin()
    return sorted(_REGISTRY)


def build(name: str, input_shape: tuple, n_outputs: int, **params):
    _builtin()
    if name not in _REGISTRY:
        raise ValueError(f"Unknown architecture {name!r}; choose from {sorted(_REGISTRY)} or register_architecture()")
    return _REGISTRY[name](tuple(input_shape), n_outputs, **params)


def _builtin():
    if _REGISTRY.get("mlp"):
        return
    import torch
    from torch import nn

    def mlp(shape, out, hidden=(256, 128), dropout=0.1, batchnorm=True, activation="gelu"):
        act = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}[activation]
        layers, d = [], shape[0]
        for h in hidden:
            layers += [nn.Linear(d, h)] + ([nn.BatchNorm1d(h)] if batchnorm else []) + [act(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, out))
        return nn.Sequential(*layers)

    class FTTransformer(nn.Module):
        def __init__(self, shape, out, d_model=64, heads=4, layers=2, dropout=0.1):
            super().__init__()
            f = shape[0]
            self.w = nn.Parameter(torch.randn(f, d_model) * 0.02)
            self.b = nn.Parameter(torch.zeros(f, d_model))
            self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
            layer = nn.TransformerEncoderLayer(d_model, heads, d_model * 2, dropout, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, out))

        def forward(self, x):
            tok = x.unsqueeze(-1) * self.w + self.b
            tok = torch.cat([self.cls.expand(x.shape[0], -1, -1), tok], dim=1)
            return self.head(self.enc(tok)[:, 0])

    class CNN1D(nn.Module):
        def __init__(self, shape, out, channels=(32, 64), kernel=5, dropout=0.1):
            super().__init__()
            t, f = shape
            blocks, c = [], f
            for ch in channels:
                blocks += [nn.Conv1d(c, ch, kernel, padding=kernel // 2), nn.BatchNorm1d(ch), nn.GELU(), nn.Dropout(dropout)]
                c = ch
            self.body = nn.Sequential(*blocks)
            self.head = nn.Linear(c, out)

        def forward(self, x):
            return self.head(self.body(x.transpose(1, 2)).mean(dim=-1))

    class Recurrent(nn.Module):
        def __init__(self, shape, out, cell="lstm", hidden=64, layers=1, bidirectional=False, dropout=0.1):
            super().__init__()
            t, f = shape
            rnn = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cell]
            self.rnn = rnn(f, hidden, num_layers=layers, batch_first=True, bidirectional=bidirectional,
                           dropout=dropout if layers > 1 else 0.0)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(hidden * (2 if bidirectional else 1), out)

        def forward(self, x):
            y, _ = self.rnn(x)
            return self.head(self.drop(y[:, -1]))

    class SeqTransformer(nn.Module):
        def __init__(self, shape, out, d_model=64, heads=4, layers=2, ff=128, dropout=0.1):
            super().__init__()
            t, f = shape
            self.inp = nn.Linear(f, d_model)
            self.pos = nn.Parameter(torch.zeros(1, t, d_model))
            layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, out))

        def forward(self, x):
            return self.head(self.enc(self.inp(x) + self.pos[:, : x.shape[1]]).mean(dim=1))

    class CNN2D(nn.Module):
        def __init__(self, shape, out, channels=(32, 64, 128), dropout=0.2):
            super().__init__()
            c = shape[0]
            blocks = []
            for ch in channels:
                blocks += [nn.Conv2d(c, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(), nn.MaxPool2d(2) if ch != channels[-1] else nn.Identity()]
                c = ch
            self.body = nn.Sequential(*blocks)
            self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c, out))

        def forward(self, x):
            return self.head(nn.functional.adaptive_avg_pool2d(self.body(x), 1))

    _REGISTRY.update({
        "mlp": mlp, "ft_transformer": FTTransformer, "cnn1d": CNN1D,
        "rnn": lambda s, o, **p: Recurrent(s, o, cell="rnn", **p), "lstm": lambda s, o, **p: Recurrent(s, o, cell="lstm", **p),
        "gru": lambda s, o, **p: Recurrent(s, o, cell="gru", **p), "transformer": SeqTransformer, "cnn2d": CNN2D,
    })


COMPATIBLE = {"tabular": {"mlp", "ft_transformer"}, "sequence": {"cnn1d", "rnn", "lstm", "gru", "transformer"}, "image": {"cnn2d"}}
