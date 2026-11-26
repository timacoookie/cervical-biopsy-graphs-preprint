"""Common residual adapters, identity M0 and the supervised morphology teacher."""

from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn

from .adapter import M1, MODES
from .schema import TARGETS


class IdentityFeatures(nn.Module):
    """M0 has no trainable parameters, classifier or optimizer state."""

    mode = "M0"

    def encode(self, z):
        if z.ndim != 2 or z.shape[1] != 1024:
            raise ValueError("M0 expects saved CLS vectors [N,1024]")
        return z

    def forward(self, z):
        return self.encode(z)

    @torch.inference_mode()
    def apply_features(self, vectors, *, batch_size, device=None):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        target = torch.device("cpu") if device is None else torch.device(device)
        for start in range(0, len(vectors), batch_size):
            z = torch.as_tensor(np.array(vectors[start:start + batch_size], copy=True),
                                dtype=torch.float32, device=target)
            yield self.encode(z).cpu().numpy()


class HintAdapter(M1):
    """Exactly M1's common initialization; M3 adds an isolated-RNG projector."""

    def __init__(self, mode):
        if mode not in MODES or mode in {"M0", "M1"}:
            raise ValueError(f"Not a hinted adapter mode: {mode!r}")
        super().__init__(mode="M1")
        self.mode = mode
        if mode.startswith("M3-"):
            # Copy the post-common CPU stream, then restore it. Restarting at
            # the original seed would duplicate the equally shaped down layer.
            # The CPU factory creates CPU parameters; no CUDA RNG is touched.
            with torch.random.fork_rng(devices=[]):
                self.projector = nn.Linear(1024, 256, bias=True)


def teacher_for_mode(mode):
    if mode not in MODES:
        raise ValueError(f"Unknown adapter mode: {mode!r}")
    if mode in {"M0", "M1"}:
        return None
    return "mlp15" if mode == "M2" else mode.rsplit("-", 1)[1].lower()


def create_hint_model(seed, *, mode, hint_source=None):
    """Match create_model's seed and common parameter construction exactly."""
    if type(seed) is not int or seed < 0:
        raise ValueError("model_seed must be a nonnegative integer")
    teacher = teacher_for_mode(mode)
    if hint_source is not None and hint_source != teacher:
        raise ValueError(f"Hint source {hint_source!r} differs from {teacher!r}")
    if mode == "M0":
        return IdentityFeatures()
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if mode == "M1":
        return M1()
    return HintAdapter(mode)


class MorphologyMLP(nn.Module):
    """All canonical 15 morphometrics; frozen TRAIN z-score is checkpointed."""

    mode = "MLP15"
    feature_names = TARGETS
    embedding_point = "256D_after_last_GELU_before_head"

    def __init__(self, mean, scale):
        super().__init__()
        mean = torch.as_tensor(mean, dtype=torch.float64).detach().clone()
        scale = torch.as_tensor(scale, dtype=torch.float64).detach().clone()
        if len(TARGETS) != 15 or mean.shape != (15,) or scale.shape != (15,):
            raise ValueError("MLP15 needs the canonical 15-column TRAIN scaler")
        if not bool(torch.isfinite(mean).all() & torch.isfinite(scale).all()
                    & (scale > 0).all()):
            raise ValueError("MLP15 scaler must be finite with positive scales")
        self.register_buffer("input_mean", mean)
        self.register_buffer("input_scale", scale)
        self.first = nn.Linear(15, 128, bias=True)
        self.norm = nn.LayerNorm(128, eps=1e-5, elementwise_affine=True)
        self.activation = nn.GELU(approximate="none")
        self.dropout = nn.Dropout(p=0.1)
        self.second = nn.Linear(128, 256, bias=True)
        self.head = nn.Linear(256, 4, bias=True)

    def encode(self, x):
        if x.ndim != 2 or x.shape[1] != len(TARGETS):
            raise ValueError("MLP15 expects canonical morphometrics [N,15]")
        x = ((x.double() - self.input_mean) / self.input_scale).float()
        x = self.dropout(self.activation(self.norm(self.first(x))))
        return self.activation(self.second(x))

    def logits(self, x):
        return self.head(self.encode(x))

    def forward(self, x):
        return self.logits(x)


def morphology_model(seed, mean, scale):
    if type(seed) is not int or seed < 0:
        raise ValueError("model_seed must be a nonnegative integer")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return MorphologyMLP(mean, scale)
