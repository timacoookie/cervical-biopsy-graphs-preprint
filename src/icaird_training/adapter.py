"""The specified M1 residual feature adapter and temporary local classifier."""

from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn

MODES = ("M0", "M1", "M2", "M3-GINE", "M4-GINE", "M5-GINE",
         "M3-TC", "M4-TC", "M5-TC")


class M1(nn.Module):
    """Consumers use encode() for 1024D features; logits() is diagnostic only."""

    def __init__(self, mode="M1", hint_source=None):
        super().__init__()
        if mode != "M1":
            raise NotImplementedError(f"Mode {mode!r} is not implemented; available: M1")
        if hint_source is not None:
            raise ValueError("M1 has no hint loss and does not consume a hint source")
        self.norm = nn.LayerNorm(1024, eps=1e-5, elementwise_affine=True)
        self.down = nn.Linear(1024, 256, bias=True)
        self.activation = nn.GELU(approximate="none")
        self.up = nn.Linear(256, 1024, bias=True)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.head = nn.Linear(1024, 4, bias=True)

    def encode(self, z):
        if z.ndim != 2 or z.shape[1] != 1024:
            raise ValueError("M1 expects saved CLS vectors [N,1024]")
        return z + self.up(self.activation(self.down(self.norm(z))))

    def logits(self, z):
        return self.head(self.encode(z))

    def forward(self, z):
        return self.logits(z)

    @torch.inference_mode()
    def apply_features(self, vectors, *, batch_size, device=None):
        """Bounded feature API, without modifying the input or exporting a cohort."""
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        target = next(self.parameters()).device if device is None else torch.device(device)
        was_training = self.training
        self.eval()
        try:
            for start in range(0, len(vectors), batch_size):
                z = torch.as_tensor(np.array(vectors[start:start + batch_size], copy=True),
                                    dtype=torch.float32, device=target)
                yield self.encode(z).float().cpu().numpy()
        finally:
            self.train(was_training)


def create_model(seed, *, mode="M1", hint_source=None):
    """Both encoders use exactly this construction order and explicit seed."""
    if type(seed) is not int or seed < 0:
        raise ValueError("model_seed must be a nonnegative integer")
    if mode != "M1":
        from .hint_models import create_hint_model

        return create_hint_model(seed, mode=mode, hint_source=hint_source)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    return M1(mode=mode, hint_source=hint_source)


def make_optimizer(model, settings):
    """Construct AdamW with the configured weight decay groups."""
    if settings["name"] != "AdamW":
        raise ValueError("Only AdamW is implemented")
    if settings["decay_policy"] == "all":
        parameters = list(model.parameters())
    elif settings["decay_policy"] == "exclude_bias_norm":
        decay, exempt = [], []
        for name, parameter in model.named_parameters():
            (exempt if name.endswith(".bias") or name.startswith("norm.") else decay).append(parameter)
        parameters = [{"params": decay, "weight_decay": settings["weight_decay"]},
                      {"params": exempt, "weight_decay": 0.0}]
    else:
        raise ValueError("Unknown AdamW decay_policy")
    return torch.optim.AdamW(
        parameters, lr=settings["lr"], weight_decay=settings["weight_decay"],
        betas=tuple(settings["betas"]), eps=settings["eps"],
        amsgrad=settings["amsgrad"],
    )


def make_scheduler(optimizer, settings):
    if settings["name"] == "none":
        return None
    if settings["name"] != "ReduceLROnPlateau":
        raise ValueError("Unknown scheduler")
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=settings["factor"], patience=settings["patience"],
        threshold=settings["threshold"], threshold_mode=settings["threshold_mode"],
        cooldown=settings["cooldown"], min_lr=settings["min_lr"], eps=settings["eps"],
    )
