"""Independent, zero-start corrections to frozen M1 local logits."""

from __future__ import annotations

import hashlib
import math

import numpy as np
import torch
from torch import nn


class LocalFusionHead(nn.Module):
    """Adjusts the four frozen M1 logits using image features and optional graph features."""

    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(1024 + 256, 128)
        self.activation = nn.GELU()
        self.correction = nn.Linear(128, 4)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    def forward(self, x, base_logits, g=None):
        if x.ndim != 2 or x.shape[1] != 1024 or base_logits.shape != (len(x), 4):
            raise ValueError("Expected 1024D M1 representation and four frozen logits")
        if g is None:
            g = x.new_zeros((len(x), 256))
        if g.shape != (len(x), 256):
            raise ValueError("Expected frozen 256D teacher vector")
        combined = torch.cat((x.detach(), g.detach()), dim=1)
        return base_logits.detach() + self.correction(self.activation(self.hidden(combined)))


def create_head(seed):
    """CPU initialization is identical across encoders/arms and preserves RNG."""
    if type(seed) is not int or seed < 0:
        raise ValueError("Head seed must be a nonnegative integer")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        return LocalFusionHead()


def state_sha(model):
    result = hashlib.sha256()
    for name, value in model.state_dict().items():
        array = value.detach().cpu().contiguous().numpy()
        result.update(name.encode("utf-8"))
        result.update(str(array.shape).encode("ascii"))
        result.update(array.tobytes(order="C"))
    return result.hexdigest()


def grouped_forward(models, x, base_logits, graphs):
    """Batched GEMM, with distinct Parameters and optimizer state for every head.

    Image and graph projections are split to avoid K copies of the 1280D input.
    Stacking parameters retains each model's independent autograd leaves.
    """
    if not models or len(models) != len(graphs):
        raise ValueError("One graph input is required per independent head")
    if x.ndim == 2:
        if x.shape[1] != 1024 or base_logits.shape != (len(x), 4):
            raise ValueError("Invalid shared frozen image inputs")
        inputs, frozen_logits, rows = x.detach().unsqueeze(0), base_logits.detach().unsqueeze(0), len(x)
    elif x.ndim == 3:
        if x.shape[0] != len(models) or x.shape[2] != 1024 or base_logits.shape != (*x.shape[:2], 4):
            raise ValueError("Invalid seed-specific frozen image inputs")
        inputs, frozen_logits, rows = x.detach(), base_logits.detach(), x.shape[1]
    else:
        raise ValueError("Image inputs must be a shared or per-head batch")
    hidden_weights = torch.stack([model.hidden.weight for model in models])
    hidden_bias = torch.stack([model.hidden.bias for model in models])
    image_terms = torch.matmul(inputs, hidden_weights[:, :, :1024].transpose(1, 2))
    graph_batch = torch.stack([
        x.new_zeros((rows, 256)) if graph is None else graph.detach()
        for graph in graphs
    ])
    if graph_batch.shape != (len(models), rows, 256):
        raise ValueError("Invalid grouped frozen graph inputs")
    hidden = torch.nn.functional.gelu(
        image_terms + torch.bmm(graph_batch, hidden_weights[:, :, 1024:].transpose(1, 2))
        + hidden_bias[:, None, :]
    )
    correction_weights = torch.stack([model.correction.weight for model in models])
    correction_bias = torch.stack([model.correction.bias for model in models])
    return frozen_logits + torch.bmm(
        hidden, correction_weights.transpose(1, 2)
    ) + correction_bias[:, None, :]


def make_optimizer(model, fit):
    matrices, other = [], []
    devices = set()
    for parameter in model.parameters():
        devices.add(parameter.device.type)
        (matrices if parameter.ndim >= 2 else other).append(parameter)
    if devices not in ({"cpu"}, {"cuda"}):
        raise ValueError("Each independent optimizer requires one CPU or CUDA parameter device")
    return torch.optim.AdamW(
        [{"params": matrices, "weight_decay": float(fit["weight_decay_matrix_only"])},
         {"params": other, "weight_decay": 0.0}],
        lr=float(fit["lr_initial"]), betas=tuple(fit["betas"]), eps=float(fit["eps"]),
        foreach=False, fused=devices == {"cuda"},
    )


def validate_gradients(models):
    """One fused foreach norm guard for the entire independent head group.

    Infinity norm detects nonfinite gradients without sum-of-squares overflow.
    This reads gradients only: no clipping and no parameter/optimizer coupling.
    """
    gradients = [parameter.grad for model in models for parameter in model.parameters()
                 if parameter.grad is not None]
    if not gradients:
        raise ValueError("No trainable-head gradients were produced")
    return torch.nn.utils.get_total_norm(
        gradients, norm_type=math.inf, error_if_nonfinite=True, foreach=True,
    )


def learning_rate(step, total_steps, initial, final):
    if not 0 <= step < total_steps:
        raise ValueError("Update number is outside the fixed training plan")
    fraction = 0.0 if total_steps == 1 else step / (total_steps - 1)
    return float(final + 0.5 * (initial - final) * (1 + math.cos(math.pi * fraction)))


def epoch_order(rows, seed, epoch):
    if rows < 1 or epoch < 1:
        raise ValueError("Positive row count and one-based epoch required")
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(epoch)])).permutation(rows)


def order_sha(order):
    return hashlib.sha256(np.asarray(order, dtype="<i8").tobytes(order="C")).hexdigest()


def training_weights(labels, wsi_ids):
    labels, wsi_ids = np.asarray(labels), np.asarray(wsi_ids)
    if (labels.ndim != 1 or labels.shape != wsi_ids.shape or not len(labels)
            or labels.dtype.kind not in "iu" or labels.min() < 0 or labels.max() > 3):
        raise ValueError("Invalid TRAIN labels/WSI registry")
    weights = np.empty(len(labels), dtype=np.float64)
    for class_id in range(4):
        rows = np.flatnonzero(labels == class_id)
        if not len(rows):
            raise ValueError("Every local class is required in TRAIN")
        _, inverse, counts = np.unique(wsi_ids[rows], return_inverse=True, return_counts=True)
        weights[rows] = len(labels) / (4.0 * len(counts) * counts[inverse])
    return weights.astype(np.float32)
