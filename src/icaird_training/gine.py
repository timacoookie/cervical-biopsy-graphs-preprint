"""GINE graph teacher with TRAIN-standardized features and density."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch_geometric.nn import GINEConv, global_max_pool, global_mean_pool

MODEL_CONTRACT = {
    "teacher": "GINE",
    "layers": 2,
    "width": 128,
    "projection_width": 256,
    "feature_dropout": 0.1,
    "edge_dim": 1,
    "eps": 0,
    "train_eps": False,
    "pool": ["mean", "max"],
}


def validate_model_batch(batch):
    """Validate a compact batch on CPU, before asynchronous device transfer.

    Full tensor comparisons are intentionally outside ``forward``: performing
    them on CUDA for every batch would synchronize the device each time.
    """
    fields = ("x", "edge_index", "edge_attr", "batch", "ptr", "density")
    if any(batch[name].device.type != "cpu" for name in fields):
        raise ValueError("Validate batch tensors on CPU before device transfer")
    x, edge_index, edge_attr = (batch[name] for name in fields[:3])
    assignment, ptr, density = (batch[name] for name in fields[3:])
    if x.ndim != 2 or x.shape[1] != 3 or x.dtype != torch.float32:
        raise ValueError("Expected FP32 standardized x[N,3]")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("Expected edge_index[2,2E]")
    if edge_index.dtype != torch.int64 or edge_attr.dtype != torch.float32:
        raise ValueError("Expected int64 arcs and FP32 edge attributes")
    if edge_attr.shape != (edge_index.shape[1], 1):
        raise ValueError("Expected aligned edge_attr[2E,1]")
    if (ptr.ndim != 1 or ptr.dtype != torch.int64 or ptr.numel() < 2
            or ptr[0] != 0 or ptr[-1] != x.shape[0]
            or torch.any(ptr[1:] <= ptr[:-1])):
        raise ValueError("ptr must describe nonempty complete graphs")
    n_graphs = ptr.numel() - 1
    expected = torch.repeat_interleave(torch.arange(n_graphs), ptr.diff())
    if assignment.dtype != torch.int64 or not torch.equal(assignment, expected):
        raise ValueError("batch assignments disagree with ptr")
    if density.shape not in {(n_graphs,), (n_graphs, 1)}:
        raise ValueError("Expected one density for every graph")
    if density.dtype != torch.float64:
        raise ValueError("Density must retain FP64 until standardization")
    if not all(torch.isfinite(value).all() for value in (x, edge_attr, density)):
        raise ValueError("Nonfinite model inputs")
    if edge_index.numel():
        if edge_index.min() < 0 or edge_index.max() >= x.shape[0]:
            raise ValueError("Arc outside the node address space")
        if not torch.equal(assignment[edge_index[0]], assignment[edge_index[1]]):
            raise ValueError("Arc crosses a graph boundary")


class GINEClassifier(nn.Module):
    """Two GINE layers and mean/max/density pooling; four local classes."""

    def __init__(self, science, model_config):
        super().__init__()
        if model_config != MODEL_CONTRACT:
            raise ValueError("Expected the L2-H128 GINE architecture")
        mean, std = float(science["density_mean"]), float(science["density_std"])
        if (science.get("density_fit") != "ALL_TRAIN_unweighted_windows_ddof0"
                or not math.isfinite(mean) or not math.isfinite(std) or std <= 0):
            raise ValueError("Invalid frozen ALL_TRAIN density scaler")
        self.register_buffer("density_mean", torch.tensor(mean, dtype=torch.float64))
        self.register_buffer("density_std", torch.tensor(std, dtype=torch.float64))
        self.input_projection = nn.Linear(3, 128)
        self.convolutions = nn.ModuleList([
            GINEConv(
                nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 128)),
                edge_dim=1, eps=0.0, train_eps=False, aggr="add",
            )
            for _ in range(2)
        ])
        self.normalizations = nn.ModuleList([nn.LayerNorm(128) for _ in range(2)])
        self.activations = nn.ModuleList([nn.GELU() for _ in range(2)])
        self.dropouts = nn.ModuleList([nn.Dropout(0.1) for _ in range(2)])
        self.projection = nn.Sequential(nn.Linear(257, 256), nn.GELU())
        self.classifier = nn.Linear(256, 4)

    def normalize_density(self, density, *, dtype):
        if density.dtype != torch.float64:
            raise ValueError("Density must be standardized in FP64")
        # This operation precedes the explicit cast to the pooled feature dtype.
        return ((density.reshape(-1, 1) - self.density_mean)
                / self.density_std).to(dtype=dtype)

    def forward(self, batch, *, return_embedding=False):
        x, arcs, edges = batch["x"], batch["edge_index"], batch["edge_attr"]
        if x.dtype != torch.float32 or edges.dtype != torch.float32:
            raise ValueError("GINE requires FP32 node/edge features")
        n_graphs = batch["ptr"].numel() - 1
        x = self.input_projection(x)
        for convolution, norm, activation, dropout in zip(
            self.convolutions, self.normalizations, self.activations, self.dropouts,
            strict=True,
        ):
            # GINEConv retains its internal message ReLU. No extra residual,
            # self-loop creation, arc duplication, or topology inference.
            x = dropout(activation(norm(convolution(x, arcs, edges))))
        pooled = torch.cat([
            global_mean_pool(x, batch["batch"], size=n_graphs),
            global_max_pool(x, batch["batch"], size=n_graphs),
            self.normalize_density(batch["density"], dtype=x.dtype),
        ], dim=1)
        embedding = self.projection(pooled)
        logits = self.classifier(embedding)
        return (logits, embedding) if return_embedding else logits
