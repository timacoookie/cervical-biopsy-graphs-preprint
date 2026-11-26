"""TransformerConv graph teacher with the shared pooling and density readout."""
import copy
import math
import torch
from torch import nn
from torch_geometric.nn import TransformerConv
from .gine import GINEClassifier
from .tc_spec import MODEL_SPEC, require_model_spec

class TransformerClassifier(GINEClassifier):
    """Two TransformerConv layers; native root, no extra residual or new arcs."""

    def __init__(self, science, model_spec=None):
        nn.Module.__init__(self)
        spec = MODEL_SPEC if model_spec is None else model_spec
        require_model_spec(spec)
        mean, std = float(science["density_mean"]), float(science["density_std"])
        if (science.get("density_fit") != "ALL_TRAIN_unweighted_windows_ddof0"
                or not math.isfinite(mean) or not math.isfinite(std) or std <= 0):
            raise ValueError("Invalid frozen ALL_TRAIN density scaler")
        self.register_buffer("density_mean", torch.tensor(mean, dtype=torch.float64))
        self.register_buffer("density_std", torch.tensor(std, dtype=torch.float64))
        self.input_projection = nn.Linear(3, 128)
        self.convolutions = nn.ModuleList([
            TransformerConv(128, 32, heads=4, concat=True, edge_dim=1,
                            root_weight=True, beta=False, dropout=0.0)
            for _ in range(2)
        ])
        self.normalizations = nn.ModuleList([nn.LayerNorm(128) for _ in range(2)])
        self.activations = nn.ModuleList([nn.GELU() for _ in range(2)])
        self.dropouts = nn.ModuleList([nn.Dropout(0.1) for _ in range(2)])
        self.projection = nn.Sequential(nn.Linear(257, 256), nn.GELU())
        self.classifier = nn.Linear(256, 4)
        self.diagnostic_spec = {**copy.deepcopy(spec), "parameters": sum(p.numel() for p in self.parameters() if p.requires_grad)}
