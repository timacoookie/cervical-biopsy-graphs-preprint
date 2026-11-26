"""Import-light, explicit architecture contract for the one TC experiment."""

MODEL_SPEC = {
    "type": "TransformerConv",
    "architecture": "TC-L2-H128-H4C32",
    "layers": 2,
    "width": 128,
    "heads": 4,
    "head_channels": 32,
    "edge_dim": 1,
    "concat": True,
    "root_weight": True,
    "beta": False,
    "attention_dropout": 0.0,
    "dropout": 0.1,
    "normalization": "LayerNorm",
    "projection_width": 256,
    "pool": ["mean", "max"],
}


def require_model_spec(spec):
    if spec != MODEL_SPEC:
        raise ValueError("Only the explicit TransformerConv L2/4x32/H128 contract is admitted")
    return spec
