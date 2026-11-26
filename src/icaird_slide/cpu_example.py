"""Predict a nonempty and an empty synthetic window bag with fixed weights."""

import io
import json
import math

import numpy as np
import torch
from torch import nn

from .inference import _predict_slide
from .statistics import canonical_sha


class DemoHead(nn.Module):
    """One projected feature and four fixed class heads for streaming attention."""

    def __init__(self):
        super().__init__()
        self.register_buffer("attention_weights", torch.tensor([0., 0., 1., 0.]))
        self.classifiers = nn.ModuleList(nn.Linear(1, 1, bias=False) for _ in range(4))
        self.requires_grad_(False)
        for classifier, weight in zip(self.classifiers, (0., 0., math.log(2), 0.), strict=True):
            classifier.weight.fill_(weight)

    def attention_net(self, windows):
        return windows[:, 1:2] * self.attention_weights, windows[:, :1]


def main():
    features = np.zeros((2, 1024), dtype=np.float32)
    features[1, :2] = [4., math.log(3)]
    head = DemoHead().eval()
    run = {"run_id": "demo/M0", "encoder": "demo"}
    bags = (
        ("two-windows", "COMPLETE", ["window-1", "window-2"], features),
        ("empty", "NO_TISSUE", [], None),
    )
    stream = io.StringIO()
    for slide, status, window_ids, values in bags:
        binding = {"n_windows": len(window_ids), "status": status, "S_sha256": canonical_sha(window_ids)}
        _predict_slide(
            stream, slide, binding, {"demo": values}, {"demo/M0": [run]}, {"demo/M0": head},
            adapters={}, resident=True, device="cpu", runtime={"clam_block_rows": 1},
        )

    complete, empty = map(json.loads, stream.getvalue().splitlines())
    if (complete["wsi"], complete["status"], complete["n_windows"], complete["predicted"]) != (
        "two-windows", "COMPLETE", 2, 2
    ):
        raise ValueError(f"Unexpected result for the two-window bag: {complete}")
    # High-grade attention weights are 1:3. The pooled feature is 3, so its logit is ln(8).
    np.testing.assert_allclose(complete["probabilities"], np.array([1, 1, 8, 1]) / 11,
                               rtol=0, atol=1e-6)
    if (empty["wsi"], empty["status"], empty["n_windows"], empty["probabilities"], empty.get("predicted")) != (
        "empty", "NO_TISSUE", 0, None, None
    ):
        raise ValueError(f"Unexpected result for the empty bag: {empty}")

    for row in (complete, empty):
        probabilities = row["probabilities"]
        if probabilities is not None:
            probabilities = [round(p, 6) for p in probabilities]
        print(f"{row['wsi']} {row['status']} windows={row['n_windows']} "
              f"class={json.dumps(row.get('predicted'))} probabilities={json.dumps(probabilities)}")


if __name__ == "__main__":
    main()
