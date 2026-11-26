"""Pinned native CLAM-MB with explicit small-bag and disjoint-tie rules."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .io import sha256_file

MODEL_CONTRACT = {
    "name": "CLAM_MB", "size": "small", "input_dim": 1024, "n_classes": 4,
    "gate": True, "dropout": 0.0, "subtyping": True, "k_sample": 8,
    "feature_normalization": "none", "instance_loss": "cross_entropy_mean",
    "instance_normalization": "mean_of_four_class_branch_means",
    "instance_ties": "stable_descending_patch_order_disjoint_ends",
}
OPTIMIZER_CONTRACT = {
    "name": "Adam", "lr": 0.0002, "weight_decay": 0.00001,
    "betas": [0.9, 0.999], "eps": 1e-8,
}


def native_class(settings):
    """Load only the authenticated local architecture, not its train/TEST CLI."""
    native = settings["native"]
    path = Path(native["repository"]) / "models" / "model_clam.py"
    if path.is_symlink() or sha256_file(path) != native["model_sha256"]:
        raise ValueError("Native CLAM model source SHA differs")
    name = "_clam_wsi_native_" + native["model_sha256"]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ValueError("Cannot resolve the pinned native CLAM implementation")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    return sys.modules[name].CLAM_MB


def instance_indices(attention, k=8):
    """Stable whole-bag ranking; no attention perturbation or overlap at ties."""
    scores = attention.reshape(-1)
    if len(scores) < 2 * k:
        raise ValueError("Disjoint CLAM top/bottom groups require at least 2*k patches")
    order = torch.argsort(scores, descending=True, stable=True)
    # Reverse the lower end to retain native ascending-score bottom order for
    # distinct scores. At ties, canonical patch order fixes both endpoints.
    return order[:k], order[-k:].flip(0)


def create_model(settings, seed):
    if settings["science"]["model"] != MODEL_CONTRACT:
        raise ValueError("CLAM model contract differs from the declared basic configuration")
    if type(seed) is not int or seed < 0:
        raise ValueError("CLAM seed must be a nonnegative integer")
    base = native_class(settings)

    class DisjointCLAM(base):
        def loss_targets(self, device, label):
            # Technical constants only: no buffers/parameters or RNG changes.
            # Keep separate entries if a caller moves the same model later.
            cached = self.__dict__.setdefault("_loss_targets", {})
            key = torch.device(device)
            if key not in cached:
                with torch.inference_mode(False), torch.no_grad():
                    positive = self.create_positive_targets(self.k_sample, key)
                    negative = self.create_negative_targets(self.k_sample, key)
                    cached[key] = (tuple(torch.tensor([value], dtype=torch.long, device=key)
                                         for value in range(self.n_classes)),
                                   torch.cat((positive, negative)), negative)
            labels, inside, outside = cached[key]
            return labels[label], inside, outside

        def inst_eval(self, attention, features, classifier):
            positive, negative = instance_indices(attention, self.k_sample)
            targets = torch.cat((
                self.create_positive_targets(self.k_sample, features.device),
                self.create_negative_targets(self.k_sample, features.device),
            ))
            instances = torch.cat((features[positive], features[negative]))
            logits = classifier(instances)
            return self.instance_loss_fn(logits, targets), logits.argmax(1), targets

        def inst_eval_out(self, attention, features, classifier):
            positive, _negative = instance_indices(attention, self.k_sample)
            targets = self.create_negative_targets(self.k_sample, features.device)
            logits = classifier(features[positive])
            return self.instance_loss_fn(logits, targets), logits.argmax(1), targets

        def forward(self, h, label=None, instance_eval=False, return_features=False,
                    attention_only=False):
            if h.ndim != 2 or h.shape[1] != 1024 or h.shape[0] < 1:
                raise ValueError("CLAM requires a nonempty whole WSI bag [N,1024]")
            if h.dtype != torch.float32:
                raise ValueError("CLAM features must be FP32 without additional normalization")
            return super().forward(
                h, label=label, instance_eval=instance_eval and len(h) >= 16,
                return_features=return_features, attention_only=attention_only,
            )

        def loss_forward(self, h, label, *, instance_eval=False):
            """Native arithmetic without unused CPU instance diagnostics.

            The public forward above remains the native diagnostic interface.
            Preserve the four-class accumulation, stable selections, GEMMs and
            classifier assignment order; only discarded host observations go.
            """
            if h.ndim != 2 or h.shape[1] != 1024 or h.shape[0] < 1:
                raise ValueError("CLAM requires a nonempty whole WSI bag [N,1024]")
            if h.dtype != torch.float32:
                raise ValueError("CLAM features must be FP32 without additional normalization")
            if type(label) is not int or not 0 <= label < self.n_classes:
                raise ValueError("A whole WSI requires one official four-class label")
            raw, projected = self.attention_net(h)
            raw = torch.transpose(raw, 1, 0)
            attention = F.softmax(raw, dim=1)
            extra = {}
            if instance_eval and len(h) >= 16:
                _target, inside, outside = self.loss_targets(h.device, label)
                total_instance_loss = 0.0
                for index, classifier in enumerate(self.instance_classifiers):
                    positive, negative = instance_indices(attention[index], self.k_sample)
                    if index == label:
                        instances = torch.cat((projected[positive], projected[negative]))
                        targets = inside
                    else:
                        instances, targets = projected[positive], outside
                    instance_loss = self.instance_loss_fn(classifier(instances), targets)
                    total_instance_loss += instance_loss
                total_instance_loss /= len(self.instance_classifiers)
                extra["instance_loss"] = total_instance_loss
            pooled = torch.mm(attention, projected)
            # Native allocates these four overwritten values on CPU first.
            logits = pooled.new_empty((1, self.n_classes))
            for index in range(self.n_classes):
                logits[0, index] = self.classifiers[index](pooled[index])
            probabilities = F.softmax(logits, dim=1)
            return logits, probabilities, None, raw, extra

    # Initialization is independent of branch order, encoder and global RNG.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = DisjointCLAM(
            gate=True, size_arg="small", dropout=0.0, k_sample=8, n_classes=4,
            instance_loss_fn=nn.CrossEntropyLoss(reduction="mean"),
            subtyping=True, embed_dim=1024,
        )
    return model


def make_optimizer(model, settings):
    if settings["science"]["optimizer"] != OPTIMIZER_CONTRACT:
        raise ValueError("CLAM requires the declared unweighted Adam configuration")
    return torch.optim.Adam(
        model.parameters(), lr=0.0002, weight_decay=0.00001, betas=(0.9, 0.999), eps=1e-8,
    )


def objective(model, features, label, *, instance=True, diagnostics=False):
    """Native basic objective; each small bag receives full, unscaled slide CE."""
    if type(label) is not int or not 0 <= label < 4:
        raise ValueError("A whole WSI requires one official four-class label")
    fast = callable(getattr(model, "loss_forward", None)) and not diagnostics
    target = (model.loss_targets(features.device, label)[0] if fast else
              torch.tensor([label], dtype=torch.long, device=features.device))
    active = bool(instance and len(features) >= 16)
    if fast:
        logits, probabilities, _native_prediction, _attention, extra = model.loss_forward(
            features, label, instance_eval=active)
    else:
        logits, probabilities, _native_prediction, _attention, extra = model(
            features, label=target, instance_eval=active)
    slide_ce = F.cross_entropy(logits, target, reduction="mean")
    inst_loss = extra["instance_loss"] if active else slide_ce.new_zeros(())
    loss = 0.7 * slide_ce + 0.3 * inst_loss if active else slide_ce
    return {
        "logits": logits, "probabilities": probabilities,
        "prediction": logits.argmax(dim=1), "slide_ce": slide_ce,
        "instance_loss": inst_loss, "total_loss": loss, "instance_enabled": active,
        "small_bag": len(features) < 16,
    }
