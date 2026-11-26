"""Fit the local image/graph fusion controls and score them on VALID."""
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from .bindings import adapter_binding, best_reference, checked_targets
from .data import Population, checkpoint, config, new_directory, population_receipt, read_matrix, receipt
from .fusion_donors import other_slide_permutation
from .fusion_metrics import StatisticsContext, expected_heads, head_statistics, paired_effects
from .fusion_model import (create_head, epoch_order, grouped_forward, learning_rate, make_optimizer,
                           training_weights, validate_gradients)
from .fusion_scaler import streaming_scale
from .train import batches
from .updates import configure_precision


class FrozenInputs:
    def __init__(self, pop, run, split, encoder, cfg, scales=None):
        self.y, self.wsi = pop.y, pop.wsi
        self.weights = training_weights(pop.y, pop.wsi) if split == "train" else None
        self.donor = other_slide_permutation(pop.wsi, cfg["donor_mapping_seeds"][split])
        features = run / "patch_features" / split / encoder
        self.arrays = {t: read_matrix(run / "targets" / t / f"{split}.npy") for t in cfg["teachers"]}
        if any(a.dtype != np.float32 or a.shape != (len(self.y), 256) for a in self.arrays.values()):
            raise ValueError(f"Expected one float32 256-D teacher vector per {split} P window")
        self.arrays["image"] = read_matrix(features / "M1.npy")
        self.logits = read_matrix(features / "M1_local_logits.npy")
        image = self.arrays["image"]
        if (image.dtype != np.float32 or image.shape != (len(self.y), 1024)
                or self.logits.dtype != np.float32 or self.logits.shape != (len(self.y), 4)):
            raise ValueError(f"Expected one M1 image vector and four logits per {split} P window")
        self.scales = scales if scales is not None else {
            k: streaming_scale(a, floor=cfg["fit"]["scale_floor_replace_with_one"])
            for k, a in self.arrays.items()
        }

    def features(self, key, rows, device):
        stats = self.scales[key]
        x = self.arrays[key][rows].astype(np.float64)
        return torch.from_numpy(((x - stats["mean"]) / stats["scale"]).astype(np.float32)).to(device)

    def packet(self, rows, arms, device):
        graphs = {}
        for arm in arms:
            if arm == "image_only":
                graphs[arm] = None
            else:
                mode, teacher = arm.split("_")
                graphs[arm] = self.features(teacher, rows if mode == "own" else self.donor[rows], device)
        return (self.features("image", rows, device), torch.from_numpy(self.logits[rows]).to(device),
                [graphs[a] for a in arms])


def fusion(cache, run, configs, device):
    configure_precision({"tf32": False})
    cfg = config(configs, "fusion")
    fit, specs = cfg["fit"], expected_heads(cfg)
    arms, size = cfg["arms_per_encoder"], fit["logical_batch"]
    by_head = {}
    source = population_receipt(cache)
    train, valid = (Population(cache, s, source) for s in ("train", "valid"))
    teachers = {t: checked_targets(run, source, configs, t, ("train", "valid"))
                for t in cfg["teachers"]}
    cfg_adapter = config(configs, "adapters")
    files = [f"{split}/{encoder}/{name}.npy" for split in ("train", "valid")
             for encoder in cfg["image_encoders"] for name in ("M1", "M1_local_logits")]
    image = receipt(run / "patch_features", files)["binding"]
    if image["cache"] != source["identity"]:
        raise ValueError("Image features use a different patch registry")
    for encoder in cfg["image_encoders"]:
        binding = adapter_binding(source, cfg_adapter, encoder, "M1", teachers)
        best = best_reference(run / "adapters" / encoder / "M1", binding)
        if image["models"].get(f"{encoder}/M1") != {"binding": binding, "best": best}:
            raise ValueError(f"Fusion features differ from the selected {encoder}/M1 adapter")
    with new_directory(run / "fusion") as out:
        for encoder in cfg["image_encoders"]:
            tr = FrozenInputs(train, run, "train", encoder, cfg)
            va = FrozenInputs(valid, run, "valid", encoder, cfg, tr.scales)
            context = StatisticsContext(va.y, va.wsi)
            steps = (len(tr.y) + size - 1) // size
            jobs = [(seed, arm) for seed in cfg["head_seeds"] for arm in arms]
            models = [create_head(seed).to(device) for seed, _ in jobs]
            opts = [make_optimizer(m, fit) for m in models]
            for epoch in range(1, fit["epochs"] + 1):
                orders = {seed: epoch_order(len(tr.y), seed, epoch) for seed in cfg["head_seeds"]}
                for step, batch in enumerate(batches(len(tr.y), size)):
                    rate = learning_rate((epoch - 1) * steps + step, fit["epochs"] * steps,
                                         fit["lr_initial"], fit["lr_final"])
                    for opt in opts:
                        opt.zero_grad(set_to_none=True)
                        for group in opt.param_groups:
                            group["lr"] = rate
                    packets, truths, weights = {}, {}, {}
                    for seed, order in orders.items():
                        rows = order[batch]
                        packets[seed] = tr.packet(rows, arms, device)
                        truths[seed] = torch.from_numpy(tr.y[rows]).to(device)
                        weights[seed] = torch.from_numpy(tr.weights[rows]).to(device)
                    x = torch.stack([packets[seed][0] for seed, arm in jobs])
                    base = torch.stack([packets[seed][1] for seed, arm in jobs])
                    gs = [packets[seed][2][arms.index(arm)] for seed, arm in jobs]
                    values = grouped_forward(models, x, base, gs)
                    truth = torch.stack([truths[seed] for seed, arm in jobs])
                    weight = torch.stack([weights[seed] for seed, arm in jobs])
                    losses = F.cross_entropy(values.flatten(0, 1), truth.flatten(), reduction="none")
                    weighted = losses.reshape(len(jobs), -1) * weight
                    (weighted.sum(dim=1).sum() / len(batch)).backward()
                    validate_gradients(models)
                    for opt in opts:
                        opt.step()
            logits = np.empty((len(jobs), len(va.y), 4), dtype=np.float32)
            with torch.inference_mode():
                for rows in batches(len(va.y), cfg["validation_batch"]):
                    x, base, gs = va.packet(rows, arms, device)
                    logits[:, rows] = grouped_forward(
                        models, x, base, [gs[arms.index(arm)] for seed, arm in jobs]
                    ).cpu().numpy()
            for (seed, arm), model, predictions in zip(jobs, models, logits, strict=True):
                head = f"{encoder}/{arm}/{seed}"
                dest = out / head
                dest.mkdir(parents=True)
                checkpoint(dest / "final.pt", model, head=head, config=cfg,
                           teacher_targets=teachers, adapter=image["models"][f"{encoder}/M1"])
                _, confusions, _, _ = head_statistics(va.y, va.wsi, predictions, context=context)
                by_head[head] = confusions
        ordered = np.stack([by_head[h["head_id"]] for h in specs])
        summary, _ = paired_effects(ordered, specs, cfg)
        pd.DataFrame(summary["effects"]).to_csv(out / "paired_effects.csv", index=False)
        pd.DataFrame(summary["paired_seed_differences"]).to_csv(out / "paired_seed_differences.csv", index=False)
