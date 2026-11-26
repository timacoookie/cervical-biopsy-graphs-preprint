"""Integer class-by-slide confusion counts for graph teacher validation."""
import math
import numpy as np
from .schema import CLASSES as LABELS
from .metrics import confusion_metrics

def prepare_groups(groups, train_size):
    """Validate full split coverage and establish the reference RNG ordering."""
    if train_size <= 0 or set(groups) != set(LABELS):
        raise ValueError("A nonempty split and all four classes are required")
    ordered = []
    for label in LABELS:
        slides = groups[label]
        if not slides:
            raise ValueError(f"No slides for {label}")
        rows = []
        for wsi in sorted(slides):
            raw = np.asarray(slides[wsi])
            if (raw.ndim != 1 or not raw.size or raw.dtype.kind not in "iu"
                    or raw.min() < 0 or raw.max() >= train_size):
                raise ValueError(f"Invalid split ordinals for {label}/{wsi}")
            rows.append(np.sort(raw.astype(np.int64, copy=False)))
        ordered.append(tuple(rows))
    addresses = np.concatenate([row for slides in ordered for row in slides])
    if (addresses.size != train_size
            or not np.array_equal(np.sort(addresses), np.arange(train_size))):
        raise ValueError("Missing or duplicated split ordinal")
    return tuple(ordered)




class GroupIndex:
    """Compact split-ordinal lookup constructed from fully validated groups."""

    def __init__(self, groups, size):
        ordered = prepare_groups(groups, size)
        self.size = size
        self.labels = np.empty(size, dtype=np.int8)
        self.group_ids = np.empty(size, dtype=np.int32)
        self.rows = []
        for class_id, (label, slides) in enumerate(zip(LABELS, ordered, strict=True)):
            for wsi, addresses in zip(sorted(groups[label]), slides, strict=True):
                group_id = len(self.rows)
                self.rows.append((class_id, label, wsi, addresses))
                self.labels[addresses] = class_id
                self.group_ids[addresses] = group_id

    def validate(self, addresses, labels):
        addresses = np.asarray(addresses)
        labels = np.asarray(labels)
        if (addresses.ndim != 1 or addresses.dtype.kind not in "iu"
                or labels.shape != addresses.shape or labels.dtype.kind not in "iu"
                or not addresses.size or addresses.min() < 0
                or addresses.max() >= self.size):
            raise ValueError("Invalid actual batch addresses or labels")
        addresses = addresses.astype(np.int64, copy=False)
        if not np.array_equal(labels, self.labels[addresses]):
            raise ValueError("Actual batch labels differ from indexed split ordinals")
        return addresses


class ValidationMetrics:
    """Integer prediction counts per (true class, WSI), FP64 weighting at end."""

    def __init__(self, groups, valid_size):
        self.index = GroupIndex(groups, valid_size)
        self.seen = np.zeros(valid_size, dtype=np.bool_)
        self.group_predictions = np.zeros((len(self.index.rows), 4), dtype=np.int64)
        self.loss_sum = 0.0

    def update(self, addresses, labels, predictions, loss_sum):
        addresses = self.index.validate(addresses, labels)
        predictions = np.asarray(predictions)
        if (predictions.shape != addresses.shape or predictions.dtype.kind not in "iu"
                or predictions.min() < 0 or predictions.max() >= 4):
            raise ValueError("Invalid VALID predictions")
        if np.unique(addresses).size != addresses.size or self.seen[addresses].any():
            raise ValueError("Duplicate VALID split ordinal")
        loss_sum = float(loss_sum)
        if not math.isfinite(loss_sum) or loss_sum < 0:
            raise ValueError("Invalid VALID CE")
        np.add.at(self.group_predictions,
                  (self.index.group_ids[addresses], predictions.astype(np.int64)), 1)
        self.seen[addresses] = True
        self.loss_sum += loss_sum

    def finish(self):
        if not self.seen.all():
            raise ValueError("Incomplete VALID coverage")
        confusion = np.zeros((4, 4), dtype=np.int64)
        balanced = np.zeros((4, 4), dtype=np.float64)
        slide_counts = np.bincount([row[0] for row in self.index.rows], minlength=4)
        if (slide_counts == 0).any():
            raise ValueError("Missing expected VALID true class")
        for group_id, (class_id, _, _, addresses) in enumerate(self.index.rows):
            counts = self.group_predictions[group_id]
            if int(counts.sum()) != len(addresses):
                raise ValueError("VALID class/WSI coverage mismatch")
            confusion[class_id] += counts
            balanced[class_id] += counts / (4.0 * slide_counts[class_id] * len(addresses))
        weighted_f1, _ = confusion_metrics(balanced)
        f1, recall = confusion_metrics(confusion)
        return {
            "balanced_macro_f1": float(weighted_f1.mean()),
            "balanced_f1_per_class": weighted_f1.tolist(),
            "balanced_confusion_matrix": balanced.tolist(),
            "macro_f1": float(f1.mean()), "f1_per_class": f1.tolist(),
            "confusion_matrix": confusion.tolist(),
            "recall_per_class": recall.tolist(),
            "support_per_class": confusion.sum(axis=1).tolist(),
            "mean_ce": self.loss_sum / self.index.size,
            "unique_windows": int(np.count_nonzero(self.seen)),
            "coverage_exactly_once": True,
        }
