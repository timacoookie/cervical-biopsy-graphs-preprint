"""Full-cohort classification metrics with global sums and explicit weighting."""

from __future__ import annotations

import numpy as np

from icaird_slide.metrics import confusion_metrics
from .schema import CLASSES as LABELS


def _class_rows(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    support, predicted = matrix.sum(1), matrix.sum(0)
    f1, recall = confusion_metrics(matrix)
    precision = np.divide(np.diag(matrix), predicted, out=np.zeros(4), where=predicted > 0)
    return [{"class": label, "precision": float(precision[c]), "recall": float(recall[c]),
             "f1": float(f1[c]), "support": float(support[c])}
            for c, label in enumerate(LABELS)]


class ValidationMetrics:
    """No partial metric is returned; every fixed VALID address occurs once."""

    def __init__(self, labels, wsi_ids):
        self.labels, self.wsi_ids = np.asarray(labels), np.asarray(wsi_ids)
        if (self.labels.ndim != 1 or not len(self.labels)
                or self.wsi_ids.shape != self.labels.shape
                or self.labels.dtype.kind not in "iu"
                or self.labels.min() < 0 or self.labels.max() > 3):
            raise ValueError("Invalid fixed VALID labels/WSI")
        counts = np.bincount(self.labels, minlength=4)
        if (counts == 0).any():
            raise ValueError("All four fixed VALID classes are required")
        self.class_weights = 1.0 / (4 * counts[self.labels])
        self.wsi_weights = np.empty(len(self.labels), dtype=np.float64)
        for c in range(4):
            rows = np.flatnonzero(self.labels == c)
            _, inverse, group_counts = np.unique(self.wsi_ids[rows], return_inverse=True,
                                                 return_counts=True)
            self.wsi_weights[rows] = 1.0 / (4 * len(group_counts) * group_counts[inverse])
        self.seen = np.zeros(len(self.labels), dtype=np.bool_)
        self.confusions = {name: np.zeros((4, 4), dtype=np.float64)
                           for name in ("raw", "class_equal", "class_wsi_equal")}
        self.losses = dict.fromkeys(self.confusions, 0.0)

    def update(self, addresses, logits, labels=None):
        addresses = np.asarray(addresses)
        logits = np.asarray(logits, dtype=np.float64)
        if (addresses.ndim != 1 or not len(addresses) or addresses.dtype.kind not in "iu"
                or addresses.min() < 0 or addresses.max() >= len(self.labels)
                or np.unique(addresses).size != len(addresses) or self.seen[addresses].any()):
            raise ValueError("Invalid/repeated VALID address")
        truth = self.labels[addresses]
        if labels is not None and not np.array_equal(labels, truth):
            raise ValueError("VALID label differs from fixed registry")
        if logits.shape != (len(addresses), 4) or not np.isfinite(logits).all():
            raise ValueError("Invalid/nonfinite VALID logits")
        shifted = logits - logits.max(axis=1, keepdims=True)
        ce = np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(truth)), truth]
        predicted = logits.argmax(axis=1)
        weights = {"raw": np.ones(len(truth)), "class_equal": self.class_weights[addresses],
                   "class_wsi_equal": self.wsi_weights[addresses]}
        for name, weight in weights.items():
            np.add.at(self.confusions[name], (truth, predicted), weight)
            self.losses[name] += float(np.dot(ce, weight))
        self.seen[addresses] = True

    def finish(self):
        if not self.seen.all():
            raise ValueError("Incomplete VALID cannot select BEST or step scheduler")
        result = {"complete": True, "coverage_exactly_once": True,
                  "windows": len(self.labels), "zero_division": 0,
                  "class_order": list(LABELS)}
        for name, matrix in self.confusions.items():
            f1, _ = confusion_metrics(matrix)
            result[f"macro_f1_{name}"] = float(f1.mean())
            result[f"ce_{name}"] = self.losses[name] / (len(self.labels) if name == "raw" else 1)
            result[f"confusion_{name}"] = (matrix.astype(np.int64).tolist()
                                         if name == "raw" else matrix.tolist())
            result[f"per_class_{name}"] = _class_rows(matrix)
        return result


def evaluate(logits, labels, wsi_ids):
    metrics = ValidationMetrics(labels, wsi_ids)
    metrics.update(np.arange(len(labels)), logits)
    return metrics.finish()
