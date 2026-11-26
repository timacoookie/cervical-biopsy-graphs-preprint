"""Paired, whole-WSI statistics for the fixed direct-fusion comparison.

Metrics are computed per head before any averaging. The shared image-only
head enters both teacher contrasts; it is never refitted or counted as a new
observation. Bootstrap multiplicities operate on complete WSI, including all
of their local classes, and recompute the class/WSI denominators.
"""

from __future__ import annotations

import math

import numpy as np

from .metrics import ValidationMetrics

CONTRASTS = ("own_minus_image_only", "own_minus_donor", "donor_minus_image_only")


def expected_heads(protocol):
    return [
        {"encoder": encoder, "arm": arm, "seed": int(seed),
         "head_id": f"{encoder}/{arm}/{seed}"}
        for encoder in protocol["image_encoders"]
        for arm in protocol["arms_per_encoder"]
        for seed in protocol["head_seeds"]
    ]


def registry_order(records, protocol):
    """Reject extra/duplicate heads; return exact order and missing identities."""
    expected = expected_heads(protocol)
    by_id = {}
    allowed = {row["head_id"]: row for row in expected}
    for record in records:
        key = record.get("head_id")
        if key not in allowed or key in by_id:
            raise ValueError(f"Unexpected or repeated prediction head: {key}")
        if any(record.get(field) != allowed[key][field]
               for field in ("encoder", "arm", "seed")):
            raise ValueError(f"Prediction head metadata differs: {key}")
        by_id[key] = record
    missing = [row["head_id"] for row in expected
               if by_id.get(row["head_id"], {}).get("status") != "COMPLETE"]
    return [by_id[row["head_id"]] for row in expected
            if row["head_id"] in by_id], missing


def _counts(confusions):
    cf = np.asarray(confusions)
    if cf.ndim != 4 or cf.shape[-2:] != (4, 4) or not cf.shape[0] or not cf.shape[1]:
        raise ValueError("Expected a nonempty model-by-WSI stack of 4x4 confusions")
    if cf.dtype.kind not in "iu" or np.any(cf < 0):
        raise ValueError("Per-WSI confusions must be nonnegative integer window counts")
    support = cf.sum(axis=-1)
    if not np.all(support == support[:1]):
        raise ValueError("Heads were not evaluated on the same labelled windows")
    return cf, support[0]


def macro_f1_class_slide(confusions, multiplicity):
    """Reference-compatible balanced F1, including repeated and missing WSI."""
    cf, counts = _counts(confusions)
    mult = np.asarray(multiplicity)
    if mult.shape != (cf.shape[1],) or mult.dtype.kind not in "iu" or np.any(mult < 0):
        raise ValueError("Invalid WSI draw multiplicities")
    copies = mult @ (counts > 0)
    if np.any(copies == 0):
        return np.full(cf.shape[0], np.nan)
    weights = np.divide(mult[:, None], counts,
                        out=np.zeros_like(counts, dtype=np.float64), where=counts > 0)
    weights /= 4.0 * copies[None, :]
    cm = np.einsum("msij,si->mij", cf, weights, optimize=True)
    denominator = cm.sum(axis=-1) + cm.sum(axis=-2)
    diagonal = np.diagonal(cm, axis1=-2, axis2=-1)
    return np.divide(2 * diagonal, denominator, out=np.zeros_like(diagonal),
                     where=denominator > 0).mean(axis=-1)


class StatisticsContext:
    """Reuse fixed-cohort weights and WSI lookup across independent heads."""

    def __init__(self, labels, wsi_ids):
        self.labels, self.wsi_ids = np.asarray(labels), np.asarray(wsi_ids)
        self.metrics = ValidationMetrics(self.labels, self.wsi_ids)
        self.wsi_order, self.inverse = np.unique(self.wsi_ids, return_inverse=True)

    def reset(self, labels, wsi_ids):
        if not np.array_equal(labels, self.labels) or not np.array_equal(wsi_ids, self.wsi_ids):
            raise ValueError("Statistics context differs from the common cohort")
        self.metrics.seen.fill(False)
        for matrix in self.metrics.confusions.values():
            matrix.fill(0)
        self.metrics.losses = dict.fromkeys(self.metrics.confusions, 0.0)
        return self.metrics


def head_statistics(labels, wsi_ids, logits, *, batch_rows=65536, context=None):
    """Streaming ValidationMetrics plus integer per-WSI sufficient statistics."""
    labels, wsi_ids = np.asarray(labels), np.asarray(wsi_ids)
    if batch_rows < 1:
        raise ValueError("batch_rows must be positive")
    if logits.shape != (len(labels), 4):
        raise ValueError("Prediction shape does not cover the complete VALID registry")
    context = StatisticsContext(labels, wsi_ids) if context is None else context
    metrics = context.reset(labels, wsi_ids)
    wsi_order, inverse = context.wsi_order, context.inverse
    cf = np.zeros((len(wsi_order), 4, 4), dtype=np.int64)
    predictions = np.empty(len(labels), dtype=np.uint8)
    for start in range(0, len(labels), batch_rows):
        end = min(start + batch_rows, len(labels))
        addresses = np.arange(start, end, dtype=np.int64)
        values = np.asarray(logits[start:end], dtype=np.float64)
        metrics.update(addresses, values)
        predictions[start:end] = values.argmax(axis=1)
        joint = 16 * inverse[start:end] + 4 * labels[start:end] + predictions[start:end]
        cf += np.bincount(joint, minlength=len(wsi_order) * 16).reshape(-1, 4, 4)
    result = metrics.finish()
    balanced = macro_f1_class_slide(cf[None], np.ones(len(wsi_order), dtype=np.int64))[0]
    difference = abs(balanced - result["macro_f1_class_wsi_equal"])
    if difference > 1e-10:
        raise ValueError(f"Unit-multiplicity ValidationMetrics parity failed: {difference}")
    result["unit_multiplicity_parity_absolute_error"] = float(difference)
    return result, cf, predictions, wsi_order


def _contrast_indices(heads, protocol):
    positions = {row["head_id"]: index for index, row in enumerate(heads)}
    branches, pairs = [], []
    for encoder in protocol["image_encoders"]:
        for teacher in protocol["teachers"]:
            branches.append({"encoder": encoder, "teacher": teacher})
            seed_pairs = []
            for seed in protocol["head_seeds"]:
                image = positions[f"{encoder}/image_only/{seed}"]
                own = positions[f"{encoder}/own_{teacher}/{seed}"]
                donor = positions[f"{encoder}/donor_{teacher}/{seed}"]
                seed_pairs.append(((own, image), (own, donor), (donor, image)))
            pairs.append(seed_pairs)
    return branches, np.asarray(pairs, dtype=np.int64)


def _interval(values, replicates):
    valid = np.isfinite(values)
    count = int(valid.sum())
    enough = count >= math.ceil(0.95 * replicates)
    bounds = np.percentile(values[valid], (2.5, 97.5), method="linear") if enough else (None, None)
    return {"ci_low_pp": None if bounds[0] is None else float(bounds[0]),
            "ci_high_pp": None if bounds[1] is None else float(bounds[1]),
            "valid_replicates": count, "invalid_replicates": replicates - count,
            "interval_status": "DEFINED" if enough else "UNDEFINED_LT_95_PERCENT_VALID",
            "invalid_reason": "A resampled cohort lacks at least one local class"}


def paired_effects(confusions, heads, protocol, *, progress=None):
    """Return fixed-cohort effects and one common, seeded paired WSI bootstrap.

    The returned draws are audit artifacts. Four branch intervals and all
    secondary contrasts are descriptive; only the overall own-image effect is
    primary. Seeds are paired training repetitions, never resampled subjects.
    """
    ordered, missing = registry_order([{**row, "status": "COMPLETE"} for row in heads], protocol)
    if missing or [row["head_id"] for row in ordered] != [row["head_id"] for row in heads]:
        raise ValueError("Complete, canonical head order is required before paired statistics")
    cf, counts = _counts(confusions)
    if len(heads) != cf.shape[0]:
        raise ValueError("Head identities and confusion stack differ")
    point = macro_f1_class_slide(cf, np.ones(cf.shape[1], dtype=np.int64))
    if not np.isfinite(point).all():
        raise ValueError("The fixed VALID cohort must contain all four classes")
    branches, pairs = _contrast_indices(heads, protocol)
    differences = 100.0 * (point[pairs[..., 0]] - point[pairs[..., 1]])
    replicas = int(protocol["bootstrap"]["replicates"])
    if replicas < 1:
        raise ValueError("Bootstrap replicates must be positive")
    rng = np.random.default_rng(int(protocol["bootstrap"]["seed"]))
    slides = cf.shape[1]
    draws = np.empty((replicas, slides), dtype=np.int32)
    for index in range(replicas):
        draws[index] = np.bincount(rng.integers(0, slides, size=slides), minlength=slides)
    copies = draws @ (counts > 0)
    missing_classes = copies == 0
    # One BLAS matrix multiplication on WSI sufficient statistics. Work scales
    # with WSI count; no draw rereads or materializes a window-level cohort.
    fractions = np.divide(cf, counts[None, :, :, None],
                          out=np.zeros(cf.shape, dtype=np.float64),
                          where=counts[None, :, :, None] > 0)
    matrices = (draws @ fractions.transpose(1, 0, 2, 3).reshape(slides, -1)).reshape(
        replicas, len(heads), 4, 4)
    np.divide(matrices, 4.0 * copies[:, None, :, None], out=matrices,
              where=copies[:, None, :, None] > 0)
    denominators = matrices.sum(axis=-1) + matrices.sum(axis=-2)
    diagonals = np.diagonal(matrices, axis1=-2, axis2=-1)
    scores = np.divide(2 * diagonals, denominators, out=np.zeros_like(diagonals),
                       where=denominators > 0).mean(axis=-1)
    scores[missing_classes.any(axis=1)] = np.nan
    values = (100.0 * (scores[:, pairs[..., 0]] - scores[:, pairs[..., 1]])).mean(axis=2)
    if progress is not None:
        progress("bootstrap", replicas, replicas)
    rows, seed_rows = [], []
    for contrast_index, contrast in enumerate(CONTRASTS):
        overall = values[:, :, contrast_index].mean(axis=1)
        rows.append({"scope": "overall", "contrast": contrast, "encoder": "all", "teacher": "all",
                     "primary": contrast_index == 0,
                     "estimate_pp": float(differences[:, :, contrast_index].mean()),
                     **_interval(overall, replicas)})
        for branch_index, branch in enumerate(branches):
            rows.append({"scope": "branch", "contrast": contrast, **branch, "primary": False,
                         "estimate_pp": float(differences[branch_index, :, contrast_index].mean()),
                         **_interval(values[:, branch_index, contrast_index], replicas)})
            for seed_index, seed in enumerate(protocol["head_seeds"]):
                seed_rows.append({**branch, "contrast": contrast, "seed": int(seed),
                                  "difference_pp": float(differences[branch_index, seed_index, contrast_index])})
    summary = {"status": "COMPLETE", "heads": len(heads), "wsis": slides,
               "effects": rows, "paired_seed_differences": seed_rows,
               "head_macro_f1_class_wsi_equal": point.tolist(),
               "bootstrap": {**protocol["bootstrap"], "shared_multiplicities": True,
                             "samples_per_replicate": slides,
                             "invalid_replicates": int(missing_classes.any(axis=1).sum()),
                             "missing_class_counts": missing_classes.sum(axis=0).tolist(),
                             "minimum_valid_fraction": 0.95,
                             "seed_is_not_resampling_unit": True}}
    return summary, {"multiplicities": draws, "branch_effects_pp": values,
                     "missing_classes": missing_classes}


def error_exchange(labels, wsi_ids, predictions, heads, protocol):
    """Descriptive corrected/introduced errors for every paired WSI comparison."""
    labels, wsi_ids, predictions = np.asarray(labels), np.asarray(wsi_ids), np.asarray(predictions)
    if predictions.shape != (len(heads), len(labels)) or wsi_ids.shape != labels.shape:
        raise ValueError("Error-exchange predictions do not cover the common cohort")
    wsi_order, inverse = np.unique(wsi_ids, return_inverse=True)
    branches, pairs = _contrast_indices(heads, protocol)
    records = []
    for branch_index, branch in enumerate(branches):
        for seed_index, seed in enumerate(protocol["head_seeds"]):
            for contrast_index, contrast in enumerate(CONTRASTS):
                first, second = pairs[branch_index, seed_index, contrast_index]
                first_correct, second_correct = predictions[first] == labels, predictions[second] == labels
                masks = {"corrected": first_correct & ~second_correct,
                         "introduced": ~first_correct & second_correct,
                         "both_correct": first_correct & second_correct,
                         "both_wrong": ~first_correct & ~second_correct}
                counts = {key: np.bincount(inverse, weights=value, minlength=len(wsi_order)).astype(np.int64)
                          for key, value in masks.items()}
                for slide_index, wsi in enumerate(wsi_order):
                    records.append({**branch, "seed": int(seed), "contrast": contrast,
                                    "wsi_id": str(wsi),
                                    **{key: int(value[slide_index]) for key, value in counts.items()}})
    return records
