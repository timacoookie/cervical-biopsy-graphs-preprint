"""Pure reporting/preparation arithmetic; never fits a probe on the CPU."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

FAMILIES = (
    *(["area"] * 4),
    *(["perimeter"] * 4),
    *(["roundness"] * 4),
    "density",
    "nearest_neighbor",
    "nearest_neighbor",
)
FAMILY_NAMES = tuple(dict.fromkeys(FAMILIES))
TARGET_WEIGHTS = np.array([0.05] * 12 + [0.2, 0.1, 0.1], dtype=np.float64)


def _matrix(values: Any, mask: Any = None) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("Expected a two-dimensional value matrix")
    available = np.ones(values.shape, dtype=bool) if mask is None else np.asarray(
        mask, dtype=bool
    )
    if available.shape != values.shape:
        raise ValueError("Availability shape differs from values")
    if not np.isfinite(values[available]).all():
        raise ValueError("Nonfinite available values; diagnose input binding")
    return values, available


def fit_scaler(
    values: Any,
    mask: Any = None,
    *,
    split: str = "train",
    chunk_size: int = 65536,
    progress=None,
) -> dict[str, Any]:
    """Unweighted population moments, merged with the Chan formula in float64."""
    if split != "train":
        raise ValueError("Scaler fit is permitted only on eligible train")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    values = np.asarray(values)
    if values.ndim != 2:
        raise ValueError("Expected a matrix")
    availability = None if mask is None else np.asarray(mask, dtype=bool)
    if availability is not None and availability.shape != values.shape:
        raise ValueError("Availability shape differs from values")
    count = np.zeros(values.shape[1], dtype=np.int64)
    mean = np.zeros(values.shape[1], dtype=np.float64)
    m2 = np.zeros_like(mean)
    for start in range(0, len(values), chunk_size):
        block = np.asarray(values[start : start + chunk_size], dtype=np.float64)
        present = np.ones(block.shape, dtype=bool) if availability is None else (
            availability[start : start + chunk_size]
        )
        if not np.isfinite(block[present]).all():
            raise ValueError("Nonfinite available scaler input")
        n = present.sum(axis=0)
        block_mean = np.divide(
            np.where(present, block, 0).sum(axis=0), n,
            out=np.zeros_like(mean), where=n > 0,
        )
        centered = np.where(present, block - block_mean, 0)
        delta = block_mean - mean
        total = count + n
        ratio = np.divide(n, total, out=np.zeros_like(mean), where=total > 0)
        m2 += (centered * centered).sum(axis=0) + delta * delta * count * ratio
        mean += delta * ratio
        count = total
        if progress is not None:
            progress(min(start + chunk_size, len(values)))
    variance = np.divide(m2, count, out=np.zeros_like(mean), where=count > 0)
    constant = (variance == 0) & (count > 0)
    scale = np.sqrt(variance)
    scale[(scale == 0) | (count == 0)] = 1.0
    return {
        "mean": mean.tolist(), "scale": scale.tolist(), "count": count.tolist(),
        "zero_variance": constant.tolist(), "unavailable": (count == 0).tolist(),
        "dtype": "float64", "ddof": 0, "fit_split": "train",
        "weighting": "unweighted", "algorithm": "chunked_chan_population",
    }


def transform(
    values: Any, scaler: dict[str, Any], mask: Any = None, dtype: Any = np.float32,
) -> np.ndarray:
    values, present = _matrix(values, mask)
    result = (values - np.asarray(scaler["mean"])) / np.asarray(scaler["scale"])
    result[~present] = np.nan
    return result.astype(dtype)


def inverse_transform(values: Any, scaler: dict[str, Any]) -> np.ndarray:
    return np.asarray(values, dtype=np.float64) * np.asarray(scaler["scale"]) + (
        np.asarray(scaler["mean"])
    )


def sample_weights(
    classes: Any, wsi: Any, scheme: str, *, class_values: Sequence[Any],
) -> np.ndarray:
    """Training weights. Four classes retain fixed N/4 mass, without clipping."""
    classes, wsi = np.asarray(classes), np.asarray(wsi)
    if classes.ndim != 1 or classes.shape != wsi.shape or len(classes) == 0:
        raise ValueError("classes/wsi require equal nonempty vectors")
    if len(class_values) != 4 or len(set(class_values)) != 4:
        raise ValueError("Exactly four canonical local classes are required")
    if not np.isin(classes, class_values).all():
        raise ValueError("Unknown local class")
    if scheme not in {"class_equal", "class_wsi_equal"}:
        raise ValueError(f"Unknown training weight scheme: {scheme}")
    weights = np.zeros(len(classes), dtype=np.float64)
    for value in class_values:
        rows = np.flatnonzero(classes == value)
        if len(rows) == 0:
            raise ValueError(f"Missing canonical local class: {value}")
        if scheme == "class_equal":
            weights[rows] = len(classes) / (4 * len(rows))
        else:
            groups, inverse, counts = np.unique(
                wsi[rows], return_inverse=True, return_counts=True
            )
            weights[rows] = len(classes) / (4 * len(groups) * counts[inverse])
    return weights


def target_mass(weights: Any, mask: Any) -> np.ndarray:
    weights, mask = np.asarray(weights, dtype=np.float64), np.asarray(mask, bool)
    if mask.ndim != 2 or weights.shape != (len(mask),) or len(mask) == 0:
        raise ValueError("Invalid weights/mask")
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Weights must be positive finite")
    return (mask * weights[:, None]).sum(axis=0) / len(mask)


def evaluation_weights(
    classes: Any, wsi: Any, mask: Any, *, class_values: Sequence[Any],
) -> np.ndarray:
    """Fixed target-specific equal-class/equal-WSI evaluation weights.

    A class missing for a target stays missing; no renormalization to fewer classes.
    The contract marks that target unavailable for primary selection.
    """
    classes, wsi, mask = np.asarray(classes), np.asarray(wsi), np.asarray(mask, bool)
    if mask.ndim != 2 or classes.shape != (len(mask),) or wsi.shape != classes.shape:
        raise ValueError("Invalid evaluation row alignment")
    if len(class_values) != 4 or not np.isin(classes, class_values).all():
        raise ValueError("Expected four canonical classes")
    weights = np.zeros(mask.shape, dtype=np.float64)
    same_masks: dict[bytes, list[int]] = {}
    for j in range(mask.shape[1]):
        same_masks.setdefault(np.packbits(mask[:, j]).tobytes(), []).append(j)
    for columns in same_masks.values():
        j = columns[0]
        for value in class_values:
            rows = np.flatnonzero(mask[:, j] & (classes == value))
            if not len(rows):
                continue
            groups, inverse, counts = np.unique(
                wsi[rows], return_inverse=True, return_counts=True
            )
            weights[rows, j] = 1 / (4 * len(groups) * counts[inverse])
        for other in columns[1:]:
            weights[:, other] = weights[:, j]
    return weights


def weighted_metrics(y: Any, prediction: Any, weights: Any = None) -> dict[str, Any]:
    """Pooled, centered float64 metrics; undefined quantities remain None."""
    y, prediction = np.asarray(y, np.float64), np.asarray(prediction, np.float64)
    weights = np.ones(y.shape, np.float64) if weights is None else np.asarray(
        weights, np.float64
    )
    if y.ndim != 1 or y.shape != prediction.shape or y.shape != weights.shape:
        raise ValueError("Metric vectors are misaligned")
    if not all(np.isfinite(v).all() for v in (y, prediction, weights)):
        raise ValueError("Nonfinite available truth/prediction/weight")
    if (weights < 0).any():
        raise ValueError("Negative evaluation weight")
    positive = weights > 0
    y, prediction, weights = y[positive], prediction[positive], weights[positive]
    n, mass = len(y), float(weights.sum())
    result = {
        "N": n, "weight_mass": mass, "R2": None, "MAE": None,
        "RMSE": None, "MSE": None, "Pearson": None, "SST": None,
        "SSE": None, "mean_true": None, "mean_prediction": None,
        "R2_reason": "no_observations", "Pearson_reason": "no_observations",
    }
    if n == 0 or mass == 0:
        return result
    mu = float(np.dot(weights, y) / mass)
    mp = float(np.dot(weights, prediction) / mass)
    cy, cp, error = y - mu, prediction - mp, prediction - y
    sst = 0.0 if np.ptp(y) == 0 else float(np.dot(weights, cy * cy))
    ssp = 0.0 if np.ptp(prediction) == 0 else float(np.dot(weights, cp * cp))
    sse = float(np.dot(weights, error * error))
    result.update(
        MAE=float(np.dot(weights, np.abs(error)) / mass), MSE=sse / mass,
        RMSE=float(np.sqrt(sse / mass)), SST=sst, SSE=sse, mean_true=mu,
        mean_prediction=mp,
    )
    reason = "insufficient_observations" if n < 2 else "constant_truth"
    if n > 1 and sst > 0:
        result.update(R2=1.0 - sse / sst, R2_reason=None)
    else:
        result["R2_reason"] = reason
    if n > 1 and sst > 0 and ssp > 0:
        result.update(
            Pearson=float(np.dot(weights, cy * cp) / np.sqrt(sst * ssp)),
            Pearson_reason=None,
        )
    else:
        result["Pearson_reason"] = reason if sst == 0 or n < 2 else (
            "constant_prediction"
        )
    return result


def evaluation_contract(
    y: Any, mask: Any, classes: Any, wsi: Any, target_names: Sequence[str],
    families: Sequence[str] = FAMILIES, class_values: Sequence[Any] = (0, 1, 2, 3),
) -> dict[str, Any]:
    y, mask = _matrix(y, mask)
    if len(target_names) != y.shape[1] or len(families) != y.shape[1]:
        raise ValueError("Target order/metadata mismatch")
    weights = evaluation_weights(classes, wsi, mask, class_values=class_values)
    classes = np.asarray(classes)
    targets = []
    for j, name in enumerate(target_names):
        rows = mask[:, j]
        missing = [str(c) for c in class_values if not np.any(rows & (classes == c))]
        metrics = weighted_metrics(y[rows, j], y[rows, j], weights[rows, j])
        reason = "missing_class:" + ",".join(missing) if missing else metrics[
            "R2_reason"
        ]
        targets.append({
            "name": name, "family": families[j], "primary_available": reason is None,
            "reason": reason, "N": int(rows.sum()),
            "weight_mass": float(weights[:, j].sum()),
        })
    return {
        "schema": "stage1_evaluation_v1", "classes": list(class_values),
        "targets": targets, "family_names": list(dict.fromkeys(families)),
        "primary_weighting": "equal_classes_equal_wsi_within_class",
        "target_specific_availability": True, "dtype": "float64",
        "R2": "1-pooled_weighted_SSE/pooled_weighted_SST_valid_centered",
        "force_finite": False,
    }


def family_aggregate(
    values: Sequence[float | None], families: Sequence[str] = FAMILIES,
    included: Sequence[bool] | None = None,
) -> tuple[float | None, dict[str, float | None]]:
    included = [True] * len(values) if included is None else included
    if len(values) != len(families) or len(values) != len(included):
        raise ValueError("Family aggregation shape mismatch")
    summaries = {}
    for family in dict.fromkeys(families):
        selected = [
            value for value, f, take in zip(values, families, included, strict=True)
            if f == family and take
        ]
        summaries[family] = (
            float(np.mean(selected))
            if selected and all(v is not None for v in selected) else None
        )
    score = float(np.mean(list(summaries.values()))) if all(
        v is not None for v in summaries.values()
    ) else None
    return score, summaries


def _canonical_json(value: Any) -> str:
    def scalar(item):
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(f"Evaluation identity is not JSON serializable: {type(item)}")

    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=scalar,
    )


def _immutable_vector(values: Any, dtype: Any) -> np.ndarray:
    """A bytes owner prevents callers from re-enabling array writes."""
    array = np.asarray(values, dtype=dtype)
    if array.ndim != 1:
        raise ValueError("Expected an evaluation vector")
    return np.frombuffer(array.tobytes(), dtype=array.dtype)


@dataclass(frozen=True, slots=True, eq=False)
class _TruthMoments:
    n: int
    mass: float
    mean: float | None
    sst: float | None


def _truth_moments(truth: np.ndarray, weights: np.ndarray) -> _TruthMoments:
    n, mass = len(truth), float(weights.sum())
    if not n or not mass:
        return _TruthMoments(n, mass, None, None)
    mean = float(np.dot(weights, truth) / mass)
    centered = truth - mean
    sst = 0.0 if np.ptp(truth) == 0 else float(
        np.dot(weights, centered * centered)
    )
    return _TruthMoments(n, mass, mean, sst)


def _cached_metrics(
    truth: np.ndarray, prediction: np.ndarray, weights: np.ndarray,
    moments: _TruthMoments,
) -> dict[str, Any]:
    """Prediction-dependent arithmetic, with the same centered reference formula."""
    n, mass, mean, sst = moments.n, moments.mass, moments.mean, moments.sst
    result = {
        "N": n, "weight_mass": mass, "R2": None, "MAE": None,
        "RMSE": None, "MSE": None, "Pearson": None, "SST": None,
        "SSE": None, "mean_true": None, "mean_prediction": None,
        "R2_reason": "no_observations", "Pearson_reason": "no_observations",
    }
    if not n or not mass:
        return result
    mp = float(np.dot(weights, prediction) / mass)
    cy, cp, error = truth - mean, prediction - mp, prediction - truth
    ssp = 0.0 if np.ptp(prediction) == 0 else float(np.dot(weights, cp * cp))
    sse = float(np.dot(weights, error * error))
    result.update(
        MAE=float(np.dot(weights, np.abs(error)) / mass), MSE=sse / mass,
        RMSE=float(np.sqrt(sse / mass)), SST=sst, SSE=sse, mean_true=mean,
        mean_prediction=mp,
    )
    reason = "insufficient_observations" if n < 2 else "constant_truth"
    if n > 1 and sst > 0:
        result.update(R2=1.0 - sse / sst, R2_reason=None)
    else:
        result["R2_reason"] = reason
    if n > 1 and sst > 0 and ssp > 0:
        result.update(
            Pearson=float(np.dot(weights, cy * cp) / np.sqrt(sst * ssp)),
            Pearson_reason=None,
        )
    else:
        result["Pearson_reason"] = reason if sst == 0 or n < 2 else (
            "constant_prediction"
        )
    return result


@dataclass(frozen=True, slots=True, eq=False)
class _ClassRows:
    name: str
    rows: np.ndarray
    weights: np.ndarray
    n_wsi: int


@dataclass(frozen=True, slots=True, eq=False)
class _EvaluationRows:
    rows: slice | np.ndarray
    weights: np.ndarray
    raw_weights: np.ndarray
    classes: tuple[_ClassRows, ...]
    n_wsi: int
    coverage: float


@dataclass(frozen=True, slots=True, eq=False)
class _TargetEvaluation:
    name: str
    family: str
    included: bool
    truth: np.ndarray
    group: _EvaluationRows
    primary: _TruthMoments
    raw: _TruthMoments
    class_moments: tuple[tuple[_TruthMoments, _TruthMoments], ...]


def _evaluation_inputs(y, mask, classes, wsi, contract, scales):
    # Do not cast the entire memmap to float64; each available column is copied once.
    y = np.asarray(y)
    mask = np.ones(y.shape, bool) if mask is None else np.asarray(mask, bool)
    classes, wsi = np.asarray(classes), np.asarray(wsi)
    if y.ndim != 2 or mask.shape != y.shape:
        raise ValueError("Evaluation truth/availability shape mismatch")
    if classes.shape != (len(y),) or wsi.shape != classes.shape:
        raise ValueError("Invalid evaluation row alignment")
    contract_json = _canonical_json(contract)
    contract = json.loads(contract_json)
    class_values = contract["classes"]
    if len(class_values) != 4 or len(set(class_values)) != 4:
        raise ValueError("Expected four distinct canonical classes")
    if not np.isin(classes, class_values).all():
        raise ValueError("Unknown local evaluation class")
    if len(contract["targets"]) != y.shape[1]:
        raise ValueError("Target order/metadata mismatch")
    scales = np.ones(y.shape[1]) if scales is None else np.asarray(scales, np.float64)
    if (
        scales.shape != (y.shape[1],) or not np.isfinite(scales).all()
        or (scales <= 0).any()
    ):
        raise ValueError("Invalid Y scales")
    return y, mask, classes, wsi, contract, contract_json, scales


def _signature_header(shape, classes, wsi, contract_json, scales):
    digest = hashlib.sha256()
    digest.update(_canonical_json({
        "shape": shape, "contract": contract_json, "scales": scales.tolist(),
    }).encode())
    for vector in (classes, wsi):
        digest.update(_canonical_json({"dtype": vector.dtype.str}).encode())
        for start in range(0, len(vector), 65536):
            chunk = _canonical_json(vector[start : start + 65536].tolist())
            digest.update(chunk.encode())
    return digest


def _evaluation_rows(mask, classes, wsi, class_values) -> _EvaluationRows:
    rows = np.flatnonzero(mask)
    observed_classes, observed_wsi = classes[rows], wsi[rows]
    weights = np.zeros(len(rows), np.float64)
    groups = []
    for value in class_values:
        subset = np.flatnonzero(observed_classes == value)
        groups_wsi, inverse, counts = np.unique(
            observed_wsi[subset], return_inverse=True, return_counts=True,
        )
        local_weights = 1 / (4 * len(groups_wsi) * counts[inverse]) if len(subset) else (
            np.empty(0, np.float64)
        )
        weights[subset] = local_weights
        groups.append(_ClassRows(
            str(value), _immutable_vector(subset, np.intp),
            _immutable_vector(local_weights, np.float64), len(groups_wsi),
        ))
    return _EvaluationRows(
        slice(None) if len(rows) == len(mask) else _immutable_vector(rows, np.intp),
        _immutable_vector(weights, np.float64),
        _immutable_vector(np.ones(len(rows)), np.float64), tuple(groups),
        len(np.unique(observed_wsi)), len(rows) / len(mask) if len(mask) else 0.0,
    )


@dataclass(frozen=True, slots=True, eq=False)
class EvaluationContext:
    """Immutable cohort snapshot, reusable across predictions and concurrent fits.

    Building admits row order, target availability, truth and scales once. The fast
    evaluate path verifies only prediction shape/finite values and an optional
    small external binding. Changing cohort/cache/scaler requires a new context;
    assert_compatible is the explicit, full-content admission check, never an
    epoch operation. Source arrays and writable flags are not retained or changed.
    """

    shape: tuple[int, int]
    targets: tuple[_TargetEvaluation, ...]
    groups: tuple[_EvaluationRows, ...]
    families: tuple[str, ...]
    included: tuple[bool, ...]
    scales: tuple[float, ...]
    contract_json: str
    binding_json: str | None
    input_digest: str
    evaluation_weighting_id: str
    within_class: bool

    def _check_binding(self, binding: Any) -> None:
        if binding is not None and _canonical_json(binding) != self.binding_json:
            raise ValueError("Evaluation context binding mismatch; rebuild context")

    def assert_compatible(
        self, y: Any, mask: Any, classes: Any, wsi: Any, contract: dict[str, Any],
        scales: Any = None, *, binding: Any = None,
    ) -> None:
        """Explicit admission-only content check; does not rebuild groups/moments."""
        self._check_binding(binding)
        y, mask, classes, wsi, _, contract_json, scales = _evaluation_inputs(
            y, mask, classes, wsi, contract, scales,
        )
        digest = _signature_header(y.shape, classes, wsi, contract_json, scales)
        for j in range(y.shape[1]):
            digest.update(np.packbits(mask[:, j]).tobytes())
            digest.update(np.asarray(y[mask[:, j], j], np.float64).tobytes())
        if digest.hexdigest() != self.input_digest:
            raise ValueError("Evaluation context input mismatch; rebuild context")

    def evaluate(self, prediction: Any, *, binding: Any = None) -> dict[str, Any]:
        self._check_binding(binding)
        prediction = np.asarray(prediction, np.float64)
        if prediction.shape != self.shape:
            raise ValueError("Prediction shape mismatch")
        targets = []
        for j, item in enumerate(self.targets):
            group = item.group
            # weighted_metrics gathers positive-weight rows into contiguous vectors.
            # Match that reduction layout even when every row is available: a
            # strided dot can round the mean differently for large-offset targets.
            pred = np.ascontiguousarray(prediction[group.rows, j])
            if not np.isfinite(pred).all():
                raise ValueError("Nonfinite available prediction")
            primary = _cached_metrics(item.truth, pred, group.weights, item.primary)
            primary["N_WSI"] = group.n_wsi
            target = {
                "name": item.name, "family": item.family, "primary": primary,
                "raw": _cached_metrics(item.truth, pred, group.raw_weights, item.raw),
                "coverage": group.coverage,
                "negative_prediction_fraction": float((pred < 0).mean())
                if len(pred) else None,
                "within_class": {},
            }
            if self.within_class:
                for subset, moments in zip(
                    group.classes, item.class_moments, strict=True,
                ):
                    truth, local_pred = item.truth[subset.rows], pred[subset.rows]
                    result = _cached_metrics(
                        truth, local_pred, subset.weights, moments[0],
                    )
                    result["N_WSI"] = subset.n_wsi
                    target["within_class"][subset.name] = {
                        "primary": result,
                        "raw": _cached_metrics(
                            truth, local_pred, group.raw_weights[:len(truth)],
                            moments[1],
                        ),
                    }
            targets.append(target)
        score, family_scores = family_aggregate(
            [item["primary"]["R2"] for item in targets], self.families, self.included,
        )
        mae_score, family_mae = family_aggregate(
            [
                item["primary"]["MAE"] / scale if item["primary"]["MAE"] is not None
                else None for item, scale in zip(targets, self.scales, strict=True)
            ], self.families, self.included,
        )
        return {
            "targets": targets, "primary_score": score,
            "family_scores": family_scores,
            "primary_family_standardized_mae": mae_score, "family_mae": family_mae,
            "evaluation_weighting_id": self.evaluation_weighting_id,
        }


def build_evaluation_context(
    y: Any, mask: Any, classes: Any, wsi: Any, contract: dict[str, Any],
    scales: Any = None, *, binding: Any = None, within_class: bool = True,
) -> EvaluationContext:
    """Cache invariant float64 truth moments and target-mask-specific row groups.

    Available truth occupies one float64 vector per target. Identical masks share
    row indices, primary/raw weights and class groups. Class truth gathers exist
    only transiently; no per-class or second full truth matrix is retained.
    """
    y, mask, classes, wsi, contract, contract_json, scales = _evaluation_inputs(
        y, mask, classes, wsi, contract, scales,
    )
    digest = _signature_header(y.shape, classes, wsi, contract_json, scales)
    groups = {}
    targets = []
    for j, metadata in enumerate(contract["targets"]):
        key = np.packbits(mask[:, j]).tobytes()
        if key not in groups:
            groups[key] = _evaluation_rows(
                mask[:, j], classes, wsi, contract["classes"],
            )
        group = groups[key]
        truth = _immutable_vector(y[group.rows, j], np.float64)
        if not np.isfinite(truth).all():
            raise ValueError("Nonfinite available truth")
        digest.update(key)
        digest.update(truth)
        class_moments = []
        if within_class:
            for subset in group.classes:
                local_truth = truth[subset.rows]
                class_moments.append((
                    _truth_moments(local_truth, subset.weights),
                    _truth_moments(local_truth, group.raw_weights[:len(local_truth)]),
                ))
        targets.append(_TargetEvaluation(
            metadata["name"], metadata["family"], metadata["primary_available"],
            truth, group, _truth_moments(truth, group.weights),
            _truth_moments(truth, group.raw_weights), tuple(class_moments),
        ))
    return EvaluationContext(
        y.shape, tuple(targets), tuple(groups.values()),
        tuple(item.family for item in targets),
        tuple(item.included for item in targets),
        tuple(float(scale) for scale in scales), contract_json,
        None if binding is None else _canonical_json(binding), digest.hexdigest(),
        contract["primary_weighting"], within_class,
    )


prepare_evaluation_context = build_evaluation_context


def evaluate_predictions(
    y: Any, prediction: Any, mask: Any, classes: Any, wsi: Any,
    contract: dict[str, Any], scales: Any = None, *, within_class: bool = True,
) -> dict[str, Any]:
    """One-off compatibility entry; repeated evaluation uses a prepared context."""
    context = build_evaluation_context(
        y, mask, classes, wsi, contract, scales, within_class=within_class,
    )
    return context.evaluate(prediction)


def select_ridge(
    lambdas: Sequence[float], target_metrics: Sequence[Sequence[dict[str, Any]]],
    *, tolerance: float = 1e-6,
) -> list[dict[str, Any]]:
    """One selection per target; tolerance band is relative to the global best."""
    selected = []
    for j in range(len(target_metrics[0])):
        r2 = [metrics[j]["R2"] for metrics in target_metrics]
        finite = [k for k, value in enumerate(r2) if value is not None]
        if finite:
            best = max(r2[k] for k in finite)
            candidates = [k for k in finite if best - r2[k] <= tolerance]
            metric = "R2"
        else:
            maes = [metrics[j]["MAE"] for metrics in target_metrics]
            finite = [k for k, value in enumerate(maes) if value is not None]
            if not finite:
                raise ValueError(f"No Ridge selection metric for target {j}")
            best = min(maes[k] for k in finite)
            candidates = [k for k in finite if maes[k] - best <= tolerance]
            metric = "MAE_FALLBACK_UNDEFINED_R2"
        chosen = max(candidates, key=lambda k: lambdas[k])
        selected.append({
            "target_index": j, "lambda_index": chosen, "lambda": lambdas[chosen],
            "selection_metric": metric,
            "at_grid_boundary": chosen in (0, len(lambdas) - 1),
        })
    return selected


@dataclass
class EarlyStopping:
    patience: int = 20
    min_delta: float = 1e-4
    best_score: float | None = None
    best_epoch: int | None = None
    patience_reference: float | None = None
    bad_epochs: int = 0

    def update(self, score: float | None, epoch: int) -> tuple[bool, bool]:
        if score is None or not np.isfinite(score):
            raise ValueError("Primary five-family score is undefined")
        improved = self.best_score is None or score > self.best_score
        if improved:
            self.best_score, self.best_epoch = score, epoch
        if (
            self.patience_reference is None
            or score > self.patience_reference + self.min_delta
        ):
            self.patience_reference, self.bad_epochs = score, 0
        else:
            self.bad_epochs += 1
        return improved, self.bad_epochs >= self.patience
