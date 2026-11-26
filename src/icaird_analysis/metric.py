import numpy as np
from time import perf_counter
from .moments import STAT_NAMES, merge_statistics, pooled_statistics
from .probe_math import family_aggregate

SCHEMA = "n20-metrics-wsi-v2"


REASONS = {0: None, 1: "MISSING_CLASS", 2: "EMPTY", 3: "CONSTANT_TRUTH",
           4: "NO_SELECTED_RIDGE_LAMBDA", 5: "NO_TRAIN_OBSERVATIONS"}


def _stop(stop):
    if stop is not None:
        stop.check()


def _progress(progress, phase, completed, total, **context):
    if progress is not None:
        progress(phase, completed, total, **context)


class StatisticsContext:
    """One immutable row/group admission reused across all prediction chunks.

    Bincount accumulates each target without a Python operation per window.
    Centered within-group moments and the existing Chan merge preserve small
    genuine variances; subtraction of two large raw second moments is avoided.
    """

    def __init__(self, y_raw, mask, wsi, classes, origin):
        self.y = np.asarray(y_raw, dtype=np.float64)
        self.mask = np.asarray(mask, dtype=bool)
        self.origin = np.asarray(origin, dtype=np.float64)
        if self.y.ndim != 2 or self.mask.shape != self.y.shape or self.origin.shape != (self.y.shape[1],):
            raise ValueError("Target/mask/origin shape differs")
        if len(wsi) != len(self.y) or len(classes) != len(self.y):
            raise ValueError("Window identifiers differ from truth")
        if not np.isfinite(self.y[self.mask]).all() or not np.isfinite(self.origin).all():
            raise ValueError("Nonfinite observed target or origin")
        self.keys = sorted(set(zip(map(str, wsi), map(str, classes), strict=True)))
        lookup = {key: i for i, key in enumerate(self.keys)}
        self.groups = np.fromiter((lookup[str(s), str(c)] for s, c in zip(wsi, classes, strict=True)),
                                  dtype=np.int64, count=len(self.y))
        self.shape = (len(self.keys), self.y.shape[1], len(STAT_NAMES))
        self._truth = None

    def empty(self):
        return np.zeros(self.shape, dtype=np.float64)

    def accumulate(self, destination, prediction, start, stop):
        if not 0 <= start < stop <= len(self.y) or destination.shape != self.shape:
            raise ValueError("Invalid sufficient-statistics block")
        prediction = np.asarray(prediction, dtype=np.float64)
        if prediction.shape != (stop - start, self.y.shape[1]):
            raise ValueError("Prediction block shape differs")
        block = self.empty()
        for j in range(self.y.shape[1]):
            take = self.mask[start:stop, j]
            group = self.groups[start:stop][take]
            truth = self.y[start:stop, j][take] - self.origin[j]
            raw_pred = prediction[take, j]
            pred = raw_pred - self.origin[j]
            if not np.isfinite(pred).all():
                raise ValueError("Nonfinite available prediction")
            count = np.bincount(group, minlength=len(self.keys)).astype(np.float64)
            block[:, j, 0] = count
            for col, values in ((1, truth), (2, pred)):
                sums = np.bincount(group, weights=values, minlength=len(self.keys))
                block[:, j, col] = np.divide(sums, count, out=np.zeros_like(sums), where=count > 0)
                low, high = np.full(len(self.keys), np.inf), np.full(len(self.keys), -np.inf)
                np.minimum.at(low, group, values)
                np.maximum.at(high, group, values)
                constant = (low == high) & (count > 0)
                block[constant, j, col] = low[constant]
            cy, cp = truth - block[group, j, 1], pred - block[group, j, 2]
            error = truth - pred
            for col, values in ((3, cy * cy), (4, cp * cp), (5, cy * cp),
                                (6, error * error), (7, np.abs(error)), (8, raw_pred < 0)):
                block[:, j, col] = np.bincount(group, weights=values, minlength=len(self.keys))
        destination[:] = merge_statistics(destination, block)

    def finalize(self, destination):
        """Identical truth moments independent of prediction chunk boundaries."""
        if self._truth is None:
            self._truth = self.empty()
            for start in range(0, len(self.y), 65536):
                end = min(start + 65536, len(self.y))
                self.accumulate(self._truth, self.y[start:end], start, end)
        destination[..., (0, 1, 3)] = self._truth[..., (0, 1, 3)]
        return destination

    def summarize(self, prediction, *, block_rows=65536, stop=None, progress=None):
        if block_rows <= 0:
            raise ValueError("Statistics block size must be positive")
        result = self.empty()
        for start in range(0, len(self.y), block_rows):
            _stop(stop)
            end = min(start + block_rows, len(self.y))
            self.accumulate(result, prediction[start:end], start, end)
            _progress(progress, "STATISTICS", end, len(self.y), unit="rows")
        return self.keys, self.finalize(result)


def wsi_draws(keys, *, replicates=1000, seed=20261021):
    order = sorted({str(key[0]) for key in keys})
    if not order or replicates < 1:
        raise ValueError("Bootstrap requires WSI groups and positive replicates")
    draws = np.random.default_rng(seed).multinomial(len(order), np.full(len(order), 1 / len(order)), size=replicates)
    return order, draws


def bootstrap_factors(keys, counts, wsi_order, draws, *, class_values=(0, 1, 2, 3)):
    """Rebuild equal-class/equal-WSI-copy weights, including target masks."""
    counts = np.asarray(counts, dtype=np.float64)
    draws = np.asarray(draws)
    if counts.shape[0] != len(keys) or draws.ndim != 2 or draws.shape[1] != len(wsi_order):
        raise ValueError("Bootstrap key/count/draw shape mismatch")
    if len(set(wsi_order)) != len(wsi_order) or set(wsi_order) != {str(k[0]) for k in keys}:
        raise ValueError("Bootstrap WSI order must cover the exact cohort")
    if not np.issubdtype(draws.dtype, np.integer) or (draws < 0).any() or not np.all(draws.sum(1) == len(wsi_order)):
        raise ValueError("Invalid whole-WSI draw multiplicity")
    index = {key: i for i, key in enumerate(wsi_order)}
    copies = draws[:, [index[str(key[0])] for key in keys]].astype(np.float64)
    categories = np.asarray([str(key[1]) for key in keys])
    factors = np.zeros((len(draws), *counts.shape), dtype=np.float64)
    present = np.ones((len(draws), counts.shape[1]), dtype=bool)
    for category in class_values:
        take = categories == str(category)
        mass = copies[:, take] @ (counts[take] > 0)
        present &= mass > 0
        denominator = len(class_values) * mass[:, None, :] * counts[None, take, :]
        factors[:, take] = np.divide(copies[:, take, None], denominator,
                                     out=np.zeros_like(denominator), where=denominator > 0)
    return factors, present, copies


def _shared_truth(counts, truth_mean, truth_m2, factors):
    mass = factors * counts[None]
    total = mass.sum(1)
    columns = np.arange(counts.shape[1])[None]
    first = np.argmax(mass > 0, axis=1)
    anchors = truth_mean[first, columns]
    mean = anchors + np.divide((mass * (truth_mean[None] - anchors[:, None])).sum(1), total,
                               out=np.zeros_like(total), where=total > 0)
    variance = (factors * truth_m2[None] + mass * (truth_mean[None] - mean[:, None]) ** 2).sum(1)
    return total, variance


def _aggregate_required(values, targets):
    families = list(dict.fromkeys(target["family"] for target in targets))
    grouped = np.stack([values[..., [i for i, target in enumerate(targets) if target["family"] == family]].mean(-1)
                        for family in families], axis=-1)
    return grouped.mean(-1), grouped, families


def bootstrap_memory_plan(model_count, group_count, target_count, family_count, replicates, *,
                          working_bytes=64 * 1024 * 1024, model_block_size=None,
                          block_replicates=32):
    """Conservative private working memory; production outputs live in mmap."""
    if min(model_count, group_count, target_count, family_count, replicates, working_bytes,
           block_replicates) < 1:
        raise ValueError("Bootstrap dimensions and memory budget must be positive")
    model_limit = min(model_count, int(model_block_size or model_count))
    draw_limit = min(replicates, int(block_replicates))
    if model_limit < 1:
        raise ValueError("Bootstrap model block must be positive")
    fixed = 8 * group_count * target_count * 5 + 8 * replicates * group_count

    def memory(models, draws):
        statistics = 2 * models * group_count * target_count * len(STAT_NAMES) * 8
        factors = 8 * draws * group_count * target_count * 8
        result = models * draws * (12 * target_count + 4 * family_count + 8) * 8
        return fixed + statistics + factors + result

    best = None
    for models in range(1, model_limit + 1):
        base = memory(models, 0)
        per_draw = memory(models, 1) - base
        draws = min(draw_limit, (working_bytes - base) // per_draw)
        candidate = (models * draws, models, draws)
        if draws >= 1 and (best is None or candidate > best):
            best = candidate
    if best is None:
        raise MemoryError(f"No exact bootstrap block fits {working_bytes} bytes; minimum={memory(1, 1)}")
    _, models, draws = best
    output = model_count * replicates * (3 * target_count + 2 * family_count + 2) * 8
    output += replicates * target_count + model_count * target_count
    return {"model_block_size": models, "block_replicates": draws,
            "working_bytes_budget": int(working_bytes), "estimated_peak_working_bytes": memory(models, draws),
            "output_array_bytes": output, "model_count": model_count,
            "group_count": group_count, "target_count": target_count, "replicates": replicates,
            "all_models_stacked": False, "production_outputs": "disk_mmap"}


def _discard_mapped_pages(array):
    """After copying a statistics block, release its read-only mapped pages."""
    import mmap

    mapping = getattr(array, "_mmap", None)
    if mapping is not None and hasattr(mapping, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
        try:
            mapping.madvise(mmap.MADV_DONTNEED)
        except OSError:
            pass


def bootstrap_many(keys, model_statistics, targets, y_scale, *, draws=None, wsi_order=None,
                   replicates=1000, seed=20261021, block_replicates=32, class_values=(0, 1, 2, 3),
                   model_block_size=None, working_bytes=64 * 1024 * 1024,
                   target_availability=None, target_unavailable_reasons=None,
                   output_arrays=None, stop=None, progress=None):
    """Shared draws/centered weights, bounded over both models and replicates.

    Only the current model block is stacked. Disk-mmap output destinations let
    this kernel process the complete study registry without allocating all result arrays.
    """
    names = list(model_statistics)
    if not names:
        raise ValueError("Bootstrap requires saved model statistics")
    families = list(dict.fromkeys(target["family"] for target in targets))
    if draws is None:
        wsi_order, draws = wsi_draws(keys, replicates=replicates, seed=seed)
    elif wsi_order is None:
        raise ValueError("Explicit bootstrap draws require their exact WSI order")
    draws = np.asarray(draws)
    scales = np.asarray(y_scale, dtype=np.float64)
    if scales.shape != (len(targets),) or (scales <= 0).any() or not np.isfinite(scales).all():
        raise ValueError("Invalid TRAIN target scales")
    output_bytes = len(names) * len(draws) * (3 * len(targets) + 2 * len(families) + 2) * 8
    output_bytes += len(draws) * len(targets) + len(names) * len(targets)
    private_budget = working_bytes - output_bytes if output_arrays is None else working_bytes
    if private_budget <= 0:
        raise MemoryError("Complete bootstrap outputs exceed the working budget; supply mmap output_arrays")
    plan = bootstrap_memory_plan(len(names), len(keys), len(targets), len(families), len(draws),
                                 working_bytes=private_budget, model_block_size=model_block_size,
                                 block_replicates=block_replicates)
    shape = (len(keys), len(targets), len(STAT_NAMES))
    reference = np.asarray(model_statistics[names[0]])
    if reference.shape != shape:
        raise ValueError("Saved model statistics shape differs")
    truth = reference[..., (0, 1, 3)].copy()
    for name in names:
        _stop(stop)
        value = np.asarray(model_statistics[name])
        if value.shape != shape or not np.isfinite(value).all() or (value[..., 0] < 0).any():
            raise ValueError(f"Invalid saved statistics: {name}")
        if not np.array_equal(value[..., (0, 1, 3)], truth):
            raise ValueError("Paired model statistics have different truth/masks/cohort")
        _discard_mapped_pages(model_statistics[name])
    available = np.asarray([(target_availability or {}).get(name, [True] * len(targets)) for name in names])
    if available.shape != (len(names), len(targets)) or available.dtype != bool:
        raise ValueError("Bootstrap prediction availability shape/type differs")
    model_reasons = np.zeros(available.shape, dtype=np.uint8)
    for index, name in enumerate(names):
        reasons = (target_unavailable_reasons or {}).get(name, [None] * len(targets))
        if len(reasons) != len(targets):
            raise ValueError("Bootstrap unavailable-target reasons differ from target order")
        for target, present in enumerate(available[index]):
            if not present:
                reason = reasons[target] or "NO_SELECTED_RIDGE_LAMBDA"
                if reason not in (REASONS[4], REASONS[5]):
                    raise ValueError(f"Unsupported unavailable prediction reason: {reason}")
                model_reasons[index, target] = 5 if reason == REASONS[5] else 4
    shapes = {"target_R2": (len(names), len(draws), len(targets)),
              "target_MAE": (len(names), len(draws), len(targets)),
              "target_standardized_MAE": (len(names), len(draws), len(targets)),
              "score": (len(names), len(draws)), "standardized_MAE_score": (len(names), len(draws)),
              "family_R2": (len(names), len(draws), len(families)),
              "family_standardized_MAE": (len(names), len(draws), len(families)),
              "reason_codes": (len(draws), len(targets)), "model_reason_codes": (len(names), len(targets))}
    if output_arrays is None:
        output = {key: np.empty(value, dtype=np.uint8 if "reason_codes" in key else np.float64)
                  for key, value in shapes.items()}
    else:
        output = output_arrays
        if set(output) != set(shapes) or any(output[key].shape != value for key, value in shapes.items()):
            raise ValueError("Bootstrap output destinations differ from the accepted model/draw layout")
    output["model_reason_codes"][:] = model_reasons
    counts, means, m2 = (truth[..., index] for index in range(3))
    for start in range(0, len(draws), plan["block_replicates"]):
        _stop(stop)
        end = min(start + plan["block_replicates"], len(draws))
        factors, present, _copies = bootstrap_factors(keys, counts, wsi_order, draws[start:end], class_values=class_values)
        mass, sst = _shared_truth(counts, means, m2, factors)
        output["reason_codes"][start:end] = np.where(~present, 1, np.where(mass <= 0, 2, np.where(sst <= 0, 3, 0)))
        for first in range(0, len(names), plan["model_block_size"]):
            _stop(stop)
            last = min(first + plan["model_block_size"], len(names))
            stats = np.stack([model_statistics[name] for name in names[first:last]])
            for name in names[first:last]:
                _discard_mapped_pages(model_statistics[name])
            sse = np.einsum("rkj,mkj->mrj", factors, stats[..., 6], optimize=True)
            sae = np.einsum("rkj,mkj->mrj", factors, stats[..., 7], optimize=True)
            selected = available[first:last, None, :]
            r2 = 1 - np.divide(sse, sst[None], out=np.full_like(sse, np.nan),
                               where=(present & (mass > 0) & (sst > 0))[None] & selected)
            mae = np.divide(sae, mass[None], out=np.full_like(sae, np.nan),
                            where=(present & (mass > 0))[None] & selected)
            standardized = mae / scales[None, None]
            score, family, _ = _aggregate_required(r2, targets)
            mae_score, family_mae, _ = _aggregate_required(standardized, targets)
            for key, value in (("target_R2", r2), ("target_MAE", mae), ("target_standardized_MAE", standardized),
                               ("score", score), ("family_R2", family), ("standardized_MAE_score", mae_score),
                               ("family_standardized_MAE", family_mae)):
                output[key][first:last, start:end] = value
            del stats, sse, sae, r2, mae, standardized, score, family, mae_score, family_mae
        _progress(progress, "BOOTSTRAP", end, len(draws), unit="replicates")
    return {"schema": SCHEMA, "models": names, "wsi_order": list(wsi_order), "draws": draws,
            "seed": seed, "replicates": len(draws), "unit": "WSI", "families": families, **output,
            "memory_plan": plan, "weighting": "four_equal_classes_equal_WSI_copies_within_class"}


def percentile_interval(values, *, reasons=None):
    values = np.asarray(values, dtype=np.float64)
    good = np.isfinite(values)
    reason_counts = {}
    if reasons is not None:
        for code in np.unique(np.asarray(reasons)[~good]):
            if code:
                reason_counts[REASONS[int(code)]] = int(np.count_nonzero((np.asarray(reasons) == code) & ~good))
    if np.count_nonzero(~good) > sum(reason_counts.values()):
        reason_counts["REQUIRED_TARGET_OR_SEED_UNDEFINED"] = int(np.count_nonzero(~good) - sum(reason_counts.values()))
    return {"lower": float(np.quantile(values[good], .025)) if good.any() else None,
            "upper": float(np.quantile(values[good], .975)) if good.any() else None,
            "valid_replicates": int(good.sum()), "invalid_replicates": int((~good).sum()),
            "invalid_reasons": reason_counts, "interval": "paired_WSI_percentile_95"}


def paired_intervals(bootstrap, lhs_models, rhs_models):
    """Mean of matched-seed differences inside each common WSI draw."""
    if not lhs_models or len(lhs_models) != len(rhs_models):
        raise ValueError("Paired intervals require equally many matched seeds")
    if len(set(lhs_models)) != len(lhs_models) or len(set(rhs_models)) != len(rhs_models):
        raise ValueError("Paired intervals require distinct fits on each side")
    index = {name: i for i, name in enumerate(bootstrap["models"])}
    lhs, rhs = [index[name] for name in lhs_models], [index[name] for name in rhs_models]
    output = {"paired_seed_count": len(lhs), "unit": "WSI", "replicates": bootstrap["replicates"]}
    for key in ("score", "family_R2", "target_R2", "target_MAE", "target_standardized_MAE",
                "standardized_MAE_score", "family_standardized_MAE"):
        differences = (bootstrap[key][lhs] - bootstrap[key][rhs]).mean(0)
        if differences.ndim == 1:
            output[key] = percentile_interval(differences)
        else:
            intervals = []
            for j in range(differences.shape[1]):
                reasons = bootstrap["reason_codes"][:, j] if key.startswith("target_") else None
                model_reasons = bootstrap.get("model_reason_codes")
                if reasons is not None and model_reasons is not None and np.any(model_reasons[lhs + rhs, j] >= 4):
                    reasons = np.full(len(differences), model_reasons[lhs + rhs, j].max(), dtype=np.uint8)
                intervals.append(percentile_interval(differences[:, j], reasons=reasons))
            output[key] = intervals
    return output
