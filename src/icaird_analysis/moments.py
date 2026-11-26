import numpy as np

STAT_NAMES = ("n", "mean_y", "mean_p", "m2_y", "m2_p", "comoment",
              "sse", "sae", "negative_predictions")


def merge_statistics(left, right, factor=1.0):
    """Stable weighted Chan merge; means do not get multiplied by the weight."""
    result = np.array(left, dtype=np.float64, copy=True)
    right = np.array(right, dtype=np.float64, copy=True)
    right[..., (0, 3, 4, 5, 6, 7, 8)] *= factor
    n1, n2 = result[..., 0].copy(), right[..., 0]
    total = n1 + n2
    fraction = np.divide(n2, total, out=np.zeros_like(total), where=total > 0)
    dy = right[..., 1] - result[..., 1]
    dp = right[..., 2] - result[..., 2]
    result[..., 3] += right[..., 3] + dy * dy * n1 * fraction
    result[..., 4] += right[..., 4] + dp * dp * n1 * fraction
    result[..., 5] += right[..., 5] + dy * dp * n1 * fraction
    result[..., 1] += dy * fraction
    result[..., 2] += dp * fraction
    result[..., 0] = total
    result[..., 6:] += right[..., 6:]
    return result


def metrics_from_sums(sums):
    """Pooled metrics, never an average of group R² values."""
    sums = np.asarray(sums, dtype=np.float64)
    mass, _, _, vy, vp, covariance, sse, sae, negative = sums
    if mass <= 0:
        return {"R2": None, "MAE": None, "RMSE": None, "Pearson": None,
                "reason_code": "EMPTY", "weight_mass": 0.0}
    if vy < 0 or vp < 0:
        raise ArithmeticError("Negative centered moment")
    return {
        "R2": float(1 - sse / vy) if vy > 0 else None,
        "MAE": float(sae / mass), "RMSE": float(np.sqrt(sse / mass)),
        "Pearson": float(covariance / np.sqrt(vy * vp))
        if vy > 0 and vp > 0 else None,
        "reason_code": "CONSTANT_TRUTH" if vy == 0 else
        ("CONSTANT_PREDICTION" if vp == 0 else None),
        "weight_mass": float(mass),
        "negative_prediction_fraction": float(negative / mass),
        "sufficient_sums": sums.tolist(),
    }


def pooled_statistics(keys, stats, class_values, multiplicity=None, primary=True):
    """WSI copies contribute equally within each class and target mask."""
    if multiplicity is None:
        multiplicity = {s: 1 for s, _ in keys}
    stats = np.asarray(stats, dtype=np.float64)
    if len(keys) != len(stats) or stats.ndim != 3 or stats.shape[2] != len(STAT_NAMES):
        raise ValueError("Cluster statistics shape/key mismatch")
    count = stats[:, :, 0]
    copies = np.asarray([multiplicity.get(wsi, 0) for wsi, _ in keys], dtype=np.float64)
    if (copies < 0).any():
        raise ValueError("Negative cluster multiplicity")
    factors = np.broadcast_to(copies[:, None], count.shape).copy()
    present = np.ones(stats.shape[1], dtype=bool)
    if primary:
        factors.fill(0)
        categories = np.asarray([category for _, category in keys], dtype=str)
        for category in class_values:
            take = categories == str(category)
            mass = ((count[take] > 0) * copies[take, None]).sum(0)
            present &= mass > 0
            denominator = len(class_values) * mass[None, :] * count[take]
            factors[take] = np.divide(
                copies[take, None], denominator,
                out=np.zeros_like(denominator), where=denominator > 0,
            )
    return pool_with_factors(stats, factors), present


def pool_with_factors(stats, factors):
    """Vectorized centered merge, preserving arbitrarily small genuine variance."""
    count = stats[:, :, 0]
    mass = count * factors
    total = mass.sum(0)
    output = np.zeros(stats.shape[1:], dtype=np.float64)
    output[:, 0] = total
    if len(stats) == 0:
        return output
    # Anchor each mean to an observed cluster; constant columns then stay exact.
    first = np.argmax(mass > 0, axis=0)
    columns = np.arange(stats.shape[1])
    anchors = stats[first, columns, 1:3]
    for k in (1, 2):
        displacement = stats[:, :, k] - anchors[None, :, k - 1]
        output[:, k] = anchors[:, k - 1] + np.divide(
            (mass * displacement).sum(0), total,
            out=np.zeros_like(total), where=total > 0,
        )
    dy = stats[:, :, 1] - output[None, :, 1]
    dp = stats[:, :, 2] - output[None, :, 2]
    output[:, 3] = (factors * stats[:, :, 3] + mass * dy * dy).sum(0)
    output[:, 4] = (factors * stats[:, :, 4] + mass * dp * dp).sum(0)
    output[:, 5] = (factors * stats[:, :, 5] + mass * dy * dp).sum(0)
    output[:, 6:] = (factors[:, :, None] * stats[:, :, 6:]).sum(0)
    output[total == 0] = 0
    return output


def family_score(metrics, targets, included=None):
    if included is None:
        included = [True] * len(targets)
    families = dict.fromkeys(target["family"] for target in targets)
    scores = {}
    for family in families:
        values = [metrics[j]["R2"] for j, target in enumerate(targets)
                  if target["family"] == family and included[j]]
        scores[family] = (float(np.mean(values)) if values
                          and all(v is not None for v in values) else None)
    score = (float(np.mean(list(scores.values())))
             if all(v is not None for v in scores.values()) else None)
    return score, scores
