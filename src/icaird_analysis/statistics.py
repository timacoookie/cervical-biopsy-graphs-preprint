"""Cluster resampling and descriptive intervals for exploratory analyses."""

from __future__ import annotations

from collections import defaultdict

import numpy as np


def bootstrap_plan(cluster_ids, strata=None):
    original = list(cluster_ids)
    labels = list(map(str, original))
    if (not labels or any(value is None for value in original)
            or any(not label.strip() for label in labels)):
        raise ValueError("Bootstrap needs nonempty independent cluster identifiers")
    groups = defaultdict(list)
    for index, label in enumerate(labels):
        groups[label].append(index)
    crossed = False
    if strata is not None:
        if len(strata) != len(labels):
            raise ValueError("Strata and cluster rows differ")
        crossed = any(len({str(strata[i]) for i in rows}) > 1 for rows in groups.values())
    stratified = strata is not None and not crossed
    buckets = defaultdict(list)
    for label in sorted(groups):
        rows = groups[label]
        bucket = str(strata[rows[0]]) if stratified else "all"
        buckets[bucket].append(label)
    return {
        "method": "stratified_cluster" if stratified else "ordinary_cluster",
        "crossing_cluster_fallback": crossed,
        "n_clusters": len(groups),
        "stratum_cluster_counts": {key: len(value) for key, value in buckets.items()},
        "singleton_strata": [key for key, value in buckets.items() if len(value) == 1],
        "interval_eligible": len(groups) >= 2 and any(len(v) > 1 for v in buckets.values()),
        "groups": dict(groups), "buckets": dict(buckets),
    }


def bootstrap_weights(cluster_ids, *, repeats=5000, seed=20261114, strata=None):
    """Yield multiplicities; a patient's windows/classes are always transferred together."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError("Positive bootstrap repeat count required")
    plan = bootstrap_plan(cluster_ids, strata)
    labels = list(plan["groups"])
    index = {label: i for i, label in enumerate(labels)}
    row_cluster = np.empty(len(cluster_ids), dtype=np.int64)
    for label, rows in plan["groups"].items():
        row_cluster[rows] = index[label]
    buckets = [np.asarray([index[label] for label in members], dtype=np.int64)
               for members in plan["buckets"].values()]
    rng = np.random.Generator(np.random.PCG64(seed))
    for _ in range(repeats):
        counts = np.zeros(len(labels), dtype=np.int64)
        for members in buckets:
            counts[members] = rng.multinomial(
                len(members), np.full(len(members), 1 / len(members)),
            )
        yield counts[row_cluster]


def interval(draws, *, n_clusters, level=0.95):
    """Undefined replicates remain undefined; never redraw or invent observations."""
    if not 0 < level < 1:
        raise ValueError("Confidence level must lie strictly between zero and one")
    values = np.asarray(draws, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("Interval requires a one-dimensional sequence of draws")
    defined = values[np.isfinite(values)]
    result = {"level": level, "requested": len(values), "defined": len(defined),
              "lower": None, "upper": None, "reason": None}
    if n_clusters < 2:
        result["reason"] = "fewer_than_two_independent_clusters"
    elif not len(defined):
        result["reason"] = "no_defined_replicates"
    else:
        result["lower"], result["upper"] = map(float, np.quantile(
            defined, [(1 - level) / 2, 1 - (1 - level) / 2], method="linear",
        ))
    return result
