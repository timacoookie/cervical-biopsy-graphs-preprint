"""Fifteen summaries of final selected objects, without graph construction."""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.spatial import cKDTree

MORPHOMETRY = ("nucleus_area", "nucleus_perimeter", "nucleus_roundness")
SUMMARY_COLUMNS = tuple(
    f"{field}_{stat}"
    for field in MORPHOMETRY
    for stat in ("median", "iqr", "mean", "std")
) + ("density_per_mm2", "nn_median_um", "nn_iqr_um")


def summarize(objects: pl.DataFrame) -> pl.DataFrame:
    """Population SD (ddof=0), linear IQR; cKDTree exact k=2, one NN thread.

    Objects are sorted once by window ordinal/record ordinal. The only Python
    hot-path loop is over final P windows, using NumPy slices, no per-window
    DataFrame allocation and no dense pairwise distance matrix. k=2 preserves
    a distinct object's zero distance even when midpoint coordinates coincide.
    """
    schema = {"patch_id": pl.String, "N_pair": pl.UInt64}
    schema.update({name: pl.Float64 for name in SUMMARY_COLUMNS})
    schema.update({"N_density": pl.UInt64})
    if objects.is_empty():
        return pl.DataFrame(schema=schema)
    aggregations = [
        pl.len().cast(pl.UInt64).alias("N_pair"),
        pl.col("density_member").sum().cast(pl.UInt64).alias("N_density"),
    ]
    for field in MORPHOMETRY:
        value = pl.col(field)
        aggregations.extend(
            [
                value.median().alias(f"{field}_median"),
                (
                    value.quantile(0.75, interpolation="linear")
                    - value.quantile(0.25, interpolation="linear")
                ).alias(f"{field}_iqr"),
                value.mean().alias(f"{field}_mean"),
                value.std(ddof=0).alias(f"{field}_std"),
            ]
        )
    result = objects.group_by("patch_id", maintain_order=True).agg(aggregations)
    ordinals = objects["ordinal"].to_numpy()
    starts = np.r_[0, np.flatnonzero(ordinals[1:] != ordinals[:-1]) + 1]
    stops = np.r_[starts[1:], len(ordinals)]
    coordinates = objects.select("midpoint_x_um", "midpoint_y_um").to_numpy()
    median = np.empty(len(starts), dtype=np.float64)
    iqr = np.empty(len(starts), dtype=np.float64)
    for index, (start, stop) in enumerate(zip(starts, stops, strict=True)):
        points = coordinates[start:stop]
        if len(points) < 2:
            raise ValueError("Final P window has fewer than two objects")
        distances, _ = cKDTree(points).query(points, k=2, eps=0, workers=1)
        nearest = distances[:, 1]
        if not np.isfinite(nearest).all():
            raise ValueError("Nonfinite nearest-neighbour distance")
        q25, q50, q75 = np.quantile(nearest, [0.25, 0.5, 0.75], method="linear")
        median[index], iqr[index] = q50, q75 - q25
    return result.with_columns(
        pl.Series("nn_median_um", median),
        pl.Series("nn_iqr_um", iqr),
    )
