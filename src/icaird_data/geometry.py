"""Bounded vector geometry, retaining the accepted reader-L0 conventions."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import shapely
from shapely.geometry import shape

CATEGORIES = (
    "normal_inflammation",
    "low_grade",
    "high_grade",
    "malignant",
)
CATEGORY_IDS = {name: index + 1 for index, name in enumerate(CATEGORIES)}


def grid_indices(coordinates: np.ndarray, mpp: float) -> np.ndarray:
    """One half-open physical112um cell, using actual producer arithmetic.

    Multiplication in the inverse can round a boundary to the neighbouring
    cell. The final comparisons use (index * 112) / mpp, exactly as production
    selection._box_row; no point rounding, epsilon, or nearest-S assignment.
    """
    if not math.isfinite(mpp) or mpp <= 0:
        raise ValueError("An explicit finite positive native MPP is required")
    values = np.asarray(coordinates, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite midpoint in grid assignment")
    quotient = values * mpp / 112.0
    if np.any(np.abs(quotient) >= np.iinfo(np.int64).max - 2):
        raise ValueError("Coordinate exceeds the exact grid index domain")
    indices = np.floor(quotient).astype(np.int64)
    lower = (indices * 112.0) / mpp
    indices -= values < lower
    upper = ((indices + 1) * 112.0) / mpp
    indices += values >= upper
    lower = (indices * 112.0) / mpp
    upper = ((indices + 1) * 112.0) / mpp
    if np.any((values < lower) | (values >= upper)):
        raise ValueError("Cannot reconcile midpoint with physical grid bounds")
    return indices


class ROIIndex:
    """Four prepared category unions; bounded batch boundary-inclusive lookup.

    Polygon covers(point) includes boundaries and respects holes. Category unions avoid
    multiplying one object by same-class overlapping annotation geometries.
    """

    def __init__(self, categories: Mapping[str, Any]) -> None:
        unknown = set(categories) - set(CATEGORIES)
        if unknown:
            raise ValueError(f"Unknown ROI categories: {sorted(unknown)}")
        self.categories = {}
        for name, geometry in categories.items():
            if geometry.geom_type not in {"Polygon", "MultiPolygon"}:
                raise ValueError(f"ROI {name} is not Polygon/MultiPolygon")
            if geometry.is_empty or not geometry.is_valid:
                raise ValueError(f"Invalid/empty ROI union for {name}")
            if not np.isfinite(shapely.get_coordinates(geometry)).all():
                raise ValueError(f"Nonfinite ROI coordinates for {name}")
            shapely.prepare(geometry)
            self.categories[name] = geometry

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> ROIIndex:
        if document.get("coordinate_system") != "reader_l0":
            raise ValueError("ROI must explicitly use reader_l0 coordinates")
        if document.get("transform_to_reader_l0") != [1, 0, 0, 0, 1, 0]:
            raise ValueError("Normalized ROI requires explicit identity transform")
        records = document.get("rois")
        if not isinstance(records, list):
            raise ValueError("Missing normalized ROI list is not empty ROI")
        groups: dict[str, list[Any]] = {}
        for record in records:
            category = record["category"]
            geometry = shape(record["geometry"])
            if (
                category not in CATEGORY_IDS
                or geometry.geom_type not in {"Polygon", "MultiPolygon"}
                or geometry.is_empty
                or not geometry.is_valid
                or not np.isfinite(shapely.get_coordinates(geometry)).all()
            ):
                raise ValueError(f"Invalid normalized ROI: {record.get('roi_id')}")
            groups.setdefault(category, []).append(geometry)
        return cls({key: shapely.union_all(value) for key, value in groups.items()})

    def memberships(
        self, x: np.ndarray, y: np.ndarray, batch_rows: int = 100_000
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return 4-bit membership and unique category ID (zero=none/multiple)."""
        if batch_rows < 1:
            raise ValueError("geometry_batch_rows must be positive")
        if len(x) != len(y):
            raise ValueError("Coordinate array length mismatch")
        bits = np.zeros(len(x), dtype=np.uint8)
        for start in range(0, len(x), batch_rows):
            stop = min(start + batch_rows, len(x))
            points = shapely.points(x[start:stop], y[start:stop])
            for category, geometry in self.categories.items():
                bit = np.uint8(1 << (CATEGORY_IDS[category] - 1))
                bits[start:stop] |= shapely.covers(geometry, points) * bit
        unique = np.zeros(len(x), dtype=np.uint8)
        for category_id in CATEGORY_IDS.values():
            unique[bits == (1 << (category_id - 1))] = category_id
        return bits, unique
