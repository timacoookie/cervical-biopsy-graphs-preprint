"""Exact GrandQC tissue-footprint/ROI intersections in the main environment.

Whole-window mixed is independent of the tissue map. Horizontal tissue runs
become rectangles; category unions are cached once per WSI. No rasterized ROI
centres, arbitrary intersection tolerance, or inferred nuclear eligibility.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np
from shapely.geometry import box, shape
from shapely.ops import unary_union

from .qc import class_counts, qc_gate, validate_geometry
from .selection import canonical_category

LOCAL_POLICY_VERSION = "whole-window-mixed-exact-tissue-footprints-local90-v1"


def normalize_category(value: Any) -> str:
    """Use the same explicit category normalization as immutable selection."""
    return canonical_category(value)


def _coordinates_are_finite(value: Any) -> bool:
    if isinstance(value, (list, tuple)):
        return all(_coordinates_are_finite(item) for item in value)
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def tissue_stripes(tissue: np.ndarray) -> Iterator[tuple[int, int, int]]:
    """Yield (row, start_column, exclusive_end_column) for each true run."""
    for row_number, row in enumerate(tissue):
        transitions = np.diff(np.concatenate(([False], row, [False])).astype(np.int8))
        starts, ends = np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)
        for start, end in zip(starts, ends, strict=True):
            yield row_number, int(start), int(end)


class LocalLabeler:
    """Reusable category-union cache for one saved normalized ROI document."""

    def __init__(self, roi_geometry: Mapping[str, Any]) -> None:
        if roi_geometry.get("coordinate_system") != "reader_l0":
            raise ValueError("Local ROI geometry must explicitly use reader_l0 coordinates")
        if roi_geometry.get("transform_to_reader_l0") != [1, 0, 0, 0, 1, 0]:
            raise ValueError("Saved reader-L0 ROI geometry requires its explicit identity transform")
        rois = roi_geometry.get("rois")
        if not isinstance(rois, list):
            raise ValueError("Missing normalized ROI list; missing is not an empty list")
        grouped: dict[str, list[Any]] = {}
        self.rois: list[tuple[dict, Any, str]] = []
        for record in rois:
            category = normalize_category(record["category"])
            document = record["geometry"]
            if document.get("type") not in {"Polygon", "MultiPolygon"}:
                raise ValueError(f"ROI {record.get('roi_id')} must be Polygon/MultiPolygon")
            if not _coordinates_are_finite(document.get("coordinates")):
                raise ValueError(f"Non-finite coordinates in ROI {record.get('roi_id')}")
            geometry = shape(document)
            if geometry.is_empty or not geometry.is_valid or not math.isfinite(geometry.area):
                raise ValueError(f"Invalid or empty ROI geometry: {record.get('roi_id')}")
            grouped.setdefault(category, []).append(geometry)
            self.rois.append((dict(record), geometry, category))
        self.categories = {
            category: unary_union(geometries)
            for category, geometries in sorted(grouped.items())
        }

    def derive(
        self, candidate: dict[str, Any], mapped: np.ndarray, support: np.ndarray,
        *, counts: dict | None = None, gate: dict | None = None,
    ) -> dict[str, Any]:
        validate_geometry(candidate)
        if counts is None:
            counts = class_counts(mapped, support)
        if gate is None:
            gate = qc_gate(counts)
        slide_category = normalize_category(candidate["slide_category"])
        x0, y0, x1, y1 = (float(candidate[key]) for key in ("x0_l0", "y0_l0", "x1_l0", "y1_l0"))
        dx, dy = (x1 - x0) / 224, (y1 - y0) / 224
        l0_to_um2 = float(candidate["mpp_x"]) * float(candidate["mpp_y"])
        window = box(x0, y0, x1, y1)
        intersections = {
            category: geometry.intersection(window)
            for category, geometry in self.categories.items()
        }
        window_areas = {
            category: float(geometry.area * l0_to_um2)
            for category, geometry in intersections.items()
        }
        present = sorted(category for category, area in window_areas.items() if area > 0)
        mixed = len(present) >= 2
        tissue = (mapped == 1) & support
        tissue_area = counts["T"] * 0.25
        area_terms: dict[str, list[float]] = {category: [] for category in self.categories}
        # Pre-clip category unions to the target window, bounding every later
        # intersection and retaining genuine fractional pixel-footprint areas.
        active = {category: intersections[category] for category in present}
        for row, start, end in tissue_stripes(tissue):
            stripe = box(x0 + start * dx, y0 + row * dy, x0 + end * dx, y0 + (row + 1) * dy)
            for category, geometry in active.items():
                if geometry.covers(stripe):
                    area = (end - start) * 0.25
                elif geometry.intersects(stripe):
                    area = float(geometry.intersection(stripe).area * l0_to_um2)
                else:
                    continue
                area_terms[category].append(area)
        # GEOS uses doubles. Do not round fractions or add a scientific epsilon
        # at 90%; fsum/stripe integration preserves the specified area convention.
        local_areas = {category: math.fsum(terms) for category, terms in area_terms.items()}
        if not all(math.isfinite(area) and area >= 0 for area in (*window_areas.values(), *local_areas.values())):
            raise ValueError("Non-finite or negative ROI intersection area")
        for category, area in local_areas.items():
            # Numerical ledger validation only: the tolerance does not alter
            # any positive-area predicate, 90% comparison, fraction or area.
            bound = min(tissue_area, window_areas[category])
            if area > bound and not math.isclose(area, bound, rel_tol=1e-10, abs_tol=1e-8):
                raise ValueError("ROI/tissue intersection exceeds its geometric area bound")
        coverage = {
            category: area / tissue_area if tissue_area else None
            for category, area in local_areas.items()
        }
        reasons: list[str] = []
        label, source = None, None
        if mixed:
            reasons.append("mixed_categories")
        if not tissue_area:
            reasons.append("no_usable_tissue")
        if not reasons:
            if slide_category == "normal_inflammation":
                label, source = "normal_inflammation", "slide_inherited"
            elif not present:
                reasons.append("pathological_context_without_roi_label")
            elif 10 * local_areas[present[0]] >= 9 * tissue_area:
                label, source = present[0], "roi_tissue_coverage"
            else:
                reasons.append("insufficient_local_tissue_coverage")
        roi_links = [
            {
                "roi_id": record["roi_id"],
                "category": category,
                "raw_category": record.get("raw_category", record["category"]),
                "whole_window_area_um2": float(area * l0_to_um2),
            }
            for record, geometry, category in self.rois
            if (area := geometry.intersection(window).area) > 0
        ]
        return {
            "patch_id": candidate["patch_id"],
            "candidate_ordinal": candidate["candidate_ordinal"],
            **gate,
            "local_policy_version": LOCAL_POLICY_VERSION,
            "mixed": mixed,
            "intersecting_categories": present,
            "whole_window_category_areas_um2": window_areas,
            "roi_links": roi_links,
            "tissue_area_um2": tissue_area,
            "tissue_roi_category_areas_um2": local_areas,
            "local_coverage": coverage,
            "local_label": label,
            "label_source": source,
            "local_label_eligible": label is not None,
            "local_label_status": "eligible" if label is not None else "ineligible",
            "local_reason_flags": reasons,
            "nuclear_status": "NOT_EVALUATED",
        }


def derive_local(
    candidate: dict[str, Any],
    mapped: np.ndarray,
    support: np.ndarray,
    roi_geometry: Mapping[str, Any],
) -> dict[str, Any]:
    """Convenience API; production should reuse LocalLabeler once per WSI."""
    return LocalLabeler(roi_geometry).derive(candidate, mapped, support)
