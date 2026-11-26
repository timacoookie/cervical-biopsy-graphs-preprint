"""Component-first sampling on the fixed physical grid."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

STRATA_SIDE_WINDOWS = 16


def _matrix(values: Any, name: str, columns: int, dtype: Any) -> np.ndarray:
    result = np.asarray(values, dtype=dtype)
    if result.ndim != 2 or result.shape[1] != columns:
        raise ValueError(f"{name} must have shape (N, {columns})")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite values")
    return result


@dataclass(frozen=True)
class SpatialSamplingInput:
    """All known mask-positive windows and their sparse component areas.

    Rows are aligned across grid_rc, centers_um, tissue_area_um2, roi_mask and
    component_overlap_um2. Columns of the sparse matrix align with component
    IDs 0..K-1 and component_area_um2; its entries are exact positive intersected
    areas. Both row and column sums are checked, so a missing mask territory
    cannot silently improve a denominator. Component IDs/order must be stable.

    roi_mask marks positive-mask windows already in the immutable ROI base.
    roi_centers_um also includes ROI windows outside the mask, if present; those
    centers remain targets for whole-S distances without inventing mask area.
    Unknown masks must be handled by the caller, never represented as empty.
    """

    grid_rc: NDArray[np.int64]
    centers_um: NDArray[np.float64]
    tissue_area_um2: NDArray[np.float64]
    component_overlap_um2: tuple[
        NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]
    ]
    component_area_um2: NDArray[np.float64]
    roi_mask: NDArray[np.bool_]
    roi_centers_um: NDArray[np.float64]

    def __post_init__(self) -> None:
        raw_grid = np.asarray(self.grid_rc)
        if not np.issubdtype(raw_grid.dtype, np.integer):
            raise ValueError("grid_rc must use integer grid coordinates")
        grid = _matrix(raw_grid, "grid_rc", 2, np.int64)
        centers = _matrix(self.centers_um, "centers_um", 2, np.float64)
        roi_centers = _matrix(self.roi_centers_um, "roi_centers_um", 2, np.float64)
        area = np.asarray(self.tissue_area_um2, dtype=np.float64)
        component_area = np.asarray(self.component_area_um2, dtype=np.float64)
        roi = np.asarray(self.roi_mask)
        n = len(grid)
        if np.any(grid < 0) or len(np.unique(grid, axis=0)) != n:
            raise ValueError("grid_rc must be unique non-negative grid coordinates")
        if len(centers) != n or len(np.unique(centers, axis=0)) != n:
            raise ValueError("centers_um must align with unique grid windows")
        if area.shape != (n,) or not np.isfinite(area).all() or np.any(area <= 0):
            raise ValueError("tissue_area_um2 must contain positive areas for all rows")
        if (
            component_area.ndim != 1
            or not np.isfinite(component_area).all()
            or np.any(component_area <= 0)
        ):
            raise ValueError("component_area_um2 must contain positive component areas")
        if roi.dtype != np.bool_ or roi.shape != (n,):
            raise ValueError("roi_mask must be a boolean vector aligned with rows")
        if (
            not isinstance(self.component_overlap_um2, tuple)
            or len(self.component_overlap_um2) != 3
        ):
            raise ValueError(
                "component_overlap_um2 must be sparse (window, component, area) triplets"
            )
        windows, components, values = (
            np.asarray(a) for a in self.component_overlap_um2
        )
        if (
            windows.ndim != 1
            or components.shape != windows.shape
            or values.shape != windows.shape
            or not np.issubdtype(windows.dtype, np.integer)
            or not np.issubdtype(components.dtype, np.integer)
            or np.any(windows < 0)
            or np.any(windows >= n)
            or np.any(components < 0)
            or np.any(components >= len(component_area))
        ):
            raise ValueError(
                "Sparse overlap indices must be aligned valid integer vectors"
            )
        values = values.astype(np.float64)
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("component overlaps must be positive finite areas")
        # Row-sort sparse edges once. Repeated entries are harmless additive areas.
        edge_order = np.lexsort((components, windows))
        overlap = (
            windows[edge_order].astype(np.int64),
            components[edge_order].astype(np.int64),
            values[edge_order],
        )
        # Ledger tolerance only; this neither removes fragments nor sets eligibility.
        if not np.allclose(
            np.bincount(windows, weights=values, minlength=n),
            area,
            rtol=1e-9,
            atol=1e-5,
        ):
            raise ValueError(
                "Component overlap row sums do not equal window tissue areas"
            )
        if not np.allclose(
            np.bincount(components, weights=values, minlength=len(component_area)),
            component_area,
            rtol=1e-9,
            atol=1e-5,
        ):
            raise ValueError(
                "Component overlap column sums do not equal component areas"
            )
        for name, value in (
            ("grid_rc", grid),
            ("centers_um", centers),
            ("tissue_area_um2", area),
            ("component_overlap_um2", overlap),
            ("component_area_um2", component_area),
            ("roi_mask", roi),
            ("roi_centers_um", roi_centers),
        ):
            object.__setattr__(self, name, value)


def _component_areas(
    data: SpatialSamplingInput, windows_selected: NDArray[np.bool_]
) -> NDArray[np.float64]:
    windows, components, values = data.component_overlap_um2
    included = windows_selected[windows]
    return np.bincount(
        components[included],
        weights=values[included],
        minlength=len(data.component_area_um2),
    )


def _eligible(data: SpatialSamplingInput, eligible: Any) -> NDArray[np.bool_]:
    result = np.asarray(eligible)
    if result.dtype != np.bool_ or result.shape != (len(data.grid_rc),):
        raise ValueError(
            "eligible must be a boolean vector aligned with all mask windows"
        )
    if np.any(result & data.roi_mask):
        raise ValueError(
            "Additional-window eligibility must exclude immutable ROI windows"
        )
    return result


def component_first_order(
    data: SpatialSamplingInput,
    eligible: NDArray[np.bool_],
    seed: int,
    *,
    strata_side_windows: int = STRATA_SIDE_WINDOWS,
) -> NDArray[np.int64]:
    """Return one full ordering; every budget is a prefix, never a new sample.

    Fixed before comparison: NumPy PCG64(seed), global-origin 32x32 grid-window
    strata, canonical row/column ordering. First visit available components not
    already represented by ROI in seeded random component-ID order. Pick their
    lowest seeded window-rank candidate and mark *all* its intersected components
    represented. If components outnumber budget, the prefix reports the remainder
    as unrepresented; there is no size cutoff or outcome-adapted priority.

    Then visit spatial strata in seeded random order, taking one remaining
    random-ranked window per stratum per round until exhausted. Sampling uses
    O(N + K + nonzero overlaps) space, not a dense pairwise distance matrix.
    """
    eligible = _eligible(data, eligible)
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if type(strata_side_windows) is not int or strata_side_windows < 1:
        raise ValueError("strata_side_windows must be a positive integer")
    indices = np.flatnonzero(eligible)
    if not len(indices):
        return np.empty(0, dtype=np.int64)
    indices = indices[np.lexsort((data.grid_rc[indices, 1], data.grid_rc[indices, 0]))]
    rng = np.random.Generator(np.random.PCG64(seed))
    rank = np.empty(len(indices), dtype=np.int64)
    rank[rng.permutation(len(indices))] = np.arange(len(indices))
    overlap_windows, overlap_components, _ = data.component_overlap_um2
    represented = _component_areas(data, data.roi_mask) > 0
    eligible_edges = eligible[overlap_windows]
    candidate_windows = overlap_windows[eligible_edges]
    candidate_components = overlap_components[eligible_edges]
    global_rank = np.full(len(eligible), len(indices), dtype=np.int64)
    global_rank[indices] = rank
    # Lowest random-ranked available window for each component, in O(E log E).
    by_component = np.lexsort((global_rank[candidate_windows], candidate_components))
    sorted_components = candidate_components[by_component]
    first = np.r_[True, sorted_components[1:] != sorted_components[:-1]]
    available_components = sorted_components[first]
    best = np.full(len(data.component_area_um2), -1, dtype=np.int64)
    best[available_components] = candidate_windows[by_component[first]]
    row_offsets = np.r_[
        0, np.cumsum(np.bincount(overlap_windows, minlength=len(eligible)))
    ]
    global_to_local = np.full(len(eligible), -1, dtype=np.int64)
    global_to_local[indices] = np.arange(len(indices))
    order: list[int] = []
    taken = np.zeros(len(indices), dtype=bool)
    for component in rng.permutation(
        available_components[~represented[available_components]]
    ):
        if represented[component]:
            continue
        original_index = int(best[component])
        order.append(original_index)
        taken[global_to_local[original_index]] = True
        represented[
            overlap_components[
                row_offsets[original_index] : row_offsets[original_index + 1]
            ]
        ] = True
    remaining = np.flatnonzero(~taken)
    if len(remaining):
        cells = data.grid_rc[indices[remaining]] // strata_side_windows
        _, inverse = np.unique(cells, axis=0, return_inverse=True)
        # Sort each stratum by the same preassigned random rank.
        grouped = np.lexsort((rank[remaining], inverse))
        counts = np.bincount(inverse)
        boundaries = np.concatenate(([0], np.cumsum(counts)))
        queues = [
            remaining[grouped[boundaries[i] : boundaries[i + 1]]]
            for i in rng.permutation(len(counts))
        ]
        active = queues
        round_index = 0
        while active:
            next_active = []
            for queue in active:
                order.append(int(indices[queue[round_index]]))
                if len(queue) > round_index + 1:
                    next_active.append(queue)
            active = next_active
            round_index += 1
    return np.asarray(order, dtype=np.int64)
