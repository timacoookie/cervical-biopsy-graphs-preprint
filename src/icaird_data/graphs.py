"""Delaunay edges in UID order and observed background on the QC raster."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import Delaunay, QhullError

QHULL_OPTIONS = "Qbb Qc Qz Q12"


@dataclass
class GraphResult:
    graph_id: str
    edges: np.ndarray | None
    status: str = "COMPLETE"
    reason: str | None = None
    parameters: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)

    @property
    def params(self) -> dict:
        return self.parameters

def canonical_edges(pairs: np.ndarray, uid_order: np.ndarray) -> np.ndarray:
    """Original node indices, oriented and sorted by their lexical UID ranks."""
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2).copy()
    if not len(pairs):
        return pairs
    rank = np.empty(len(uid_order), dtype=np.int64)
    rank[uid_order] = np.arange(len(uid_order))
    reverse = rank[pairs[:, 0]] > rank[pairs[:, 1]]
    pairs[reverse] = pairs[reverse, ::-1]
    pairs = np.unique(pairs, axis=0)
    order = np.lexsort((rank[pairs[:, 1]], rank[pairs[:, 0]]))
    return np.ascontiguousarray(pairs[order], dtype=np.int64)


def _delaunay(
    points: np.ndarray, uid_order: np.ndarray, duplicate_excess: int
) -> GraphResult:
    diagnostics = {
        "qhull_options": QHULL_OPTIONS,
        "qhull_status": "NOT_RUN",
        "exact_duplicate_excess_nodes": duplicate_excess,
        "omitted_vertices": [],
        "coplanar": [],
        "zero_area_triangles": 0,
        "coordinate_origin": "minimum_record_uid",
    }

    def failed(reason: str) -> GraphResult:
        return GraphResult("delaunay", None, "FAILED", reason, {}, diagnostics)

    if len(points) < 3:
        return failed("FEWER_THAN_THREE_POINTS")
    if duplicate_excess:
        return failed("EXACT_DUPLICATE_COORDINATES")
    # Canonicalize before translation: a different input-first origin can
    # change Qhull's finite-precision choice of a cocircular diagonal.
    ordered = points[uid_order]
    local = ordered - ordered[0]
    shifted = local - local.mean(axis=0)
    singular = np.linalg.svd(shifted, compute_uv=False)
    tolerance = float(np.finfo(np.float64).eps * max(shifted.shape) * singular[0])
    diagnostics["near_collinear_svd_tolerance_um"] = tolerance
    diagnostics["near_collinear"] = bool(singular[-1] <= tolerance)
    vector = local[1] - local[0]
    cross = (
        vector[0] * (local[:, 1] - local[0, 1])
        - vector[1] * (local[:, 0] - local[0, 0])
    )
    diagnostics["float64_exact_collinear"] = bool(np.all(cross == 0))
    if diagnostics["float64_exact_collinear"]:
        return failed("COLLINEAR_COORDINATES")
    try:
        triangulation = Delaunay(local, qhull_options=QHULL_OPTIONS)
    except QhullError as error:
        diagnostics["qhull_status"] = "FAILED"
        diagnostics["qhull_error"] = str(error)
        return failed("QHULL_ERROR")
    diagnostics["qhull_status"] = "COMPLETED"
    simplices = np.asarray(triangulation.simplices, dtype=np.int64)
    if np.any(simplices < 0) or np.any(simplices >= len(local)):
        return failed("QHULL_INVALID_VERTEX_INDEX")
    triangles = uid_order[simplices]
    diagnostics["omitted_vertices"] = np.setdiff1d(
        np.arange(len(local)), np.unique(triangles)
    ).tolist()
    coplanar = triangulation.coplanar.copy()
    if len(coplanar):
        coplanar[:, 0] = uid_order[coplanar[:, 0]]
        coplanar[:, 2] = uid_order[coplanar[:, 2]]
    diagnostics["coplanar"] = coplanar.tolist()
    diagnostics["coplanar_columns"] = [
        "original_node_index", "simplex_index", "original_nearest_vertex_index"
    ]
    a = local[simplices[:, 1]] - local[simplices[:, 0]]
    b = local[simplices[:, 2]] - local[simplices[:, 0]]
    twice_area = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    diagnostics["zero_area_triangles"] = int(np.count_nonzero(twice_area == 0))
    if diagnostics["omitted_vertices"] or diagnostics["coplanar"]:
        return failed("OMITTED_OR_COPLANAR_VERTICES")
    if diagnostics["zero_area_triangles"] or not np.all(np.isfinite(twice_area)):
        return failed("DEGENERATE_TRIANGLES")
    pairs = np.concatenate(
        (triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [0, 2]])
    )
    return GraphResult(
        "delaunay", canonical_edges(pairs, uid_order), diagnostics=diagnostics
    )


GRAPH_VERSION = "stage2-delaunay-q95-bg2-v1"
RADIUS_UM = 39.461413114585746
BACKGROUND_UM = 2.0
WINDOW_SIDE_UM = 112.0




def retained_mask(length_um, background_um):
    """Inclusive FP64 boundaries; background is the sum of observed intervals."""
    lengths = np.asarray(length_um, dtype=np.float64)
    background = np.asarray(background_um, dtype=np.float64)
    if (lengths.shape != background.shape or not np.isfinite(lengths).all()
            or not np.isfinite(background).all() or np.any(lengths < 0)
            or np.any(background < 0)):
        raise ValueError("INVALID_EDGE_LENGTH_OR_BACKGROUND")
    return (lengths <= RADIUS_UM) & (background <= BACKGROUND_UM)


def build_candidates(xy_um, uids):
    """Canonical Delaunay with O(N+E) distance storage."""
    xy = np.asarray(xy_um, dtype=np.float64)
    identifiers = tuple(str(value) for value in uids)
    if xy.shape != (len(identifiers), 2) or not np.isfinite(xy).all():
        raise ValueError("INVALID_COORDINATES")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("DUPLICATE_RECORD_UID")
    uid_order = np.asarray(
        sorted(range(len(xy)), key=identifiers.__getitem__), dtype=np.int64,
    )
    local = xy - xy[0] if len(xy) else xy.copy()
    duplicates = len(xy) - len(np.unique(local, axis=0))
    graph = _delaunay(xy, uid_order, duplicates)
    if graph.status != "COMPLETE":
        return graph, None, None
    pairs = graph.edges
    # Match build_graphs' translated hypot exactly, without its NxN matrices.
    delta = local[pairs[:, 0]] - local[pairs[:, 1]]
    lengths = np.hypot(delta[:, 0], delta[:, 1])
    if not np.isfinite(lengths).all():
        raise ValueError("NONFINITE_DISTANCE")
    selected = lengths <= RADIUS_UM
    return graph, pairs[selected].copy(), lengths[selected].copy()



QC_LENGTH_FIELDS = (
    "tissue_length_um",
    "background_length_um",
    "artifact_length_um",
    "outside_support_length_um",
    "unmapped_length_um",
)
LENGTH_ATOL_UM = 1e-9
LENGTH_RTOL = 1e-10


def _validate(xy_um, edges, context: dict):
    xy = np.asarray(xy_um, dtype=np.float64)
    pairs = np.asarray(edges)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("Finite N by 2 physical coordinates are required")
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in "iu":
        raise ValueError("Integer M by 2 edge indices are required")
    if np.any(pairs < 0) or np.any(pairs >= len(xy)):
        raise ValueError("Edge index outside the unchanged node set")
    mapped = np.asarray(context["mapped"])
    support = np.asarray(context["support"])
    if mapped.ndim != 2 or min(mapped.shape) < 1 or mapped.dtype.kind not in "iu":
        raise ValueError("A nonempty integer GrandQC map is required")
    if support.shape != mapped.shape or support.dtype != np.bool_:
        raise ValueError("QC support must be Boolean with the same raster shape")
    origin = np.asarray(context["raster_origin_um"], dtype=np.float64)
    end = np.asarray(context["raster_end_um"], dtype=np.float64)
    if origin.shape != (2,) or end.shape != (2,):
        raise ValueError("Physical raster endpoints require two axes")
    if not np.isfinite(np.r_[origin, end]).all() or np.any(end <= origin):
        raise ValueError("Invalid physical raster footprint")
    return xy, pairs.astype(np.int64, copy=False), mapped, support, origin, end


def diagnose_edges(
    xy_um, edges, context: dict, *, buffer_bytes: int,
) -> np.ndarray:
    """Measure one union of unique edges once, with a runtime memory budget.

    Exact parametric intersections with every crossed raster boundary separate
    constant-class intervals. No sparse sampling, epsilon, clipping or edge
    deletion is used. The buffer bounds concurrent work, never scientific scope.
    """
    if type(buffer_bytes) is not int or buffer_bytes < 1:
        raise ValueError("Positive diagnostic work-buffer bytes are required")
    xy, pairs, mapped, support, origin, end = _validate(xy_um, edges, context)
    height, width = mapped.shape
    step = (end - origin) / np.array([width, height], dtype=np.float64)
    boundaries = [
        origin[axis] + np.arange(size + 1) * step[axis]
        for axis, size in enumerate((width, height))
    ]
    arrays = {"background_length_um": np.zeros(len(pairs), dtype=np.float64)}
    lengths = np.hypot(*(xy[pairs[:, 1]] - xy[pairs[:, 0]]).T)
    batch_edges = max(1, buffer_bytes // ((width + height + 4) * 128))
    for start in range(0, len(pairs), batch_edges):
        stop = min(start + batch_edges, len(pairs))
        pair = pairs[start:stop]
        first = xy[pair[:, 0]]
        delta = xy[pair[:, 1]] - first
        crossings = [np.zeros((len(pair), 1)), np.ones((len(pair), 1))]
        for axis in (0, 1):
            time = np.ones((len(pair), len(boundaries[axis])))
            np.divide(
                boundaries[axis][None, :] - first[:, axis, None],
                delta[:, axis, None],
                out=time,
                where=delta[:, axis, None] != 0,
            )
            time[(time <= 0) | (time >= 1)] = 1.0
            crossings.append(time)
        ordered = np.sort(np.concatenate(crossings, axis=1), axis=1)
        dt = np.diff(ordered, axis=1)
        midpoint = (ordered[:, :-1] + ordered[:, 1:]) * 0.5
        positions = first[:, None, :] + midpoint[:, :, None] * delta[:, None, :]
        within = np.all((positions >= origin) & (positions < end), axis=2)
        index = np.zeros(positions.shape, dtype=np.int64)
        index[within] = np.floor((positions[within] - origin) / step).astype(np.int64)
        index -= ((positions < origin + index * step) & within[:, :, None]).astype(
            np.int64,
        )
        index += (
            (positions >= origin + (index + 1) * step) & within[:, :, None]
        ).astype(np.int64)
        if np.any(within & (
            (index[:, :, 0] < 0) | (index[:, :, 0] >= width)
            | (index[:, :, 1] < 0) | (index[:, :, 1] >= height)
        )):
            raise ValueError("Raster footprint index cannot be reconciled")
        labels = np.zeros(within.shape, dtype=mapped.dtype)
        valid = np.zeros(within.shape, dtype=bool)
        labels[within] = mapped[index[:, :, 1][within], index[:, :, 0][within]]
        valid[within] = support[index[:, :, 1][within], index[:, :, 0][within]]
        physical = dt * lengths[start:stop, None]
        masks = {
            "tissue_length_um": valid & (labels == 1),
            "background_length_um": valid & (labels == 7),
            "artifact_length_um": valid & (labels >= 2) & (labels <= 6),
            "outside_support_length_um": ~valid,
            "unmapped_length_um": valid & ((labels == 0) | (labels > 7)),
        }
        measured = {name: np.sum(physical * selected, axis=1)
                    for name, selected in masks.items()}
        total = sum(measured[name] for name in QC_LENGTH_FIELDS)
        if not np.allclose(total, lengths[start:stop], rtol=LENGTH_RTOL, atol=LENGTH_ATOL_UM):
            raise ValueError("QC lengths do not sum to edge length")
        arrays["background_length_um"][start:stop] = measured["background_length_um"]
    return arrays["background_length_um"]
