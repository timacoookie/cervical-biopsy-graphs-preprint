"""Tissue contours and intersections on the fixed physical grid."""
from __future__ import annotations
import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np
import shapely
from .contours import validate_metadata, _parts, _union, validate_polygons
TOLERANCE_L0 = 1e-7
INTERSECTION_GROUP_COLUMNS = 32
INTERSECTION_GROUP_ROWS = 8

def load_tissue(
    mask_path: Path | None, report_path: Path | None, metadata: dict, slide_id: str,
    *, split: str = "train",
) -> tuple[object, dict]:
    """Known zero and unknown are different. Missing contours remain unknown."""
    receipt = {
        "mask_status": "missing",
        "mask_path": str(mask_path) if mask_path else None,
        "report_path": str(report_path) if report_path else None,
    }
    if mask_path is None or not mask_path.is_file():
        receipt["issue"] = (
            "No saved areal mask; historical no_tissue is not an observed empty contour"
        )
        return shapely.GeometryCollection(), receipt
    try:
        data = json.loads(mask_path.read_text())
    except (OSError, ValueError, UnicodeError) as error:
        return shapely.GeometryCollection(), {
            **receipt,
            "mask_status": "unreadable",
            "issue": str(error),
        }
    try:
        if report_path is None or not report_path.is_file():
            raise ValueError("Registered provenance report absent")
        report = json.loads(report_path.read_text())
        geom = {**metadata, "slide_id": slide_id, "split": split}
        rings, validation = validate_polygons(data, report, geom, slide_id, split=split)
        # Lines have zero area. Preserve each polygon and its holes.
        from shapely.geometry import shape

        if any(not shape(f["geometry"]).is_valid for f in data["features"]):
            raise ValueError("Invalid original feature topology; no silent repair")
        parts = [shapely.Polygon(p[0], p[1:]) for p in rings]
        if not all(p.is_valid for p in parts):
            raise ValueError("Invalid areal topology; no silent repair")
        tissue = _union(parts)
        if not tissue.is_valid:
            raise ValueError("Invalid tissue union")
        receipt.update(
            mask_status="mask_ok",
            issue="",
            validation=validation,
            tissue_mpp=report["manifest_row"].get("tissue_mpp"),
            tissue_area_um2=tissue.area
            * metadata["mpp"]["mpp_x"]
            * metadata["mpp"]["mpp_y"],
            source_non_areal_parts=len(validation["non_areal_parts"]),
        )
        receipt["validation"].pop("non_areal_parts")
        return tissue, receipt
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        shapely.errors.GEOSException,
    ) as error:
        return shapely.GeometryCollection(), {
            **receipt,
            "mask_status": "transform_unresolved",
            "issue": str(error),
        }


def boxes_for_keys(keys: np.ndarray, metadata: dict) -> np.ndarray:
    width, height, mx, my = validate_metadata(metadata)
    keys = np.asarray(keys, dtype=np.int64).reshape(-1, 2)
    rows, cols = keys.T
    return shapely.box(
        cols * 112 / mx,
        rows * 112 / my,
        np.minimum((cols + 1) * 112 / mx, width),
        np.minimum((rows + 1) * 112 / my, height),
    )


def _rectangle_areas_direct(
    geom: object,
    boxes: np.ndarray,
    batch_size: int = 2048,
    *,
    tolerance_l0: float = TOLERANCE_L0,
) -> np.ndarray:
    """Fast exact containment; GEOS intersections only for boundary rectangles."""
    result = np.zeros(len(boxes), dtype=float)
    if geom.is_empty or not len(boxes):
        return result
    shapely.prepare(geom)
    for start in range(0, len(boxes), batch_size):
        chunk = boxes[start : start + batch_size]
        inside = shapely.covers(geom, chunk)
        vals = np.zeros(len(chunk))
        vals[inside] = shapely.area(chunk[inside])
        boundary = (~inside) & shapely.intersects(geom, chunk)
        vals[boundary] = shapely.area(shapely.intersection(geom, chunk[boundary]))
        vals[vals <= tolerance_l0] = 0
        result[start : start + len(chunk)] = vals
    return result


def rectangle_areas(
    geom: object,
    boxes: np.ndarray,
    batch_size: int = 2048,
    *,
    tolerance_l0: float = TOLERANCE_L0,
) -> np.ndarray:
    """Exact areas with local contour clipping before boundary intersections.

    Prepared containment/intersection tests identify boundary rectangles. Group
    those rectangles on a global-origin 32x8 grid measured in their maximum
    available width/height (normally the untruncated field). Intersect the source
    contour with each group's enclosing rectangle once, then use the original
    exact method within that rectangle. Each requested box lies entirely inside
    its group's enclosing rectangle, so holes and multipart areas are preserved.
    Grouping changes runtime only; there is no simplification or morphology.
    The default preserves historical callers. Stage 1 explicitly passes zero
    so every computed positive area survives; no scientific tolerance is added.
    """
    if not math.isfinite(tolerance_l0) or tolerance_l0 < 0 or batch_size < 1:
        raise ValueError("Invalid area tolerance or geometry batch size")
    result = np.zeros(len(boxes), dtype=float)
    if geom.is_empty or not len(boxes):
        return result
    shapely.prepare(geom)
    inside = shapely.covers(geom, boxes)
    result[inside] = shapely.area(boxes[inside])
    # Preserve the direct method even for fully covered sub-tolerance edge boxes.
    result[result <= tolerance_l0] = 0
    boundary_ids = np.flatnonzero((~inside) & shapely.intersects(geom, boxes))
    if not len(boundary_ids):
        return result
    bounds = shapely.bounds(boxes[boundary_ids])
    widths = bounds[:, 2] - bounds[:, 0]
    heights = bounds[:, 3] - bounds[:, 1]
    scale = np.array(
        [
            max(widths.max(), 1) * INTERSECTION_GROUP_COLUMNS,
            max(heights.max(), 1) * INTERSECTION_GROUP_ROWS,
        ]
    )
    groups = np.floor(bounds[:, :2] / scale).astype(np.int64)
    _, inverse = np.unique(groups, axis=0, return_inverse=True)
    for group_id in range(int(inverse.max()) + 1):
        local = np.flatnonzero(inverse == group_id)
        ids = boundary_ids[local]
        local_bounds = bounds[local]
        enclosing = shapely.box(
            *local_bounds[:, :2].min(axis=0), *local_bounds[:, 2:].max(axis=0)
        )
        clipped = shapely.intersection(geom, enclosing)
        if not clipped.is_valid:
            raise ValueError("Exact partition clipping produced invalid geometry")
        result[ids] = _rectangle_areas_direct(
            clipped, boxes[ids], batch_size, tolerance_l0=tolerance_l0
        )
    result[result <= tolerance_l0] = 0
    return result


def tissue_grid(
    tissue: object,
    metadata: dict,
    batch_size: int = 2048,
    *,
    tolerance_l0: float = TOLERANCE_L0,
) -> dict:
    """Enumerate exact positive intersections once, retaining sparse components.

    Components are the maximal Polygon parts of the areal union. Edge-connected
    parts merge; parts meeting only at one point remain distinct. No component
    area threshold, rasterization, contour simplification or morphology is added.
    ``tolerance_l0=0`` is the active strict-positive contract; its bbox search
    includes neighbouring cells to avoid inverse-transform rounding omissions.
    """
    width, height, mx, my = validate_metadata(metadata)
    components = sorted(_parts(tissue), key=lambda g: (g.bounds, g.wkb_hex))
    values: dict[tuple[int, int], list[tuple[int, float]]] = defaultdict(list)
    for ci, g in enumerate(components):
        left, top, right, bottom = g.bounds
        c0, r0 = max(0, math.floor(left * mx / 112)), max(0, math.floor(top * my / 112))
        c1, r1 = (
            min(math.ceil(width * mx / 112), math.ceil(right * mx / 112)),
            min(math.ceil(height * my / 112), math.ceil(bottom * my / 112)),
        )
        if tolerance_l0 == 0:
            # Bbox search only: exact area > 0 still determines membership.
            c0, r0 = max(0, c0 - 1), max(0, r0 - 1)
            c1 = min(math.ceil(width * mx / 112), c1 + 1)
            r1 = min(math.ceil(height * my / 112), r1 + 1)
        for row in range(r0, r1):
            for start in range(c0, c1, batch_size):
                keys = np.column_stack(
                    (
                        np.full(min(batch_size, c1 - start), row),
                        np.arange(start, min(c1, start + batch_size)),
                    )
                )
                areas = (
                    rectangle_areas(
                        g,
                        boxes_for_keys(keys, metadata),
                        batch_size,
                        tolerance_l0=tolerance_l0,
                    )
                    * mx
                    * my
                )
                for key, a in zip(keys[areas > 0], areas[areas > 0], strict=True):
                    values[tuple(map(int, key))].append((ci, float(a)))
    keys = np.asarray(sorted(values), dtype=np.int64).reshape(-1, 2)
    ir, ic, areas = [], [], []
    for wi, key in enumerate(map(tuple, keys)):
        for ci, a in values[key]:
            ir.append(wi)
            ic.append(ci)
            areas.append(a)
    overlap = (
        np.asarray(ir, dtype=np.int64),
        np.asarray(ic, dtype=np.int64),
        np.asarray(areas, dtype=float),
    )
    tissue_areas = np.bincount(overlap[0], weights=overlap[2], minlength=len(keys))
    component_areas = np.asarray([g.area * mx * my for g in components])
    if not np.allclose(
        np.bincount(overlap[1], weights=overlap[2], minlength=len(components)),
        component_areas,
        rtol=1e-10,
        atol=1e-5,
    ):
        raise ValueError("Grid does not partition component area")
    boxes = boxes_for_keys(keys, metadata)
    bounds = shapely.bounds(boxes)
    window_areas = shapely.area(boxes) * mx * my
    centers = (bounds[:, :2] + bounds[:, 2:]) / 2 * np.array([mx, my])
    return {
        "keys": keys,
        "boxes": boxes,
        "bounds": bounds,
        "centers_um": centers,
        "window_area_um2": window_areas,
        "tissue_area_um2": tissue_areas,
        "tissue_fraction": tissue_areas / window_areas,
        "overlap": overlap,
        "component_area_um2": component_areas,
        "components": components,
    }
