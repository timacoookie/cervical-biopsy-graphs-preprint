"""Select all positive ROI windows and a component-first tissue sample."""
from __future__ import annotations
from typing import Any
import math
import numpy as np
import shapely
from shapely.geometry import mapping
from shapely.strtree import STRtree
from .contours import validate_metadata, GRID_VERSION, _parts
from .tissue_grid import boxes_for_keys, tissue_grid
from .sampling import SpatialSamplingInput, component_first_order
def scientific_split(scientific: dict) -> str:
    """Cohort scope is explicit; the historical omitted scope remains train."""
    if not isinstance(scientific, dict):
        raise ValueError("Scientific scope must be an object")
    allowed = scientific.get("allowed_splits", ["train"])
    if allowed not in (["train"], ["valid"]):
        raise ValueError("Exactly one supported scientific scope is required: train or valid")
    return allowed[0]

CATEGORIES = ("normal_inflammation", "low_grade", "high_grade", "malignant")

_LABELS = {
    "normal": "normal_inflammation",
    "normal/inflammation": "normal_inflammation",
    "normal_inflammation": "normal_inflammation",
    "low grade": "low_grade",
    "low_grade": "low_grade",
    "high grade": "high_grade",
    "high_grade": "high_grade",
    "malignant": "malignant",
}


def canonical_category(raw: str) -> str:
    """Explicit diagnostic aliases; do not infer severity or unknown labels."""
    if not isinstance(raw, str) or raw.strip().casefold() not in _LABELS:
        raise ValueError(f"Unknown diagnostic category: {raw!r}")
    return _LABELS[raw.strip().casefold()]


def validate_rules(scientific: dict) -> None:
    """Check the fixed selection parameters."""
    accepted = {
        "grid_version": GRID_VERSION,
        "field_um": 112.0,
        "stride_um": 112.0,
        "target_side_px": 224,
        "target_mpp": 0.5,
        "context_budget": 500,
        "normal_budget": 4000,
        "strata_side_windows": 16,
        "seed": 42,
        "refill_after_qc": False,
    }
    for key, value in accepted.items():
        if key not in scientific or scientific[key] != value:
            raise ValueError(f"Scientific {key} must explicitly equal {value!r}")
    scientific_split(scientific)



def _box_row(slide: dict, metadata: dict, row: int, col: int) -> dict:
    width, height, mx, my = validate_metadata(metadata)
    x0, y0 = col * 112 / mx, row * 112 / my
    x1, y1 = (col + 1) * 112 / mx, (row + 1) * 112 / my
    clipped = [x0, y0, min(x1, width), min(y1, height)]
    real = (clipped[2] - x0) * (clipped[3] - y0) * mx * my / 112**2
    return {
        "patch_id": f"{slide['slide_id']}:{GRID_VERSION}:r{row}:c{col}",
        "slide_id": slide["slide_id"],
        "split": slide["split"],
        "slide_category": slide["category"],
        "wsi_path": slide["wsi_path"],
        "grid_version": GRID_VERSION,
        "grid_row": row,
        "grid_col": col,
        "x0_l0": x0,
        "y0_l0": y0,
        "x1_l0": x1,
        "y1_l0": y1,
        "nominal_box_l0": [x0, y0, x1, y1],
        "clipped_box_l0": clipped,
        "nominal_box_um": [
            col * 112, row * 112, (col + 1) * 112, (row + 1) * 112
        ],
        "source_clipped_x1_l0": clipped[2],
        "source_clipped_y1_l0": clipped[3],
        "source_width_l0": x1 - x0,
        "source_height_l0": y1 - y0,
        "mpp_x": mx,
        "mpp_y": my,
        "wsi_width_l0": width,
        "wsi_height_l0": height,
        "target_side_px": 224,
        "target_mpp": 0.5,
        "target_field_um": 112.0,
        "target_support": {
            "convention": "pixel-centre-in-clipped-box-halfopen-v1",
            "clipped_box_l0": clipped,
            "target_affine_l0": [0.5 / mx, 0, x0, 0, 0.5 / my, y0],
        },
        "target_padding": {
            "fill_rgb": [255, 255, 255],
            "is_padded": x1 > width or y1 > height,
            "geometric_fraction": 1.0 - real,
            "context_padding_is_separate": True,
        },
        "real_image_fraction": real,
        "padding_fraction": 1.0 - real,
    }


def roi_windows(
    rois: list[dict],
    metadata: dict,
    batch_size: int,
) -> list[dict]:
    """Strict-positive ROI base on the same physical bounds as tissue/reader.

    Bbox search includes one neighbouring cell to avoid losing a tiny positive
    intersection from an inverse-transform rounding boundary. Search guards do
    not include windows: final membership always uses actual polygon area > 0.
    Old census multiplication ``col * (112 / mpp)`` is not reused because active
    bounds consistently use ``(col * 112) / mpp`` on both axes, including x1/y1.
    """
    width, height, mx, my = validate_metadata(metadata)
    if not rois:
        return []
    geoms = [r["geom"] for r in rois]
    union = shapely.union_all(geoms)
    categories = sorted({r["category"] for r in rois})
    category_unions = {
        c: shapely.union_all([r["geom"] for r in rois if r["category"] == c])
        for c in categories
    }
    tree = STRtree(geoms)
    max_cols, max_rows = math.ceil(width * mx / 112), math.ceil(height * my / 112)
    positive: set[tuple[int, int]] = set()
    for component in _parts(union):
        left, top, right, bottom = component.bounds
        c0 = max(0, math.floor(left * mx / 112) - 1)
        r0 = max(0, math.floor(top * my / 112) - 1)
        c1 = min(max_cols, math.ceil(right * mx / 112) + 1)
        r1 = min(max_rows, math.ceil(bottom * my / 112) + 1)
        for row in range(r0, r1):
            for start in range(c0, c1, batch_size):
                keys = np.asarray(
                    [(row, col) for col in range(start, min(c1, start + batch_size))],
                    dtype=np.int64,
                )
                boxes = boxes_for_keys(keys, metadata)
                areas = shapely.area(shapely.intersection(component, boxes))
                positive.update(tuple(map(int, key)) for key in keys[areas > 0])
    keys = sorted(positive)
    result = []
    for start in range(0, len(keys), batch_size):
        chunk = keys[start : start + batch_size]
        boxes = boxes_for_keys(np.asarray(chunk, dtype=np.int64), metadata)
        links: dict[int, list[str]] = {}
        for wi, ri in tree.query(boxes, predicate="intersects").T:
            if boxes[wi].intersection(geoms[ri]).area > 0:
                links.setdefault(int(wi), []).append(rois[ri]["roi_id"])
        category_areas = {
            c: shapely.area(shapely.intersection(boxes, g)) * mx * my
            for c, g in category_unions.items()
        }
        for i, (row, col) in enumerate(chunk):
            present = {c: float(a[i]) for c, a in category_areas.items() if a[i] > 0}
            if not present or i not in links:
                raise ValueError("Positive ROI union lacks source/category membership")
            if not all(math.isfinite(area) and area > 0 for area in present.values()):
                raise ValueError("Invalid ROI intersection area")
            result.append(
                {
                    "grid_row": row,
                    "grid_col": col,
                    "roi_ids": sorted(set(links[i])),
                    "roi_categories": sorted(present),
                    "category_areas_um2": present,
                }
            )
    return result


def select_geometry(
    slide: dict,
    metadata: dict,
    rois: list[dict],
    tissue: Any | None,
    mask_receipt: dict,
    scientific: dict,
    *,
    geometry_batch_size: int = 2048,
    input_issues: list[dict] | None = None,
) -> tuple[list[dict], dict]:
    """Prepare one WSI using already loaded geometry; in candidate ordinal order.

    The selection requires a registered tissue contour and uses fixed budgets before QC.
    """
    validate_rules(scientific)
    width, height, _, _ = validate_metadata(metadata)
    split = scientific_split(scientific)
    if slide["split"] != split:
        raise ValueError(f"Only accepted, non-excluded {split} WSIs are eligible")
    if slide["category"] not in CATEGORIES:
        raise ValueError("Unknown official slide category")
    if type(geometry_batch_size) is not int or geometry_batch_size < 1:
        raise ValueError("geometry_batch_size must be a positive integer")
    issues = list(input_issues or [])
    normalized = []
    for roi in rois:
        try:
            if (
                roi["geometry_status"] != "valid"
                or not roi["geom"].is_valid
                or roi["geom"].is_empty
            ):
                raise ValueError("Invalid ROI geometry; no automatic repair")
            if roi["geom"].geom_type not in {"Polygon", "MultiPolygon"}:
                raise ValueError("Expected areal Polygon/MultiPolygon ROI")
            coords = shapely.get_coordinates(roi["geom"])
            if not np.isfinite(coords).all():
                raise ValueError("Nonfinite ROI coordinates")
            if (
                np.any(coords < 0)
                or np.any(coords[:, 0] > width)
                or np.any(coords[:, 1] > height)
            ):
                raise ValueError(
                    "ROI outside reader canvas; resolve source transform explicitly"
                )
            category = canonical_category(roi["raw_category"])
            normalized.append({**roi, "category": category})
        except (KeyError, TypeError, ValueError) as error:
            issues.append(
                {"source": "roi", "roi_id": roi.get("roi_id"), "issue": str(error)}
            )
    saved_rois = {
        "schema_version": "stage1-roi-v1",
        "coordinate_system": "reader_l0",
        "transform_to_reader_l0": [1, 0, 0, 0, 1, 0],
        "numeric_convention": "GEOS double; positive area >0; no repair or snap",
        "label_normalization_version": "diagnostic-aliases-casefold-v1",
        "rois": [
            {
                "roi_id": r["roi_id"],
                "category": r["category"],
                "raw_category": r["raw_category"],
                "source_id": r.get("source_id"),
                "feature_ordinal": r.get("feature_ordinal"),
                "geometry": mapping(r["geom"]),
            }
            for r in normalized
        ],
        "input_issues": list(issues),
    }
    # Errors must never masquerade as a complete, partially parsed ROI base.
    roi_rows = [] if issues else roi_windows(
        normalized, metadata, geometry_batch_size
    )
    roi_by_key = {(r["grid_row"], r["grid_col"]): r for r in roi_rows}
    pathological = slide["category"] != "normal_inflammation"
    base = roi_by_key if pathological else {}
    known_mask = mask_receipt.get("mask_status") == "mask_ok"
    if known_mask and tissue is None:
        raise ValueError("mask_ok requires explicit areal geometry")
    grid = None
    selected_indices: list[int] = []
    full_order: list[int] = []
    ranks: dict[int, int] = {}
    phases: dict[int, str] = {}
    component_links: dict[tuple[int, int], list[int]] = {}
    tissue_lookup: dict[tuple[int, int], float] = {}
    if known_mask and not issues:
        if not tissue.is_valid or not math.isfinite(tissue.area):
            raise ValueError("Invalid or nonfinite old-mask geometry")
        grid = tissue_grid(tissue, metadata, geometry_batch_size, tolerance_l0=0.0)
        keys = [tuple(map(int, k)) for k in grid["keys"]]
        tissue_lookup = dict(
            zip(keys, map(float, grid["tissue_area_um2"]), strict=True)
        )
        for wi, ci in zip(grid["overlap"][0], grid["overlap"][1], strict=True):
            component_links.setdefault(keys[int(wi)], []).append(int(ci))
        roi_mask = np.asarray([key in base for key in keys], dtype=bool)
        base_centers = np.asarray(
            [[(c + 0.5) * 112, (r + 0.5) * 112] for r, c in base], dtype=float
        ).reshape(-1, 2)
        sampling = SpatialSamplingInput(
            grid_rc=grid["keys"],
            centers_um=grid["centers_um"],
            tissue_area_um2=grid["tissue_area_um2"],
            component_overlap_um2=grid["overlap"],
            component_area_um2=grid["component_area_um2"],
            roi_mask=roi_mask,
            roi_centers_um=base_centers,
        )
        full_order = list(
            map(
                int,
                component_first_order(
                    sampling,
                    ~roi_mask,
                    scientific["seed"],
                    strata_side_windows=scientific["strata_side_windows"],
                ),
            )
        )
        budget = scientific["context_budget" if pathological else "normal_budget"]
        selected_indices = full_order[:budget]
        ranks = {index: rank for rank, index in enumerate(full_order)}
        represented = {c for key in base for c in component_links.get(key, [])}
        for index in full_order:
            components = set(component_links[keys[index]])
            phases[index] = (
                "component_first" if components - represented else "spatial_round_robin"
            )
            represented.update(components)
    rows = []
    ordered = [(key, None) for key in sorted(base)]
    if grid is not None:
        ordered += [(tuple(map(int, grid["keys"][i])), i) for i in selected_indices]
    for ordinal, (key, index) in enumerate(ordered):
        row = _box_row(slide, metadata, *key)
        roi = roi_by_key.get(key, {})
        in_roi = key in base
        area = tissue_lookup.get(key, 0.0) if known_mask and not issues else None
        row.update(
            candidate_ordinal=ordinal,
            in_roi_base=in_roi,
            origin_roi=in_roi,
            origin_context=pathological and not in_roi,
            origin_normal=not pathological,
            source="roi" if in_roi else "context" if pathological else "normal",
            roi_ids=roi.get("roi_ids", []),
            roi_categories=roi.get("roi_categories", []),
            whole_window_category_areas_um2=roi.get("category_areas_um2", {}),
            mixed=len(roi.get("roi_categories", [])) >= 2,
            component_ids=component_links.get(key, []),
            selection_rank=None if index is None else ranks[index],
            selection_reason="all_roi" if index is None else phases[index],
            mask_status=mask_receipt.get("mask_status", "missing"),
            old_tissue_area_um2=area,
            old_tissue_fraction=None if area is None else area / 112**2,
            old_tissue_fraction_denominator="nominal_112um_square",
            old_mask_transform=mask_receipt.get("validation", {}).get(
                "transform_mask_to_reader_level0"
            ),
        )
        rows.append(row)
    if not known_mask:
        issues.append({"source": "old_mask", **mask_receipt})
    if issues:
        raise ValueError(f"Incomplete window selection: {issues}")
    return rows, saved_rois
