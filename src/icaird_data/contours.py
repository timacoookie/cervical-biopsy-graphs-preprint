from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
from typing import Any
import numpy as np
import shapely
from shapely.geometry import GeometryCollection, shape
GRID_VERSION = "L0-origin-0-physical112um-halfopen-v1"
ROI_LABEL_MAP = {
    "Low Grade": "low_grade",
    "Low grade": "low_grade",
    "low grade": "low_grade",
    "High Grade": "high_grade",
    "High grade": "high_grade",
    "high grade": "high_grade",
    "Malignant": "malignant",
    "malignant": "malignant",
    "normal": "normal_inflammation",
    "normal/inflammation": "normal_inflammation",
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _parts(geom: Any) -> list:
    if geom.geom_type == "Polygon":
        return [geom] if not geom.is_empty else []
    if geom.geom_type in {"MultiPolygon", "GeometryCollection"}:
        return [part for child in geom.geoms for part in _parts(child)]
    return []


def _union(geometries: list) -> Any:
    return shapely.union_all(geometries) if geometries else GeometryCollection()


def _check_source_rings(geometry: dict | None) -> None:
    """Reject open/short source rings before Shapely could close them implicitly."""
    if not geometry:
        return
    kind = geometry.get("type")
    if kind == "GeometryCollection":
        for child in geometry.get("geometries", []):
            _check_source_rings(child)
        return
    polygons = (
        [geometry.get("coordinates", [])]
        if kind == "Polygon"
        else geometry.get("coordinates", [])
        if kind == "MultiPolygon"
        else []
    )
    for polygon in polygons:
        for ring in polygon:
            if len(ring) < 4 or ring[0] != ring[-1]:
                raise ValueError(
                    "Source ring is open or has fewer than four positions; no implicit repair"
                )


def _source_geometry(
    path: Path | None, slide_id: str, role: str, issues: list[dict]
) -> tuple[list[dict], Any, str | None]:
    if path is None or not path.is_file():
        issues.append(
            {
                "slide_id": slide_id,
                "source": role,
                "item": "",
                "issue": "source_missing",
                "interpretation": "denominator_unavailable",
            }
        )
        return [], GeometryCollection(), None
    digest = None
    try:
        digest = sha256(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("type") != "FeatureCollection" or data.get("crs"):
            raise ValueError("Expected local pixel FeatureCollection without CRS")
        features = data["features"]
    except (ValueError, KeyError, TypeError, OSError, UnicodeError) as error:
        issues.append(
            {
                "slide_id": slide_id,
                "source": role,
                "item": "",
                "issue": str(error),
                "interpretation": "denominator_unavailable",
            }
        )
        return [], GeometryCollection(), digest
    rows = []
    for ordinal, feature in enumerate(features, 1):
        props = feature.get("properties") or {}
        raw_category = props.get("classification", {})
        if isinstance(raw_category, dict):
            raw_category = raw_category.get("name", "")
        if not raw_category:
            raw_category = props.get("class", props.get("name", ""))
        # Preserve exact source category alongside the registered explicit dictionary.
        category_raw = str(raw_category) or "UNLABELLED"
        category = ROI_LABEL_MAP.get(category_raw, category_raw)
        item_id = f"{slide_id}:{role}:{digest[:16]}:{ordinal:05d}"
        status = "valid"
        reason = ""
        try:
            _check_source_rings(feature.get("geometry"))
            source = shape(feature.get("geometry"))
            if not np.all(np.isfinite(shapely.get_coordinates(source))):
                raise ValueError("Nonfinite source coordinates")
            if source.is_empty:
                status = "empty"
            elif not source.is_valid:
                status = "invalid"
                reason = shapely.is_valid_reason(source)
            parts = _parts(source)
            geom = _union(parts) if status == "valid" else GeometryCollection()
            if status == "valid" and not parts:
                status = "non_areal"
            if source.geom_type == "GeometryCollection" and any(
                not _parts(g) for g in source.geoms
            ):
                issues.append(
                    {
                        "slide_id": slide_id,
                        "source": role,
                        "item": item_id,
                        "issue": "non_areal_parts_preserved_in_source",
                        "interpretation": "zero_area_parts_omitted_from_areal_union",
                    }
                )
        except (
            ValueError,
            TypeError,
            AttributeError,
            shapely.errors.GEOSException,
        ) as error:
            status, reason, geom, parts = (
                "invalid",
                str(error),
                GeometryCollection(),
                [],
            )
        if status != "valid":
            issues.append(
                {
                    "slide_id": slide_id,
                    "source": role,
                    "item": item_id,
                    "issue": status + ":" + reason,
                    "interpretation": "excluded_from_geometric_interpretation_without_repair",
                }
            )
        rows.append(
            {
                "roi_id": item_id,
                "feature_ordinal": ordinal,
                "source_id": feature.get("id"),
                "raw_category": category_raw,
                "category": category,
                "properties": props,
                "geometry_status": status,
                "geometry_issue": reason,
                "n_components": len(parts),
                "geom": geom,
            }
        )
    return rows, _union([r["geom"] for r in rows]), digest


def validate_metadata(metadata: dict) -> tuple[int, int, float, float]:
    if metadata["mpp"]["status"] != "confirmed_from_file":
        raise ValueError("Per-file MPP is not confirmed")
    if metadata["geometry_crosscheck"]["status"] != "confirmed_reader_xml_bookkeeping":
        raise ValueError("Per-file dimensions/origin are not confirmed")
    width, height = metadata["dimensions"]
    mx, my = (float(metadata["mpp"][f"mpp_{a}"]) for a in "xy")
    if any(type(v) is not int or v <= 0 for v in (width, height)):
        raise ValueError("Dimensions must be positive integer L0 pixels")
    if not all(math.isfinite(v) and v > 0 for v in (mx, my)):
        raise ValueError("MPP must be finite and positive")
    return width, height, mx, my


def read_rois(
    path: Path, slide_id: str
) -> tuple[list[dict], Any, str | None, list[dict]]:
    issues: list[dict] = []
    try:
        rois, union, digest = _source_geometry(path, slide_id, "roi", issues)
    except (AttributeError, KeyError, TypeError, IndexError) as error:
        issues.append(
            {
                "slide_id": slide_id,
                "source": "roi",
                "issue": f"Malformed annotation structure: {error}",
                "interpretation": "denominator_unavailable",
            }
        )
        return (
            [],
            shapely.GeometryCollection(),
            sha256(path) if path.is_file() else None,
            issues,
        )
    return rois, union, digest, issues


def validate_polygons(
    data: dict, report: dict, geometry: dict, slide_id: str, *, split: str = "train"
) -> tuple[list[list[list[tuple[float, float]]]], dict]:
    """Reject mismatched IDs/frames, open rings, nonfinite or out-of-bounds points.

    Each polygon has its outer ring followed by holes. This does not certify
    topology (self-intersection/overlap) or biological completeness.
    """
    row = report["manifest_row"]
    if row["slide_id"] != slide_id or geometry["slide_id"] != slide_id:
        raise ValueError("Slide/mask identity mismatch")
    if split not in {"train", "valid"} or row["split"] != split or geometry["split"] != split:
        raise ValueError(f"Only {split} masks in the explicit scope are authorized")
    if Path(str(row["isyntax_path"]).replace(chr(92), "/")).name != Path(geometry["path"]).name:
        raise ValueError("Tissue report and WSI filenames differ")
    dims = geometry["dimensions"]
    if [row["slide_width"], row["slide_height"]] != dims:
        raise ValueError("Dimensions differ: no implicit resize allowed")
    if (
        row["tissue_key"] != "grandqc_tissue"
        or row["tissue_export_status"] != "geojson_ok"
    ):
        raise ValueError("Not a successful documented tissue contour export")
    if data.get("type") != "FeatureCollection" or data.get("crs"):
        raise ValueError(
            "Expected local pixel FeatureCollection without geographic CRS"
        )
    polygons = []
    non_areal = []

    def polygon_groups(g: dict) -> list:
        if g["type"] == "GeometryCollection":
            return [p for child in g["geometries"] for p in polygon_groups(child)]
        if g["type"] in {"LineString", "MultiLineString"}:
            non_areal.append(g)
            return []
        if g["type"] == "Polygon":
            return [g["coordinates"]]
        if g["type"] == "MultiPolygon":
            return g["coordinates"]
        raise ValueError(f"Unsupported tissue geometry {g['type']}")

    ids = set()
    for feature in data["features"]:
        tissue_id = feature["properties"].get("tissue_id")
        if type(tissue_id) is not int or tissue_id in ids:
            raise ValueError("Invalid or repeated tissue_id")
        ids.add(tissue_id)
        groups = polygon_groups(feature["geometry"])
        for group in groups:
            if not group:
                raise ValueError("Empty polygon")
            rings = []
            for ring in group:
                if len(ring) < 4 or ring[0] != ring[-1]:
                    raise ValueError(
                        "Polygon ring must be closed with at least 4 points"
                    )
                points = []
                for point in ring:
                    if len(point) != 2 or not all(math.isfinite(v) for v in point):
                        raise ValueError("Expected finite XY point")
                    x, y = point
                    if not (0 <= x <= dims[0] and 0 <= y <= dims[1]):
                        raise ValueError("Tissue coordinate outside WSI bounds")
                    points.append((float(x), float(y)))
                rings.append(points)
            polygons.append(rings)
    if not polygons:
        raise ValueError("No tissue polygons: requires separate no_tissue review")
    for item in non_areal:
        lines = (
            [item["coordinates"]]
            if item["type"] == "LineString"
            else item["coordinates"]
        )
        for line in lines:
            for p in line:
                if len(p) != 2 or not all(math.isfinite(v) for v in p):
                    raise ValueError("Nonfinite non-areal geometry")
                if not (0 <= p[0] <= dims[0] and 0 <= p[1] <= dims[1]):
                    raise ValueError("Non-areal coordinate outside WSI bounds")
    points = [p for poly in polygons for ring in poly for p in ring]
    area = sum(
        abs(ring_area(poly[0])) - sum(abs(ring_area(r)) for r in poly[1:])
        for poly in polygons
    )
    if not math.isclose(area, float(row["tissue_area_sum"]), abs_tol=1e-4):
        raise ValueError(
            "Contour area differs from saved report; check export identity"
        )
    return polygons, {
        "feature_count": len(ids),
        "polygon_count": len(polygons),
        "hole_count": sum(len(poly) - 1 for poly in polygons),
        "non_areal_parts": non_areal,
        "non_areal_policy": "preserved separately; zero area; not rendered as tissue boundary",
        "area_level0_px2": area,
        "bounds_level0": [
            min(p[0] for p in points),
            min(p[1] for p in points),
            max(p[0] for p in points),
            max(p[1] for p in points),
        ],
        "coordinates_on_32px_grid": all(v % 32 == 0 for p in points for v in p),
        "transform_mask_to_reader_level0": [1, 0, 0, 0, 1, 0],
        "transform_basis": "same original path and dimensions; unchanged L0 export; visual review separate",
        "class_encoding": "polygon interior tissue; holes/outside not selected tissue; tissue_id is component ID",
        "topology_validation": "ring closure/bounds/area only; no self-intersection certification",
    }


def ring_area(ring: list[tuple[float, float]]) -> float:
    return sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(ring, ring[1:])) / 2
