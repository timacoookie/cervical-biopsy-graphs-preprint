"""Explicit areal interpretation of image-only tissue contours.

Linework repair defines polygon support for invalid contours; it does not prove
equivalence to the segmentation raster. Raw GeoJSON remains untouched.
"""

from __future__ import annotations

import hashlib
import json
import math
from numbers import Real

POLICY = "polygon-linework-union-v1"


class ShapeError(ValueError):
    """Invalid tissue input, retaining the completed topology audit for callers."""

    def __init__(self, message, report):
        super().__init__(message)
        self.report = {**report, "status": "FAILED", "reason": message}


def _wkb(geometry):
    import shapely

    return shapely.to_wkb(shapely.normalize(geometry), output_dimension=2,
                          byte_order=1, include_srid=False)


def _validate_coordinates(coordinates, depth, location, report):
    if not isinstance(coordinates, (list, tuple)):
        raise ShapeError(f"Tissue coordinates must be arrays at {location}", report)
    if depth:
        for index, item in enumerate(coordinates):
            _validate_coordinates(item, depth - 1, f"{location}/{index}", report)
        return
    try:
        finite = (len(coordinates) == 2 and all(not isinstance(value, bool) and isinstance(value, Real)
                                               and math.isfinite(value) for value in coordinates))
    except (OverflowError, TypeError, ValueError):
        finite = False
    if not finite:
        raise ShapeError(f"Tissue coordinates must be finite 2D positions at {location}", report)


def _source_polygons(value, location, report):
    """Validate source types before repair can produce nonareal remnants."""
    if not isinstance(value, dict):
        raise ShapeError(f"Tissue geometry must be an object at {location}", report)
    kind = value.get("type")
    if kind == "GeometryCollection":
        if set(value) != {"type", "geometries"} or not isinstance(value["geometries"], (list, tuple)):
            raise ShapeError(f"Malformed tissue GeometryCollection at {location}", report)
        for index, child in enumerate(value["geometries"]):
            yield from _source_polygons(child, f"{location}/geometries/{index}", report)
    elif kind in {"Polygon", "MultiPolygon"}:
        if set(value) != {"type", "coordinates"}:
            raise ShapeError(f"Tissue geometry contains non-neutral fields at {location}", report)
        _validate_coordinates(value["coordinates"], 2 if kind == "Polygon" else 3, location, report)
        if kind == "Polygon":
            yield location, value
        else:
            for index, coordinates in enumerate(value["coordinates"]):
                yield f"{location}/coordinates/{index}", {"type": "Polygon", "coordinates": coordinates}
    else:
        raise ShapeError(f"Tissue features must be areal; found {kind!r} at {location}", report)


def _positive_parts(geometry, location, feature_index, report):
    if geometry.geom_type in {"MultiPolygon", "GeometryCollection", "MultiLineString", "MultiPoint"}:
        parts = []
        for index, item in enumerate(geometry.geoms):
            parts.extend(_positive_parts(item, f"{location}/{index}", feature_index, report))
        return parts
    if geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        if not math.isfinite(geometry.area):
            raise ShapeError(f"Polygon repair produced nonfinite area at {location}", report)
        if geometry.area > 0:
            if not geometry.is_valid:
                raise ShapeError(f"Polygon repair remained invalid at {location}", report)
            return [geometry]
    report["collapsed_components"].append({
        "feature_index": feature_index, "component": location,
        "geometry_type": geometry.geom_type, "geometry_sha256": hashlib.sha256(_wkb(geometry)).hexdigest(),
    })
    return []


def tissue_geometry(geojson):
    """Return normalized areal union and an explicit, reproducible repair audit."""
    import shapely
    from shapely.geometry import GeometryCollection, shape
    from shapely.ops import unary_union

    report = {"schema": "n19-tissue-geometry-v1", "policy": POLICY, "status": "PENDING",
              "raw_geojson_sha256": None, "normalized_geometry_sha256": None, "changed": False,
              "invalid_features": [], "repaired_polygons": [], "collapsed_components": [],
              "versions": {"shapely": shapely.__version__, "geos": shapely.geos_version_string},
              "raster_equivalence": "NOT_CLAIMED"}
    if (not isinstance(geojson, dict) or set(geojson) != {"type", "features"}
            or geojson.get("type") != "FeatureCollection" or not isinstance(geojson.get("features"), list)):
        raise ShapeError("Tissue mask must be an image-only FeatureCollection", report)
    prepared = []
    for index, feature in enumerate(geojson["features"]):
        if (not isinstance(feature, dict) or set(feature) != {"type", "properties", "geometry"}
                or feature.get("type") != "Feature" or feature.get("properties") != {}):
            raise ShapeError(f"Tissue feature {index} must have neutral, empty properties", report)
        prepared.append(list(_source_polygons(feature["geometry"], f"features/{index}/geometry", report)))
    # This encoding matches the existing raw mask identity; never serialize a
    # repaired geometry under the original GeoJSON checksum.
    try:
        raw = json.dumps(geojson, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError) as error:
        raise ShapeError(f"Tissue GeoJSON is not finite JSON: {error}", report) from error
    report["raw_geojson_sha256"] = hashlib.sha256(raw).hexdigest()
    polygons, nonempty_sources = [], 0
    for index, source_parts in enumerate(prepared):
        try:
            source_feature = shape(geojson["features"][index]["geometry"])
            if not source_feature.is_valid:
                report["invalid_features"].append({"feature_index": index,
                                                    "reason": str(shapely.is_valid_reason(source_feature))})
            for location, source in source_parts:
                polygon = shape(source)
                if polygon.is_empty:
                    continue
                nonempty_sources += 1
                if polygon.is_valid:
                    if not math.isfinite(polygon.area) or polygon.area <= 0:
                        raise ShapeError(f"Nonempty tissue polygon has no finite positive area at {location}", report)
                    polygons.append(polygon)
                    continue
                report["repaired_polygons"].append({"feature_index": index, "component": location,
                                                     "reason": str(shapely.is_valid_reason(polygon))})
                fixed = shapely.make_valid(polygon, method="linework", keep_collapsed=True)
                parts = _positive_parts(fixed, location, index, report)
                if not parts:
                    raise ShapeError(f"Nonempty tissue polygon collapsed without positive area at {location}", report)
                polygons.extend(parts)
        except ShapeError:
            raise
        except (ValueError, TypeError, shapely.errors.GEOSException) as error:
            raise ShapeError(f"Cannot interpret tissue feature {index}: {error}", report) from error
    try:
        # Sorting canonical components fixes feature-order effects in GEOS's
        # union schedule. Overlapping source MultiPolygons are never repaired
        # as one linework object, which could remove their shared support.
        result = unary_union(sorted(polygons, key=_wkb)) if polygons else GeometryCollection()
        result = shapely.normalize(result)
        if (not result.is_valid or (not result.is_empty and result.geom_type not in {"Polygon", "MultiPolygon"})
                or not math.isfinite(result.area) or (nonempty_sources and result.area <= 0)
                or any(not math.isfinite(value) for point in shapely.get_coordinates(result) for value in point)):
            raise ShapeError("Normalized tissue union is not valid finite positive areal support", report)
    except ShapeError:
        raise
    except (ValueError, TypeError, shapely.errors.GEOSException) as error:
        raise ShapeError(f"Cannot union tissue polygons: {error}", report) from error
    report.update(status="PASS", normalized_geometry_sha256=hashlib.sha256(_wkb(result)).hexdigest(),
                  changed=bool(report["invalid_features"] or report["repaired_polygons"] or report["collapsed_components"]),
                  source_feature_count=len(prepared), source_nonempty_polygon_count=nonempty_sources,
                  retained_polygon_count=len(polygons), normalized_area_l0=float(result.area),
                  confirmed_empty=bool(result.is_empty))
    return result, report
