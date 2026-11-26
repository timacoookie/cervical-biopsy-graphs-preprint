"""Area-weighted agreement of physician contours and patch attention percentile ranks."""

import math
from typing import NamedTuple

from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from shapely.prepared import prep


class Coverage(NamedTuple):
    area: float
    intersections: list
    covered: float


def measure(region, tiles, areas):
    prepared = prep(region)
    intersections = []
    for tile, area in zip(tiles, areas, strict=True):
        if prepared.covers(tile):
            intersection = area
        elif prepared.intersects(tile):
            intersection = min(area, region.intersection(tile).area)
        else:
            intersection = 0.0
        intersections.append(intersection)
    return Coverage(region.area, intersections, math.fsum(intersections))


def slide_regions(snapshots, cells, areas):
    """Cache each boundary and each union across models and versions of this slide."""
    tiles = [box(*cell) for cell in cells]
    polygons, measured, unions, by_snapshot = {}, {}, {}, {}
    for name, marks, _ in snapshots:
        single = {}
        boundaries = []
        for mark in marks:
            boundary = tuple(map(tuple, mark["ring"]))
            if boundary not in measured:
                polygons[boundary] = Polygon(boundary)
                measured[boundary] = measure(polygons[boundary], tiles, areas)
            single[mark["id"]] = measured[boundary]
            boundaries.append(boundary)
        key = frozenset(boundaries)
        if len(key) == 1:
            union = measured[boundaries[0]]
        elif key:
            if key not in unions:
                geometry = unary_union([polygons[b] for b in boundaries])
                unions[key] = measure(geometry, tiles, areas)
            union = unions[key]
        else:
            union = None
        by_snapshot[name] = union, single
    return by_snapshot


def ratio(num, den):
    return num / den if den else None


def weighted_mean(ranks, weights):
    total = math.fsum(weights)
    return ratio(math.fsum(r * w for r, w in zip(ranks, weights, strict=True)), total)


def attention_mass(intersections, areas, weights):
    """Distribute each patch's mass uniformly across its visible footprint."""
    fractions = [v / a for v, a in zip(intersections, areas, strict=True)]
    native = math.fsum(w * f for w, f in zip(weights, fractions, strict=True))
    return native, math.fsum(fractions) / len(areas)


def rank_summary(coverage, areas, ranks, weights, top):
    if coverage is None:
        return dict(roi_area_l0px2=None, all_overlap_l0px2=None, top_overlap_l0px2=None,
                    top_patches_with_positive_overlap=None, mean_rank_inside_roi=None,
                    mean_rank_outside_roi=None, attention_mass_in_roi=None, uniform_patch_mass_in_roi=None)
    intersections = coverage.intersections
    outside = [a - w for a, w in zip(areas, intersections, strict=True)]
    mass, uniform = attention_mass(intersections, areas, weights)
    return dict(roi_area_l0px2=coverage.area, all_overlap_l0px2=coverage.covered,
                top_overlap_l0px2=math.fsum(intersections[i] for i in top),
                top_patches_with_positive_overlap=sum(intersections[i] > 0 for i in top),
                mean_rank_inside_roi=weighted_mean(ranks, intersections),
                mean_rank_outside_roi=weighted_mean(ranks, outside) if coverage.covered else None,
                attention_mass_in_roi=mass, uniform_patch_mass_in_roi=uniform)


CONTOUR_COLUMNS = (
    "slide", "snapshot", "model", "item_id", "diagnosis", "shown_to_reader",
    "region_id", "region_label", "geojson", "status", "roi_area_l0px2",
    "all_overlap_l0px2", "roi_fraction_covered_by_all_patches", "n_tiles_with_positive_overlap",
    "top_overlap_l0px2", "top_patches_with_positive_overlap", "n_top_actual",
    "covered_roi_fraction_in_top_patches", "mean_rank_inside_roi", "mean_rank_all_patches",
    "attention_mass_in_roi", "uniform_patch_mass_in_roi", "raw_attention_sha256",
)


def contour_record(mark, coverage, model_row, areas, ranks, weights, top):
    intersections = coverage.intersections
    top_overlap = math.fsum(intersections[i] for i in top)
    mass, uniform = attention_mass(intersections, areas, weights)
    return dict(
        slide=model_row["slide"], snapshot=model_row["snapshot"], model=model_row["model"],
        item_id=model_row["item_id"], diagnosis=model_row["diagnosis"],
        shown_to_reader=model_row["shown_to_reader"], region_id=mark["id"], region_label=mark["label"],
        geojson=model_row["geojson"], status="defined" if coverage.covered else "outside_accepted_patches",
        roi_area_l0px2=coverage.area, all_overlap_l0px2=coverage.covered,
        roi_fraction_covered_by_all_patches=coverage.covered / coverage.area,
        n_tiles_with_positive_overlap=sum(w > 0 for w in intersections), top_overlap_l0px2=top_overlap,
        top_patches_with_positive_overlap=sum(intersections[i] > 0 for i in top), n_top_actual=len(top),
        covered_roi_fraction_in_top_patches=ratio(top_overlap, coverage.covered),
        mean_rank_inside_roi=weighted_mean(ranks, intersections), mean_rank_all_patches=model_row["mean_rank_all_patches"],
        attention_mass_in_roi=mass, uniform_patch_mass_in_roi=uniform,
        raw_attention_sha256=model_row["raw_attention_sha256"])


def rank_band_records(model_row, bands, areas, weights, coverage):
    """Fixed percentile bands include their lower edge; the last includes percentile 100."""
    for j, indices in enumerate(bands):
        area = math.fsum(areas[i] for i in indices)
        overlap = math.fsum(coverage.intersections[i] for i in indices) if coverage is not None else None
        defined = model_row["status"] == "defined"
        yield dict(slide=model_row["slide"], snapshot=model_row["snapshot"], model=model_row["model"],
                   item_id=model_row["item_id"], diagnosis=model_row["diagnosis"],
                   shown_to_reader=model_row["shown_to_reader"], status=model_row["status"],
                   percentile_lo_inclusive=10 * j, percentile_hi=10 * (j + 1), upper_inclusive=j == 9,
                   n_band=len(indices), n_accepted=model_row["n_accepted"], band_patch_area_l0px2=area,
                   attention_mass_in_band=math.fsum(weights[i] for i in indices),
                   band_overlap_l0px2=overlap, all_overlap_l0px2=model_row["all_overlap_l0px2"],
                   fraction_all_patch_area_in_band=area / model_row["all_patch_area_l0px2"],
                   fraction_band_area_in_roi=ratio(overlap, area) if defined else None,
                   fraction_covered_roi_in_band=overlap / coverage.covered if defined else None)
