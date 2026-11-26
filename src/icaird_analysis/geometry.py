import math
import heapq
import numpy as np

def grid_geometry(rows):
    """Validate the frozen nonoverlapping 112-um grid, including partial edges."""
    from icaird_data.qc import validate_geometry

    if not rows:
        raise ValueError("Empty accepted grid")
    lookup, footprints, areas, nominal_areas = {}, [], [], []
    frame = tuple(rows[0][key] for key in ("mpp_x", "mpp_y", "wsi_width_l0", "wsi_height_l0"))
    for i, row in enumerate(rows):
        validate_geometry(row)
        if tuple(row[key] for key in ("mpp_x", "mpp_y", "wsi_width_l0", "wsi_height_l0")) != frame:
            raise ValueError("Accepted windows have different slide frames")
        key = (int(row["grid_row"]), int(row["grid_col"]))
        if key in lookup or row["grid_version"] != "L0-origin-0-physical112um-halfopen-v1":
            raise ValueError("Duplicate or unsupported grid geometry")
        lookup[key] = i
        box = np.asarray([row[k] for k in ("x0_l0", "y0_l0", "x1_l0", "y1_l0")])
        if not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError("Invalid window footprint")
        dx, dy = 112 / row["mpp_x"], 112 / row["mpp_y"]
        expected = [key[1] * dx, key[0] * dy, (key[1] + 1) * dx, (key[0] + 1) * dy]
        if not np.allclose(box, expected, rtol=0, atol=1e-6):
            raise ValueError("Overlapping/altered grid requires a separately reviewed expansion rule")
        nominal_areas.append(float((box[2] - box[0]) * (box[3] - box[1]) * row["mpp_x"] * row["mpp_y"]))
        # The accepted grid preserves the nominal square and pads outside the image. Padding
        # is not physical WSI area; QC T/N already includes that padding in N.
        clipped = box.copy()
        clipped[2] = min(clipped[2], row["wsi_width_l0"])
        clipped[3] = min(clipped[3], row["wsi_height_l0"])
        footprints.append(clipped.tolist())
        areas.append(float((clipped[2] - clipped[0]) * (clipped[3] - clipped[1]) * row["mpp_x"] * row["mpp_y"]))
    neighbors = []
    for row in rows:
        r, c = int(row["grid_row"]), int(row["grid_col"])
        neighbors.append([lookup[key] for key in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)) if key in lookup])
    return {"lookup": lookup, "neighbors": neighbors, "areas_um2": np.asarray(areas), "nominal_areas_um2": np.asarray(nominal_areas), "footprints_l0": footprints, "step_l0": [112 / frame[0], 112 / frame[1]]}


def region_sequence(order, neighbors):
    """Grow through the highest original-rank frontier; restart at next component."""
    order = np.asarray(order, dtype=int)
    if sorted(order.tolist()) != list(range(len(neighbors))):
        raise ValueError("Region priority must be a permutation of the complete bag")
    rank = np.empty(len(order), int)
    rank[order] = np.arange(len(order))
    seen, result, frontier = set(), [], []
    for seed in order:
        if int(seed) in seen:
            continue
        heapq.heappush(frontier, (int(rank[seed]), int(seed)))
        while frontier:
            _priority, index = heapq.heappop(frontier)
            if index in seen:
                continue
            seen.add(index)
            result.append(index)
            for neighbor in neighbors[index]:
                if neighbor not in seen:
                    heapq.heappush(frontier, (int(rank[neighbor]), neighbor))
    return np.asarray(result, dtype=int)


def deletion_budgets(n, fractions=(0, .01, .02, .05, .1, .2)):
    if n < 1:
        raise ValueError("Empty bag")
    result = []
    for fraction in fractions:
        if not 0 <= fraction < 1:
            raise ValueError("Invalid deletion fraction")
        count = 0 if fraction == 0 else min(n - 1, max(1, math.floor(n * fraction + .5)))
        result.append({"requested_fraction": fraction, "count": count, "actual_fraction": count / n})
    return result


def components(indices, neighbors):
    remaining, count = set(map(int, indices)), 0
    while remaining:
        stack = [remaining.pop()]
        count += 1
        while stack:
            for neighbor in neighbors[stack.pop()]:
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    stack.append(neighbor)
    return count


def translated_controls(sequence, rows, geometry, tissue_fraction, budgets, *, rng, repeats=20, max_attempts=1000, tissue_atol=.05):
    """Rigid grid translations preserve shape/union/connectivity and nesting exactly.

    Candidate translations are drawn once per sequence, without looking at model
    response. A sequence can be valid at only some budgets, and keeps its ID.
    """
    if tissue_fraction is None:
        return [], "MISSING_QC_TISSUE_COVERAGE"
    if type(repeats) is not int or type(max_attempts) is not int or repeats < 1 or max_attempts < repeats:
        raise ValueError("Invalid finite control search settings")
    sequence = np.asarray(sequence, dtype=int)
    if not sequence.size or not budgets:
        raise ValueError("Empty region sequence")
    if (not math.isfinite(tissue_atol) or tissue_atol < 0
            or any(type(count) is not int or count < 0 or count >= len(rows) for count in budgets)):
        raise ValueError("Invalid control budgets/tissue tolerance")
    tissue_fraction = np.asarray(tissue_fraction, dtype=float)
    if tissue_fraction.shape != (len(rows),) or not np.isfinite(tissue_fraction).all() or ((tissue_fraction < 0) | (tissue_fraction > 1)).any():
        raise ValueError("Invalid full-nominal-window QC fractions")
    cells = np.asarray([[int(r["grid_row"]), int(r["grid_col"])] for r in rows])
    footprints = np.asarray(geometry["footprints_l0"], dtype=float)
    areas = geometry["areas_um2"]
    tissue_areas = geometry["nominal_areas_um2"] * tissue_fraction
    first = cells[sequence[0]]
    anchors = rng.permutation(len(rows))[:max_attempts]
    controls = []
    for anchor in anchors:
        delta = cells[anchor] - first
        if not delta.any():
            continue
        shifted = [geometry["lookup"].get(tuple(cells[index] + delta)) for index in sequence[:max(budgets)]]
        dx, dy = delta[1] * geometry["step_l0"][0], delta[0] * geometry["step_l0"][1]
        translation = np.asarray([dx, dy, dx, dy])
        points = []
        for count in budgets:
            selected = shifted[:count]
            if any(index is None for index in selected):
                points.append({"count": count, "status": "NA", "reason": "TRANSLATION_LEAVES_ACCEPTED_BAG"})
                continue
            source = sequence[:count]
            observed = np.asarray(selected, int)
            # The whole real footprint, not merely a grid-cell index, must be
            # a rigid translate. A clipped edge cell cannot stand in for a full
            # interior cell of another area/shape.
            if count and not np.allclose(footprints[source] + translation, footprints[observed], rtol=0, atol=1e-6):
                points.append({"count": count, "status": "NA", "reason": "PHYSICAL_FOOTPRINT_MISMATCH"})
                continue
            deviation = 0.0 if count == 0 else float(abs(tissue_areas[source].sum() / areas[source].sum() - tissue_areas[observed].sum() / areas[observed].sum()))
            valid = deviation <= tissue_atol
            points.append({"count": count, "status": "PASS" if valid else "NA", "reason": None if valid else "TISSUE_COVERAGE_MISMATCH", "indices": selected, "tissue_fraction_deviation": deviation})
        if any(p["count"] and p["status"] == "PASS" for p in points):
            controls.append({"control_id": len(controls), "translation_rc": delta.tolist(), "points": points})
        if len(controls) == repeats:
            break
    return controls, None if len(controls) == repeats else "FEWER_THAN_REQUESTED_TRANSLATIONS"
