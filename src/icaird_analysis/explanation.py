import math
import numpy as np
from .geometry import grid_geometry, deletion_budgets, region_sequence, translated_controls, components
from .io import digest
from .native_clam import ranked_order, average_ranks, reduce_statistics, _prefix_reductions
from .statistics import bootstrap_plan, bootstrap_weights, interval

def _patient_mapping(config, wsi_ids):
    return list(wsi_ids), "WSI clusters; patient mapping unavailable"

def _seed(wsi, namespace):
    return int(digest({"seed": 20261114, "wsi": wsi, "namespace": namespace})[:16], 16)


def deletion_unit(raw, z, rows, tissue, *, seed, settings, geometry=None, sequence=None, control_cache=None):
    """One immutable full-bag ranking and one nested sequence per control."""
    label = int(settings["label"])
    geometry = grid_geometry(rows) if geometry is None else geometry
    ids = [row["patch_id"] for row in rows]
    budgets = deletion_budgets(len(rows), settings.get("fractions", [0, .01, .02, .05, .1, .2]))
    counts = sorted({point["count"] for point in budgets})
    if sequence is None:
        sequence = region_sequence(ranked_order(raw[:, label], ids), geometry["neighbors"])
    cache = control_cache if control_cache is not None else {}
    key = digest(sequence.tolist())
    if key not in cache:
        # Only the preceding identical geometry can be reused; retaining every
        # model's large translated index lists grows memory with model count.
        cache.clear()
        cache[key] = translated_controls(
            sequence, rows, geometry, tissue, counts,
            rng=np.random.default_rng(seed), repeats=settings.get("repeats", 20),
            max_attempts=settings.get("max_attempts", 1000),
            tissue_atol=settings.get("tissue_atol", .05),
        )
    templates, control_reason = cache[key]
    base_logit, base_p, weights = reduce_statistics(raw, z)
    totals = weights.sum(axis=0), (weights * np.abs(z)).sum(axis=0)
    top_values = _prefix_reductions(raw, z, sequence, counts, weights, base_logit, totals=totals)
    top_components = {count: components(sequence[:count], geometry["neighbors"]) for count in counts}
    points = []
    for count in counts:
        selected = sequence[:count]
        logits, probabilities = top_values[count]
        area = float(geometry["areas_um2"][selected].sum())
        points.append({"count": count, "fraction": count / len(rows), "requested_fractions": [p["requested_fraction"] for p in budgets if p["count"] == count], "p_full": float(base_p[label]), "p_after": float(probabilities[label]), "probability_drop": float(base_p[label] - probabilities[label]), "logit_full": float(base_logit[label]), "logit_after": float(logits[label]), "all_logits": logits.tolist(), "all_probabilities": probabilities.tolist(), "n_remaining": len(rows) - count, "union_area_um2": area, "qc_tissue_area_estimate_um2": None if tissue is None else float((geometry["nominal_areas_um2"][selected] * tissue[selected]).sum()), "components": top_components[count], "selection": "region_sequence_patch_ids[:count]"})
    controls = []
    for template in templates:
        valid = [point for point in template["points"] if point["status"] == "PASS"]
        longest = max(valid, key=lambda point: point["count"])
        values = _prefix_reductions(raw, z, longest["indices"], [point["count"] for point in valid], weights, base_logit, totals=totals)
        control = {**template, "points": []}
        for original in template["points"]:
            point = {key: value for key, value in original.items() if key != "indices"}
            control["points"].append(point)
            if point["status"] != "PASS":
                continue
            indices = np.asarray(original["indices"], dtype=int)
            logits, probabilities = values[point["count"]]
            point.update(fraction=point["count"] / len(rows), probability_drop=float(base_p[label] - probabilities[label]), p_after=float(probabilities[label]), logit_after=float(logits[label]), n_remaining=len(rows) - point["count"], union_area_um2=float(geometry["areas_um2"][indices].sum()), qc_tissue_area_estimate_um2=float((geometry["nominal_areas_um2"][indices] * tissue[indices]).sum()), components=top_components[point["count"]])
        controls.append(control)
    return {"status": "COMPLETE" if controls else "PARTIAL", "n_windows": len(rows), "label": label, "points": points, "controls": controls, "control_reason": control_reason, "region_sequence_patch_ids": [ids[index] for index in sequence], "control_geometry_seed": seed, "geometry_rule": "nonoverlapping frozen grid; 4-neighbor highest-original-rank frontier; disconnected restarts", "control_rule": "rigid whole-sequence translations of actual WSI-clipped footprints; identical shape/area/components; QC tissue area divided by real footprint area; finite attempts; no model response used", "tissue_area_note": "nominal window area * saved QC T/N; N includes padding. An estimate, not new segmentation or tissue ground truth"}


def _auc(unit, counts, control_ids):
    points = {point["count"]: point for point in unit["points"]}
    x = np.asarray([points[count]["fraction"] for count in counts])
    if len(x) < 2 or x[-1] <= x[0] or not control_ids:
        return None
    selected = np.asarray([points[count]["probability_drop"] for count in counts])
    control_curves = []
    for control in unit["controls"]:
        if control["control_id"] not in control_ids:
            continue
        values = {point["count"]: point for point in control["points"]}
        control_curves.append([values[count]["probability_drop"] for count in counts])
    random = np.asarray(control_curves)
    difference = selected - random.mean(axis=0)
    auc = float(np.sum((difference[:-1] + difference[1:]) * np.diff(x) / 2) / (x[-1] - x[0]))
    return {"auc_difference": auc, "range": [float(x[0]), float(x[-1])], "counts": counts, "control_ids": control_ids, "n_controls": len(control_ids), "p_full": points[0]["p_full"], "control_drop_sd": random.std(axis=0).tolist()}


def paired_auc(units):
    """Longest common usable prefix, fixed controls across all included budgets."""
    common = sorted(set.intersection(*[{p["count"] for p in unit["points"]} for unit in units]))
    prefix, ids_by_unit = [], []
    for count in common:
        candidate = [*prefix, count]
        valid_ids = []
        for unit in units:
            valid_ids.append([control["control_id"] for control in unit["controls"] if all(any(p["count"] == k and p["status"] == "PASS" for p in control["points"]) for k in candidate)])
        if not all(valid_ids):
            break
        prefix, ids_by_unit = candidate, valid_ids
    if len(prefix) < 2:
        return None, "NO_COMMON_RANGE_WITH_FIXED_CONTROLS"
    values = [_auc(unit, prefix, control_ids) for unit, control_ids in zip(units, ids_by_unit, strict=True)]
    return values, None


def summarize_pairs(config, rows, value_key):
    """One row per WSI after seed averaging; all CIs are exploratory."""
    results = []
    keys = sorted({(row["pair"], tuple(row.get("range", []))) for row in rows})
    for pair, domain in keys:
        matching = [row for row in rows if row["pair"] == pair and tuple(row.get("range", [])) == domain]
        if len({row["wsi"] for row in matching}) != len(matching):
            raise ValueError("Exploratory summary requires one seed-averaged row per WSI")
        all_clusters, cluster_note = _patient_mapping(config, [row["wsi"] for row in matching])
        full_plan = bootstrap_plan(all_clusters, [row["label"] for row in matching])
        crosses = any(
            len({(matching[i]["label"], matching[i].get("site", matching[i]["group"])) for i in indices}) > 1
            for indices in full_plan["groups"].values()
        )
        for group in ("all", "seen", "6", "8", "6+8"):
            subset_indices = [i for i, row in enumerate(matching) if group == "all" or row["group"] == group or (group == "6+8" and row["group"] in {"6", "8"})]
            selected = [matching[i] for i in subset_indices]
            if not selected:
                continue
            clusters, _note = _patient_mapping(config, [row["wsi"] for row in selected])
            labels = [row["label"] for row in selected]
            strata = None if crosses else labels
            resample_clusters = all_clusters if crosses else clusters
            plan = bootstrap_plan(resample_clusters, strata)
            values = np.asarray([row[value_key] for row in selected], float)
            draws = []
            if len(set(clusters)) >= 2 and plan["interval_eligible"]:
                for weights in bootstrap_weights(resample_clusters, repeats=5000, seed=20261114, strata=strata):
                    local = weights[subset_indices] if crosses else weights
                    draws.append(float(np.dot(local, values) / local.sum()) if local.sum() else float("nan"))
            results.append({"pair": pair, "group": group, "range": list(domain), "n_wsi": len(selected), "class_counts": {str(label): labels.count(label) for label in range(4)}, "estimate": float(values.mean()), "interval": interval(draws, n_clusters=len(set(clusters))), "cluster_note": cluster_note, "resampling": {k: v for k, v in plan.items() if k not in {"groups", "buckets"}}, "patient_cross_class_or_site_fallback": crosses, "status": "EXPLORATORY_DESCRIPTIVE", "wsi": [row["wsi"] for row in selected]})
    return results


def stability_pair(left, right, patch_ids):
    if not len(left) or len(left) != len(right) or len(left) != len(patch_ids):
        raise ValueError("Seed stability requires matching nonempty full-bag vectors")
    a, b = average_ranks(left), average_ranks(right)
    a, b = a - a.mean(), b - b.mean()
    denominator = math.sqrt(float(np.dot(a, a) * np.dot(b, b)))
    spearman = float(np.dot(a, b) / denominator) if denominator else None
    count = max(1, math.floor(len(left) * .1 + .5))
    x, y = set(ranked_order(left, patch_ids)[:count]), set(ranked_order(right, patch_ids)[:count])
    return {"spearman": spearman, "spearman_reason": None if spearman is not None else "CONSTANT_ATTENTION_VECTOR", "top10_count": count, "top10_jaccard": len(x & y) / len(x | y)}
