from collections import Counter
from statistics import fmean
import numpy as np
from .statistics import bootstrap_plan, bootstrap_weights, interval
SEEDS = (20260426, 20260427, 20260428)

FRACTIONS = (.01, .02, .05, .1, .2)


PAIRS = ("phikon/GINE", "phikon/TC", "uni/GINE", "uni/TC")


def paired_points(units):
    """Six admitted units in seed-major M1/M4 order; original AUC controls."""
    if len(units) != 2 * len(SEEDS):
        raise ValueError("Pointwise pairing requires M1/M4 for all three seeds")
    if (len({unit["n_windows"] for unit in units}) != 1
            or len({unit["label"] for unit in units}) != 1):
        raise ValueError("Paired deletion bags or labels differ")
    points = [{row["count"]: row for row in unit["points"]} for unit in units]
    common = sorted(set.intersection(*(set(rows) for rows in points)))
    prefix, controls = [], []
    for count in common:
        candidate = [*prefix, count]
        selected = [[control for control in unit["controls"]
                     if all(any(point["count"] == k and point["status"] == "PASS"
                                for point in control["points"]) for k in candidate)]
                    for unit in units]
        if not all(selected):
            break
        prefix, controls = candidate, selected
    output = []
    for fraction in FRACTIONS:
        endpoint = [next(row for row in unit["points"]
                         if fraction in row["requested_fractions"]) for unit in units]
        counts = {row["count"] for row in endpoint}
        if len(counts) != 1:
            raise ValueError("Paired actual deletion counts differ")
        count = endpoint[0]["count"]
        aliases = endpoint[0]["requested_fractions"]
        row = {"requested_fraction": fraction, "count": count,
               "n_windows": units[0]["n_windows"], "actual_fraction": endpoint[0]["fraction"],
               "n_remaining": units[0]["n_windows"] - count,
               "nominal_aliases": aliases, "common_prefix_counts": prefix,
               "status": "NA", "reason": None, "mean_seed_contrast": None,
               "mean_p_full_M1": None, "mean_p_full_M4": None,
               "per_seed": []}
        if count == 0:
            row["reason"] = "NO_POSITIVE_DELETION_COUNT"
        elif len(prefix) < 2:
            row["reason"] = "NO_COMMON_RANGE_WITH_FIXED_CONTROLS"
        elif count not in prefix:
            row["reason"] = "BUDGET_OUTSIDE_COMMON_FIXED_CONTROL_PREFIX"
        else:
            effects = []
            for point, selected in zip(endpoint, controls, strict=True):
                control_drop = fmean(next(p["probability_drop"] for p in control["points"]
                                         if p["count"] == count) for control in selected)
                effects.append({"p_full": point["p_full"], "p_after": point["p_after"],
                                "important_drop": point["probability_drop"],
                                "control_drop": control_drop,
                                "adjusted_drop": point["probability_drop"] - control_drop,
                                "control_ids": [control["control_id"] for control in selected],
                                "n_controls": len(selected)})
            for index, seed in enumerate(SEEDS):
                left, right = effects[2 * index:2 * index + 2]
                row["per_seed"].append({"seed": seed, "M1": left, "M4": right,
                                       "M4_minus_M1": right["adjusted_drop"] - left["adjusted_drop"]})
            row.update(status="DEFINED", mean_seed_contrast=fmean(
                item["M4_minus_M1"] for item in row["per_seed"]),
                mean_p_full_M1=fmean(item["M1"]["p_full"] for item in row["per_seed"]),
                mean_p_full_M4=fmean(item["M4"]["p_full"] for item in row["per_seed"]))
        output.append(row)
    return output


def summarize_points(rows, bags, clusters, cluster_note):
    """Twenty visible cells, including empty ones; no averaging across budgets."""
    summary = []
    for fraction in FRACTIONS:
        for pair in PAIRS:
            matching = [row for row in rows if row["pair"] == pair
                        and row["requested_fraction"] == fraction]
            if (len(matching) != len(bags)
                    or {row["wsi"] for row in matching} != {bag["wsi"] for bag in bags}):
                raise ValueError("Incomplete or duplicate pointwise coverage roster")
            selected = [row for row in matching if row["status"] == "DEFINED"]
            labels = [row["label"] for row in selected]
            ids = [clusters[row["wsi"]] for row in selected]
            plan = bootstrap_plan(ids, labels) if ids else None
            crosses = bool(plan and any(
                len({(selected[i]["label"], selected[i]["site"]) for i in indices}) > 1
                for indices in plan["groups"].values()
            ))
            strata = None if crosses else labels
            if crosses:
                plan = bootstrap_plan(ids, strata)
            values = np.asarray([row["mean_seed_contrast"] for row in selected], float)
            draws = []
            if plan is not None and plan["interval_eligible"]:
                for weights in bootstrap_weights(ids, repeats=5000, seed=20261114, strata=strata):
                    draws.append(float(np.dot(weights, values) / weights.sum()))
            n_clusters = len(set(ids))
            actual = [row["actual_fraction"] for row in selected]
            coverage = {}
            for key in ("label", "site"):
                coverage[key] = {str(value): {
                    "total": sum(str(row[key]) == str(value) for row in matching),
                    "defined": sum(str(row[key]) == str(value) for row in selected),
                } for value in sorted({str(row[key]) for row in matching})}
            summary.append({
                "pair": pair, "requested_fraction": fraction, "group": "all",
                "n_total": len(bags), "n_wsi": len(selected), "n_na": len(matching) - len(selected),
                "na_reasons": dict(Counter(row["reason"] for row in matching if row["status"] == "NA")),
                "coverage": coverage, "estimate": float(values.mean()) if len(values) else None,
                "mean_p_full_M1": fmean(row["mean_p_full_M1"] for row in selected) if selected else None,
                "mean_p_full_M4": fmean(row["mean_p_full_M4"] for row in selected) if selected else None,
                "interval": interval(draws, n_clusters=n_clusters),
                "bootstrap_repeats_planned": 5000, "bootstrap_seed": 20261114,
                "actual_fraction_min": min(actual) if actual else None,
                "actual_fraction_max": max(actual) if actual else None,
                "defined_wsi": [row["wsi"] for row in selected],
                "cluster_note": cluster_note, "n_clusters": n_clusters,
                "patient_cross_class_or_site_fallback": crosses,
                "resampling": ({k: v for k, v in plan.items() if k not in {"groups", "buckets"}}
                               if plan is not None else None),
                "status": "EXPLORATORY_DESCRIPTIVE" if selected else "NA",
            })
    return summary
