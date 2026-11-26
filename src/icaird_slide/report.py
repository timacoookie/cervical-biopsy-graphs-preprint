"""Post-seal metadata join, laboratory effects and matched error tables."""

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from .io import read_json, read_rows, write_table, new_directory, atomic_json
from .scoring import (
    CLASSES, SEEDS, score_generation, _truth, _predictions, diagnostic_metrics,
    site_id, subgroup_memberships, verified_patient,
)
from .statistics import canonical_sha
from .study_v6 import admit_v6_cohort, admit_v6_metadata
from .tables_v6 import write_v6_table

ENCODERS = ("phikon", "uni")
TEACHERS = ("GINE", "TC")
UNKNOWN = (None, "", "NA", "UNKNOWN")
PAIR_CATEGORIES = ("both_correct", "corrected", "worsened", "both_wrong")


def finite(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Nonfinite saved estimate: {value}")
    return number


def optional_number(value):
    return None if value in (None, "") else finite(value)


def orient_contrast(row: dict, *, reverse: bool = False) -> dict:
    """Reverse a saved estimate and BOTH CI endpoints without refitting it."""
    out = dict(row)
    if reverse:
        out["left"], out["right"] = row["right"], row["left"]
        mean = optional_number(row["delta_mean_pp"])
        out["delta_mean_pp"] = None if mean is None else -mean
        for prefix in ("descriptive_95", "bonferroni_98_75"):
            lower, upper = f"{prefix}.lower_pp", f"{prefix}.upper_pp"
            if row.get(lower) not in (None, ""):
                out[lower], out[upper] = -finite(row[upper]), -finite(row[lower])
        out["per_seed_delta_pp"] = json.dumps([
            None if x is None else -float(x) for x in json.loads(row["per_seed_delta_pp"])
        ])
        for seed in SEEDS:
            left, right = f"left_runs.{seed}", f"right_runs.{seed}"
            if left in row:
                out[left], out[right] = row[right], row[left]
        if "supports_improvement" in row:
            # Only the adjusted interval enters the primary improvement decision.
            lower = optional_number(out.get("bonferroni_98_75.lower_pp"))
            out["supports_improvement"] = lower is not None and lower > 0
    out["orientation_reversed"] = reverse
    return out


def requested_controls(comparisons: list[dict]) -> list[dict]:
    """All prespecified control families, both lambdas and teachers where matched."""
    by_pair = {(r["left"], r["right"]): r for r in comparisons if r["subgroup"] == "all"}
    requests = []
    for encoder in ENCODERS:
        def request(left, right, family):
            requests.append((f"{encoder}/{left}", f"{encoder}/{right}", family))
        request("M1", "M0", "adapter_CE")
        for strength in ("0.3", "1.0"):
            request(f"M2-L{strength}", "M1", "aggregated_morphometry")
            for teacher in TEACHERS:
                left = f"M4-{teacher}-L{strength}"
                for right, family in (("M0", "original_features"),
                                      (f"M2-L{strength}", "graph_vs_aggregates"),
                                      (f"M3-{teacher}-L{strength}", "hint_objective"),
                                      (f"M5-{teacher}-L{strength}", "individual_specificity")):
                    request(left, right, family)
            for branch in ("M3", "M4", "M5"):
                request(f"{branch}-GINE-L{strength}", f"{branch}-TC-L{strength}", "teacher")
        for branch in ("M2", "M3-GINE", "M3-TC", "M4-GINE", "M4-TC", "M5-GINE", "M5-TC"):
            request(f"{branch}-L0.3", f"{branch}-L1.0", "hint_strength")
    output = []
    for left, right, family in requests:
        direct = by_pair.get((left, right))
        source = direct if direct is not None else by_pair.get((right, left))
        if source is None:
            raise ValueError(f"Missing frozen control: {left} minus {right}")
        row = orient_contrast(source, reverse=direct is None)
        # Explicit per-seed columns must follow the same sign as the interval.
        for seed, delta in zip(SEEDS, json.loads(row["per_seed_delta_pp"]), strict=True):
            row[f"delta_pp_{seed}"] = delta
        row.update(control_family=family, analysis_role="descriptive", ci_level=.95, nSeeds=3,
                   unit="percentage_points", estimator="mean of three separate seed effects", cohort="saved paired roster",
                   multiplicity="uncorrected descriptive")
        output.append(row)
    return output


def pair_category(truth: int, baseline: int, hinted: int) -> str:
    if baseline == truth:
        return "both_correct" if hinted == truth else "worsened"
    return "corrected" if hinted == truth else "both_wrong"


def safe_rate(numerator: int, denominator: int) -> float | None:
    if denominator < 0 or numerator < 0 or numerator > denominator:
        raise ValueError("Invalid numerator/denominator")
    return numerator / denominator if denominator else None


def require(condition, message):
    if not condition:
        raise ValueError(message)


def merge_sites(truth, metadata, *, historical_v6=True):
    merged, seen = [], set()
    for original in truth:
        key = original.get("opaque_wsi_id", original.get("wsi"))
        require(key in metadata and key not in seen, "Duplicate/foreign truth WSI")
        seen.add(key)
        site = site_id(metadata[key].get("StainingSiteID"), historical_v6=historical_v6)
        for name in ("StainingSiteID", "site"):
            require(site_id(original.get(name), historical_v6=historical_v6) in {"UNKNOWN", site},
                    "Known truth site conflicts with metadata")
        truth_patient = verified_patient(original)
        site_patient = verified_patient(metadata[key])
        if truth_patient and site_patient and truth_patient != site_patient:
            raise ValueError(f"Conflicting confirmed patient IDs in truth and sites for {key}")
        merged.append({**original, "StainingSiteID": site, "verified_patient_id": truth_patient or site_patient})
    require(seen == set(metadata), "Truth roster differs from metadata roster")
    return merged


def contrast_tables(score, out, write=write_v6_table):
    comparisons = []
    for job in score["comparisons"]:
        flat = dict(job)
        flat["per_seed_delta_pp"] = json.dumps(flat["per_seed_delta_pp"], separators=(",",":"))
        for field in ("left_runs", "right_runs", "descriptive_95", "bonferroni_98_75"):
            group = flat.pop(field)
            if group:
                flat.update({f"{field}.{key}": value for key, value in group.items()})
        flat.setdefault("bonferroni_98_75", None)
        comparisons.append(flat)
    controls = requested_controls(comparisons)
    families = {(r["left"], r["right"]): r["control_family"] for r in controls}
    write(out / "controls_all.csv", controls)
    rows = []
    for job in score["comparisons"]:
        primary = job["role"] == "primary" and job["subgroup"] == "all"
        interval = job["bonferroni_98_75"] if primary else job["descriptive_95"]
        rows.append({"subgroup": job["subgroup"], "encoder": job["encoder"],
                     "left": job["left"], "right": job["right"], "n_wsi": job["wsi_count"], "n_seeds": 3,
                     "analysis_role": "primary" if primary else "descriptive",
                     "control_family": families.get((job["left"], job["right"]), "") if job["subgroup"] == "all" else "",
                     "mean_left_minus_right_pp": job["delta_mean_pp"], "ci_level": .9875 if primary else .95,
                     "ci_low_pp": interval["lower_pp"], "ci_high_pp": interval["upper_pp"],
                     "ci_na_reason": interval["NA_reason"], "bootstrap_requested": interval["requested"],
                     "bootstrap_defined": interval["defined"]})
    rows.sort(key=lambda row: (row["subgroup"], row["encoder"], row["left"], row["right"]))
    write(out / "diagnostic_contrasts.csv", rows)


def _seed_summary(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["representation_id"], row["subgroup"])].append(row)
    output = []
    for (representation, subgroup), group in sorted(groups.items()):
        if {int(r["seed"]) for r in group} != set(SEEDS) or len(group) != 3:
            raise ValueError("Incomplete seed summary")
        values = [optional_number(r["macro_f1"]) for r in group]
        defined = all(v is not None for v in values)
        if len({r["accepted"] for r in group}) != 1:
            raise ValueError("Different seed cohorts")
        output.append({"representation_id": representation, "subgroup": subgroup,
                       "nWSI": int(group[0]["accepted"]), "nSeeds": 3,
                       "mean_seed_macro_f1": sum(values) / 3 if defined else None,
                       "min_seed_macro_f1": min(values) if defined else None,
                       "max_seed_macro_f1": max(values) if defined else None,
                       "NA_reason": "" if defined else "MISSING_TRUE_CLASS",
                       "aggregation": "mean/min/max of separate seed metrics; not ensemble"})
    return output


def error_tables(score, normalized_truth, metadata, predictions, c18, out, write=write_v6_table,
                 *, historical_v6=True):
    paired, sensitivity, misses = [], [], []
    memberships = {w: subgroup_memberships(row["StainingSiteID"], historical_v6=historical_v6)
                   for w, row in metadata.items()}
    groups = {group for names in memberships.values() for group in names}
    for encoder in ENCODERS:
        for teacher in TEACHERS:
            variant = f"M4-{teacher}-L0.3"
            for seed in SEEDS:
                counts = {(group, label): Counter() for group in groups for label in ("all", *CLASSES)}
                for w in c18:
                    label = normalized_truth[w]["label"]
                    m1 = predictions[w, f"{encoder}/M1/seed-{seed}"]
                    m4 = predictions[w, f"{encoder}/{variant}/seed-{seed}"]
                    category = pair_category(label, m1["predicted"], m4["predicted"])
                    for group in memberships[w]:
                        for cls in ("all", CLASSES[label]):
                            counts[group, cls][category] += 1
                for (group, cls), counted in sorted(counts.items()):
                    total = sum(counted.values())
                    paired.append({"encoder": encoder, "variant": variant, "seed": seed,
                        "subgroup": group, "class": cls, "nWSI": total,
                        **{name: counted[name] for name in PAIR_CATEGORIES},
                        "NA_reason": "ZERO_TRUE_CLASS_SUPPORT" if not total else "",
                        "analysis_role": "exploratory_descriptive", "sampling_unit": "WSI within individual seed"})
    for metric in score["metrics"]:
        if metric["cohort"] != "C18":
            continue
        common = {k: metric[k] for k in ("run_id", "seed", "encoder", "branch", "adapter_lambda", "subgroup")}
        for cls in metric["per_class"]:
            sensitivity.append({**common, **cls, "cohort": "C18", "metric_population": "accepted_predictions", "denominator": cls["support"],
                                "NA_reason": "ZERO_TRUE_CLASS_SUPPORT" if not cls["support"] else ""})
        supports = metric["support"]
        for field, count, denominator in (
            ("argmax_high_grade_or_malignant_to_low", metric["high_risk_to_low_risk"], sum(supports[2:])),
            ("argmax_malignant_to_normal", metric["malignant_to_normal_inflammation"], supports[3]),
            ("binary_p2_plus_p3_lt_0.5", metric["binary_high_risk"]["false_negative"], sum(supports[2:])),
        ):
            misses.append({"run_id": metric["run_id"], "subgroup": metric["subgroup"], "seed": metric["seed"],
                           "definition": field, "count": count, "denominator": denominator, "analysis_role": "descriptive",
                           "rate": safe_rate(count, denominator),
                           "NA_reason": "ZERO_TRUE_CLASS_SUPPORT" if not denominator else ""})
    for name, rows in (("paired_errors_per_seed", paired), ("class_sensitivity", sensitivity),
                       ("high_risk_misses", misses)):
        write(out / (name + ".csv"), rows)


def score_seal(args, settings, runs):
    seal = read_json(args.seal, expected_sha256=args.seal_sha256)
    forecasts_path = args.seal.parent / "predictions.jsonl"
    if (seal["runs_sha256"] != canonical_sha(runs) or
            seal["protocol_sha256"] != canonical_sha(settings["protocol"]) or
            seal["slides"] < 1 or seal["rows"] != seal["slides"] * len(runs)):
        raise ValueError("A complete sealed WSI-by-run prediction matrix is required")
    checksum = hashlib.sha256()
    forecasts = []
    with forecasts_path.open("rb") as stream:
        for line in stream:
            checksum.update(line)
            forecasts.append(json.loads(line))
    if checksum.hexdigest() != seal["forecasts_sha256"]:
        raise ValueError("Prediction records differ from the sealed generation")
    model_map = {r["run_id"]: r for r in runs}
    predictions, roster = _predictions(forecasts, model_map)
    if len(roster) != seal["slides"] or len(forecasts) != seal["rows"]:
        raise ValueError("Incomplete sealed prediction roster")
    historical = args.mode == "v6"
    reference = None
    if historical:
        reference = read_json(args.config.parent / "slide_cohort_v6.json")
        checkpoints = read_json(args.config.parent / "slide_checkpoints_v6.json")
        by_wsi = defaultdict(dict)
        for row in forecasts:
            by_wsi[row["wsi"]][row["run_id"]] = row
        admit_v6_cohort(by_wsi, seal, reference, checkpoints)
    supplied = read_rows(args.sites) if args.sites else []
    metadata = {row["wsi"]:dict(row) for row in supplied}
    if len(metadata) != len(supplied) or not set(metadata).issubset(roster):
        raise ValueError("Duplicate or foreign laboratory WSI ID")
    if historical and (set(metadata) != set(roster) or any(
            site_id(row.get("StainingSiteID")) == "UNKNOWN" or row.get("StainingProtocol") in UNKNOWN
            for row in supplied)):
        raise ValueError("The historical TEST roster requires complete site and protocol metadata")
    roster_set = set(roster)
    annotations = read_rows(args.truth)
    for row in annotations:
        w = row.get("opaque_wsi_id",row.get("wsi"))
        if w not in roster_set:
            raise ValueError("Truth WSI is outside the sealed population")
        site_row = metadata.setdefault(w, {"wsi": w})
        if site_id(site_row.get("StainingSiteID"), historical_v6=historical) == "UNKNOWN":
            site_row["StainingSiteID"] = row.get("StainingSiteID",row.get("site"))
    for w in roster:
        site_row = metadata.setdefault(w, {"wsi": w})
        site_row["StainingSiteID"] = site_id(site_row.get("StainingSiteID"), historical_v6=historical)
        if site_row.get("StainingProtocol") in UNKNOWN:
            site_row["StainingProtocol"] = "UNKNOWN"
    if not historical:
        known = {row.get("opaque_wsi_id",row.get("wsi")) for row in annotations}
        annotations.extend({"wsi":w} for w in roster if w not in known)
    merged = merge_sites(annotations, metadata, historical_v6=historical)
    truth = _truth(merged, roster, historical_v6=historical)
    if historical:
        admit_v6_metadata(truth, metadata, reference)
    with new_directory(args.output) as out:
        score = score_generation(forecasts, merged, runs, settings["protocol"], out,
                                 historical_v6=historical)
        c18 = read_json(out / "ANALYTIC_COHORTS.json")["C18"]
        write = write_v6_table if historical else write_table
        write(out / "diagnostic_scores.csv", _seed_summary([r for r in score["metrics"] if r["cohort"] == "C18"]))
        heads = [{**r, "source_best_sha256":seal["source_best_sha256"][r["run_id"]],
                  "checkpoint_role":seal["checkpoint_roles"][r["run_id"]],"nSeeds":1}
                 for r in score["metrics"] if r["cohort"] == "C18" and r["subgroup"] == "all"]
        write(out / "diagnostic_all_runs.csv", heads)
        write(out / "official_test_metrics.csv", [r for r in score["metrics"] if r["cohort"] == "available_known_truth"])
        contrast_tables(score, out, write)
        error_tables(score, truth, metadata, predictions, c18, out, write, historical_v6=historical)
        protocols = defaultdict(list)
        for w in roster:
            protocols[metadata[w]["StainingProtocol"]].append(w)
        descriptive = []
        for name, members in sorted(protocols.items()):
            for run in runs:
                mapping = {w: predictions[w, run["run_id"]] for w in members}
                for cohort, group in (("available_known_truth", members), ("C18", [w for w in members if w in c18])):
                    descriptive.append({**run, "StainingProtocol": name, "cohort": cohort,
                                        **diagnostic_metrics(group, mapping, truth)})
        atomic_json(out / "protocol_descriptive.json", descriptive)
