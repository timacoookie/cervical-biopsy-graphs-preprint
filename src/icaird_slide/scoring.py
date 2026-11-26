"""Post-seal WSI scoring. Callers verify the seal before opening truth.

This module accepts decoded records, never discovers images, labels or model
files. It publishes the complete analytic roster before calculating metrics.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from .io import write_table
from .metrics import malignant_average_precision, prediction_metrics
from .io import atomic_json, read_json
from .io import locked
from .statistics import (
    bootstrap_parameters,
    bootstrap_scores,
    canonical_sha,
    interval,
    resampling_plan,
    v6_resampling_roster,
)

CLASSES = ("normal_inflammation", "low_grade", "high_grade", "malignant")
SEEDS = (20260426, 20260427, 20260428)
SEEN = ("1", "2", "3", "4", "5", "7")


def site_id(value, *, historical_v6=True):
    """Keep missing staining sites as an explicit analysis stratum."""
    site = "" if value is None else str(value).strip()
    if site.lower() in {"", "na", "none", "null", "unknown"}:
        return "UNKNOWN"
    if historical_v6 and site not in (*SEEN, "6", "8"):
        raise ValueError(f"Unmapped staining site: {site}")
    return site


def nullable_bool(value, field):
    """Decode explicit CSV/JSON booleans; a string 'false' is never truthy."""
    if value is None or isinstance(value, str) and value.strip().lower() in {"", "na", "null", "none"}:
        return None
    if type(value) is bool:
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false", "1", "0"}:
        return value.strip().lower() in {"true", "1"}
    if type(value) is int and value in (0, 1):
        return bool(value)
    raise ValueError(f"Invalid explicit boolean in {field}: {value!r}")


def verified_patient(row):
    """Read a confirmed identifier from one truth or laboratory metadata record."""
    def identifier(name):
        value = row.get(name)
        if value is None or str(value).strip().lower() in {"", "na", "none", "null", "unknown"}:
            return None
        return str(value).strip()

    explicit = identifier("verified_patient_id")
    verified = nullable_bool(row.get("patient_id_verified"), "patient_id_verified")
    alternate = identifier("patient_id") if verified else None
    if explicit and alternate and explicit != alternate:
        raise ValueError("Conflicting confirmed patient IDs within one record")
    return explicit or alternate


def normalize_truth_records(rows):
    """One strict parser for decoded CSV and JSON, before scientific admission."""
    result = []
    for source in rows:
        row = dict(source)
        for name in ("train_valid_overlap", "overlap_resolved", "patient_id_verified"):
            row[name] = nullable_bool(row.get(name), name)
        value = row.get("label")
        if isinstance(value, str):
            value = value.strip()
            if value.lower() in {"", "na", "null", "none"}:
                value = None
            elif value in {"0", "1", "2", "3"}:
                value = int(value)
        if value is not None and (type(value) is not int or value not in range(4)):
            raise ValueError(f"Invalid truth label: {row.get('opaque_wsi_id', row.get('wsi'))}")
        row["label"] = value
        result.append(row)
    return result


def _wsi(row):
    value = row.get("opaque_wsi_id", row.get("wsi"))
    if not isinstance(value, str) or not value:
        raise ValueError("An explicit nonempty opaque WSI identifier is required")
    return value


def _model(row):
    identifier = row.get("run_id", row.get("model_id"))
    if not isinstance(identifier, str) or not identifier:
        raise ValueError("An explicit model run_id is required")
    return identifier


def _normalize_model(row):
    identifier = _model(row)
    encoder = row["encoder"]
    branch = row.get("branch", row.get("variant"))
    if not branch:
        raise ValueError("Expected model requires an explicit branch")
    weight = row.get("adapter_lambda", row.get("adapter_hint_lambda"))
    weight = None if weight in (None, "") else float(weight)
    seed = int(row["seed"])
    if encoder not in ("phikon", "uni") or seed not in SEEDS:
        raise ValueError("Unexpected encoder or CLAM seed")
    if "-L" in branch:
        native, explicit = branch.rsplit("-L", 1)
        if weight is not None and float(explicit) != weight:
            raise ValueError("Variant lambda conflicts with the model registry")
        branch, weight = native, float(explicit)
    if branch in ("M0", "M1"):
        if weight is not None:
            raise ValueError("M0/M1 have no hint lambda")
    elif weight not in (.3, 1.):
        raise ValueError("N19 diagnostic CLAM requires lambda 0.3 or 1.0")
    if branch not in {"M0", "M1", "M2", "M3-GINE", "M3-TC", "M4-GINE", "M4-TC", "M5-GINE", "M5-TC"}:
        raise ValueError("Unknown slide representation")
    representation = encoder + "/" + branch + ("" if weight is None else f"-L{weight:.1f}")
    if row.get("representation_id", representation) != representation or identifier != f"{representation}/seed-{seed}":
        raise ValueError("Model identity differs from its encoder, variant and seed")
    core = branch == "M1" or (branch in ("M4-GINE", "M4-TC") and weight == .3)
    if "c18" in row and str(row["c18"]).lower() not in ({"1", "true"} if core else {"0", "false"}):
        raise ValueError("C18 flag conflicts with the fixed core model identity")
    return {"run_id": identifier, "representation_id": representation, "encoder": encoder,
            "branch": branch, "adapter_lambda": weight, "seed": seed, "c18": core}


def _truth(rows, roster, *, historical_v6=True):
    result = {}
    allowed = set(roster)
    for row in normalize_truth_records(rows):
        key = _wsi(row)
        if key not in allowed:
            raise ValueError(f"Truth WSI is outside the sealed prediction roster: {key}")
        if key in result:
            raise ValueError(f"Duplicate truth WSI: {key}")
        label = row.get("label")
        if label in (None, "", "NA"):
            label = None
        elif type(label) is not int or label not in range(4):
            raise ValueError(f"Invalid truth label: {key}")
        if row.get("train_valid_overlap") and not row.get("overlap_resolved"):
            raise ValueError(f"Unresolved TRAIN/VALID overlap before scoring: {key}")
        site = site_id(row.get("StainingSiteID", row.get("site")), historical_v6=historical_v6)
        result[key] = {"wsi": key, "label": label, "site": site,
                       "verified_patient_id": verified_patient(row),
                       "overlap_documented": bool(row.get("train_valid_overlap")),
                       "overlap_resolution": row.get("overlap_resolution")}
    for key in roster:
        result.setdefault(key, {"wsi": key, "label": None, "site": "UNKNOWN",
                                "verified_patient_id": None, "truth_missing": True})
    return result


def _predictions(records, models):
    output, roster = {}, set()
    for source in records:
        wsi, model = _wsi(source), _model(source)
        if model not in models:
            raise ValueError(f"Prediction from an undeclared model: {model}")
        key = (wsi, model)
        if key in output:
            raise ValueError(f"Duplicate WSI/model prediction: {key}")
        status = source.get("status")
        if not isinstance(status, str) or not status:
            raise ValueError(f"Every sealed prediction requires an explicit status: {key}")
        probability = source.get("probabilities")
        if status == "COMPLETE":
            values = np.asarray(probability, dtype=float)
            if (values.shape != (4,) or not np.isfinite(values).all() or (values < 0).any()
                    or (values > 1).any() or abs(values.sum() - 1) > 1e-5):
                raise ValueError(f"Invalid completed probabilities: {key}")
            predicted = int(values.argmax())
            if source.get("predicted", predicted) != predicted:
                raise ValueError(f"Prediction argmax differs: {key}")
            probability = values.tolist()
        else:
            if probability not in (None, []):
                raise ValueError(f"Refusal must not contain probabilities: {key}")
            predicted = None
        output[key] = {"wsi": wsi, "run_id": model, "status": status,
                       "reason": source.get("reason", status), "predicted": predicted,
                       "probabilities": probability}
        roster.add(wsi)
    for wsi in roster:
        for model in models:
            if (wsi, model) not in output:
                raise ValueError(f"Missing sealed status row: {(wsi, model)}")
    return output, sorted(roster)


def subgroup_memberships(site, *, historical_v6=True):
    site = site_id(site, historical_v6=historical_v6)
    if site == "UNKNOWN":
        return ("all", "unknown_site")
    if site in ("6", "8"):
        return ("all", "held_6_8", f"held_{site}")
    if site in SEEN:
        return ("all", "seen_1_2_3_4_5_7", f"seen_{site}")
    return ("all", f"site_{site}")


def _subgroups(roster, truth, *, historical_v6=True):
    # Preserve the study export order, including its empty strata.
    names = ("all", "seen_1_2_3_4_5_7", "held_6_8", "held_6", "held_8",
             *(f"seen_{site}" for site in SEEN), "unknown_site")
    groups = {name: [] for name in names}
    for wsi in roster:
        for name in subgroup_memberships(truth[wsi]["site"], historical_v6=historical_v6):
            groups.setdefault(name, []).append(wsi)
    return groups


def _auc(truth, scores):
    truth, scores = np.asarray(truth, dtype=bool), np.asarray(scores)
    positive, negative = int(truth.sum()), int((~truth).sum())
    if not positive or not negative:
        return None
    order = np.argsort(scores, kind="stable")
    ordered = scores[order]
    ranks = np.empty(len(scores), dtype=float)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and ordered[end] == ordered[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end
    return float((ranks[truth].sum() - positive * (positive + 1) / 2) / (positive * negative))


def _matrix_metrics(matrix, support):
    predicted, tp = matrix.sum(0), matrix.diagonal()
    classes = []
    for k, name in enumerate(CLASSES):
        denominator = int(support[k] + predicted[k])
        classes.append({"class": name, "support": int(support[k]), "true_positive": int(tp[k]),
                        "false_negative": int(support[k] - tp[k]),
                        "false_positive": int(predicted[k] - tp[k]),
                        "recall": float(tp[k] / support[k]) if support[k] else None,
                        "f1": float(2 * tp[k] / denominator) if denominator else None})
    return {"macro_f1": float(np.mean([row["f1"] for row in classes])) if (support > 0).all() else None,
            "balanced_accuracy": float(np.mean([row["recall"] for row in classes])) if (support > 0).all() else None,
            "NA_reason": None if (support > 0).all() else "MISSING_TRUE_CLASS",
            "per_class": classes}


def diagnostic_metrics(roster, predictions, truth):
    """Successful-only metrics and separate refusal-as-false-negative metrics."""
    known = [w for w in roster if truth[w]["label"] is not None]
    accepted = [w for w in known if predictions[w]["status"] == "COMPLETE"]
    matrix = np.zeros((4, 4), dtype=np.int64)
    for wsi in accepted:
        matrix[truth[wsi]["label"], predictions[wsi]["predicted"]] += 1
    support = matrix.sum(1)
    all_support = np.bincount([truth[w]["label"] for w in known], minlength=4)
    result = _matrix_metrics(matrix, support)
    if accepted and (support > 0).all():
        # Reuse the already accepted CLAM metric implementation on full support.
        native = prediction_metrics([{"wsi": w, "label": truth[w]["label"],
                    "predicted": predictions[w]["predicted"],
                    "probabilities": predictions[w]["probabilities"], "slide_ce": 0.}
                   for w in accepted])
        result["macro_f1"], result["balanced_accuracy"] = native["macro_f1"], native["balanced_accuracy"]
    y = np.asarray([truth[w]["label"] for w in accepted], dtype=int)
    probs = np.asarray([predictions[w]["probabilities"] for w in accepted], dtype=float).reshape(-1, 4)
    high = probs[:, 2] + probs[:, 3]
    binary = high >= .5
    high_truth = y >= 2
    for k, row in enumerate(result["per_class"]):
        row["ovr_auroc"] = _auc(y == k, probs[:, k])
    ap_rows = [{"label": truth[w]["label"], "probabilities": predictions[w]["probabilities"]} for w in accepted]
    refusal = _matrix_metrics(matrix, all_support)
    result.update(
        official_roster=len(roster), known_truth=len(known), accepted=len(accepted),
        successful_predictions=sum(predictions[w]["status"] == "COMPLETE" for w in roster),
        missing_truth=len(roster) - len(known), support=all_support.tolist(),
        coverage=len(accepted) / len(known) if known else None,
        coverage_official=sum(predictions[w]["status"] == "COMPLETE" for w in roster) / len(roster) if roster else None,
        status_counts=dict(Counter(str(predictions[w]["status"]) for w in roster)),
        refusal_reason_counts=dict(Counter(str(predictions[w]["reason"]) for w in roster
                                           if predictions[w]["status"] != "COMPLETE")),
        confusion_matrix=matrix.tolist(),
        confusion_with_refusal=np.column_stack((matrix, all_support - support)).tolist(),
        confusion_with_refusal_true_row_fraction=[
            [*(matrix[k] / all_support[k]).tolist(), float((all_support[k] - support[k]) / all_support[k])]
            if all_support[k] else [None] * 5 for k in range(4)],
        confusion_true_row_fraction=[(matrix[k] / support[k]).tolist() if support[k] else [None] * 4 for k in range(4)],
        refusal_as_FN=refusal, malignant_to_normal_inflammation=int(matrix[3, 0]),
        high_risk_to_low_risk=int(matrix[2:, :2].sum()),
        malignant_AP=malignant_average_precision(ap_rows) if ap_rows else None,
        binary_high_risk={"threshold_inclusive": .5, "AUROC": _auc(high_truth, high),
                          "sensitivity": float(binary[high_truth].mean()) if high_truth.any() else None,
                          "specificity": float((~binary[~high_truth]).mean()) if (~high_truth).any() else None,
                          "false_negative": int((high_truth & ~binary).sum()),
                          "false_positive": int((~high_truth & binary).sum())})
    return result


def _contrasts(models):
    groups = defaultdict(dict)
    representative = {}
    for model in models.values():
        key = (model["encoder"], model["representation_id"])
        groups[key][model["seed"]] = model["run_id"]
        representative[key] = model
    output = []
    for encoder in ("phikon", "uni"):
        for first, second in combinations(sorted(key for key in groups if key[0] == encoder), 2):
            a, b = representative[first], representative[second]
            role = "descriptive"
            # Report each pair once. For primary contrasts, positive M4 - M1 means higher macro-F1 with M4.
            if a["branch"] == "M0" or (a["branch"] == "M1" and b["branch"] != "M0"):
                first, second, a, b = second, first, b, a
            if (b["branch"].startswith("M4-") and a["branch"].split("-", 1)[0] in ("M2", "M3", "M5")
                    and a["adapter_lambda"] == b["adapter_lambda"]
                    and (a["branch"] == "M2" or a["branch"].split("-", 1)[1] == b["branch"].split("-", 1)[1])):
                first, second, a, b = second, first, b, a
                role = "matched_diagnostic_control"
            if (a["branch"].endswith("-TC") and b["branch"].endswith("-GINE")
                    and a["branch"].split("-")[0] == b["branch"].split("-")[0]
                    and a["adapter_lambda"] == b["adapter_lambda"]):
                first, second, a, b = second, first, b, a
                role = "matched_teacher"
            if a["branch"] in ("M4-GINE", "M4-TC") and a["adapter_lambda"] == .3 and b["branch"] == "M1":
                role = "primary"
            elif a["branch"] == b["branch"] and a["branch"].startswith("M4-"):
                if a["adapter_lambda"] != .3:
                    first, second, a, b = second, first, b, a
                role = "hint_strength"
            elif b["branch"] == "M0":
                role = "original_features"
            elif (a["branch"].startswith("M4-") and b["branch"].split("-", 1)[0] in ("M2", "M3", "M5")
                  and a["adapter_lambda"] == b["adapter_lambda"]
                  and (b["branch"] == "M2" or a["branch"].split("-", 1)[1] == b["branch"].split("-", 1)[1])):
                role = "matched_diagnostic_control"
            elif (a["branch"].endswith("-GINE") and b["branch"].endswith("-TC")
                  and a["branch"].split("-")[0] == b["branch"].split("-")[0]
                  and a["adapter_lambda"] == b["adapter_lambda"]):
                role = "matched_teacher"
            output.append({"encoder": encoder, "left": first[1], "right": second[1], "role": role,
                           "left_runs": groups[first], "right_runs": groups[second]})
    return output


def score_generation(prediction_records, truth_records, expected_models, protocol, output, *, historical_v6=False):
    """Score immutable decoded records supplied by the verified-seal entry point."""
    with locked(Path(output) / "score.lock", blocking=False):
        return _score_generation(prediction_records, truth_records, expected_models, protocol, output,
                                 historical_v6=historical_v6)


def _score_generation(prediction_records, truth_records, expected_models, protocol, output, *, historical_v6=False):
    replicates, bootstrap_seed = bootstrap_parameters(protocol)
    normalized = [_normalize_model(row) for row in expected_models]
    models = {row["run_id"]: row for row in normalized}
    cells = {(m["encoder"], m["branch"], m["adapter_lambda"], m["seed"]) for m in normalized}
    if len(models) != len(normalized) or len(cells) != len(normalized):
        raise ValueError("Duplicate expected model run or scientific cell")
    predictions, roster = _predictions(prediction_records, models)
    if not roster:
        raise ValueError("Scoring requires a nonempty sealed prediction roster")
    truth = _truth(truth_records, roster, historical_v6=historical_v6)
    sampling_roster = v6_resampling_roster(truth) if historical_v6 else truth
    core = [m["run_id"] for m in models.values() if m["c18"]]
    complete_core = len(core) == 18
    technical = [w for w in roster if complete_core and all(predictions[w, m]["status"] == "COMPLETE" for m in core)]
    c18 = [w for w in technical if truth[w]["label"] is not None]
    comparisons = _contrasts(models)
    groups = _subgroups(roster, truth, historical_v6=historical_v6)
    jobs, paired_rosters, roster_plans = [], {}, {}
    for comparison in comparisons:
        seeds_present = set(comparison["left_runs"]) & set(comparison["right_runs"])
        runs = [mapping[s] for mapping in (comparison["left_runs"], comparison["right_runs"])
                for s in SEEDS if s in mapping]
        available = [w for w in c18 if seeds_present == set(SEEDS)
                     and all(predictions[w, m]["status"] == "COMPLETE" for m in runs)]
        for subgroup, members in groups.items():
            selected = tuple(sorted(set(available) & set(members)))
            if selected not in roster_plans:
                roster_plans[selected] = resampling_plan([sampling_roster[w] for w in selected])
            plan = roster_plans[selected]
            paired_rosters[plan["identity"]] = plan
            jobs.append({**comparison, "subgroup": subgroup, "roster_sha256": plan["identity"],
                         "wsi_count": len(selected), "seed_complete": seeds_present == set(SEEDS)})
    manifest = {"schema": "n19-analytic-cohorts-v1", "protocol_sha256": canonical_sha(protocol),
                "prediction_records_sha256": canonical_sha(prediction_records),
                "truth_join_sha256": canonical_sha({w: truth[w] for w in roster}),
                "expected_models": normalized, "official_roster": roster,
                "technical_C18_before_truth_filter": technical, "C18": c18,
                "core_models": core, "core_complete": complete_core,
                "missing_truth": [w for w in roster if truth[w]["label"] is None],
                "truth_rows_outside_prediction_roster": sorted(set(truth) - set(roster)),
                "subgroups": groups, "paired_rosters": paired_rosters,
                "comparison_cohorts": jobs, "patient_ids": "verified only",
                "created_before_metrics": True}
    destination = Path(output)
    path = destination / "ANALYTIC_COHORTS.json"
    if path.exists() and canonical_sha(read_json(path)) != canonical_sha(manifest):
        raise ValueError("Analytic cohort is already fixed differently; use a new score generation")
    if not path.exists():
        atomic_json(path, manifest)
    metric_rows, coverage_rows = [], []
    for model in models.values():
        mapping = {w: predictions[w, model["run_id"]] for w in roster}
        for subgroup, members in groups.items():
            measured = diagnostic_metrics(members, mapping, truth)
            primary_measured = diagnostic_metrics([w for w in members if w in c18], mapping, truth)
            metric_rows.append({**model, "subgroup": subgroup, "cohort": "available_known_truth", **measured})
            metric_rows.append({**model, "subgroup": subgroup, "cohort": "C18", **primary_measured})
        for wsi in roster:
            coverage_rows.append({"wsi": wsi, "run_id": model["run_id"], "status": mapping[wsi]["status"],
                                  "reason": mapping[wsi]["reason"], "label": truth[wsi]["label"],
                                  "site": truth[wsi]["site"], "in_C18": wsi in c18})
    contrasts, per_seed, proofs = [], [], {}
    by_cohort = defaultdict(list)
    for job in jobs:
        by_cohort[job["roster_sha256"]].append(job)
    for identity, cohort_jobs in by_cohort.items():
        plan = paired_rosters[identity]
        names = sorted({name for job in cohort_jobs for side in ("left_runs", "right_runs")
                        for name in job[side].values()})
        selected = [row["wsi"] for row in plan["roster"]]
        predicted = {name: np.asarray([predictions[w, name]["predicted"] for w in selected], dtype=int)
                     for name in names}
        draws, proof = bootstrap_scores(plan, predicted, replicates, bootstrap_seed)
        proofs[identity] = proof
        point = {name: diagnostic_metrics(selected, {w: predictions[w, name] for w in selected}, truth)["macro_f1"]
                 for name in names}
        for job in cohort_jobs:
            deltas = []
            vectors = []
            for seed in SEEDS:
                left, right = job["left_runs"].get(seed), job["right_runs"].get(seed)
                a, b = point.get(left), point.get(right)
                difference = 100 * (a - b) if a is not None and b is not None else None
                per_seed.append({**{k: job[k] for k in ("encoder", "left", "right", "role", "subgroup", "roster_sha256")},
                                 "seed": seed, "left_macro_f1": a, "right_macro_f1": b, "delta_pp": difference})
                deltas.append(difference)
                vectors.append(100 * (draws[left] - draws[right]) if left in draws and right in draws
                               else np.full(replicates, np.nan))
            values = np.mean(vectors, axis=0)
            estimate = float(np.mean(deltas)) if all(v is not None for v in deltas) else None
            primary = job["role"] == "primary" and job["subgroup"] == "all"
            adjusted = interval(values, (.00625, .99375)) if primary else None
            contrasts.append({**job, "delta_mean_pp": estimate, "per_seed_delta_pp": deltas,
                              "descriptive_95": interval(values), "bonferroni_98_75": adjusted,
                              "supports_improvement": bool(adjusted and adjusted["lower_pp"] is not None
                                                           and adjusted["lower_pp"] > 0),
                              "inference": "Same held cohort; no equivalence conclusion from an interval crossing zero"})
    known_truth = sum(truth[w]["label"] is not None for w in roster)
    result = {"schema": "n19-scoring-v1", "status": "COMPLETE" if known_truth else "NA",
              "reason": None if known_truth else "NO_KNOWN_TRUTH",
              "known_truth_count": known_truth, "missing_truth_count": len(roster) - known_truth,
              "synthetic": bool(protocol.get("_synthetic")),
              "official_wsi_count": len(roster), "C18_count": len(c18), "core_complete": complete_core,
              "metrics": metric_rows, "comparisons": contrasts, "per_seed": per_seed,
              "analytic_cohort_sha256": canonical_sha(manifest), "bootstrap_proofs": proofs,
              "probability_ensembling": False, "training_performed": False}
    atomic_json(destination / "BOOTSTRAP_PROVENANCE.json", proofs)
    for filename, rows in (("METRICS.csv", metric_rows), ("COMPARISONS.csv", contrasts),
                           ("PER_SEED.csv", per_seed), ("COVERAGE.csv", coverage_rows)):
        if rows:
            write_table(destination / filename, rows)
    # Commit only once every table for this cohort has been written.
    atomic_json(destination / "SCORE.json", result)
    return result
