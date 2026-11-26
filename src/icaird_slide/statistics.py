"""Paired whole-slide inference uncertainty; no fitting or label I/O.

The PCG64 stream is advanced in replicate/stratum order. Changing the working
block size therefore never changes a scientific resample. Patient clusters
are expanded to their complete WSI membership after sampling.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict

import numpy as np


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def bootstrap_parameters(protocol, *, morphometry=False):
    settings = (protocol["morphometry_secondary"]["local_bootstrap"] if morphometry
                else protocol["bootstrap"])
    replicates, seed = settings["replicates"], settings["seed"]
    if type(replicates) is not int or replicates < 1 or type(seed) is not int:
        raise ValueError("Bootstrap requires positive integer replicates and an integer seed")
    if not protocol.get("_synthetic", False) and (replicates, seed) != (20000, 20261109):
        raise ValueError("Official N19 uncertainty requires 20000 PCG64 draws, seed 20261109")
    return replicates, seed


def require_distinct_v6_patients(records):
    patients = [row["verified_patient_id"] for row in records if row.get("verified_patient_id")]
    if len(set(patients)) != len(patients):
        raise ValueError("Confirmed repeated patients require a revised cluster analysis before V6 replay")


def v6_resampling_roster(truth):
    """Keep the original WSI units after checking patient IDs on the full TEST roster."""
    require_distinct_v6_patients(truth.values())
    return {wsi: {**row, "verified_patient_id": None} for wsi, row in truth.items()}


def resampling_plan(records):
    """Records: unique wsi, label, site, optional verified_patient_id.

    V6 assigns multiplicities in the original sorted WSI order within each
    class/site stratum. In general scoring, confirmed patient IDs define units.
    A repeated patient crossing strata triggers the unstratified patient bootstrap.
    """
    rows = sorted(records, key=lambda row: row["wsi"])
    if len({row["wsi"] for row in rows}) != len(rows):
        raise ValueError("Duplicate WSI in bootstrap roster")
    units = defaultdict(list)
    for index, row in enumerate(rows):
        if type(row["label"]) is not int or row["label"] not in range(4):
            raise ValueError("Bootstrap roster requires known four-class labels")
        patient = row.get("verified_patient_id")
        key = ("patient", str(patient)) if patient not in (None, "") else ("wsi", row["wsi"])
        units[key].append(index)
    keys = sorted(units)
    membership = [units[key] for key in keys]
    strata = []
    crossing = False
    repeated = any(len(group) > 1 for group in membership)
    for group in membership:
        values = {(rows[i]["label"], str(rows[i].get("site") or "UNKNOWN")) for i in group}
        crossing |= len(values) > 1
        strata.append(sorted(values))
    buckets = defaultdict(list)
    for index, values in enumerate(strata):
        buckets["ALL_PATIENTS" if crossing else json.dumps(values[0])].append(index)
    body = {"schema": "n19-resampling-roster-v1", "roster": rows,
            "units": [{"kind": key[0], "id": key[1], "wsi_indices": group}
                      for key, group in zip(keys, membership, strict=True)],
            "strata": [{"id": key, "unit_indices": buckets[key]} for key in sorted(buckets)],
            "unit": "patient_cluster" if repeated else "WSI",
            "strategy": "global_patient_cluster" if crossing else "class_x_site_stratified",
            "unverified_patient_ids_used": False, "cross_stratum_patient": crossing}
    return {**body, "identity": canonical_sha(body)}


def draw_blocks(plan, replicates, seed=20261109, *, block_size=256):
    """Yield (first replicate, WSI multiplicities), bounded by block_size×WSI."""
    if replicates < 1 or block_size < 1:
        raise ValueError("Positive bootstrap block dimensions required")
    rng = np.random.Generator(np.random.PCG64(seed))
    n = len(plan["roster"])
    for start in range(0, replicates, block_size):
        counts = np.zeros((min(block_size, replicates - start), n), dtype=np.int32)
        for row in counts:
            for stratum in plan["strata"]:
                indices = stratum["unit_indices"]
                number = len(indices)
                copies = rng.multinomial(number, np.full(number, 1. / number))
                for unit, count in zip(indices, copies, strict=True):
                    row[plan["units"][unit]["wsi_indices"]] = count
        yield start, counts


def macro_f1_from_counts(true_support, predicted_support, true_positive):
    """Four-class macro-F1, NA if any true class is absent, no class dropping."""
    support = np.asarray(true_support)
    denominator = support + np.asarray(predicted_support)
    f1 = np.divide(2. * true_positive, denominator, out=np.zeros_like(denominator, dtype=np.float64),
                   where=denominator > 0)
    return np.where((support > 0).all(axis=-1), f1.mean(axis=-1), np.nan)


def bootstrap_scores(plan, predictions, replicates, seed=20261109, *, block_size=256):
    """All models on one exact roster share draws; return per-model macro-F1.

    Roster subsets are never obtained by filtering a larger roster's draws.
    Output memory is models×replicates, not models×replicates×WSI.
    """
    names = sorted(predictions)
    truth = np.asarray([row["label"] for row in plan["roster"]], dtype=np.int64)
    results = {name: np.full(replicates, np.nan) for name in names}
    matrices = {}
    for name in names:
        predicted = np.asarray(predictions[name])
        if predicted.shape != truth.shape or not np.isin(predicted, range(4)).all():
            raise ValueError("Bootstrap predictions must cover exactly one accepted roster")
        matrices[name] = np.stack([predicted == k for k in range(4)] +
                                 [(predicted == k) & (truth == k) for k in range(4)], axis=1).astype(float)
    truth_matrix = (truth[:, None] == np.arange(4)).astype(float)
    draw_sha = hashlib.sha256()
    for start, counts in draw_blocks(plan, replicates, seed, block_size=block_size):
        draw_sha.update(counts.astype("<i4", copy=False).tobytes())
        support = counts @ truth_matrix
        for name, matrix in matrices.items():
            totals = counts @ matrix
            results[name][start:start + len(counts)] = macro_f1_from_counts(support, totals[:, :4], totals[:, 4:])
    proof = {"roster_sha256": plan["identity"], "draws_sha256": draw_sha.hexdigest(),
             "generator": "numpy.random.PCG64", "numpy_version": np.__version__, "seed": seed,
             "replicates": replicates, "unit": plan["unit"], "strategy": plan["strategy"],
             "algorithm": "sorted-roster; replicate/stratum order; multinomial unit multiplicities; int32LE",
             "invalid_replicates_redrawn": False, "probabilities_ensembled": False}
    return results, proof


def interval(values, quantiles=(.025, .975)):
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    bounds = np.quantile(finite, quantiles, method="linear").tolist() if len(finite) else [None, None]
    return {"lower_pp": bounds[0], "upper_pp": bounds[1], "requested": len(values),
            "defined": len(finite), "undefined": len(values) - len(finite),
            "NA_reason": "MISSING_TRUE_CLASS" if len(finite) != len(values) else None,
            "quantiles": list(quantiles), "interpolation": "linear"}
