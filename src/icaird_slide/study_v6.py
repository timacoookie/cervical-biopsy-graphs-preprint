"""Admission of the frozen TEST populations, weights and labels used in V6."""
from .statistics import canonical_sha, require_distinct_v6_patients


def admit_v6_inputs(roster, seal, reference, checkpoints):
    """Verify the registered model and mask inputs for these historical slides."""
    if (seal["runs_sha256"] != reference["runs_sha256"]
            or seal["protocol_sha256"] != reference["protocol_sha256"]):
        raise ValueError("Historical run definitions or diagnostic protocol differ")
    counts = reference["counts"]
    bindings = seal.get("historical_mask_bindings", {})
    if set(bindings) != set(roster) or set(bindings.values()) != {checkpoints["mask_registry_sha256"]}:
        raise ValueError("V6 requires the original verified mask registry for every TEST slide")
    model_ids = set(checkpoints["models"])
    weights = {**checkpoints["models"], **checkpoints["adapters"]}
    if len(model_ids) != counts["heads"] or any(
            seal.get(field) != {k:r[key] for k,r in weights.items()}
            for field,key in (("weights_sha256","weights_sha256"),("source_best_sha256","source_best_sha256"))):
        raise ValueError("Historical extracted weights or the corresponding source BEST differ")
    if seal.get("checkpoint_roles") != {k:"VALID-selected BEST" for k in weights}:
        raise ValueError("A VALID-selected checkpoint binding is missing")
    return model_ids


def admit_v6_cohort(predictions_by_wsi, seal, reference, checkpoints):
    """Check all 96 forecasts per WSI, using the original sorted population identities."""
    if reference["schema"] != "icaird-v6-test-v1":
        raise ValueError("Unknown study cohort reference")
    roster = sorted(predictions_by_wsi)
    counts = reference["counts"]
    if len(roster) != counts["official"] or canonical_sha(roster) != reference["official_sha256"]:
        raise ValueError("WSI identifiers differ from the official historical TEST roster")
    model_ids = admit_v6_inputs(roster, seal, reference, checkpoints)
    complete, refused, windows = [], [], []
    for wsi in roster:
        members = predictions_by_wsi[wsi]
        if set(members) != model_ids:
            raise ValueError(f"Incomplete or unexpected historical runs for {wsi}")
        observations = {(r["status"], r["n_windows"], r["S_sha256"]) for r in members.values()}
        if len(observations) != 1:
            raise ValueError(f"Historical heads differ in coverage or window order for {wsi}")
        status, count, order = observations.pop()
        if status == "COMPLETE" and type(count) is int and count > 0:
            complete.append(wsi)
        elif status == "NO_TISSUE" and type(count) is int and count == 0:
            refused.append(wsi)
        else:
            raise ValueError(f"Unexpected historical forecast status for {wsi}")
        windows.append([wsi, count, order])
    if (len(complete) != counts["complete"] or len(refused) != counts["no_tissue"]
            or canonical_sha(complete) != reference["complete_sha256"]
            or canonical_sha(refused) != reference["no_tissue_sha256"]):
        raise ValueError("The observed common prediction and NO_TISSUE rosters differ from V6")
    if canonical_sha(windows) != reference["window_counts_and_order_sha256"]:
        raise ValueError("Accepted window counts or ordered coordinate identities differ from V6")
    return complete


def admit_v6_metadata(truth, sites, reference):
    """Bind the joined four-class labels and laboratory strata to the same official roster."""
    require_distinct_v6_patients(truth.values())
    ordered = [[w, row["label"], row["site"], sites[w]["StainingProtocol"]]
               for w, row in sorted(truth.items())]
    if canonical_sha(ordered) != reference["label_site_protocol_sha256"]:
        raise ValueError("Reference diagnosis, staining site or staining protocol differs from V6")
