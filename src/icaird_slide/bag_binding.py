"""Connect TEST window and feature bytes to the source slide and encoder."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from icaird_data.encoder_environment import get_spec, PHIKON_PROCESSOR, UNI_TRANSFORM
from icaird_data.identity import file_stat, payload
from .io import read_json, sha256_file
from .statistics import canonical_sha


@lru_cache(maxsize=1)
def study_bindings():
    source = Path(__file__).resolve().parents[2] / "configs" / "slide_checkpoints_v6.json"
    return read_json(source)


def checked_wsi(name):
    if (
        not isinstance(name, str)
        or not name
        or name.startswith(".")
        or name in ("job.json", "seal.json", "windows.csv", "slides.csv", "bags.csv", "predictions.jsonl")
        or Path(name).name != name
        or "\\" in name
        or any(ord(c) < 32 for c in name)
    ):
        raise ValueError("Supply a filename-safe WSI identifier")
    return name


def source_files(*paths):
    return {path.name: sha256_file(path) for path in paths}


def adapter_sources():
    from icaird_training import adapter, hint_models

    return source_files(Path(adapter.__file__), Path(hint_models.__file__))


def positive_batch_size(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def generated_mask_binding(root, row, image, detector):
    """Check the WSI's original mask publication before using the contour."""
    wsi = checked_wsi(row["wsi"])
    if row["mask"] != f"{wsi}/tissue.geojson" or row.get("image_sha256") != image["sha256"]:
        raise ValueError(f"Generated mask path or source image differs for {wsi}")
    folder = root / wsi
    unit = read_json(folder / "unit.json", expected_sha256=row.get("mask_unit_sha256"))
    if unit["inputs"] != {"wsi": wsi, "image": image, "detector": detector}:
        raise ValueError(f"Generated mask receipt belongs to a different image, WSI or detector: {wsi}")
    mask = read_json(folder / "mask.json", expected_sha256=unit["receipts"]["mask.json"])
    if mask["sha256"] != row["mask_sha256"]:
        raise ValueError(f"Generated mask differs from the producer's contour for {wsi}")
    return {"kind": "generated", "detector_sha256": canonical_sha(detector),
            "mask_receipt_sha256": unit["receipts"]["mask.json"]}


def check_image_bytes(path, expected):
    stamp = file_stat(path)
    if payload(path) != expected:
        raise ValueError("H&E image bytes changed since QC")
    return stamp


def read_windows(directory, binding):
    rows = read_json(directory / "windows.json", expected_sha256=binding["windows_sha256"])
    counts = read_json(directory / "qc.json", expected_sha256=binding["qc_sha256"])
    ids = [r["patch_id"] for r in rows]
    geometry = binding["geometry"]
    image = binding["image"]
    if (
        not isinstance(image["bytes"], int)
        or image["bytes"] < 1
        or len(bytes.fromhex(image["sha256"])) != 32
        or len(bytes.fromhex(binding["mask_sha256"])) != 32
        or geometry["level_dimensions"][0] != [geometry["width"], geometry["height"]]
        or min(geometry["width"], geometry["height"], geometry["mpp_x"], geometry["mpp_y"]) <= 0
        or canonical_sha(rows) != binding["S_sha256"]
        or len(rows) != binding["n_windows"]
        or len(set(ids)) != len(ids)
        or ids != [r["patch_id"] for r in counts]
        or any(
            r["wsi_id"] != binding["wsi"]
            or (r["mpp_x"], r["mpp_y"], r["wsi_width_l0"], r["wsi_height_l0"])
            != (geometry["mpp_x"], geometry["mpp_y"], geometry["width"], geometry["height"])
            for r in rows
        )
        or any(
            c["N"] <= 0
            or min(c["T"], c["A"]) < 0
            or c["T"] + c["A"] > c["N"]
            or c["tissue_fraction"] != c["T"] / c["N"]
            for c in counts
        )
    ):
        raise ValueError("The accepted geometry, window order and QC counts disagree")
    if (rows and binding["status"] != "COMPLETE") or (
        not rows and binding["status"] not in ("NO_TISSUE", "NO_ACCEPTED_WINDOWS")
    ):
        raise ValueError("Window count disagrees with the recorded slide status")
    return rows, counts


def load_verified_bag(root, wsi, expected_sha256):
    """Validate contiguous ordered feature containers and QC once for this WSI."""
    directory = Path(root) / checked_wsi(wsi)
    binding = read_json(directory / "bag.json", expected_sha256=expected_sha256)
    if (
        binding.get("schema") != "icaird-bag-v2"
        or binding.get("wsi") != wsi
        or binding["window_binding"]["wsi"] != wsi
    ):
        raise ValueError("Incorrect bag identity or schema")
    science = binding["window_binding"]
    rows, counts = read_windows(directory, science)
    arrays = {}
    if set(binding["encoders"]) != {"phikon", "uni"}:
        raise ValueError("Both image encoders are required")
    for name, spec in binding["encoders"].items():
        encoder = get_spec(name)
        profile = spec["profile"]
        preprocess = PHIKON_PROCESSOR if name == "phikon" else UNI_TRANSFORM
        precision = "fp16-sdpa-v1" if name == "phikon" else "fp32-sdpa-v1"
        if (
            spec["encoder"] != name
            or (profile["name"], profile["repo"], profile["revision"], profile["sha256"])
            != (name, encoder.repo, encoder.revision, encoder.sha256)
            or profile["preprocessing"] != preprocess
            or profile["numerical_profile"]["profile"] != precision
            or profile["stored_feature_dtype"] != "float32"
            or spec["S_sha256"] != science["S_sha256"]
        ):
            raise ValueError("Encoder identity or feature row order differs")
        if not rows:
            if spec["file"] is not None or (directory / (name + ".npy")).exists():
                raise ValueError("Empty bag has an encoder array")
            arrays[name] = None
            continue
        path = directory / (name + ".npy")
        before = file_stat(path)
        if spec["file"] != payload(path):
            raise ValueError(f"Feature bytes differ for {wsi}/{name}")
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        if file_stat(path) != before or values.shape != (len(rows), 1024) or values.dtype != np.float32:
            raise ValueError(f"Feature container differs for {wsi}/{name}")
        # The producer validates every finite output before binding these exact bytes.
        arrays[name] = values
    return rows, counts, arrays, binding


def historical_masks(registry_path):
    if registry_path is None:
        return {}, {}
    expected = study_bindings()
    registry = read_json(registry_path, expected_sha256=expected["mask_registry_sha256"])
    evidence = read_json(
        registry_path.with_name("HISTORICAL_TEST_MASK_EVIDENCE.json"),
        expected_sha256=expected["mask_evidence_sha256"],
    )
    derived = read_json(
        registry_path.with_name("DERIVED_EMPTY_MASKS.json"),
        expected_sha256=expected["derived_empty_sha256"],
    )
    empty = {r["wsi_id"]: r for r in derived["records"]}
    by_slide = {r["wsi_id"]: r for r in evidence["records"]}
    for name, case in by_slide.items():
        rec = registry["records"][name]
        if case["historical_tissue_status"] == "no_tissue_detected":
            original = empty[name]
            if (
                original["derived_file"]["sha256"] != rec["sha256"]
                or original["historical_report"]["sha256"] != case["historical_report"]["sha256"]
                or rec["provenance"]["evidence_sha256"] != expected["derived_empty_sha256"]
            ):
                raise ValueError(f"Historical empty-mask derivation differs for {name}")
        elif rec["provenance"]["evidence_sha256"] != expected["mask_evidence_sha256"]:
            raise ValueError(f"Historical tissue producer differs for {name}")
    return registry["records"], by_slide


def historical_mask_binding(
    wsi, registry, evidence, source_path, image_identity, mask_sha, geometry, is_empty
):
    if not registry:
        return None
    if wsi not in registry or wsi not in evidence:
        raise ValueError("Slide is absent from the historical TEST mask evidence")
    record, case = registry[wsi], evidence[wsi]
    link = case["source_binding"]
    dims = case["historical_reported_dimensions"]
    empty = case["historical_tissue_status"] == "no_tissue_detected"
    if (
        record["sha256"] != mask_sha
        or record["detector"] != case["detector"]
        or record["source_path"] != link["path"]
        or Path(link["path"]).name != source_path.name
        or link["wsi_id"] != wsi
        or image_identity["bytes"] != link["historical_manifest_size_bytes"]
        or empty != is_empty
        or any(
            dims.get(k) not in (None, "") and float(dims[k]) != float(geometry[k])
            for k in ("width", "height", "mpp_x", "mpp_y")
        )
        or not empty
        and case["mask"]["original_file"]["sha256"] != mask_sha
    ):
        raise ValueError(f"Tissue mask or source differs from the historical preparation of {wsi}")
    return {
        "registry_sha256": study_bindings()["mask_registry_sha256"],
        "evidence_sha256": study_bindings()["mask_evidence_sha256"],
        "report_sha256": case["historical_report"]["sha256"],
        "recorded_status": case["historical_tissue_status"],
    }
