"""GrandQC raw maps and the accepted stage-1 image gate, without ROI imports.

The existing reader and categorical centre lookup are reused. Class 0 is an
explicit unmapped output of the eight-channel model: it is allowed in unused
context/padding, but never in the real target support of a successful result.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Integral, Real
from typing import Any

import numpy as np

from .qc_geometry import (
    context_box,
    field_padding_fraction,
    map_classes,
    read_field,
    real_pixel_mask,
    target_box,
)

TARGET_SIDE = 224
TARGET_PIXELS = TARGET_SIDE**2
MAPPING_VERSION = "grandqc-mpp1-centre-nearest-target224-v1"
GATE_VERSION = "tissue25-artifact10-inclusive-v1"
ARTIFACT_IDS = {
    2: "fold",
    3: "dark_spot_or_foreign_object",
    4: "pen",
    5: "air_bubble_or_slide_edge",
    6: "blur",
}


class QCOutputError(ValueError):
    """Technical output/geometry error; never a scientific QC rejection."""


def validate_geometry(row: Mapping[str, Any]) -> None:
    """Reject non-finite geometry and a field other than the accepted 112 µm."""
    keys = ("x0_l0", "y0_l0", "x1_l0", "y1_l0", "mpp_x", "mpp_y")
    if any(isinstance(row.get(key), bool) or not isinstance(row.get(key), Real) for key in keys):
        raise QCOutputError("Target geometry requires explicit numbers, never bool/strings")
    try:
        values = {key: float(row[key]) for key in keys}
    except (KeyError, TypeError, ValueError) as exc:
        raise QCOutputError("Missing or nonnumeric target geometry") from exc
    if not all(math.isfinite(value) for value in values.values()):
        raise QCOutputError("Target geometry must be finite")
    if values["mpp_x"] <= 0 or values["mpp_y"] <= 0:
        raise QCOutputError("Both MPP values must be positive")
    for axis in ("x", "y"):
        extent = values[f"{axis}1_l0"] - values[f"{axis}0_l0"]
        # Floating conversion error only; not an intersection-area cutoff.
        if extent <= 0 or not math.isclose(
            extent * values[f"mpp_{axis}"], 112.0, rel_tol=1e-10, abs_tol=1e-8
        ):
            raise QCOutputError("Nominal target field must be 112 µm on each axis")
    for key in ("wsi_width_l0", "wsi_height_l0"):
        value = row.get(key)
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise QCOutputError(f"{key} must be a positive integer")
    for axis, extent_key, grid_key in (
        ("x", "wsi_width_l0", "grid_col"),
        ("y", "wsi_height_l0", "grid_row"),
    ):
        origin = values[f"{axis}0_l0"]
        if origin < 0 or origin >= row[extent_key]:
            raise QCOutputError("Nominal target origin must lie inside the WSI")
        if grid_key in row:
            position = row[grid_key]
            if isinstance(position, bool) or not isinstance(position, Integral) or position < 0:
                raise QCOutputError(f"{grid_key} must be a nonnegative integer")
            if not math.isclose(origin * values[f"mpp_{axis}"], position * 112, rel_tol=1e-10, abs_tol=1e-8):
                raise QCOutputError("Nominal target does not match its global grid index")
    for key, expected in (("target_side_px", 224), ("target_field_um", 112.0), ("target_mpp", 0.5)):
        if key in row and row[key] != expected:
            raise QCOutputError(f"{key} must equal {expected}")


def validate_class_ids(
    values: Any, shape: tuple[int, int] | None = None
) -> np.ndarray:
    """Validate *before* uint8 casting, including unused-context class zero."""
    if values is None:
        raise QCOutputError("Missing GrandQC output")
    array = np.asarray(values)
    if array.ndim != 2 or (shape is not None and array.shape != shape):
        raise QCOutputError(f"Invalid class-map shape {array.shape}; expected {shape}")
    if array.dtype.kind not in "iuf":
        raise QCOutputError("Class IDs require a numeric non-bool dtype")
    if not np.isfinite(array).all() or not np.equal(array, np.floor(array)).all():
        raise QCOutputError("Class IDs must be finite integers before uint8 casting")
    if array.size == 0 or np.any(array < 0) or np.any(array > 7):
        raise QCOutputError("GrandQC class IDs must be in the explicit range 0..7")
    return array.astype(np.uint8, copy=False)


def logits_to_classes(logits: Any) -> np.ndarray:
    """CPU adapter boundary used by synthetic checks; channel IDs are 0..7."""
    values = np.asarray(logits)
    if values.shape != (8, 512, 512) or values.dtype.kind not in "iuf":
        raise QCOutputError("GrandQC logits must have shape [8,512,512]")
    if not np.isfinite(values).all():
        raise QCOutputError("Non-finite GrandQC logits before argmax")
    return np.argmax(values, axis=0).astype(np.uint8)


def class_counts(mapped: Any, support: Any) -> dict[str, Any]:
    """Reconstruct exact integer sufficient statistics from saved raw maps."""
    classes = validate_class_ids(mapped, (TARGET_SIDE, TARGET_SIDE))
    valid = np.asarray(support)
    if valid.shape != classes.shape or valid.dtype != np.bool_:
        raise QCOutputError("Real support must be a bool[224,224] array")
    if np.any((classes == 0) & valid):
        raise QCOutputError("Unmapped class 0 inside real target support")
    counts = np.bincount(classes[valid], minlength=8)
    artifacts = {name: int(counts[key]) for key, name in ARTIFACT_IDS.items()}
    real = int(valid.sum())
    result = {
        "T": int(counts[1]),
        "A": sum(artifacts.values()),
        "artifact_counts": artifacts,
        "background": int(counts[7]),
        "invalid_unmapped": 0,
        "valid_pixels": real,
        "padding_pixels": TARGET_PIXELS - real,
        "N": TARGET_PIXELS,
    }
    validate_counts(result)
    return result


def validate_counts(counts: Mapping[str, Any]) -> None:
    """Reject malformed counts and every violated valid/padding partition."""
    fields = ("T", "A", "background", "invalid_unmapped", "valid_pixels", "padding_pixels", "N")
    values = [counts.get(key) for key in fields]
    artifacts = counts.get("artifact_counts")
    if not isinstance(artifacts, Mapping) or set(artifacts) != set(ARTIFACT_IDS.values()):
        raise QCOutputError("All five separately named artifact counts are required")
    values.extend(artifacts.values())
    if any(
        isinstance(value, bool) or not isinstance(value, Integral) or value < 0
        for value in values
    ):
        raise QCOutputError("Counts must be nonnegative integers")
    if counts["N"] != TARGET_PIXELS or counts["invalid_unmapped"] != 0:
        raise QCOutputError("Invalid target denominator or unmapped real pixels")
    if counts["A"] != sum(artifacts.values()):
        raise QCOutputError("Artifact sum differs from five class counts")
    if counts["T"] + counts["A"] + counts["background"] != counts["valid_pixels"]:
        raise QCOutputError("Class counts do not partition real support")
    if counts["valid_pixels"] + counts["padding_pixels"] != counts["N"]:
        raise QCOutputError("Real support and padding do not partition N")


def qc_gate(counts: Mapping[str, Any]) -> dict[str, Any]:
    """Inclusive T/N >= 1/4 and A/(T+A) <= 1/10, with Python-int arithmetic."""
    validate_counts(counts)
    tissue, artifact = int(counts["T"]), int(counts["A"])
    denominator = tissue + artifact
    low_tissue = 4 * tissue < TARGET_PIXELS
    high_artifacts = denominator > 0 and 10 * artifact > denominator
    flags = []
    if denominator == 0:
        flags.append("no_tissue_or_artifacts")
    if low_tissue:
        flags.append("low_tissue")
    if high_artifacts:
        flags.append("high_artifacts")
    passed = denominator > 0 and not low_tissue and not high_artifacts
    return {
        "gate_version": GATE_VERSION,
        "qc_pass": passed,
        "image_eligible": passed,
        "reason_flags": flags,
        "low_tissue": low_tissue,
        "high_artifacts": high_artifacts,
        "no_tissue_or_artifacts": denominator == 0,
        "tissue_fraction": tissue / TARGET_PIXELS,
        "artifact_fraction": artifact / denominator if denominator else None,
    }


def mapping_metadata(row: dict[str, Any]) -> dict[str, Any]:
    """Record reconstructible corner affines and the nearest-centre convention."""
    validate_geometry(row)
    target = target_box(row)
    context = context_box(row, 512, 1.0)
    x0, y0, x1, y1 = target
    cx0, cy0, cx1, cy1 = context
    dx, dy = (x1 - x0) / TARGET_SIDE, (y1 - y0) / TARGET_SIDE
    return {
        "mapping_version": MAPPING_VERSION,
        "target_box_l0": list(target),
        "context_box_l0": list(context),
        "target_affine_l0": [dx, 0.0, x0, 0.0, dy, y0],
        "source_affine_l0": [(cx1 - cx0) / 512, 0.0, cx0, 0.0, (cy1 - cy0) / 512, cy0],
        "source_map_shape": [512, 512],
        "target_map_shape": [224, 224],
        "context_mpp": 1.0,
        "mpp_x": float(row["mpp_x"]),
        "mpp_y": float(row["mpp_y"]),
        "source_crop_xyxy": [
            (x0 - cx0) / (cx1 - cx0) * 512,
            (y0 - cy0) / (cy1 - cy0) * 512,
            (x1 - cx0) / (cx1 - cx0) * 512,
            (y1 - cy0) / (cy1 - cy0) * 512,
        ],
        "source_lookup": "floor((target_centre-context_origin)/context_extent*512)",
        "support_convention": "target-pixel-centre-inside-halfopen-WSI-v1",
        "target_padding_fraction_geometric": field_padding_fraction(row, target),
        "context_padding_fraction_geometric": field_padding_fraction(row, context),
    }


def prepare_context(reader: Any, row: dict[str, Any]) -> tuple[np.ndarray, dict]:
    """Read only the actual 512 µm GrandQC context, retaining white padding."""
    metadata = mapping_metadata(row)
    rgb = read_field(reader, row, tuple(metadata["context_box_l0"]), 512)
    if rgb.shape != (512, 512, 3) or rgb.dtype != np.uint8:
        raise QCOutputError("Reader must produce uint8 RGB[512,512,3]")
    return rgb, metadata


def map_output(
    context_map: Any, row: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Validate output then align and count it; failures propagate as technical."""
    metadata = mapping_metadata(row)
    classes = validate_class_ids(context_map, (512, 512))
    mapped = map_classes(
        classes, tuple(metadata["context_box_l0"]), tuple(metadata["target_box_l0"])
    )
    support = real_pixel_mask(row)
    return mapped, support, {"counts": class_counts(mapped, support), "mapping": metadata}



class GrandQCAdapter:
    """Fixed eight-class GrandQC with explicit local weights."""
    def __init__(self, config):
        import torch
        import segmentation_models_pytorch as smp
        from pathlib import Path
        from .identity import file_sha

        path = Path(config["weights"])
        if file_sha(path) != "cda7506dbb2e21be1410077d4f55632e7073fe068cf318df8fbc185a66806ecf":
            raise ValueError("GrandQC_MPP1 weight digest mismatch")
        self.device = torch.device(config.get("device", "cuda"))
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.preprocessing = smp.encoders.get_preprocessing_fn("timm-efficientnet-b0", "imagenet")
        self.model = torch.load(path, map_location="cpu", weights_only=False).eval().to(self.device)
        self.model.requires_grad_(False)

    def infer_batch(self, contexts):
        import torch

        if not contexts:
            return []
        if any(image.shape != (512, 512, 3) or image.dtype != np.uint8 for image in contexts):
            raise QCOutputError("GrandQC requires uint8 RGB[512,512,3]")
        inputs = np.stack([self.preprocessing(image).transpose(2, 0, 1).astype(np.float32)
                           for image in contexts])
        with torch.inference_mode(), torch.autocast(device_type=self.device.type, enabled=False):
            logits = self.model(torch.from_numpy(inputs).to(self.device))
        if tuple(logits.shape) != (len(inputs), 8, 512, 512) or not torch.isfinite(logits).all():
            raise QCOutputError("Invalid GrandQC logits")
        classes = logits.argmax(dim=1).to(torch.uint8).cpu().numpy()
        return [validate_class_ids(row, (512, 512)) for row in classes]
