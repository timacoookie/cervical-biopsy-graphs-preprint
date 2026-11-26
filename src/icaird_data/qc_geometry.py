"""Physical, half-open QC fields; decoded RGB, white padding, no tissue gating."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image

from .isyntax_geometry import Region, opaque_rgb


def target_box(row: dict) -> tuple[float, float, float, float]:
    return tuple(float(row[k]) for k in ("x0_l0", "y0_l0", "x1_l0", "y1_l0"))


def context_box(row: dict, side_px: int, mpp: float) -> tuple[float, ...]:
    x0, y0, x1, y1 = target_box(row)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hx, hy = (
        side_px * mpp / float(row["mpp_x"]) / 2,
        side_px * mpp / float(row["mpp_y"]) / 2,
    )
    return cx - hx, cy - hy, cx + hx, cy + hy


def real_pixel_mask(row: dict, side: int = 224) -> np.ndarray:
    x0, y0, x1, y1 = target_box(row)
    x = x0 + (np.arange(side) + 0.5) * (x1 - x0) / side
    y = y0 + (np.arange(side) + 0.5) * (y1 - y0) / side
    return (
        (y[:, None] >= 0)
        & (y[:, None] < int(row["wsi_height_l0"]))
        & (x[None, :] >= 0)
        & (x[None, :] < int(row["wsi_width_l0"]))
    )


def read_field(reader: Any, row: dict, box: tuple[float, ...], side: int) -> np.ndarray:
    """Read one bounded pyramid region and bilinear-resample its physical extent.

    Finest pyramid scale no coarser than requested. Exterior pixels are white;
    no ICC or stain normalization, same decoded RGB convention for both models.
    """
    x0, y0, x1, y1 = box
    requested = min((x1 - x0) / side, (y1 - y0) / side)
    level = max(
        0,
        min(
            int(math.floor(math.log2(max(1, requested)))),
            len(reader.slide.level_dimensions) - 1,
        ),
    )
    ds = 2**level
    lx0, ly0, lx1, ly1 = x0 / ds, y0 / ds, x1 / ds, y1 / ds
    left, top, right, bottom = (
        math.floor(lx0),
        math.floor(ly0),
        math.ceil(lx1),
        math.ceil(ly1),
    )
    canvas = Image.new("RGB", (right - left, bottom - top), "white")
    width, height = reader.slide.level_dimensions[level]
    a, b, c, d = max(0, left), max(0, top), min(width, right), min(height, bottom)
    if c > a and d > b:
        rgb = opaque_rgb(reader.read(Region(a, b, c - a, d - b, level)))
        canvas.paste(Image.fromarray(rgb), (a - left, b - top))
    output = canvas.transform(
        (side, side),
        Image.Transform.EXTENT,
        (lx0 - left, ly0 - top, lx1 - left, ly1 - top),
        Image.Resampling.BILINEAR,
        fillcolor="white",
    )
    return np.array(output, copy=True)


def map_classes(
    mask: np.ndarray,
    block: tuple[float, ...],
    target: tuple[float, ...],
    side: int = 224,
) -> np.ndarray:
    """Nearest-neighbour class lookup at target physical pixel centres."""
    if mask.ndim != 2 or mask.dtype.kind not in "ui":
        raise ValueError("Expected a 2D integer class map")
    bx0, by0, bx1, by1 = block
    x0, y0, x1, y1 = target
    x = x0 + (np.arange(side) + 0.5) * (x1 - x0) / side
    y = y0 + (np.arange(side) + 0.5) * (y1 - y0) / side
    ix = np.floor((x - bx0) / (bx1 - bx0) * mask.shape[1]).astype(int)
    iy = np.floor((y - by0) / (by1 - by0) * mask.shape[0]).astype(int)
    if (
        ix.min() < 0
        or iy.min() < 0
        or ix.max() >= mask.shape[1]
        or iy.max() >= mask.shape[0]
    ):
        raise ValueError("Target extends outside the model field")
    return mask[iy[:, None], ix[None, :]]


def class_statistics(mask: np.ndarray, valid: np.ndarray, classes: dict) -> dict:
    if mask.shape != (224, 224) or valid.shape != mask.shape or valid.dtype != bool:
        raise ValueError("Target maps and real-image validity must be 224x224")
    ids = {int(k): v for k, v in classes.items()}
    if not set(np.unique(mask)).issubset(ids):
        raise ValueError("Unknown model output class")
    denominator = int(valid.sum())
    counts = {name: int(((mask == key) & valid).sum()) for key, name in ids.items()}
    return {
        "total_pixels": mask.size,
        "real_pixels": denominator,
        "padding_pixels": int((~valid).sum()),
        "class_counts": counts,
        "class_fractions": {
            k: v / denominator if denominator else None for k, v in counts.items()
        },
        "fractions_of_full_square": {k: v / mask.size for k, v in counts.items()},
    }


def field_padding_fraction(row: dict, box: tuple[float, ...]) -> float:
    """Exact geometric white-padding fraction of an unrounded contextual field."""
    x0, y0, x1, y1 = box
    area = (x1 - x0) * (y1 - y0)
    width = max(0, min(x1, int(row["wsi_width_l0"])) - max(0, x0))
    height = max(0, min(y1, int(row["wsi_height_l0"])) - max(0, y0))
    return 1 - width * height / area
