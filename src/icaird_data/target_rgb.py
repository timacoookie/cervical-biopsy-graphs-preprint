"""Bounded Stage1 target-field RGB reader for frozen image encoders."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from .isyntax_geometry import ISyntaxGeometryReader
from .qc import validate_geometry
from .qc_geometry import field_padding_fraction, read_field, target_box


@dataclass(frozen=True)
class RGBBatch:
    patch_ids: tuple[str, ...]
    images: tuple[np.ndarray, ...]
    diagnostics: dict[str, Any]


class TargetReadError(OSError):
    """Exhausted target read with tile identity for later error/report joins."""

    def __init__(self, message: str, diagnostics: dict):
        super().__init__(message)
        self.diagnostics = diagnostics


def validate_rgb(images: Sequence[np.ndarray]) -> None:
    if not len(images):
        raise ValueError("An encoder RGB batch cannot be empty")
    for rgb in images:
        if not isinstance(rgb, np.ndarray) or rgb.shape != (224, 224, 3) or rgb.dtype != np.uint8:
            raise ValueError("Encoder input must be RGB uint8 HWC[224,224,3]")


class TargetRGBReader:
    """One native handle per WSI; at most two physical attempts per target."""

    def __init__(
        self, wsi_path: str | Path, *, cache_size: int = 64,
        reader_factory: Callable = ISyntaxGeometryReader,
    ) -> None:
        if type(cache_size) is not int or cache_size <= 0:
            raise ValueError("reader cache_size must be a positive integer")
        self.path = Path(wsi_path)
        self.cache_size = cache_size
        self.reader_factory = reader_factory
        self.reader = None
        self.last_diagnostics: dict[str, Any] = {}

    def __enter__(self) -> TargetRGBReader:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def close(self) -> None:
        if self.reader is not None:
            reader, self.reader = self.reader, None
            reader.close()

    def read(self, row: dict) -> np.ndarray:
        validate_geometry(row)
        if "wsi_path" in row and Path(row["wsi_path"]) != self.path:
            raise ValueError("Target row belongs to a different WSI path")
        box = target_box(row)
        clipped = [box[0], box[1], min(box[2], row["wsi_width_l0"]),
                   min(box[3], row["wsi_height_l0"])]
        for field, expected in (("nominal_box_l0", list(box)), ("clipped_box_l0", clipped)):
            if field in row and not np.allclose(row[field], expected, rtol=1e-10, atol=1e-8):
                raise ValueError(f"Saved Stage1 {field} disagrees with target coordinates")
        started = perf_counter()
        for attempt in (1, 2):
            try:
                if self.reader is None:
                    self.reader = self.reader_factory(self.path, cache_size=self.cache_size)
                if tuple(self.reader.slide.level_dimensions[0]) != (
                    row["wsi_width_l0"], row["wsi_height_l0"]
                ):
                    raise ValueError("Reader dimensions changed since Stage1 selection")
                rgb = read_field(self.reader, row, box, 224)
                validate_rgb([rgb])
                self.last_diagnostics = {
                    "patch_id": row["patch_id"], "target_box_l0": list(box),
                    "clipped_box_l0": clipped, "attempts": attempt,
                    "rgb_read_seconds": perf_counter() - started,
                    "padding_fraction": field_padding_fraction(row, box),
                    "reader_contract": "raw-opaque-RGB/white-bilinear-extent-v1",
                    "target_side_px": 224, "target_field_um": 112.0,
                }
                return rgb
            except (OSError, RuntimeError) as error:
                self.close()
                if attempt == 2:
                    self.last_diagnostics = {
                        "patch_id": row["patch_id"], "target_box_l0": list(box),
                        "clipped_box_l0": clipped, "attempts": attempt,
                        "rgb_read_seconds": perf_counter() - started,
                        "status": "ERROR", "failure": str(error),
                        "reader_contract": "raw-opaque-RGB/white-bilinear-extent-v1",
                    }
                    raise TargetReadError(
                        f"Target {row['patch_id']} failed after two reads: {error}",
                        dict(self.last_diagnostics),
                    ) from error
        raise AssertionError("Unreachable bounded read retry")

    def read_batch(self, rows: Sequence[dict]) -> RGBBatch:
        ids = tuple(row["patch_id"] for row in rows)
        if not ids or len(set(ids)) != len(ids) or any(not isinstance(x, str) or not x for x in ids):
            raise ValueError("RGB portion requires nonempty unique patch IDs")
        images, diagnostics = [], []
        for row in rows:
            images.append(self.read(row))
            diagnostics.append(dict(self.last_diagnostics))
        return RGBBatch(ids, tuple(images), {
            "rows": diagnostics,
            "rgb_read_seconds": sum(item["rgb_read_seconds"] for item in diagnostics),
        })


RGBReader = TargetRGBReader
