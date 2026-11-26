"""Explicit pyisyntax geometry and bounded XML evidence, without import-time IO.

This adapter preserves decoded samples. It does not establish HALO/ROI alignment,
infer HALO coverage, apply an ICC transform, or replace unknown physical scale.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any, BinaryIO
from xml.parsers import expat

SUPPORTED_READER_VERSION = "0.1.7"


@dataclass(frozen=True)
class Region:
    """Half-open pixel rectangle; every coordinate belongs to ``level``."""

    x: int
    y: int
    width: int
    height: int
    level: int = 0

    def __post_init__(self) -> None:
        values = (self.x, self.y, self.width, self.height, self.level)
        if any(type(value) is not int for value in values):
            raise TypeError("Region coordinates, sizes and level must be integers")
        if self.x < 0 or self.y < 0 or self.level < 0:
            raise ValueError("Negative pixel coordinates or pyramid level")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Region dimensions must be positive")

    def validate_bounds(self, dimensions: tuple[int, int]) -> None:
        if self.x + self.width > dimensions[0] or self.y + self.height > dimensions[1]:
            raise ValueError(f"Region {self} exceeds level dimensions {dimensions}")

    def as_level0(self, downsample: int) -> Region:
        if type(downsample) is not int or downsample <= 0:
            raise ValueError("Downsample must be a positive integer")
        return Region(
            self.x * downsample,
            self.y * downsample,
            self.width * downsample,
            self.height * downsample,
        )


def enclosing_region(
    bbox_level0: tuple[float, float, float, float], *, level: int, downsample: int
) -> Region:
    """Enclose (xmin,ymin,xmax,ymax) without silently clipping or rounding inward."""
    if type(downsample) is not int or downsample <= 0:
        raise ValueError("Downsample must be a positive integer")
    if not all(math.isfinite(value) for value in bbox_level0):
        raise ValueError("Nonfinite bounding box")
    xmin, ymin, xmax, ymax = bbox_level0
    if xmin >= xmax or ymin >= ymax:
        raise ValueError("Bounding box must have positive width and height")
    left, top = math.floor(xmin / downsample), math.floor(ymin / downsample)
    right, bottom = math.ceil(xmax / downsample), math.ceil(ymax / downsample)
    return Region(left, top, right - left, bottom - top, level)


@dataclass(frozen=True)
class FrameTransform:
    """An explicit scale/translation hypothesis, never an implicit fitted shift."""

    source_frame: str
    target_frame: str
    scale_x: float
    scale_y: float
    translate_x: float
    translate_y: float
    status: str
    evidence: str

    def __post_init__(self) -> None:
        if self.status not in {"hypothesis", "confirmed", "unresolved"}:
            raise ValueError("Transform status must be hypothesis/confirmed/unresolved")
        if not self.source_frame or not self.target_frame or not self.evidence:
            raise ValueError("Transforms require named frames and evidence")
        values = (self.scale_x, self.scale_y, self.translate_x, self.translate_y)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Transform values must be finite")
        if self.scale_x <= 0 or self.scale_y <= 0:
            raise ValueError(
                "Rotation/reflection is outside this scale/translation API"
            )

    def point(self, x: float, y: float) -> tuple[float, float]:
        if self.status == "unresolved":
            raise ValueError("Cannot apply an unresolved transform")
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("Nonfinite point")
        return self.scale_x * x + self.translate_x, self.scale_y * y + self.translate_y


_XML_FIELDS = {
    "PIM_DP_IMAGE_TYPE",
    "UFS_IMAGE_DIMENSION_NAME",
    "UFS_IMAGE_DIMENSION_UNIT",
    "UFS_IMAGE_DIMENSION_SCALE_FACTOR",
    "UFS_IMAGE_DIMENSION_RANGE",
    "DICOM_DERIVATION_DESCRIPTION",
    "DICOM_SAMPLES_PER_PIXEL",
    "DICOM_BITS_ALLOCATED",
    "DICOM_BITS_STORED",
    "DICOM_LOSSY_IMAGE_COMPRESSION",
    "DICOM_LOSSY_IMAGE_COMPRESSION_METHOD",
}


class _HeaderComplete(Exception):
    pass


# These bound parser state, not the length of a valid XML header. Embedded image
# text may span any number of read blocks. The token limit retains the former
# total-header allowance for one unfinished lexical token (tag/comment/entity).
_XML_BLOCK_BYTES = 65536
_XML_PENDING_BYTES = 64 << 20
_XML_MAX_DEPTH = 4096
_XML_MAX_NAMES = 4096
_XML_METADATA_CHARS = 4096


def inspect_xml_header(
    stream: BinaryIO, *, max_bytes: int | None = None
) -> dict[str, Any]:
    """Stream XML metadata; never retain embedded JPEG or block tables.

    The stream starts at byte zero. Hash describes the inspected XML prefix
    through the closing root element, not the complete WSI file. Parsing stops
    immediately at that element, before the EOT marker and binary codeblocks.
    ``max_bytes`` is an optional explicit caller budget; production metadata has
    no total-header ceiling. Fixed reads, bounded unfinished tokens, nesting and
    the existing selected-field limits constrain pending parser/geometry buffers.
    """
    if max_bytes is not None and (type(max_bytes) is not int or max_bytes <= 0):
        raise ValueError("max_bytes must be a positive integer or None")
    parser = expat.ParserCreate()
    depth = 0
    object_counter = 0
    objects: list[tuple[int, str]] = []
    attributes: list[dict[str, Any]] = []
    active: dict[str, Any] | None = None
    active_depth = -1
    digest = hashlib.sha256()
    bytes_read = 0
    xml_bytes = 0
    hashed_bytes = 0
    pending = bytearray()
    vocabulary: set[str] = set()

    def bounded_name(value: str) -> None:
        if len(value) > _XML_METADATA_CHARS:
            raise ValueError("Unexpected oversized XML metadata name")
        vocabulary.add(value)
        if len(vocabulary) > _XML_MAX_NAMES:
            raise ValueError("Unexpected XML metadata vocabulary size")

    def bounded_field(value: str | None) -> str | None:
        if value is not None and len(value) > _XML_METADATA_CHARS:
            raise ValueError("Unexpected oversized XML metadata attribute")
        return value

    def hash_through(offset: int) -> None:
        nonlocal hashed_bytes
        count = offset - hashed_bytes
        if count < 0 or count > len(pending):
            raise ValueError("Invalid XML parser byte accounting")
        digest.update(pending[:count])
        del pending[:count]
        hashed_bytes = offset

    def start(name: str, attrs: dict[str, str]) -> None:
        nonlocal depth, object_counter, active, active_depth
        depth += 1
        if depth > _XML_MAX_DEPTH:
            raise ValueError("Unexpected XML metadata nesting depth")
        bounded_name(name)
        for key in attrs:
            bounded_name(key)
        if name == "DataObject":
            object_counter += 1
            kind = attrs.get("ObjectType", "")
            bounded_field(kind)
            objects.append((object_counter, kind))
        if name == "Attribute" and attrs.get("Name") in _XML_FIELDS:
            if active is not None:
                raise ValueError("Nested selected XML attribute")
            active = {
                "name": attrs["Name"],
                "group": bounded_field(attrs.get("Group")),
                "element": bounded_field(attrs.get("Element")),
                "objects": [list(item) for item in objects],
                "value": "",
            }
            active_depth = depth

    def content(value: str) -> None:
        if active is not None:
            active["value"] += value
            if len(active["value"]) > 4096:
                raise ValueError("Unexpected oversized XML geometry field")

    def end(name: str) -> None:
        nonlocal depth, active, xml_bytes
        if name == "Attribute" and depth == active_depth and active is not None:
            if len(attributes) >= 4096:
                raise ValueError("Unexpected number of XML geometry attributes")
            attributes.append(active)
            active = None
        if name == "DataObject":
            objects.pop()
        depth -= 1
        if depth == 0:
            # A normal end callback points at '</'; an empty-element callback
            # points after '/>'. Include actual end-tag whitespace and encoded
            # bytes instead of inferring the length from the decoded name.
            context = parser.GetInputContext() or b""
            xml_bytes = parser.CurrentByteIndex
            for prefix, marker in (
                (b"</", b">"),
                (b"<\x00/\x00", b">\x00"),
                (b"\x00<\x00/", b"\x00>"),
            ):
                if context.startswith(prefix):
                    offset = context.find(marker, len(prefix))
                    if offset < 0:
                        raise ValueError("XML root closing token is unavailable")
                    xml_bytes += offset + len(marker)
                    break
            else:
                if attributes:
                    raise ValueError("XML root closing token is unavailable")
            raise _HeaderComplete

    def reject_doctype(*_args: Any) -> None:
        raise ValueError("DTD/entity declarations are not accepted in WSI metadata")

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.CharacterDataHandler = content
    parser.StartDoctypeDeclHandler = reject_doctype
    parser.EntityDeclHandler = reject_doctype
    parser.ExternalEntityRefHandler = reject_doctype
    parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    while True:
        if max_bytes is not None and bytes_read >= max_bytes:
            raise ValueError(f"XML header exceeded configured {max_bytes} byte limit")
        read_size = _XML_BLOCK_BYTES
        if max_bytes is not None:
            read_size = min(read_size, max_bytes - bytes_read)
        block = stream.read(read_size)
        if not block:
            # Finalization also forces any Expat-deferred token to be parsed.
            # Incomplete tags/CDATA/roots must never become successful metadata.
            try:
                parser.Parse(b"", True)
            except _HeaderComplete:
                hash_through(xml_bytes)
                break
            except expat.ExpatError as error:
                raise ValueError(
                    "XML header ended before a complete root element"
                ) from error
            raise ValueError("XML header ended before a complete root element")
        bytes_read += len(block)
        pending.extend(block)
        try:
            parser.Parse(block, False)
        except _HeaderComplete:
            hash_through(xml_bytes)
            break
        except expat.ExpatError as error:
            raise ValueError(f"Malformed XML header: {error}") from error
        # Expat may retain an unfinished token between Parse calls. Hash only
        # the consumed prefix, keeping the tail until it is proven XML rather
        # than a binary trailer. Normal image text is consumed incrementally.
        # The position may be unavailable (-1) while Expat defers a token after
        # growing its input buffer. Keep that prefix until a position is known.
        position = parser.CurrentByteIndex
        if position >= 0:
            hash_through(position)
        if len(pending) > _XML_PENDING_BYTES:
            raise ValueError("XML metadata token exceeds bounded parser buffer")
    image_types = {
        item["objects"][-1][0]: item["value"].strip()
        for item in attributes
        if item["name"] == "PIM_DP_IMAGE_TYPE" and item["objects"]
    }
    wsi_attributes = [
        item
        for item in attributes
        if any(image_types.get(number) == "WSI" for number, _kind in item["objects"])
    ]
    if sum(value == "WSI" for value in image_types.values()) != 1:
        raise ValueError("Expected exactly one WSI image in XML metadata")
    return {
        "xml_prefix_bytes": xml_bytes,
        "bytes_read": bytes_read,
        "xml_prefix_sha256": digest.hexdigest(),
        "wsi_attributes": wsi_attributes,
    }


def verify_mpp(xml: dict[str, Any], api_x: float, api_y: float) -> dict[str, Any]:
    """Confirm both named axes, explicit micrometre units and reader agreement."""
    dimensions: dict[int, dict[str, str]] = {}
    for attr in xml["wsi_attributes"]:
        if attr["objects"] and attr["objects"][-1][1] == "UFSImageDimension":
            number = attr["objects"][-1][0]
            dimensions.setdefault(number, {})[attr["name"]] = attr["value"].strip()
    axes: dict[str, set[tuple[str, str]]] = {"x": set(), "y": set()}
    for fields in dimensions.values():
        axis = fields.get("UFS_IMAGE_DIMENSION_NAME", "").lower()
        if axis in axes:
            axes[axis].add(
                (
                    fields.get("UFS_IMAGE_DIMENSION_UNIT", ""),
                    fields.get("UFS_IMAGE_DIMENSION_SCALE_FACTOR", ""),
                )
            )
    result: dict[str, Any] = {
        "status": "unresolved",
        "mpp_x": None,
        "mpp_y": None,
        "api_mpp_x": api_x,
        "api_mpp_y": api_y,
        "xml_axis_values": {axis: sorted(values) for axis, values in axes.items()},
        "source": "WSI/UFSImageDimension/UFS_IMAGE_DIMENSION_SCALE_FACTOR",
    }
    values: dict[str, float] = {}
    for axis, api in (("x", api_x), ("y", api_y)):
        if len(axes[axis]) != 1:
            result["issue"] = f"missing_or_conflicting_{axis}_dimension"
            return result
        unit, raw = next(iter(axes[axis]))
        if unit not in {"um", "µm", "μm", "micrometer", "micrometre", "MicroMeter"}:
            result["issue"] = f"unverified_{axis}_unit:{unit}"
            return result
        try:
            value = float(raw)
        except ValueError:
            result["issue"] = f"invalid_{axis}_scale:{raw}"
            return result
        if not math.isfinite(value) or value <= 0 or not math.isfinite(api):
            result["issue"] = f"nonpositive_or_nonfinite_{axis}_scale"
            return result
        # API stores float32; tolerance concerns representation, not calibration.
        if not math.isclose(value, api, rel_tol=1e-6, abs_tol=0):
            result["issue"] = f"reader_xml_{axis}_scale_mismatch"
            return result
        values[axis] = value
    result.update(status="confirmed_from_file", mpp_x=values["x"], mpp_y=values["y"])
    return result


def verify_dimensions(
    xml: dict[str, Any],
    level_dimensions: list[tuple[int, int]],
    offset_xy: tuple[int, int],
) -> dict[str, Any]:
    """Crosscheck the version-pinned decoder padding formula against file ranges.

    Internal decoder padding is recorded, not reapplied to requested coordinates.
    Agreement establishes reader/file bookkeeping, not an external export frame.
    """
    general: dict[int, list[dict[str, Any]]] = {}
    for attr in xml["wsi_attributes"]:
        for number, kind in attr["objects"]:
            if kind == "UFSImageGeneralHeader":
                general.setdefault(number, []).append(attr)
    result: dict[str, Any] = {"status": "unresolved"}
    if len(general) != 1:
        return result | {"issue": "missing_or_multiple_general_headers"}
    attrs = next(iter(general.values()))
    axis_order = [
        item["value"].strip()
        for item in attrs
        if item["name"] == "UFS_IMAGE_DIMENSION_NAME"
    ]
    ranges = [
        item["value"] for item in attrs if item["name"] == "UFS_IMAGE_DIMENSION_RANGE"
    ]
    result.update(axis_order=axis_order, raw_ranges=ranges)
    if (
        axis_order != ["x", "y", "component", "scale", "waveletcoef"]
        or len(ranges) != 5
    ):
        return result | {"issue": "unsupported_dimension_order_or_ranges"}
    try:
        parsed = [tuple(map(int, value.split())) for value in ranges]
    except ValueError:
        return result | {"issue": "noninteger_general_header_range"}
    if any(len(value) != 3 for value in parsed):
        return result | {"issue": "invalid_range_arity"}
    if any(step != 1 or end < start for start, step, end in parsed):
        return result | {"issue": "unsupported_range_step_or_order"}
    level_count = parsed[3][2] - parsed[3][0] + 1
    if parsed[3][0] != 0 or not 1 <= level_count <= 20:
        return result | {"issue": "unsupported_scale_range"}
    padding = (3 << level_count) - 3
    padded = [parsed[axis][2] - parsed[axis][0] + 1 for axis in (0, 1)]
    dimensions = [value - 2 * padding for value in padded]
    expected = [
        (dimensions[0] >> level, dimensions[1] >> level) for level in range(level_count)
    ]
    expected_offset = (parsed[0][0], parsed[1][0])
    result.update(
        level_count=level_count,
        padded_dimensions=padded,
        level0_padding_per_side_px=padding,
        decoder_read_region_added_offset_px=[
            padding >> level for level in range(level_count)
        ],
        xml_offset_xy=list(expected_offset),
        xml_expected_level_dimensions=[list(item) for item in expected],
        source="pyisyntax 0.1.7 sdist libisyntax.c + isyntax/isyntax.c",
    )
    if expected != level_dimensions or expected_offset != offset_xy:
        return result | {"issue": "reader_xml_dimension_or_offset_mismatch"}
    return result | {"status": "confirmed_reader_xml_bookkeeping"}


class ISyntaxGeometryReader:
    """Pinned direct reader with checked bounds and explicit cache target.

    ``cache_size`` is a libisyntax tile-cache target, not a hard RAM limit.
    Native decoder metadata and allocations can exceed that target.
    """

    def __init__(self, path: Path, *, cache_size: int = 128) -> None:
        if version("pyisyntax") != SUPPORTED_READER_VERSION:
            raise RuntimeError(
                f"Reader contract requires pyisyntax {SUPPORTED_READER_VERSION}"
            )
        if type(cache_size) is not int or cache_size <= 0:
            raise ValueError("cache_size must be a positive integer")
        from isyntax import ISyntax

        self.path = Path(path)
        self.cache_size = cache_size
        self.slide = ISyntax.open(self.path, cache_size=cache_size)

    def metadata(self) -> dict[str, Any]:
        with self.path.open("rb") as stream:
            xml = inspect_xml_header(stream)
        icc = self.slide.read_icc_profile()
        dimensions = self.slide.level_dimensions
        return {
            "path": str(self.path),
            "reader_distribution": "pyisyntax",
            "reader_version": SUPPORTED_READER_VERSION,
            "cache_size_target_tiles": self.cache_size,
            "dimensions": list(self.slide.dimensions),
            "level_dimensions": [list(item) for item in dimensions],
            "level_downsamples": self.slide.level_downsamples,
            "offset_x_from_macro_api": self.slide.offset_x,
            "offset_y_from_macro_api": self.slide.offset_y,
            "mpp": verify_mpp(xml, self.slide.mpp_x, self.slide.mpp_y),
            "geometry_crosscheck": verify_dimensions(
                xml, dimensions, (self.slide.offset_x, self.slide.offset_y)
            ),
            "xml": xml,
            "icc_bytes": len(icc) if icc is not None else 0,
            "icc_sha256": hashlib.sha256(icc).hexdigest() if icc is not None else None,
            "icc_applied": False,
            "color_policy": "raw decoded RGBA; alpha checked before RGB extraction",
            "halo_to_wsi": "unresolved; must be validated separately",
            "annotation_to_wsi": "unresolved; must be validated separately",
        }

    def read(self, region: Region) -> Any:
        """Return unmodified RGBA; reject invalid requests before native decoding."""
        import numpy as np

        dimensions = self.slide.level_dimensions
        if region.level >= len(dimensions):
            raise ValueError(f"Unavailable pyramid level {region.level}")
        region.validate_bounds(dimensions[region.level])
        image = self.slide.read_region(**asdict(region))
        if image.shape != (region.height, region.width, 4) or image.dtype != np.uint8:
            raise RuntimeError(
                f"Unexpected RGBA data: shape={image.shape}, dtype={image.dtype}"
            )
        return image

    def close(self) -> None:
        self.slide.close()

    def __enter__(self) -> ISyntaxGeometryReader:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def opaque_rgb(rgba: Any) -> Any:
    """Remove an all-opaque alpha channel without normalization or compositing."""
    import numpy as np

    if rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
        raise ValueError("Expected uint8 RGBA pixels")
    if not np.all(rgba[..., 3] == 255):
        raise ValueError("Nonopaque pixels require an explicit transparency policy")
    return np.ascontiguousarray(rgba[..., :3])
