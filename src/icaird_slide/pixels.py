"""Label-blind TEST masks and the global 112 µm grid."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .io import sha256_file

GRID_VERSION = "L0-origin-0-physical112um-halfopen-v1"
TISSUE_PARAMETERS = {"model":"grandqc","mpp":8.0,"threshold":0.5,"bbox_ratio":0.05,"min_area":0.001,"min_hole_area":0.00001,"detect_holes":True,"amp":False}


@dataclass(frozen=True)
class SlideGeometry:
    width: int
    height: int
    mpp_x: float
    mpp_y: float
    level_dimensions: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        if (type(self.width) is not int or type(self.height) is not int
                or min(self.width, self.height) <= 0
                or not all(math.isfinite(x) and x > 0 for x in (self.mpp_x, self.mpp_y))
                or not self.level_dimensions or self.level_dimensions[0] != (self.width, self.height)):
            raise ValueError("Invalid neutral WSI geometry")

    def as_dict(self) -> dict:
        return {"width": self.width, "height": self.height, "mpp_x": self.mpp_x,
                "mpp_y": self.mpp_y, "level_dimensions": [list(x) for x in self.level_dimensions]}


def _geometry(geojson: dict):
    from .mask_geometry import tissue_geometry

    return tissue_geometry(geojson)[0]


def full_grid(wsi_id: str, geometry: SlideGeometry, tissue) -> list[dict]:
    """All unique global-grid rectangles with strictly positive tissue overlap."""
    import shapely

    if not isinstance(wsi_id, str) or not wsi_id or any(x in wsi_id for x in ("/", "\\", "\n")):
        raise ValueError("An opaque filename-safe WSI ID is required")
    if tissue.is_empty:
        return []
    width, height, mx, my = geometry.width, geometry.height, geometry.mpp_x, geometry.mpp_y
    cols, rows = math.ceil(width * mx / 112), math.ceil(height * my / 112)
    xmin, ymin, xmax, ymax = tissue.bounds
    first_col, last_col = max(0, math.floor(xmin * mx / 112)), min(cols, math.ceil(xmax * mx / 112))
    first_row, last_row = max(0, math.floor(ymin * my / 112)), min(rows, math.ceil(ymax * my / 112))
    output = []
    # Per-grid-row vectorization is bounded by WSI width and preserves y/x order.
    for r in range(first_row, last_row):
        indices = np.arange(first_col, last_col, dtype=np.int64)
        boxes = shapely.box(indices * 112 / mx, r * 112 / my,
                            np.minimum((indices + 1) * 112 / mx, width), min((r + 1) * 112 / my, height))
        intersects = shapely.intersects(boxes, tissue)
        retained = indices[intersects][shapely.area(shapely.intersection(boxes[intersects], tissue)) > 0]
        for c in retained.tolist():
            output.append({
                "patch_id": f"{wsi_id}__n19_r{r:06d}_c{c:06d}", "wsi_id": wsi_id,
                "grid_version": GRID_VERSION, "grid_row": r, "grid_col": c,
                "x0_l0": c * 112 / mx, "y0_l0": r * 112 / my,
                "x1_l0": (c + 1) * 112 / mx, "y1_l0": (r + 1) * 112 / my,
                "mpp_x": mx, "mpp_y": my, "wsi_width_l0": width, "wsi_height_l0": height,
                "target_side_px": 224, "target_field_um": 112.0, "target_mpp": 0.5,
            })
    return output


def _load_tissue_detector(config):
    import hashlib
    import io
    import torch

    raw = Path(config["tissue_weights"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != config["tissue_weights_sha256"]:
        raise ValueError("GrandQC tissue-only checkpoint SHA mismatch")
    return torch.jit.load(io.BytesIO(raw), map_location="cpu").eval()


def build_mask(slide, config, tissue_model=None):
    import warnings

    import lazyslide as zs
    import torch
    from lazyslide.models import segmentation
    from wsidata import open_wsi

    if tissue_model is None:
        tissue_model = _load_tissue_detector(config)
    original = segmentation.GrandQCTissue

    class PinnedGrandQCTissue(original):
        def __init__(self):
            self.model = tissue_model

    # Limit the override to the duration of this tissue call.
    segmentation.GrandQCTissue = PinnedGrandQCTissue
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    wsi = None
    try:
        # The tissue detector reads its own mpp8 field directly from the H&E image.
        wsi = open_wsi(slide["path"], reader="isyntax", store=None,
                       attach_images=False, save_images=False, attach_thumbnail=False,
                       save_thumbnail=False)
        key = "n19_image_only_tissue"
        with warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter("always")
            zs.seg.tissue(wsi, **TISSUE_PARAMETERS, device=config.get("device", "cuda"), key_added=key)
        layer = None
        # Actual supported WSIDATA stores shape layers; no annotation fallback.
        for container in (getattr(wsi, "shapes", None), getattr(getattr(wsi, "sdata", None), "shapes", None)):
            if container is not None and key in container:
                layer = container[key]
                break
        if layer is None:
            try:
                layer = wsi[key]
            except (KeyError, TypeError):
                pass
        if layer is None:
            if any("No tissues were found" in str(item.message) for item in notices):
                return {"type": "FeatureCollection", "features": []}
            raise RuntimeError("GrandQC returned no tissue layer without confirmed-empty evidence")
        if not hasattr(layer, "geometry"):
            raise TypeError("Unexpected tissue geometry layer")
        from shapely.geometry import mapping

        return {"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {}, "geometry": mapping(geom)}
            for geom in layer.geometry
        ]}
    finally:
        segmentation.GrandQCTissue = original
        close = getattr(wsi, "close", None)
        if close:
            close()


def _neutral_geometry(value):
    if not isinstance(value, dict):
        raise ValueError("Tissue geometry must contain only GeoJSON geometry")
    kind = value.get("type")
    if kind == "GeometryCollection":
        if set(value) != {"type", "geometries"} or not isinstance(value["geometries"], (list, tuple)):
            raise ValueError("Non-neutral tissue geometry collection")
        return {"type": kind, "geometries": [_neutral_geometry(item) for item in value["geometries"]]}
    if (kind not in {"Polygon", "MultiPolygon", "Point", "MultiPoint", "LineString", "MultiLineString"}
            or set(value) != {"type", "coordinates"} or not isinstance(value["coordinates"], (list, tuple))):
        raise ValueError("Non-neutral tissue geometry fields")

    def coordinates(item):
        # Shapely mapping emits tuples; JSON decoding emits lists. Normalize
        # both recursively to a JSON-compatible form.
        if isinstance(item, (list, tuple)):
            return [coordinates(child) for child in item]
        if type(item) not in {int, float} or not math.isfinite(item):
            raise ValueError("Tissue coordinates must be finite numbers")
        return item

    return {"type": kind, "coordinates": coordinates(value["coordinates"])}


def _neutral_geojson(value):
    if (not isinstance(value, dict) or set(value) != {"type", "features"}
            or value.get("type") != "FeatureCollection" or not isinstance(value.get("features"), list)):
        raise ValueError("Historical tissue must be a neutral FeatureCollection")
    features = []
    for feature in value["features"]:
        if (not isinstance(feature, dict) or set(feature) != {"type", "geometry", "properties"}
                or feature.get("type") != "Feature"):
            raise ValueError("Non-neutral tissue feature fields")
        properties = feature["properties"]
        if not isinstance(properties, dict) or set(properties) - {"tissue_id"}:
            raise ValueError("Tissue properties may contain only tissue_id; annotations are forbidden")
        if "tissue_id" in properties and (type(properties["tissue_id"]) is not int or properties["tissue_id"] < 0):
            raise ValueError("Tissue identifier must be a nonnegative integer")
        # tissue_id is an image-derived export index, never a model input.
        features.append({"type": "Feature", "properties": {},
                         "geometry": _neutral_geometry(feature["geometry"])})
    return {"type": "FeatureCollection", "features": features}


def _historical_areal_geojson(value):
    """Record zero-area remnants of the historical make_valid export only."""
    geojson = _neutral_geojson(value)
    collapsed = {}
    for feature in geojson["features"]:
        geometry = feature["geometry"]
        if geometry["type"] in {"Polygon", "MultiPolygon"}:
            continue
        if geometry["type"] != "GeometryCollection":
            raise ValueError("Historical tissue feature must be areal; direct nonareal geometry is forbidden")
        retained = []

        def collect(item):
            kind = item["type"]
            if kind == "GeometryCollection":
                for child in item["geometries"]:
                    collect(child)
            elif kind in {"Polygon", "MultiPolygon"}:
                if item["coordinates"]:
                    retained.append(item)
            else:
                collapsed[kind] = collapsed.get(kind, 0) + 1

        collect(geometry)
        if not retained:
            raise ValueError("Historical tissue collection has no areal component; it is not confirmed empty")
        feature["geometry"] = (retained[0] if len(retained) == 1 else
                               {"type": "GeometryCollection", "geometries": retained})
    return geojson, collapsed


def neutral_slides(path):
    from .io import read_rows
    from .bag_binding import checked_wsi

    rows = read_rows(path)
    fields = set(rows[0])
    if fields not in (
        {"wsi", "image", "mask", "mask_sha256"},
        {"wsi", "image", "mask", "mask_sha256", "image_sha256"},
        {"wsi", "image", "mask", "mask_sha256", "image_sha256", "mask_unit_sha256"},
    ):
        raise ValueError("Supply the neutral image and mask manifest")
    if len({checked_wsi(r["wsi"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate source WSI")
    return rows


def _open_geometry(image):
    from icaird_data.isyntax_geometry import ISyntaxGeometryReader

    reader = ISyntaxGeometryReader(image, cache_size=128)
    try:
        metadata = reader.metadata()
        if (
            metadata["mpp"]["status"] != "confirmed_from_file"
            or metadata["geometry_crosscheck"]["status"] != "confirmed_reader_xml_bookkeeping"
        ):
            raise ValueError(f"Unconfirmed geometry: {image.name}")
        levels = tuple(tuple(map(int, dims)) for dims in reader.slide.level_dimensions)
        return reader, SlideGeometry(
            *levels[0], metadata["mpp"]["mpp_x"], metadata["mpp"]["mpp_y"], levels
        )
    except BaseException:
        reader.close()
        raise


def mask_runtime(requested_device):
    from importlib.metadata import PackageNotFoundError, version
    import torch

    device = torch.device(requested_device)
    runtime = {"device": str(device), "dependencies": {}}
    if device.type == "cuda":
        index = torch.cuda.current_device() if device.index is None else device.index
        runtime.update(device=f"cuda:{index}", gpu=torch.cuda.get_device_name(index),
                       cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    for name in ("lazyslide", "wsidata", "torch", "torchvision", "shapely", "numpy", "pillow",
                 "pyisyntax", "isyntax", "opencv-python", "opencv-python-headless",
                 "opencv-contrib-python", "opencv-contrib-python-headless"):
        try:
            runtime["dependencies"][name] = version(name)
        except PackageNotFoundError:
            runtime["dependencies"][name] = None
    return runtime


def make_masks(args, settings):
    from .io import atomic_json, read_json, slide_job, slide_unit, publish_table
    from icaird_data.identity import file_stat, payload
    import os

    rows = neutral_slides(args.slides)
    job = {
        "roster": [r["wsi"] for r in rows],
        "detector": TISSUE_PARAMETERS,
        "tissue_weights": settings["pixels"]["tissue_weights_sha256"],
        "implementation": sha256_file(Path(__file__)),
        "runtime": mask_runtime(args.device),
    }
    records = []
    tissue_config = {**settings["pixels"], "device": job["runtime"]["device"],
                     "tissue_weights": args.weights}
    detector = None
    with slide_job(args.output, "masks", job) as out:
        for row in rows:
            wsi = row["wsi"]
            image = (args.slides.parent / row["image"]).resolve()
            stamp, image_proof = file_stat(image), payload(image)
            with slide_unit(out, wsi, {"wsi": wsi, "image": image_proof, "detector": job}) as dest:
                if dest is not None:
                    if detector is None:
                        detector = _load_tissue_detector(tissue_config)
                    mask = build_mask({"path": str(image)}, tissue_config, detector)
                    if stamp != file_stat(image):
                        raise ValueError("Image changed during mask generation")
                    atomic_json(dest / "tissue.geojson", mask)
                    atomic_json(dest / "mask.json", {"sha256": sha256_file(dest / "tissue.geojson")})
            mask_sha = read_json(out / wsi / "mask.json")["sha256"]
            if dest is None and sha256_file(out / wsi / "tissue.geojson") != mask_sha:
                raise ValueError("Previously generated tissue mask changed")
            records.append(
                {
                    "wsi": wsi,
                    "image": os.path.relpath(image, out.resolve()),
                    "image_sha256": image_proof["sha256"],
                    "mask": f"{wsi}/tissue.geojson",
                    "mask_sha256": mask_sha,
                    "mask_unit_sha256": sha256_file(out / wsi / "unit.json"),
                }
            )
        publish_table(out / "slides.csv", records)


def accepted_windows(args, settings):
    import os
    from icaird_data import qc, qc_geometry, isyntax_geometry
    from icaird_data.identity import file_stat, payload
    from icaird_data.qc import GrandQCAdapter, prepare_context, map_output, qc_gate
    from . import bag_binding, mask_geometry
    from .bag_binding import historical_masks, historical_mask_binding, source_files, read_windows
    from .io import atomic_json, read_json, slide_job, slide_unit, publish_table
    from .statistics import canonical_sha

    batch_size = bag_binding.positive_batch_size(settings["runtime"]["qc_batch_size"], "qc_batch_size")
    rows = neutral_slides(args.slides)
    registry, mask_evidence = historical_masks(args.historical_mask_registry)
    job_path = args.slides.parent / "job.json"
    producer = read_json(job_path) if job_path.is_file() else {}
    mask_detector = producer["inputs"] if producer.get("stage") == "masks" else None
    if mask_detector is None and ("mask_unit_sha256" in rows[0] or
                                  "image_sha256" in rows[0] and not registry):
        raise ValueError("Generated mask manifests require the original masks job.json and WSI receipts. "
                         "Use wsi,image,mask,mask_sha256 for independently supplied contours.")
    job = {
        "roster": [r["wsi"] for r in rows],
        "grid": GRID_VERSION,
        "qc_weights": settings["pixels"]["weights_sha256"],
        "registry_sha256": bag_binding.study_bindings()["mask_registry_sha256"] if registry else None,
        "batch_size": batch_size,
        "device": args.device,
        "code": source_files(
            *(
                Path(m.__file__)
                for m in (qc, qc_geometry, isyntax_geometry, bag_binding, mask_geometry)
            ),
            Path(__file__),
        ),
    }
    model = None
    index = []
    with slide_job(args.output, "windows", job) as out:
        for row in rows:
            wsi = row["wsi"]
            image = (args.slides.parent / row["image"]).resolve()
            mask_path = args.slides.parent / row["mask"]
            stamp, image_proof = file_stat(image), payload(image)
            if row.get("image_sha256") and image_proof["sha256"] != row["image_sha256"]:
                raise ValueError("Image differs from the source of its tissue mask")
            generated = (bag_binding.generated_mask_binding(args.slides.parent, row, image_proof, mask_detector)
                         if mask_detector is not None else None)
            mask, _ = _historical_areal_geojson(
                read_json(mask_path, expected_sha256=row["mask_sha256"])
            )
            tissue = _geometry(mask)
            inputs = {
                "wsi": wsi,
                "image": image_proof,
                "mask_sha256": row["mask_sha256"],
                "generated_mask": generated,
                "job": canonical_sha(job),
                "image_name": image.name,
            }
            with slide_unit(out, wsi, inputs) as dest:
                if dest is not None:
                    reader, geometry = _open_geometry(image)
                    accepted, quality = [], []
                    try:
                        historic = historical_mask_binding(
                            wsi,
                            registry,
                            mask_evidence,
                            image,
                            image_proof,
                            row["mask_sha256"],
                            geometry.as_dict(),
                            tissue.is_empty,
                        )
                        candidates = full_grid(wsi, geometry, tissue)
                        if candidates and model is None:
                            model = GrandQCAdapter(
                                {
                                    "weights": args.weights,
                                    "weights_sha256": job["qc_weights"],
                                    "device": args.device,
                                    "precision": "float32",
                                }
                            )
                        for first in range(0, len(candidates), batch_size):
                            batch = candidates[first : first + batch_size]
                            maps = model.infer_batch(
                                [prepare_context(reader, entry)[0] for entry in batch]
                            )
                            for entry, classes in zip(batch, maps, strict=True):
                                _, _, info = map_output(classes, entry)
                                if qc_gate(info["counts"])["qc_pass"]:
                                    accepted.append(entry)
                                    counts = info["counts"]
                                    quality.append(
                                        {
                                            "patch_id": entry["patch_id"],
                                            **{k: counts[k] for k in ("T", "N", "A")},
                                            "tissue_fraction": counts["T"] / counts["N"],
                                        }
                                    )
                    finally:
                        reader.close()
                    if file_stat(image) != stamp:
                        raise ValueError("Image changed during QC")
                    atomic_json(dest / "windows.json", accepted)
                    atomic_json(dest / "qc.json", quality)
                    binding = {
                        **inputs,
                        "geometry": geometry.as_dict(),
                        "historical_mask": historic,
                        "status": "COMPLETE"
                        if accepted
                        else ("NO_TISSUE" if tissue.is_empty else "NO_ACCEPTED_WINDOWS"),
                        "n_windows": len(accepted),
                        "S_sha256": canonical_sha(accepted),
                        "qc_sha256": sha256_file(dest / "qc.json"),
                        "windows_sha256": sha256_file(dest / "windows.json"),
                    }
                    atomic_json(dest / "window_binding.json", binding)
            directory = out / wsi
            if dest is None:
                binding = read_json(directory / "window_binding.json")
                read_windows(directory, binding)
            index.append(
                {
                    "wsi": wsi,
                    "image": os.path.relpath(image, out.resolve()),
                    "windows": f"{wsi}/windows.json",
                    **{k: binding[k] for k in ("status", "n_windows", "S_sha256")},
                    "binding_sha256": sha256_file(directory / "window_binding.json"),
                }
            )
        publish_table(out / "windows.csv", index)


def encoder_profile(session):
    from icaird_data.encoder_environment import PHIKON_PROCESSOR, UNI_TRANSFORM

    data = session.metadata
    profile = {k: data["identity"][k] for k in ("name", "repo", "revision", "sha256", "config_sha256")}
    profile["preprocessing"] = PHIKON_PROCESSOR if profile["name"] == "phikon" else UNI_TRANSFORM
    for k in (
        "numerical_profile",
        "precision",
        "model_parameter_dtypes_observed",
        "autocast_enabled",
        "input_tensor_dtype",
        "stored_feature_dtype",
        "attention_implementation",
    ):
        profile[k] = data[k]
    return profile


def _encode_pixels(directory, accepted, reader, sessions, sizes):
    from icaird_data.qc_geometry import read_field, target_box

    outputs = {
        e: np.lib.format.open_memmap(
            directory / (e + ".npy"), mode="w+", dtype=np.float32, shape=(len(accepted), 1024)
        )
        for e in sessions
    }
    pending = {e: [] for e in sessions}
    offsets = {e: 0 for e in sessions}
    for i, item in enumerate(accepted):
        rgb = read_field(reader, item, target_box(item), 224)
        for e, session in sessions.items():
            pending[e].append(rgb)
            if len(pending[e]) == sizes[e] or i + 1 == len(accepted):
                batch = pending[e]
                values = session.infer_batch(batch)
                if (
                    values.shape != (len(batch), 1024)
                    or values.dtype != np.float32
                    or not np.isfinite(values).all()
                ):
                    raise ValueError(f"Invalid {e} feature batch")
                start = offsets[e]
                outputs[e][start : start + len(batch)] = values
                offsets[e] += len(batch)
                pending[e] = []
    for array in outputs.values():
        array.flush()


def encode_windows(args, settings):
    from icaird_data import encoders, qc_geometry, target_rgb, encoder_environment, isyntax_geometry
    from icaird_data.encoders import load_encoder
    from icaird_data.identity import file_stat, payload
    from . import bag_binding
    from .bag_binding import (
        checked_wsi,
        check_image_bytes,
        source_files,
        read_windows,
        load_verified_bag,
    )
    from .io import atomic_json, read_json, read_rows, slide_job, slide_unit, publish_table
    from .statistics import canonical_sha

    rows = read_rows(args.windows)
    if len({checked_wsi(r["wsi"]) for r in rows}) != len(rows) or any(
        "binding_sha256" not in r for r in rows
    ):
        raise ValueError("Window manifest needs unique WSI and source/QC bindings; regenerate windows")
    sizes = settings["runtime"]["encoder_batch_sizes"]
    if any(type(sizes.get(e)) is not int or sizes[e] < 1 for e in ("phikon", "uni")):
        raise ValueError("Each encoder requires a positive batch size")
    sessions = {}
    try:
        for name in ("phikon", "uni"):
            sessions[name] = load_encoder(name, getattr(args, name), device=args.device)
        profiles = {e: encoder_profile(s) for e, s in sessions.items()}
        job = {
            "windows_csv": sha256_file(args.windows),
            "profiles": profiles,
            "sizes": sizes,
            "device": args.device,
            "code": source_files(
                *(
                    Path(m.__file__)
                    for m in (
                        encoders,
                        qc_geometry,
                        target_rgb,
                        encoder_environment,
                        isyntax_geometry,
                        bag_binding,
                    )
                ),
                Path(__file__),
            ),
        }
        index = []
        with slide_job(args.output, "encode", job) as out:
            for row in rows:
                wsi = row["wsi"]
                src = args.windows.parent / wsi
                if row["windows"] != f"{wsi}/windows.json":
                    raise ValueError("Window path differs from its WSI")
                binding = read_json(src / "window_binding.json", expected_sha256=row["binding_sha256"])
                if binding["wsi"] != wsi or (row["S_sha256"], int(row["n_windows"]), row["status"]) != (
                    binding["S_sha256"],
                    binding["n_windows"],
                    binding["status"],
                ):
                    raise ValueError("Window scientific inputs differ from the index")
                accepted, quality = read_windows(src, binding)
                image = (args.windows.parent / row["image"]).resolve()
                stamp = check_image_bytes(image, binding["image"])
                unit = {
                    "wsi": wsi,
                    "window_binding": row["binding_sha256"],
                    "encoder_job": canonical_sha(job),
                }
                with slide_unit(out, wsi, unit) as dest:
                    if dest is not None:
                        atomic_json(dest / "windows.json", accepted)
                        atomic_json(dest / "qc.json", quality)
                        if accepted:
                            reader, geo = _open_geometry(image)
                            try:
                                if geo.as_dict() != binding["geometry"]:
                                    raise ValueError("Physical slide geometry changed since QC")
                                _encode_pixels(dest, accepted, reader, sessions, sizes)
                            finally:
                                reader.close()
                        if file_stat(image) != stamp:
                            raise ValueError("Image changed during encoding")
                        encoded = {
                            name: {
                                "encoder": name,
                                "profile": profile,
                                "S_sha256": binding["S_sha256"],
                                "file": payload(dest / (name + ".npy")) if accepted else None,
                            }
                            for name, profile in profiles.items()
                        }
                        atomic_json(
                            dest / "bag.json",
                            {
                                "schema": "icaird-bag-v2",
                                "wsi": wsi,
                                "window_binding": binding,
                                "encoding_job": unit["encoder_job"],
                                "encoders": encoded,
                            },
                        )
                bag_sha = sha256_file(out / wsi / "bag.json")
                if dest is None:
                    load_verified_bag(out, wsi, bag_sha)
                for name in sessions:
                    index.append(
                        {
                            "wsi": wsi,
                            "encoder": name,
                            "features": f"{wsi}/{name}.npy" if accepted else "",
                            **{k: binding[k] for k in ("status", "n_windows", "S_sha256")},
                            "binding_sha256": bag_sha,
                        }
                    )
            publish_table(out / "bags.csv", index)
    finally:
        for session in sessions.values():
            session.close()
