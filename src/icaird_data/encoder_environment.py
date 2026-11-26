from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
ADAPTER_VERSION = "stage2-frozen-encoders-v1"
PHIKON_PROCESSOR = {
    "image_processor_type": "BitImageProcessor",
    "do_resize": True,
    "size": {"shortest_edge": 224},
    "resample": 3,
    "do_center_crop": True,
    "crop_size": {"height": 224, "width": 224},
    "do_rescale": True,
    "rescale_factor": 1 / 255,
    "do_normalize": True,
    "image_mean": MEAN,
    "image_std": STD,
    "do_convert_rgb": True,
}
UNI_TRANSFORM = {
    "class": "torchvision.transforms.Compose",
    "resize": 224,
    "interpolation": "bilinear",
    "antialias": True,
    "to_tensor": "uint8_HWC_to_float32_CHW_div255",
    "mean": MEAN,
    "std": STD,
}
UNI_MODEL = {
    "architecture": "vit_large_patch16_224",
    "img_size": 224,
    "patch_size": 16,
    "init_values": 1e-5,
    "num_classes": 0,
    "dynamic_img_size": True,
    "pretrained": False,
    "global_pool": "token",
}

NUMERICAL_PROFILES = {
    "fp32-sdpa-v1": {"precision": "float32", "attention_implementation": "sdpa",
                      "tf32": False, "sdpa_kernels": ["MATH", "FLASH_ATTENTION",
                                                      "EFFICIENT_ATTENTION", "CUDNN_ATTENTION"]},
    "fp16-sdpa-v1": {
        "precision": "autocast_float16", "model_dtype": "float16",
        "autocast_dtype": "float16", "supported_models": ["phikon"],
        "attention_implementation": "sdpa", "tf32": False,
        "sdpa_kernels": ["MATH", "FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION"],
    },

}


def resolve_numerical_profile(name: str | None, *, precision: str = "float32",
                              encoder_name: str | None = None) -> dict:
    """Resolve the study precision and SDPA settings."""
    if name not in NUMERICAL_PROFILES:
        raise EncoderEnvironmentError(f"Unknown numerical profile: {name}")
    value = NUMERICAL_PROFILES[name]
    if encoder_name is not None and encoder_name not in value.get(
        "supported_models", ("phikon", "uni")
    ):
        raise EncoderEnvironmentError(f"Profile {name} is not supported for {encoder_name}")
    if value["precision"] != precision:
        raise EncoderEnvironmentError(f"Profile {name} requires precision {value['precision']}")
    return {"profile": name, **value, "sdpa_kernels": list(value["sdpa_kernels"])}


@dataclass(frozen=True)
class EncoderSpec:
    name: str
    repo: str
    revision: str
    filename: str
    size_bytes: int
    sha256: str
    auxiliary_files: tuple[str, ...] = ()


SPECS = {
    "phikon": EncoderSpec(
        "phikon", "owkin/phikon-v2", "2ae989a9c40cffaa27f0a6cb29cc94d1d6f9a5fd",
        "model.safetensors", 1213455560,
        "261ae680fa699b3b951597fd57aa19c02ef735805acb104b93af69b36d928569",
        ("config.json", "preprocessor_config.json"),
    ),
    "uni": EncoderSpec(
        "uni", "MahmoodLab/UNI", "b55a5ec6cade1a39edfe6534189a9b8ca7a022f0",
        "pytorch_model.bin", 1213527781,
        "56ef09b44a25dc5c7eedc55551b3d47bcd17659a7a33837cf9abc9ec4e2ffb40",
    ),
}


class EncoderEnvironmentError(ValueError):
    """Missing or incompatible pinned local files or numerical settings."""


def get_spec(name: str) -> EncoderSpec:
    if name not in SPECS:
        raise EncoderEnvironmentError(f"Unsupported encoder: {name!r}")
    return SPECS[name]


def snapshot_path(name: str, snapshot: str | Path) -> Path:
    path = Path(snapshot).expanduser().resolve()
    spec = get_spec(name)
    if not path.is_absolute() or path.name != spec.revision:
        raise EncoderEnvironmentError(
            f"{name} snapshot must be an absolute directory ending in {spec.revision}"
        )
    return path


def _json_file(path: Path) -> tuple[dict, str]:
    if not path.is_file():
        raise EncoderEnvironmentError(f"Missing required local file: {path}")
    if path.stat().st_size > 1 << 20:
        raise EncoderEnvironmentError(f"Oversized model configuration: {path}")
    raw = path.read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise EncoderEnvironmentError(f"Expected object in {path}")
    return value, hashlib.sha256(raw).hexdigest()


def validate_phikon_config(config: dict, processor: dict) -> None:
    for field, expected in {
        "model_type": "dinov2", "hidden_size": 1024, "patch_size": 16,
        "image_size": 224, "num_channels": 3,
    }.items():
        if config.get(field) != expected:
            raise EncoderEnvironmentError(f"Phikon config {field} must equal {expected!r}")
    if config.get("architectures") != ["Dinov2Model"] or config.get("auto_map"):
        raise EncoderEnvironmentError("Phikon must be the native Dinov2Model")
    # These optional flags may be omitted by the official serialized slow
    # processor; their explicit constructor defaults are fixed here.
    defaults = {"do_convert_rgb": True, "do_rescale": True}
    for field, expected in PHIKON_PROCESSOR.items():
        if processor.get(field, defaults.get(field)) != expected:
            raise EncoderEnvironmentError(
                f"Phikon processor {field} must equal {expected!r}"
            )


def local_config(name: str, snapshot: str | Path) -> dict:
    """Read only explicitly configured small local configuration files."""
    path = snapshot_path(name, snapshot)
    if not path.is_dir():
        raise EncoderEnvironmentError(f"Missing local model snapshot: {path}")
    if name == "uni":
        return {"model": dict(UNI_MODEL), "transform": dict(UNI_TRANSFORM), "hashes": {}}
    config, config_hash = _json_file(path / "config.json")
    processor, processor_hash = _json_file(path / "preprocessor_config.json")
    if (config_hash != "31b069a93e6b68741aba703e9b44b01c2e0d00a251023fde2af8e6fd80bc77fc"
            or processor_hash != "dde0ea8d89652cd0c34dd25b5bf68ea9d948defc06edbeefed21aa1c103f2b51"):
        raise EncoderEnvironmentError("Phikon configuration differs from the study snapshot")
    validate_phikon_config(config, processor)
    return {
        "model": config,
        "transform": {**PHIKON_PROCESSOR, "use_fast": False},
        "hashes": {"config.json": config_hash, "preprocessor_config.json": processor_hash},
    }


def inspect_local_weights(
    name: str, snapshot: str | Path, *, progress: Callable[[dict], None] | None = None,
) -> dict:
    """Verify bytes once per call; no receipt-only trust across process/session."""
    started = perf_counter()
    spec, path = get_spec(name), snapshot_path(name, snapshot)
    config = local_config(name, path)
    weight = path / spec.filename
    if not weight.is_file():
        raise EncoderEnvironmentError(f"Missing pinned local weight file: {weight}")
    before = weight.stat()
    if before.st_size != spec.size_bytes:
        raise EncoderEnvironmentError(
            f"Wrong weight size {before.st_size}; expected {spec.size_bytes}: {weight}"
        )
    digest, done = hashlib.sha256(), 0
    operation = "Phikon-v2" if name == "phikon" else "UNI"
    if progress:
        progress({"operation": operation, "phase": "weights_sha256", "done": 0,
                  "total": spec.size_bytes, "percent": 0.0})
    with weight.open("rb") as stream:
        while block := stream.read(16 << 20):
            digest.update(block)
            done += len(block)
            if progress:
                progress({"operation": operation, "phase": "weights_sha256", "done": done,
                          "total": spec.size_bytes, "percent": done / spec.size_bytes * 100})
    after = weight.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (
        after.st_size, after.st_mtime_ns, after.st_ino
    ) or digest.hexdigest() != spec.sha256:
        raise EncoderEnvironmentError(f"Pinned weight SHA256 mismatch or concurrent change: {weight}")
    return {
        "status": "LOCAL_FILES_VERIFIED", "forward_status": "NOT_RUN",
        "name": name, "repo": spec.repo, "revision": spec.revision,
        "snapshot": str(path), "weight_path": str(weight), "size_bytes": done,
        "sha256": digest.hexdigest(), "config_sha256": config["hashes"],
        "hash_seconds": perf_counter() - started,
    }
