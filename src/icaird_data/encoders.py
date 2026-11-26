"""Frozen offline Phikon-v2 and original UNI with true batched inference.

Importing this module does not import Torch/timm/Transformers or load models.
All weight validation and forwards are explicit manual runtime operations.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from .encoder_environment import (
    MEAN,
    PHIKON_PROCESSOR,
    STD,
    UNI_MODEL,
    EncoderEnvironmentError,
    inspect_local_weights,
    resolve_numerical_profile,
)
from .target_rgb import validate_rgb


@dataclass(frozen=True)
class EncodedBatch:
    patch_ids: tuple[str, ...]
    features: np.ndarray
    timings: dict[str, float]
    diagnostics: dict[str, Any]


class EncoderNumericalError(ValueError):
    """Invalid output is never committed or counted as numerical admission."""


def uni_preprocessor() -> Callable:
    """Official local UNI transform; explicit stable PIL resize semantics."""
    import torch
    from PIL import Image
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode

    transform = transforms.Compose([
        transforms.Resize(224, interpolation=InterpolationMode.BILINEAR, antialias=True),
        transforms.ToTensor(), transforms.Normalize(mean=MEAN, std=STD),
    ])

    def preprocess(images: Sequence[np.ndarray]):
        return torch.stack([transform(Image.fromarray(image)) for image in images])

    return preprocess


def load_phikon_components(snapshot: Path, *, model_loader=None, processor_loader=None,
                           attention_implementation: str = "sdpa",
                           model_dtype: str = "float16"):
    """Load the native Transformers backbone and its pinned processor."""
    import torch

    if model_loader is None or processor_loader is None:
        from transformers import AutoImageProcessor, AutoModel

        model_loader = AutoModel.from_pretrained if model_loader is None else model_loader
        processor_loader = (AutoImageProcessor.from_pretrained if processor_loader is None
                            else processor_loader)
    if attention_implementation != "sdpa":
        raise EncoderEnvironmentError("Phikon requires native DINOv2 SDPA")
    if model_dtype != "float16":
        raise EncoderEnvironmentError("Phikon requires float16 weights")
    processor = processor_loader(
        str(snapshot), local_files_only=True, trust_remote_code=False, use_fast=False,
    )
    if type(processor).__name__ != "BitImageProcessor":
        raise EncoderEnvironmentError("Phikon requires the native slow BitImageProcessor")
    resolved = processor.to_dict()
    for field, expected in PHIKON_PROCESSOR.items():
        if field != "image_processor_type" and resolved.get(field) != expected:
            raise EncoderEnvironmentError(f"Resolved Phikon processor differs: {field}")
    model, loading = model_loader(
        str(snapshot), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, output_loading_info=True,
        torch_dtype=getattr(torch, model_dtype),
        attn_implementation=attention_implementation, ignore_mismatched_sizes=False,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if key not in loading or loading[key]:
            raise EncoderEnvironmentError(f"Phikon strict loading rejected {key}: {loading.get(key)!r}")
    if model.config.model_type != "dinov2" or model.config.hidden_size != 1024:
        raise EncoderEnvironmentError("Loaded Phikon is not the required Dinov2Model")
    if getattr(model.config, "_attn_implementation", None) != attention_implementation:
        raise EncoderEnvironmentError("Loaded Phikon attention differs from requested profile")

    observed_dtypes = sorted({
        str(parameter.dtype).removeprefix("torch.") for parameter in model.parameters()
        if parameter.is_floating_point()
    })
    if observed_dtypes != [model_dtype]:
        raise EncoderEnvironmentError("Loaded Phikon weight dtype differs from requested precision")

    def preprocess(images: Sequence[np.ndarray]):
        return processor(images=list(images), return_tensors="pt",
                         input_data_format="channels_last", data_format="channels_first")["pixel_values"]

    return model, preprocess, {"processor_class": type(processor).__name__,
                               "processor_resolved": resolved, "loading_info": loading,
                               "effective_attention_interface": attention_implementation,
                               "loader_model_dtype_requested": model_dtype,
                               "loader_observed_parameter_dtypes": observed_dtypes}


def load_uni_components(snapshot: Path, *, model_factory=None, weight_loader=None,
                        attention_implementation: str = "sdpa"):
    """Original UNI; safe CPU state dict followed by strict native loading."""
    import torch

    if model_factory is None:
        import timm

        model_factory = timm.create_model
    if weight_loader is None:
        weight_loader = torch.load
    if attention_implementation != "sdpa":
        raise EncoderEnvironmentError("UNI requires timm SDPA")
    if attention_implementation == "sdpa" and not hasattr(
        torch.nn.functional, "scaled_dot_product_attention"
    ):
        raise EncoderEnvironmentError("Installed Torch lacks SDPA; no package update/fallback")
    kwargs = {key: value for key, value in UNI_MODEL.items() if key != "architecture"}
    model = model_factory(UNI_MODEL["architecture"], **kwargs)
    state = weight_loader(snapshot / "pytorch_model.bin", map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state or not all(isinstance(key, str) for key in state):
        raise EncoderEnvironmentError("UNI must contain the original flat state_dict")
    loaded = model.load_state_dict(state, strict=True)
    if loaded.missing_keys or loaded.unexpected_keys:
        raise EncoderEnvironmentError("UNI strict state_dict returned incompatible keys")
    if getattr(model, "num_features", None) != 1024 or getattr(model, "num_classes", None) != 0:
        raise EncoderEnvironmentError("UNI loaded backbone must expose 1024 features without a head")
    # Keep the numerical path explicit in both identity and actual modules.
    attention_count = 0
    for module in model.modules():
        if hasattr(module, "fused_attn"):
            module.fused_attn = attention_implementation == "sdpa"
            attention_count += 1
    if attention_count != 24:
        raise EncoderEnvironmentError("UNI must have 24 original ViT-L attention blocks")
    return model, uni_preprocessor(), {"strict_loading": True,
                                      "weights_only": True, "attention_blocks": attention_count,
                                      "effective_attention_interface": attention_implementation}


class EncoderAdapter:
    """Frozen encoder with batched native preprocessing.

    The loader validates the
    pinned files before constructing a model. No model-forward warmup is hidden.
    """

    def __init__(
        self, name: str, model: Any, preprocess: Callable, *, identity: dict,
        device: str = "cuda", precision: str = "float32", metadata: dict | None = None,
        numerical_profile: str | None = None,
    ) -> None:
        import torch

        if name not in {"phikon", "uni"}:
            raise ValueError("Only phikon and original uni are supported")
        if precision not in {"float32", "autocast_float16"}:
            raise ValueError(f"Unsupported precision: {precision}")
        self.device = torch.device(device)
        self.numerical_profile = resolve_numerical_profile(
            numerical_profile, precision=precision, encoder_name=name,
        )
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("Only explicit CPU and CUDA devices are supported")
        if precision == "autocast_float16" and (
            self.device.type != "cuda" or not torch.cuda.is_available()
        ):
            raise EncoderEnvironmentError("Phikon float16 requires CUDA; no precision/device fallback")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        self.name, self.precision = name, precision
        self.model = model.eval()
        self.model.requires_grad_(False)
        model_dtype = self.numerical_profile.get("model_dtype", "float32")
        self.model = self.model.to(device=self.device, dtype=getattr(torch, model_dtype))
        observed_dtypes = sorted({
            str(parameter.dtype).removeprefix("torch.") for parameter in self.model.parameters()
            if parameter.is_floating_point()
        })
        if observed_dtypes != [model_dtype]:
            raise EncoderEnvironmentError("Actual encoder weight dtype differs from its numerical profile")
        self.preprocess, self.identity = preprocess, identity
        self.metadata = {**(metadata or {}), "identity": identity, "device": str(self.device),
                         "precision": precision, "eval": True, "gradients": False,
                         "tf32": False, "compile": False, "attention_implementation": "sdpa",
                         "torch_cpu_threads": torch.get_num_threads(),
                         "vram_scope": "cuda_allocator_process_lifetime_no_reset"}
        self.metadata.update({
            "numerical_profile": self.numerical_profile,
            "model_dtype_requested": model_dtype,
            "model_parameter_dtypes_observed": observed_dtypes,
            "autocast_enabled": precision == "autocast_float16",
            "autocast_dtype": "float16" if precision == "autocast_float16" else None,
            "input_tensor_dtype": "float32", "stored_feature_dtype": "float32",
            "tf32": self.numerical_profile["tf32"],
            "attention_implementation": self.numerical_profile["attention_implementation"],
            "effective_sdpa_kernel": "NOT_OBSERVED" if
            self.numerical_profile["attention_implementation"] == "sdpa" else "NOT_APPLICABLE",
        })
        self.last_diagnostics: dict[str, Any] = {}
        self.batch_count = 0
        if self.device.type == "cuda":
            self.metadata["cuda_device_name"] = torch.cuda.get_device_name(self.device)
            self.metadata["cuda_capability"] = list(torch.cuda.get_device_capability(self.device))

    def _synchronize(self) -> None:
        import torch

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @contextmanager
    def _numerical_context(self):
        """Sequential GPU owner scopes global TF32 policy; producer is CPU-only."""
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel

        old_matmul = torch.backends.cuda.matmul.allow_tf32
        old_cudnn = torch.backends.cudnn.allow_tf32
        old_precision = torch.get_float32_matmul_precision()
        policy = self.numerical_profile
        try:
            torch.set_float32_matmul_precision("high" if policy["tf32"] else "highest")
            torch.backends.cuda.matmul.allow_tf32 = policy["tf32"]
            torch.backends.cudnn.allow_tf32 = policy["tf32"]
            with torch.autocast(
                device_type=self.device.type, dtype=torch.float16,
                enabled=self.precision == "autocast_float16",
            ):
                if policy["attention_implementation"] == "sdpa":
                    backends = [getattr(SDPBackend, key) for key in policy["sdpa_kernels"]]
                    with sdpa_kernel(backends):
                        yield
                else:
                    yield
        finally:
            torch.set_float32_matmul_precision(old_precision)
            torch.backends.cuda.matmul.allow_tf32 = old_matmul
            torch.backends.cudnn.allow_tf32 = old_cudnn

    def _forward_tensor(self, tensor):
        if self.model is None:
            raise RuntimeError("Encoder session is closed")
        if self.model.training or any(parameter.requires_grad for parameter in self.model.parameters()):
            raise RuntimeError("Frozen encoder was externally changed to train/gradient mode")
        with self._numerical_context():
            output = (self.model(pixel_values=tensor, output_hidden_states=False,
                                 output_attentions=False, return_dict=True)
                      if self.name == "phikon" else self.model(tensor))
            return output.last_hidden_state[:, 0, :] if self.name == "phikon" else output

    def infer_batch(self, images: Sequence[np.ndarray]) -> np.ndarray:
        import torch

        validate_rgb(images)
        if self.model is None:
            raise RuntimeError("Encoder session is closed")
        if self.model.training or any(parameter.requires_grad for parameter in self.model.parameters()):
            raise RuntimeError("Frozen encoder was externally changed to train/gradient mode")
        started = perf_counter()
        with torch.inference_mode():
            tensor = self.preprocess(images)
            if (tuple(tensor.shape) != (len(images), 3, 224, 224)
                    or tensor.dtype != torch.float32 or tensor.device.type != "cpu"
                    or not bool(torch.isfinite(tensor).all())):
                raise ValueError("Preprocessor must return finite CPU float32[B,3,224,224]")
            transformed = perf_counter()
            tensor = tensor.to(self.device, non_blocking=False)
            self._synchronize()
            transferred = perf_counter()
            events = None
            if self.device.type == "cuda":
                events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                events[0].record(torch.cuda.current_stream(self.device))
            vectors = self._forward_tensor(tensor)
            if events:
                events[1].record(torch.cuda.current_stream(self.device))
            self._synchronize()
            inferred = perf_counter()
            if tuple(vectors.shape) != (len(images), 1024):
                raise EncoderNumericalError(
                    f"Encoder output must have shape [B,1024], got {tuple(vectors.shape)}")
            result = vectors.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
            self._synchronize()
            copied = perf_counter()
        if not np.isfinite(result).all():
            raise EncoderNumericalError("Non-finite embedding; no feature rows may be committed")
        self.last_timings = {
            "transform_seconds": transformed - started,
            "h2d_seconds": transferred - transformed,
            "inference_seconds": inferred - transferred,
            "d2h_seconds": copied - inferred,
            "validation_seconds": perf_counter() - copied,
            "batch_wall_seconds": perf_counter() - started,
        }
        if events:
            self.last_timings["inference_cuda_seconds"] = events[0].elapsed_time(events[1]) / 1000
        self.last_diagnostics = {
            "first_batch": self.batch_count == 0,
            "zero_vectors": int(np.count_nonzero(np.all(result == 0, axis=1))),
            "constant_vectors": int(np.count_nonzero(np.ptp(result, axis=1) == 0)),
            "timing_kind": "cuda_synchronized" if events else "cpu_wall",
        }
        self.batch_count += 1
        return result

    def encode(self, patch_ids: Sequence[str], images: Sequence[np.ndarray]) -> EncodedBatch:
        ids = tuple(patch_ids)
        if (len(ids) != len(images) or not ids or len(set(ids)) != len(ids)
                or any(not isinstance(value, str) or not value for value in ids)):
            raise ValueError("Encoder requires aligned, nonempty, unique patch IDs")
        values = self.infer_batch(images)
        return EncodedBatch(ids, values, dict(self.last_timings), dict(self.last_diagnostics))



    def close(self):
        self.model = None
        self.preprocess = None


def load_encoder(name, snapshot, *, device="cuda"):
    """Load the study profile and verify the released checkpoint bytes once."""
    snapshot = Path(snapshot).resolve()
    if name not in {"phikon", "uni"}:
        raise ValueError("Expected phikon or uni")
    receipt = inspect_local_weights(name, snapshot)
    if name == "phikon":
        precision, profile = "autocast_float16", "fp16-sdpa-v1"
        model, preprocess, metadata = load_phikon_components(
            snapshot, model_dtype="float16", attention_implementation="sdpa",
        )
    else:
        precision, profile = "float32", "fp32-sdpa-v1"
        model, preprocess, metadata = load_uni_components(snapshot, attention_implementation="sdpa")
    return EncoderAdapter(name, model, preprocess, identity=receipt, device=device,
                          precision=precision, numerical_profile=profile, metadata=metadata)
