"""Frozen H&E-only whole-slide prediction."""

from __future__ import annotations

import hashlib
import io
import json
from contextlib import contextmanager
from typing import TYPE_CHECKING, Iterable
from pathlib import Path

import numpy as np
import torch

from .metrics import CLASSES as CLASS_ORDER
from .io import atomic_json, read_json, read_rows, sha256_file, slide_job, slide_unit
from .bag_binding import load_verified_bag, study_bindings, checked_wsi, positive_batch_size
from .model import create_model
from .statistics import canonical_sha

if TYPE_CHECKING:
    from torch import Tensor


def _pool_blocks(blocks, expected_rows, xp, tensor_type):
    """Shared arithmetic for the Torch implementation and NumPy reference tests."""
    if type(expected_rows) is not int or expected_rows < 1:
        raise ValueError("The WSI must have a positive integer number of accepted patches")

    rows = 0
    running_max = None
    first_device, width = None, None
    for raw, projected in blocks:
        if not isinstance(raw, tensor_type) or not isinstance(projected, tensor_type):
            raise TypeError("Both block arrays must use the same tensor backend")
        if raw.ndim != 2 or raw.shape[1] != 4 or raw.shape[0] < 1:
            raise ValueError("Expected raw attention logits with shape [N>0, 4]")
        if projected.ndim != 2 or projected.shape[0] != raw.shape[0] or projected.shape[1] < 1:
            raise ValueError("Expected aligned projected tile features with shape [N, D>0]")
        if raw.dtype != xp.float32 or projected.dtype != xp.float32:
            raise TypeError("Attention logits and projected features must use FP32")
        device = getattr(raw, "device", None)
        if getattr(projected, "device", None) != device:
            raise ValueError("Block logits and features are on different devices")
        if running_max is not None and (device != first_device or projected.shape[1] != width):
            raise ValueError("Device or projected feature width changed within one WSI")
        rows += raw.shape[0]
        if rows > expected_rows:
            raise ValueError("Received more patches than the WSI manifest specifies")

        logits = raw.T
        block_max = xp.amax(logits, 1)[:, None]
        center = block_max if running_max is None else xp.maximum(block_max, running_max)
        weights = xp.exp(logits - center)
        block_mass = weights.sum(1)[:, None]
        block_sum = weights @ projected
        # Keep this flag on-device. Reading a Python bool here would synchronize CUDA.
        block_finite = xp.isfinite(raw).all() & xp.isfinite(projected).all()
        if running_max is None:
            first_device, width = device, projected.shape[1]
            mass, weighted_sum, finite = block_mass, block_sum, block_finite
        else:
            rescale = xp.exp(running_max - center)
            mass = mass * rescale + block_mass
            weighted_sum = weighted_sum * rescale + block_sum
            finite = finite & block_finite
        running_max = center

    if rows != expected_rows:
        raise ValueError(f"Received {rows} of {expected_rows} patches for this WSI")
    pooled = weighted_sum / mass
    # One host-visible numerical validity check for the completed bag.
    if not bool(finite & xp.isfinite(pooled).all()):
        raise ValueError("Nonfinite CLAM inputs or pooled output")
    return pooled


def pool_clam_mb(
    blocks: Iterable[tuple[Tensor, Tensor]], *, expected_rows: int
) -> Tensor:
    """Stream native raw logits and projected features; return one [4, D] tensor.

    Generate blocks lazily. Example: pool_clam_mb((model.attention_net(x)
    for x in tile_batches), expected_rows=n_accepted). Keep model.eval() and
    the subsequent native classifier heads inside the caller's inference context.
    Memory scales with the largest block, not the total number of tiles.
    """
    import torch

    with (
        torch.inference_mode(),
        torch.autocast("cuda", enabled=False),
        torch.autocast("cpu", enabled=False),
    ):
        return _pool_blocks(blocks, expected_rows, torch, torch.Tensor)


@contextmanager
def numerical_context(device, *, fp16=False, sdpa=False):
    """Apply the inference precision policy within this context."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    before = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
              torch.get_float32_matmul_precision())
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with torch.inference_mode(), torch.autocast(torch.device(device).type, dtype=torch.float16, enabled=fp16):
            if sdpa:
                with sdpa_kernel([SDPBackend.MATH, SDPBackend.FLASH_ATTENTION,
                                  SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION]):
                    yield
            else:
                yield
    finally:
        torch.set_float32_matmul_precision(before[2])
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = before[:2]


def _features(values):
    array = np.asarray(values)
    if array.ndim != 2 or array.shape[1] != 1024 or array.dtype != np.float32:
        raise ValueError("Expected finite FP32[N,1024] frozen features")
    for start in range(0, len(array), 8192):
        if not np.isfinite(array[start:start + 8192]).all():
            raise ValueError("Expected finite FP32[N,1024] frozen features")
    return array


def _tensor(values, device):
    import torch

    # mmap is read-only. A bounded explicit copy prevents undefined tensor writes.
    return torch.from_numpy(np.array(values, dtype=np.float32, order="C", copy=True)).to(device)


def _frozen(model, device):
    model.requires_grad_(False)
    return model.to(device).eval()


def _load_native_state(model, saved):
    """Classify malformed weight data without suppressing system/CUDA failures."""
    expected = model.state_dict()
    if set(saved) != set(expected) or any(saved[key].shape != tensor.shape or saved[key].dtype != tensor.dtype
                                         for key, tensor in expected.items()):
        raise ValueError("Inference model tensor keys, shapes or dtypes differ from native architecture")
    model.load_state_dict(saved, strict=True)


def clam_forward(model, values, *, device="cpu", streaming=False, block_rows=8192):
    """Same whole-bag attention and class heads; no window averaging or top-k."""
    return _clam_checked(model,_features(values),device=device,streaming=streaming,block_rows=block_rows)


def _clam_checked(model, values, *, device, streaming, block_rows):
    if len(values) < 1:
        raise ValueError("A CLAM bag must contain at least one accepted window")
    if type(block_rows) is not int or block_rows < 1:
        raise ValueError("CLAM block_rows must be a positive integer")
    if model.training or any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("N19 CLAM must remain frozen in eval mode")
    with numerical_context(device):
        if streaming:
            def blocks():
                for start in range(0, len(values), block_rows):
                    yield model.attention_net(_tensor(values[start:start + block_rows], device))
            pooled = pool_clam_mb(blocks(), expected_rows=len(values))
            logits = torch.cat([head(pooled[index]) for index, head in enumerate(model.classifiers)]).reshape(1, 4)
            probabilities = torch.softmax(logits, dim=1)
        else:
            logits, probabilities, _pred, _attention, _extra = model(
                _tensor(values, device), label=None, instance_eval=False)
        logits = logits.detach().cpu().numpy().reshape(-1)
        probabilities = probabilities.detach().cpu().numpy().reshape(-1)
    if (logits.shape != (4,) or probabilities.shape != (4,) or not np.isfinite(logits).all()
            or not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or (probabilities > 1).any() or abs(float(probabilities.sum()) - 1.) > 1e-5):
        raise ValueError("CLAM must produce four finite normalized probabilities")
    return {"logits": logits.tolist(), "probabilities": probabilities.tolist(),
            "prediction": int(probabilities.argmax()), "high_risk": float(probabilities[2:].sum()),
            "n_patches": len(values), "class_order": list(CLASS_ORDER),
            "path": "streaming" if streaming else "native_full_bag", "device": str(device)}


def feature_values(model, values, device, packet_rows):
    """Only encode; ordinary forward/logits and M3 projector never run."""
    import torch

    return _feature_values_checked(model, _features(values), device, packet_rows)


def _feature_values_checked(model, values, device, packet_rows):
    positive_batch_size(packet_rows, "adapter_batch_rows")
    if model.training or any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("Feature export requires a frozen eval adapter")
    output = np.empty_like(values)
    with torch.inference_mode(), torch.autocast(device_type=torch.device(device).type, enabled=False):
        for start in range(0, len(values), packet_rows):
            end = min(start + packet_rows, len(values))
            tensor = torch.from_numpy(np.ascontiguousarray(values[start:end])).to(device=device, dtype=torch.float32)
            encoded = model.encode(tensor)
            if encoded.shape != tensor.shape or encoded.dtype != torch.float32:
                raise ValueError("Adapter encode did not return finite FP32[N,1024]; never use logits/projector")
            output[start:end] = encoded.cpu().numpy()
            # D2H is already required for persistence. Check those exact bytes
            # instead of forcing another GPU scalar synchronization beforehand.
            if not np.isfinite(output[start:end]).all():
                raise ValueError("Adapter encode did not return finite FP32[N,1024]; never use logits/projector")
            del tensor, encoded
    return output


def _checkpoint(root, name, kind, run, digests, source_digests, expected_sha256, *, parent_best_sha256=None):
    section = "models" if kind == "clam" else "adapters"
    reference = study_bindings()[section][name]
    if kind == "clam" and (reference["seed"], reference["representation_id"]) != (
        run["seed"],
        run["representation_id"],
    ):
        raise ValueError("The requested CLAM identity differs from the historical run registry")
    path = Path(root) / name / "best.pt"
    if not path.exists():
        path = Path(root) / (kind + "-" + reference["source_best_sha256"] + ".pt")
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(f"Checkpoint differs from the sealed weights for {name}")
    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    source = actual
    if payload.get("schema") == "n19-inference-weights-v1":
        if (
            set(payload) != {"schema", "kind", "source_best_sha256", "binding_sha256", "model"}
            or payload["kind"] != kind
            or actual != reference["weights_sha256"]
            or payload["source_best_sha256"] != reference["source_best_sha256"]
            or payload["binding_sha256"] != reference["binding_sha256"]
        ):
            raise ValueError(f"Historical extracted weights do not match the bound BEST for {name}")
        if kind == "clam" and parent_best_sha256 is not None:
            recorded = study_bindings()["adapters"].get(run["representation_id"], {})
            if parent_best_sha256 != recorded.get("source_best_sha256"):
                raise ValueError(f"Historical CLAM head was selected with another adapter BEST: {name}")
        source = payload["source_best_sha256"]
    elif kind == "clam":
        selected = read_json(path.with_name("best_valid.json"))
        features = payload.get("features_binding")
        if not isinstance(features, dict) or selected.get("features_binding") != features:
            raise ValueError(f"Training features differ between the local CLAM weights and selection record: {name}")
        if features.get("representation_id") != run["representation_id"]:
            raise ValueError(f"Local CLAM training features belong to a different representation: {name}")
        if "adapter_best_sha256" not in features or features["adapter_best_sha256"] != parent_best_sha256:
            raise ValueError(f"Local CLAM head requires the same adapter BEST used to produce its training features: {name}")
        if (run["branch"] == "M0") != (parent_best_sha256 is None):
            raise ValueError(f"Local CLAM parent adapter presence is inconsistent with branch {run['branch']}: {name}")

        selected_run = selected.get("run", {})
        if payload.get("run_id") != name or not isinstance(selected_run, dict) or selected_run.get("run_id") != name:
            raise ValueError(f"Local CLAM run ID differs from the requested run: {name}")
        if selected_run.get("seed") != run["seed"]:
            raise ValueError(f"Local CLAM selection records a different seed: {name}")
        if selected_run.get("representation_id") != run["representation_id"]:
            raise ValueError(f"Local CLAM selection records a different representation: {name}")
        if not isinstance(payload.get("epoch"), int) or selected.get("epoch") != payload["epoch"]:
            raise ValueError(f"Local CLAM epoch is missing or differs from the selected epoch: {name}")
        if selected.get("checkpoint_role") != "VALID-selected BEST":
            raise ValueError(f"Local CLAM selection does not identify the VALID-selected BEST: {name}")
        if selected.get("source_best_sha256") != actual:
            raise ValueError(f"Local CLAM weights differ from the selected file checksum: {name}")
    else:
        selected = read_json(path.with_name("selected.json"))
        if selected.get("format") != "icaird-local-best-v2":
            raise ValueError(f"Unknown local adapter selection format: {name}")
        if selected.get("selection") != "BEST" or payload.get("selection") != "BEST":
            raise ValueError(f"Local adapter weights and selection record must both identify BEST: {name}")
        if selected.get("source_best_sha256") != actual:
            raise ValueError(f"Local adapter weights differ from the selected file checksum: {name}")
        if selected.get("selection_step") != payload.get("selection_step"):
            raise ValueError(f"Local adapter step differs from the selected step: {name}")

        binding = selected.get("binding", {})
        if not isinstance(binding, dict) or binding != payload.get("binding") or binding.get("kind") != "adapter":
            raise ValueError(f"Local adapter binding is inconsistent with its selection record: {name}")
        if binding.get("encoder") != run["encoder"] or payload.get("encoder") != run["encoder"]:
            raise ValueError(f"Local adapter encoder differs from the requested encoder: {name}")
        if binding.get("variant") != name.split("/")[1] or payload.get("variant") != binding["variant"]:
            raise ValueError(f"Local adapter variant differs from the requested variant: {name}")
        if binding.get("protocol", {}).get("variant", {}).get("mode") != run["branch"]:
            raise ValueError(f"Local adapter training mode differs from the requested branch: {name}")
    if digests is not None:
        digests[name] = actual
    if source_digests is not None:
        source_digests[name] = source
    return payload


def load_clam(
    run, settings, model_root, device, *, digests=None, source_digests=None, expected_sha256=None,
    parent_best_sha256=None
):
    payload = _checkpoint(
        model_root, run["run_id"], "clam", run, digests, source_digests, expected_sha256,
        parent_best_sha256=parent_best_sha256
    )
    model = create_model(settings, run["seed"])
    _load_native_state(model, payload["model"])
    return _frozen(model, device)


def load_adapter(run, adapter_root, device, *, digests=None, source_digests=None, expected_sha256=None):
    if run["branch"] == "M0":
        return None
    from icaird_training.hint_models import create_hint_model

    payload = _checkpoint(
        adapter_root, run["representation_id"], "adapter", run, digests, source_digests, expected_sha256
    )
    model = create_hint_model(0, mode=run["branch"])
    _load_native_state(model, payload["model"])
    return _frozen(model, device)


def adapt_bag(adapter, base, device, packet_rows=8192):
    base = _features(base)
    if adapter is None:
        return base
    with numerical_context(device):
        return _feature_values_checked(adapter, base, device, packet_rows)


def image_roster(manifest):
    rows = read_rows(manifest)
    fields = {"wsi", "encoder", "features", "status", "S_sha256", "n_windows", "binding_sha256"}
    if set(rows[0]) != fields:
        raise ValueError(
            "TEST bag manifest lacks physical bindings. Rebuild the bags from bound windows."
        )
    inputs = {}
    for row in rows:
        wsi, encoder = checked_wsi(row["wsi"]), row["encoder"]
        count = int(row["n_windows"])
        if (
            encoder not in {"phikon", "uni"}
            or (wsi, encoder) in inputs
            or len(row["binding_sha256"]) != 64
            or len(row["S_sha256"]) != 64
            or row["features"] != (f"{wsi}/{encoder}.npy" if count else "")
            or not (
                (count > 0 and row["status"] == "COMPLETE")
                or (count == 0 and row["status"] in {"NO_TISSUE", "NO_ACCEPTED_WINDOWS"})
            )
        ):
            raise ValueError(f"Invalid TEST bag identity: {wsi}/{encoder}")
        inputs[wsi, encoder] = row
    roster = sorted({wsi for wsi, _ in inputs})
    if set(inputs) != {(w, e) for w in roster for e in ("phikon", "uni")}:
        raise ValueError("The prediction manifest must cover every WSI with both encoders")
    for wsi in roster:
        if any(
            inputs[wsi, "phikon"][k] != inputs[wsi, "uni"][k]
            for k in ("status", "S_sha256", "n_windows", "binding_sha256")
        ):
            raise ValueError("The two encoders must refer to one accepted slide and window order")
    return {wsi: inputs[wsi, "phikon"] for wsi in roster}


def _resident_device(nets, device):
    """Keep modules resident when their combined tensors fit with working headroom."""
    if torch.device(device).type != "cuda":
        return True
    free, _ = torch.cuda.mem_get_info(device)
    size = sum(t.numel() * t.element_size() for net in nets for t in net.state_dict().values())
    return size < free // 2


def _predict_slide(output, wsi, science, arrays, heads, models, adapters, resident, device, runtime):
    count = science["n_windows"]
    for encoder, base in arrays.items():
        for rep, members in heads.items():
            if members[0]["encoder"] != encoder:
                continue
            features = base
            if count and rep in adapters:
                adapter = adapters[rep].to(device) if not resident else adapters[rep]
                with numerical_context(device):
                    features = _feature_values_checked(
                        adapter, base, device, runtime["adapter_batch_rows"]
                    )
                if not resident:
                    adapter.cpu()
            for run in members:
                row = {
                    "wsi": wsi,
                    "run_id": run["run_id"],
                    "status": science["status"],
                    "n_windows": count,
                    "S_sha256": science["S_sha256"],
                    "probabilities": None,
                }
                if count:
                    model = models[run["run_id"]]
                    try:
                        if not resident or next(model.parameters()).device.type != torch.device(device).type:
                            model.to(device)
                        result = _clam_checked(
                            model,
                            features,
                            device=device,
                            streaming=True,
                            block_rows=runtime["clam_block_rows"],
                        )
                    except torch.cuda.OutOfMemoryError:
                        model.cpu()
                        result = _clam_checked(
                            model,
                            features,
                            device="cpu",
                            streaming=True,
                            block_rows=runtime["clam_block_rows"],
                        )
                    if not resident:
                        model.cpu()
                    row.update(probabilities=result["probabilities"], predicted=result["prediction"])
                output.write(json.dumps(row, allow_nan=False) + "\n")


def predict_bags(args, settings, runs):
    import shutil
    import tempfile
    from . import bag_binding, model as model_module

    positive_batch_size(settings["runtime"]["adapter_batch_rows"], "adapter_batch_rows")
    roster = image_roster(args.bags)
    models, adapters, heads, weights, sources = {}, {}, {}, {}, {}
    for run in runs:
        rep, run_id = run["representation_id"], run["run_id"]
        if run["branch"] != "M0" and rep not in adapters:
            adapters[rep] = load_adapter(
                run, args.adapters, "cpu", digests=weights, source_digests=sources
            )
        models[run_id] = load_clam(
            run, settings, args.models, "cpu", digests=weights, source_digests=sources,
            parent_best_sha256=sources.get(rep)
        )
        heads.setdefault(rep, []).append(run)
    nets = [*models.values(), *adapters.values()]
    resident = _resident_device(nets, args.device)
    if resident:
        try:
            for net in nets:
                net.to(args.device)
        except torch.cuda.OutOfMemoryError:
            for net in nets:
                net.cpu()
            resident = False
    job = {
        "runs_sha256": canonical_sha(runs),
        "protocol_sha256": canonical_sha(settings["protocol"]),
        "runtime": settings["runtime"],
        "device": args.device,
        "weights_sha256": weights,
        "source_best_sha256": sources,
        "bag_manifest_sha256": sha256_file(args.bags),
        "code": bag_binding.source_files(
            Path(__file__),
            Path(bag_binding.__file__),
            Path(model_module.__file__),
        ) | bag_binding.adapter_sources(),
    }
    proofs, mask_proofs = {}, {}
    with slide_job(args.output, "predict", job) as out:
        job_id = canonical_sha(job)
        for wsi, index in roster.items():
            proof = index["binding_sha256"]
            _, _, arrays, binding = load_verified_bag(args.bags.parent, wsi, proof)
            science = binding["window_binding"]
            if (index["S_sha256"], int(index["n_windows"]), index["status"]) != (
                science["S_sha256"],
                science["n_windows"],
                science["status"],
            ):
                raise ValueError(f"Window binding differs from the TEST index for {wsi}")
            proofs[wsi] = proof
            historical = science["historical_mask"]
            mask_proofs[wsi] = historical["registry_sha256"] if historical else None
            with slide_unit(out, wsi, {"wsi": wsi, "bag_sha256": proof, "job_sha256": job_id}) as dest:
                if dest is not None:
                    with (dest / "forecasts.jsonl").open("w", encoding="utf-8") as stream:
                        _predict_slide(
                            stream,
                            wsi,
                            science,
                            arrays,
                            heads,
                            models,
                            adapters,
                            resident,
                            args.device,
                            settings["runtime"],
                        )
        with tempfile.TemporaryDirectory(dir=out) as temp:
            aggregate = Path(temp) / "predictions.jsonl"
            with aggregate.open("wb") as sink:
                for wsi in roster:
                    with (out / wsi / "forecasts.jsonl").open("rb") as stream:
                        shutil.copyfileobj(stream, sink)
            forecasts_sha = sha256_file(aggregate)
            aggregate.replace(out / "predictions.jsonl")
        seal = {
            **job,
            "checkpoint_roles": {k: "VALID-selected BEST" for k in sources},
            "bag_bindings": proofs,
            "historical_mask_bindings": mask_proofs,
            "forecasts_sha256": forecasts_sha,
            "slides": len(roster),
            "rows": len(roster) * len(runs),
        }
        atomic_json(out / "seal.json", seal)
    print("seal.json SHA-256", sha256_file(args.output / "seal.json"))
