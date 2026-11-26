"""FP32 adapter updates and full-validation model selection."""
import math

import numpy as np
import torch
from torch.nn import functional as F

def configure_precision(precision):
    torch.backends.cuda.matmul.allow_tf32 = precision["tf32"]
    torch.backends.cudnn.allow_tf32 = precision["tf32"]


def _autocast(device, precision):
    dtype = {"float32": torch.float32, "float16": torch.float16,
             "bfloat16": torch.bfloat16}[precision["dtype"]]
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=precision["amp"])


def _tensors(batch, device):
    # get_rows is a detached batch copy; source arrays are always read-only.
    z = torch.as_tensor(batch["z"], dtype=(torch.float64 if batch.get("input_dtype") == "float64" else torch.float32))
    y = torch.as_tensor(batch.get("device_y", batch["y"]), dtype=torch.int64)
    return z.to(device, non_blocking=True), y.to(device, non_blocking=True)


def _finite_all(values, device):
    grouped = {}
    for value in values:
        if torch.is_tensor(value):
            grouped.setdefault(value.device, []).append(torch.isfinite(value).all())
    # AdamW step counters may live on CPU while moments/parameters live on
    # CUDA. Reduce there first, then transfer at most one flag per device.
    flags = [torch.stack(items).all().to(device, non_blocking=True) for items in grouped.values()]
    return torch.stack(flags).all() if flags else torch.tensor(False, device=device)


def train_update(model, optimizer, batch, device, precision, scaler=None, *, hint=None, return_details=False):
    """No partial update is returned as complete; on error reload durable LAST.

    No copy of model/AdamW is made before a step. One combined host transfer
    checks outputs/loss/gradients, one checks updated trainable state afterwards.
    AMP overflow is an explicit failure, never a silently skipped batch.
    """
    device = torch.device(device)
    z, y = _tensors(batch, device)
    if len(y) < 1:
        raise ValueError("Empty TRAIN batch")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    diagnostics = {}
    with _autocast(device, precision):
        if hint is not None and hint["mode"] not in {"M1", "MLP15"}:
            from .hint_losses import hint_objective

            target = torch.as_tensor(batch["targets"], dtype=torch.float32, device=device).detach()
            values = hint_objective(model, z, y, target, mode=hint["mode"],
                                    lambda_hint=hint["lambda_hint"], addresses=batch["indices"])
            logits, ce, hint_loss, loss = (values[key] for key in ("logits", "ce", "hint", "total"))
            diagnostics = values["diagnostics"]
        else:
            logits = model.logits(z)
            ce = loss = F.cross_entropy(logits, y, reduction="mean")
            hint_loss = loss.detach().new_zeros(())
    if scaler is None:
        loss.backward()
    else:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    finite = _finite_all([logits, ce, hint_loss, loss, *gradients], device)
    names = list(diagnostics)
    observations = [torch.as_tensor(diagnostics[key], device=device).detach().double().reshape(()) for key in names]
    observed = torch.stack((loss.detach().double(), finite.double(), ce.detach().double(),
                            hint_loss.detach().double(), *observations)).cpu().tolist()
    loss_value, good, ce_value, hint_value = observed[:4]
    if not gradients or not good or not math.isfinite(loss_value):
        addresses = f"; logical_indices={batch['indices'].tolist()}" if hint is not None else ""
        raise FloatingPointError("Nonfinite logits/loss/gradients; update not committed" + addresses)
    if scaler is None:
        optimizer.step()
    else:
        scaler.step(optimizer)
        scaler.update()
    trainable = list(model.parameters())
    trainable.extend(value for values in optimizer.state.values() for value in values.values()
                     if torch.is_tensor(value))
    if not bool(_finite_all(trainable, device).cpu()):
        raise FloatingPointError("Nonfinite parameters/AdamW after update; reload the previous checkpoint")
    if return_details:
        return {"ce_sum": ce_value * len(y), "hint_sum": hint_value * len(y),
                "total_sum": loss_value * len(y), "windows": len(y),
                "diagnostics": dict(zip(names, observed[4:], strict=True))}
    return ce_value * len(y)


@torch.inference_mode()
def valid_forward(model, batch, device, precision):
    device = torch.device(device)
    model.eval()
    z, _y = _tensors(batch, device)
    with _autocast(device, precision):
        logits = model.logits(z)
    result = logits.float().cpu().numpy()
    if result.shape != (len(z), 4) or not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite/invalid VALID logits")
    return result


def validation_transition(state, result, scheduler, early):
    """Raw strict BEST is independent of scheduler/early-stop thresholds."""
    identifier = result["validation_id"]
    if (result.get("full_valid") is not True or result["metrics"].get("complete") is not True
            or result["metrics"].get("coverage_exactly_once") is not True):
        raise ValueError("Only an exactly-once complete VALID can update BEST/scheduler/early stopping")
    if identifier in state["completed_validation_ids"]:
        return False
    score = result["metrics"]["macro_f1_class_wsi_equal"]
    if not math.isfinite(score):
        raise FloatingPointError("Nonfinite full VALID metric")
    improved = state["best_score"] is None or score > state["best_score"]
    if improved:
        state["best_score"], state["best_validation"] = score, result
    if scheduler is not None:
        scheduler.step(score)
    if early["enabled"]:
        anchor = state["early"]["reference_score"]
        if anchor is None or score > anchor + early["min_delta"]:
            state["early"] = {"reference_score": score, "bad_evaluations": 0}
        else:
            state["early"]["bad_evaluations"] += 1
        state["early_stopped"] = state["early"]["bad_evaluations"] >= early["patience"]
    state["completed_validation_ids"].append(identifier)
    state["valid_history"].append(result)
    state["last_validation"] = result
    return improved
