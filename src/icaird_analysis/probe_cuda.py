from __future__ import annotations
import math
from typing import Any
from collections.abc import Sequence
import numpy as np
from .probe_math import FAMILIES, TARGET_WEIGHTS

def require_cuda(device: str = "cuda") -> Any:
    import torch

    requested = torch.device(device)
    if requested.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Fitting the morphology MLP requires CUDA-enabled PyTorch.")
    return requested


def _tensor(values: Any, *, device: Any, dtype: Any) -> Any:
    import torch

    if isinstance(values, torch.Tensor):
        return values.to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(values), device=device, dtype=dtype)


def ridge_solve(
    statistics: dict[str, Any], lambdas: Sequence[float], *,
    residual_tolerance: float = 1e-8,
) -> list[dict[str, Any]]:
    import torch

    device = require_cuda(statistics["device"])
    arithmetic = getattr(torch, statistics["dtype"])
    if not lambdas or any(value <= 0 for value in lambdas):
        raise ValueError("Ridge lambdas must be positive")
    decompositions = []
    for group in statistics["groups"]:
        gram = group["gram"]
        norm = torch.linalg.matrix_norm(gram).clamp_min(torch.finfo(arithmetic).tiny)
        asymmetry = float((torch.linalg.matrix_norm(gram - gram.T) / norm).cpu())
        if asymmetry > residual_tolerance:
            raise RuntimeError(
                f"Ridge Gram is not symmetric: relative error {asymmetry}"
            )
        symmetric = (gram + gram.T) * 0.5
        eigenvalues, vectors = torch.linalg.eigh(symmetric)
        eigen_scale = eigenvalues.abs().max().clamp_min(1)
        negative_tolerance = 64 * torch.finfo(arithmetic).eps * len(gram) * eigen_scale
        if bool(eigenvalues.min() < -negative_tolerance):
            raise RuntimeError("Ridge Gram has materially negative eigenvalues")
        # Tiny negatives remain recorded; lambda shifts must make the solve positive.
        transformed = vectors.T @ group["cross"]
        decompositions.append(
            (group, symmetric, eigenvalues, vectors, transformed, asymmetry)
        )
    models = []
    for regularization in lambdas:
        coef = torch.empty(
            (statistics["n_features"], statistics["n_targets"]),
            device=device, dtype=arithmetic,
        )
        intercept = torch.empty(
            statistics["n_targets"], device=device, dtype=arithmetic
        )
        alphas = torch.empty_like(intercept)
        diagnostics = []
        for group, gram, eigenvalues, vectors, transformed, asymmetry in decompositions:
            alpha = regularization * group["sum_weight"]
            denominator = eigenvalues + alpha
            if bool(denominator.min() <= 0):
                raise RuntimeError("Ridge regularized system is not positive definite")
            beta = vectors @ (transformed / denominator[:, None])
            residual = gram @ beta + alpha * beta - group["cross"]
            scale = torch.linalg.matrix_norm(group["cross"]).clamp_min(1)
            relative = float((torch.linalg.matrix_norm(residual) / scale).cpu())
            if not math.isfinite(relative) or relative > residual_tolerance:
                raise RuntimeError(
                    f"Ridge residual {relative} exceeds {residual_tolerance}"
                )
            columns = group["columns"]
            coef[:, columns] = beta
            intercept[columns] = group["mean_y"] - group["mean_x"] @ beta
            alphas[columns] = alpha
            diagnostics.append({
                "columns": columns, "relative_residual": relative,
                "symmetry_relative_error": asymmetry,
                "minimum_eigenvalue": float(eigenvalues.min().cpu()),
                "regularized_condition": float(
                    (denominator.max() / denominator.min()).cpu()
                ),
                "sum_weight": float(group["sum_weight"].cpu()),
                "count": group["count"],
            })
        models.append({
            "lambda": float(regularization), "alpha_effective": alphas,
            "coef": coef, "intercept": intercept, "diagnostics": diagnostics,
            "device": str(device), "dtype": statistics["dtype"],
            "solver": "cuda_eigh_reused_all_lambdas", "penalize_intercept": False,
        })
    return models


def build_mlp(
    seed: int, input_dim: int = 1024, hidden: int = 256, outputs: int = 15,
    *, device: str = "cuda",
) -> tuple[Any, Any, Any]:
    import torch

    device = require_cuda(device)
    initialization = torch.Generator(device=device).manual_seed(seed)
    shuffle = torch.Generator(device="cpu").manual_seed(seed)
    # Meta construction consumes no CPU/CUDA random numbers. Each actual parameter
    # is initialized explicitly using this fit's private initialization generator.
    model = torch.nn.Sequential(
        torch.nn.Linear(input_dim, hidden, device="meta"), torch.nn.ReLU(),
        torch.nn.Linear(hidden, outputs, device="meta"),
    ).to_empty(device=device)
    with torch.no_grad():
        for layer in (model[0], model[2]):
            bound = 1 / math.sqrt(layer.in_features)
            layer.weight.uniform_(-bound, bound, generator=initialization)
            layer.bias.uniform_(-bound, bound, generator=initialization)
    return model, initialization, shuffle


def build_optimizer(model: Any, name: str, learning_rate: float) -> Any:
    import torch

    if any(parameter.device.type != "cuda" for parameter in model.parameters()):
        raise RuntimeError("Optimizer parameters must be CUDA tensors")
    groups = [
        {
            "params": [p for p in model.parameters() if p.ndim == 2],
            "weight_decay": 1e-4,
        },
        {"params": [p for p in model.parameters() if p.ndim == 1], "weight_decay": 0.0},
    ]
    if name == "AdamW":
        return torch.optim.AdamW(groups, lr=learning_rate, betas=(0.9, 0.999), eps=1e-8)
    if name == "SGD":
        return torch.optim.SGD(
            groups, lr=learning_rate, momentum=0.9, dampening=0, nesterov=False,
        )
    raise ValueError(f"Unsupported optimizer: {name}")


def loss_components(
    prediction: Any, target: Any, weights: Any, mask: Any, q: Any,
    loss_name: str, *, delta: float = 1.0,
) -> Any:
    """Return [B,J] weighted contributions; caller divides by actual logical B."""
    import torch

    available = mask & (q[None, :] > 0)
    safe_target = torch.where(available, target, prediction.detach())
    error = prediction.float() - safe_target.float()
    if loss_name == "MSE":
        element = error.square()
    elif loss_name == "MAE":
        element = error.abs()
    elif loss_name == "Huber":
        absolute = error.abs()
        element = torch.where(
            absolute <= delta, 0.5 * error.square(), delta * (absolute - 0.5 * delta),
        )
    else:
        raise ValueError(f"Unsupported loss: {loss_name}")
    coefficients = torch.as_tensor(
        TARGET_WEIGHTS, device=prediction.device, dtype=torch.float32
    )
    safe_q = torch.where(q > 0, q, torch.ones_like(q))
    return (
        element * available * coefficients[None, :] / safe_q[None, :]
        * weights[:, None]
    )


def train_epoch(
    model: Any, optimizer: Any, x: Any = None, y: Any = None, weights: Any = None,
    mask: Any = None, q: Any = None, shuffle_generator: Any = None,
    precision: str = "float32", microbatch: int = 4096, effective_batch: int = 4096,
    scaler: Any = None, *, source: Any = None, loss_name: str = "MSE",
    progress: Any = None,
) -> dict[str, Any]:
    """One uniform full epoch, with exact logical-batch gradient accumulation.

    source.iter_batches(cpu_order_slice, microbatch) must yield CUDA (X,Y,w,mask).
    Finite flags and loss reductions synchronize only at the epoch boundary;
    a nonfinite attempt is rejected before any epoch checkpoint can be committed.
    """
    import torch

    device = next(model.parameters()).device
    require_cuda(str(device))
    if precision not in {"float32", "float16", "bfloat16"}:
        raise ValueError("Unknown MLP precision")
    if microbatch < 1 or effective_batch < 1 or microbatch > effective_batch:
        raise ValueError("Invalid effective/microbatch")
    if precision == "float16" and scaler is None:
        raise ValueError("FP16 requires an explicitly saved GradScaler")
    if shuffle_generator is None or q is None:
        raise ValueError("Private shuffle generator and fixed train q are required")
    n = len(source) if source is not None else len(x)
    if n == 0:
        raise ValueError("No eligible train rows")
    order = torch.randperm(n, generator=shuffle_generator, device="cpu")
    q = _tensor(q, device=device, dtype=torch.float32)
    totals = torch.zeros(15, device=device, dtype=torch.float64)
    finite = torch.ones((), device=device, dtype=torch.bool)
    successful = [0]

    def count_step(*_args: Any, **_kwargs: Any) -> None:
        successful[0] += 1

    hook = optimizer.register_step_post_hook(count_step)
    model.train()
    logical_steps, processed = 0, 0
    starting_scale = scaler.get_scale() if scaler is not None else None
    try:
        for start in range(0, n, effective_batch):
            selection = order[start : start + effective_batch]
            actual = len(selection)
            optimizer.zero_grad(set_to_none=True)
            if source is not None:
                batches = source.iter_batches(selection, microbatch)
            else:
                def resident_batches() -> Any:
                    for offset in range(0, actual, microbatch):
                        indices = selection[offset : offset + microbatch].to(device)
                        yield x[indices], y[indices], weights[indices], mask[indices]

                batches = resident_batches()
            seen = 0
            for xb, yb, wb, mb in batches:
                if any(tensor.device.type != "cuda" for tensor in (xb, yb, wb, mb)):
                    raise RuntimeError("Training batches must be on CUDA")
                with torch.autocast(
                    device_type="cuda", enabled=precision != "float32",
                    dtype=torch.bfloat16 if precision == "bfloat16" else torch.float16,
                ):
                    prediction = model(xb)
                components = loss_components(prediction, yb, wb, mb, q, loss_name)
                loss = components.sum() / actual
                finite &= torch.isfinite(loss.detach())
                totals += components.detach().to(torch.float64).sum(0)
                if scaler is None:
                    loss.backward()
                else:
                    scaler.scale(loss).backward()
                seen += len(xb)
            if seen != actual:
                raise ValueError("Batch source lost/duplicated logical-batch rows")
            if scaler is None:
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        finite &= torch.isfinite(parameter.grad).all()
                optimizer.step()
            else:
                scaler.step(optimizer)
                scaler.update()
            logical_steps += 1
            processed += actual
            if progress is not None:
                progress(processed, n)
    finally:
        hook.remove()
    if not bool(finite):
        raise RuntimeError("FAILED_NONFINITE_LOSS_OR_GRADIENT: epoch is not committed")
    if successful[0] == 0:
        raise RuntimeError("FAILED_NO_OPTIMIZER_PROGRESS: scheduler must not advance")
    components = (totals / n).cpu().tolist()
    skipped = logical_steps - successful[0]
    return {
        "train_online_loss": sum(components), "loss_components": components,
        "family_losses": {
            family: sum(
                value for value, f in zip(components, FAMILIES, strict=True)
                if f == family
            )
            for family in dict.fromkeys(FAMILIES)
        },
        "processed": processed, "logical_steps": logical_steps,
        "successful_steps": successful[0], "skipped_steps": skipped,
        "overflow_steps": skipped, "scale_start": starting_scale,
        "scale_end": scaler.get_scale() if scaler is not None else None,
        "precision": precision, "effective_batch": effective_batch,
        "microbatch": microbatch, "device": str(device), "finite": True,
        "reduction": "sum_weighted_target_contributions_divided_by_N",
    }
