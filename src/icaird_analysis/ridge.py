import time
import math
import numpy as np

LAMBDAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def _check(stop):
    if stop is not None:
        stop.check()


def _progress(progress, phase, done, total, **fields):
    if progress is not None:
        progress(phase, done, total, **fields)


def _numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def ridge_statistics_cpu(x, y, weights, mask, *, batch_size=65536, stop=None, progress=None,
                         device="cpu", initial=None, checkpoint=None):
    """FP64 weighted Chan sufficient statistics; the native CUDA equations on CPU.

    Grouping uses full target masks, so unequal masks cannot accidentally share a
    Gram matrix. Positive target mass is retained for alpha=lambda*mass.
    """
    import torch

    if batch_size < 1 or len(x) != len(y) or len(weights) != len(y):
        raise ValueError("Invalid Ridge rows or block size")
    masks = np.asarray(mask, dtype=bool)
    if masks.shape != tuple(y.shape):
        raise ValueError("Ridge target mask shape differs")
    grouped = {}
    for j in range(y.shape[1]):
        grouped.setdefault(np.packbits(masks[:, j]).tobytes(), []).append(j)
    groups = []
    target_counts = masks.sum(axis=0).astype(int).tolist()
    for columns in grouped.values():
        count = int(masks[:, columns[0]].sum())
        if not count:
            continue
        groups.append({"columns": columns, "count": count,
                       "sum_weight": torch.zeros((), dtype=torch.float64, device=device),
                       "mean_x": torch.zeros(x.shape[1], dtype=torch.float64, device=device),
                       "mean_y": torch.zeros(len(columns), dtype=torch.float64, device=device),
                       "gram": torch.zeros((x.shape[1], x.shape[1]), dtype=torch.float64, device=device),
                       "cross": torch.zeros((x.shape[1], len(columns)), dtype=torch.float64, device=device)})
    statistics = {"groups": groups, "n_features": x.shape[1], "n_targets": y.shape[1],
                  "n_rows": len(y), "dtype": "float64", "device": device,
                  "algorithm": "weighted_centered_chan_blocks", "matmul_dtype": "float64",
                  "accumulator_dtype": "float64", "solve_dtype": "float64", "tf32": False,
                  "target_counts": target_counts, "target_availability": [count > 0 for count in target_counts],
                  "target_unavailable_reasons": [None if count else "NO_TRAIN_OBSERVATIONS" for count in target_counts],
                  "completed_rows": 0}
    if initial is not None:
        if (initial["n_rows"] != len(y) or initial["n_features"] != x.shape[1]
                or [g["columns"] for g in initial["groups"]] != [g["columns"] for g in groups]
                or initial.get("target_counts", target_counts) != target_counts):
            raise ValueError("Resumed Ridge sufficient statistics shape or masks differ")
        statistics, groups = initial, initial["groups"]
        statistics["device"] = device
    checkpoint_at = time.monotonic()
    for start in range(statistics["completed_rows"], len(y), batch_size):
        try:
            _check(stop)
        except BaseException:
            if checkpoint is not None:
                checkpoint(statistics)
            raise
        end = min(len(y), start + batch_size)
        xb = torch.as_tensor(np.asarray(x[start:end]), dtype=torch.float64, device=device)
        yb = torch.as_tensor(np.asarray(y[start:end]), dtype=torch.float64, device=device)
        wb = torch.as_tensor(np.asarray(weights[start:end]), dtype=torch.float64, device=device)
        if not bool(torch.isfinite(xb).all() & torch.isfinite(wb).all() & (wb > 0).all()):
            raise ValueError("Nonfinite Ridge feature or invalid TRAIN weight")
        for group in groups:
            columns = group["columns"]
            keep = torch.as_tensor(masks[start:end, columns[0]], dtype=torch.bool, device=device)
            if not bool(keep.any()):
                continue
            xx, yy, ww = xb[keep], yb[keep][:, columns], wb[keep]
            if not bool(torch.isfinite(yy).all()):
                raise ValueError("Nonfinite observed Ridge TRAIN target")
            mass = ww.sum()
            mx, my = (xx * ww[:, None]).sum(0) / mass, (yy * ww[:, None]).sum(0) / mass
            dx, dy = mx - group["mean_x"], my - group["mean_y"]
            total = group["sum_weight"] + mass
            correction = group["sum_weight"] * mass / total
            cx, cy = xx - mx, yy - my
            group["gram"] += cx.T @ (cx * ww[:, None]) + correction * torch.outer(dx, dx)
            group["cross"] += cx.T @ (cy * ww[:, None]) + correction * torch.outer(dx, dy)
            group["mean_x"] += dx * mass / total
            group["mean_y"] += dy * mass / total
            group["sum_weight"] = total
        statistics["completed_rows"] = end
        # Wall-time cadence is I/O policy only; a manual stop always commits the
        # last complete block. Seven penalties still share this single pass.
        if checkpoint is not None and time.monotonic() - checkpoint_at >= 30:
            checkpoint(statistics)
            checkpoint_at = time.monotonic()
        try:
            _progress(progress, "RIDGE_ACCUMULATE", end, len(y), unit="rows")
        except BaseException:
            if checkpoint is not None:
                checkpoint(statistics)
            raise
    return statistics


def ridge_solve_cpu(statistics, lambdas=LAMBDAS, *, residual_tolerance=1e-8):
    """Reuse one symmetric eigensystem per compatible mask, all seven penalties."""
    import torch

    if statistics["dtype"] != "float64" or statistics["device"] != "cpu":
        raise ValueError("CPU Ridge requires the FP64 sufficient-statistics contract")
    if not lambdas or any(value <= 0 or not math.isfinite(value) for value in lambdas):
        raise ValueError("Ridge penalties must be finite positive values")
    decomposed = []
    for group in statistics["groups"]:
        gram = group["gram"]
        norm = torch.linalg.matrix_norm(gram).clamp_min(torch.finfo(torch.float64).tiny)
        asymmetry = float(torch.linalg.matrix_norm(gram - gram.T) / norm)
        if asymmetry > residual_tolerance:
            raise ValueError("CPU Ridge Gram symmetry tolerance exceeded")
        symmetric = (gram + gram.T) * .5
        eigenvalues, vectors = torch.linalg.eigh(symmetric)
        negative_limit = 64 * torch.finfo(torch.float64).eps * len(gram) * eigenvalues.abs().max().clamp_min(1)
        if bool(eigenvalues.min() < -negative_limit):
            raise ValueError("CPU Ridge Gram is materially indefinite")
        decomposed.append((group, symmetric, eigenvalues, vectors, vectors.T @ group["cross"], asymmetry))
    models = []
    for regularization in lambdas:
        coefficients = torch.zeros((statistics["n_features"], statistics["n_targets"]), dtype=torch.float64)
        intercept, alpha = (torch.zeros(statistics["n_targets"], dtype=torch.float64) for _ in range(2))
        diagnostics = []
        for group, gram, eigenvalues, vectors, transformed, asymmetry in decomposed:
            penalty = regularization * group["sum_weight"]
            denominator = eigenvalues + penalty
            if bool(denominator.min() <= 0):
                raise ValueError("CPU Ridge regularized system is not positive")
            beta = vectors @ (transformed / denominator[:, None])
            residual = gram @ beta + penalty * beta - group["cross"]
            relative = float(torch.linalg.matrix_norm(residual) / torch.linalg.matrix_norm(group["cross"]).clamp_min(1))
            if not math.isfinite(relative) or relative > residual_tolerance:
                raise ValueError("CPU Ridge residual tolerance exceeded")
            columns = group["columns"]
            coefficients[:, columns] = beta
            intercept[columns] = group["mean_y"] - group["mean_x"] @ beta
            alpha[columns] = penalty
            diagnostics.append({"columns": columns, "relative_residual": relative,
                                "symmetry_relative_error": asymmetry, "count": group["count"],
                                "sum_weight": float(group["sum_weight"]),
                                "minimum_eigenvalue": float(eigenvalues.min()),
                                "regularized_condition": float(denominator.max() / denominator.min())})
        models.append({"lambda": float(regularization), "coef": coefficients, "intercept": intercept,
                       "alpha_effective": alpha, "diagnostics": diagnostics, "device": "cpu",
                       "dtype": "float64", "penalize_intercept": False, "solver": "cpu_eigh_reused_all_lambdas"})
    return models
