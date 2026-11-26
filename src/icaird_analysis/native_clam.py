import numpy as np

def check_fast_contract(model):
    """Accept only the audited native row-local network and four linear heads."""
    import torch

    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("CLAM must be frozen in eval mode")
    if len(model.classifiers) != 4 or any(
        not isinstance(head, torch.nn.Linear) or head.out_features != 1
        for head in model.classifiers
    ):
        raise ValueError("Fast deletion requires four linear scalar heads")
    allowed = {
        "Sequential", "Linear", "ReLU", "Dropout", "Tanh", "Sigmoid",
        "Attn_Net_Gated",
    }
    if any(type(layer).__name__ not in allowed for layer in model.attention_net.modules()):
        raise ValueError("Unreviewed attention architecture: use direct native forward")
    if any(layer.training for layer in model.modules()):
        raise ValueError("All CLAM modules must remain in eval mode")


def resolve_block_rows(n_rows, device, requested=None, *, operation="clam"):
    """Size row-local work from current RAM/VRAM, without a fixed batch ceiling.

    The estimate includes FP32 input and overlapping row-local intermediates.
    Thirty percent of available memory is reserved for allocator/workspace and
    other processes. It is an admission estimate, not a measured peak or an OOM
    retry policy. Explicit positive integers remain an author-controlled override.
    """
    if type(n_rows) is not int or n_rows < 1:
        raise ValueError("A nonempty bag is required")
    if requested is not None and requested != "auto":
        if type(requested) is not int or requested < 1:
            raise ValueError("block_rows must be null, 'auto', or a positive integer")
        return min(n_rows, requested), {"policy": "explicit", "requested": requested}
    if operation not in {"clam", "adapter"}:
        raise ValueError("Unknown row-local operation")
    from .memory import host_available_bytes

    host_available = host_available_bytes()
    # Native CLAM: input1024, projected512 and gated256 activations. Adapter:
    # LayerNorm/residual1024 and bottleneck256. Counts conservatively overlap.
    per_row = 4 * (1024 + 4 * 512 + 4 * 256 + 64) if operation == "clam" else 4 * (5 * 1024 + 2 * 256 + 16)
    output_bytes = n_rows * (32 if operation == "clam" else 4 * 1024)
    host_budget = int(host_available * .70) - output_bytes
    capacities = [host_budget // per_row]
    plan = {"policy": "available_memory_estimate", "operation": operation,
            "host_available_bytes": host_available, "reserve_fraction": .30,
            "estimated_bytes_per_row": per_row, "host_output_bytes": output_bytes}
    if str(device).startswith("cuda"):
        import torch

        free, total = torch.cuda.mem_get_info(device)
        reusable = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
        capacities.append(int((free + reusable) * .70) // per_row)
        plan.update(cuda_free_bytes=free, cuda_total_bytes=total,
                    cuda_reusable_allocator_bytes=reusable)
    effective = min(n_rows, *capacities)
    if effective < 1:
        raise MemoryError("Insufficient available memory for row-local work and full outputs; no bag truncation is allowed")
    plan["effective_rows"] = effective
    return effective, plan


def export_statistics(model, features, *, device, block_rows=None):
    """Produce raw a[N,4] and head scalars z[N,4], without chunk softmax."""
    import torch

    from icaird_slide.inference import numerical_context

    check_fast_contract(model)
    if features.ndim != 2 or features.shape[1] != 1024 or features.dtype != np.float32:
        raise ValueError("Expected original FP32[N,1024] features, no normalization")
    block_rows, _plan = resolve_block_rows(len(features), device, block_rows)
    raw = np.empty((len(features), 4), np.float32)
    scalars = np.empty_like(raw)
    with numerical_context(device):
        for start in range(0, len(features), block_rows):
            block = np.array(features[start:start + block_rows], copy=True)
            if not np.isfinite(block).all():
                raise ValueError("Nonfinite frozen features")
            a, h = model.attention_net(torch.from_numpy(block).to(device))
            z = torch.cat([head(h) for head in model.classifiers], dim=1)
            if a.shape != z.shape or a.shape[1] != 4:
                raise ValueError("Invalid attention/head output shape")
            raw[start:start + len(block)] = a.cpu().numpy()
            scalars[start:start + len(block)] = z.cpu().numpy()
    if not np.isfinite(raw).all() or not np.isfinite(scalars).all():
        raise ValueError("Nonfinite exported statistics")
    return raw, scalars


def reduce_statistics(raw, scalars, keep=None):
    """Recenter on remaining windows; never subtract nearly equal total sums."""
    raw, scalars = np.asarray(raw), np.asarray(scalars)
    if raw.ndim != 2 or raw.shape[1] != 4 or scalars.shape != raw.shape:
        raise ValueError("Expected aligned a,z[N,4]")
    if keep is not None:
        keep = np.asarray(keep)
        if keep.dtype != bool or keep.shape != (len(raw),):
            raise ValueError("keep must be a boolean mask in the full bag order")
        raw, scalars = raw[keep], scalars[keep]
    if not len(raw) or not np.isfinite(raw).all() or not np.isfinite(scalars).all():
        raise ValueError("Empty or nonfinite retained bag")
    a = raw.astype(np.float64)
    weights = np.exp(a - a.max(axis=0))
    weights /= weights.sum(axis=0)
    logits = (weights * scalars.astype(np.float64)).sum(axis=0)
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    if not np.isfinite(logits).all() or not np.isfinite(probabilities).all():
        raise ValueError("Nonfinite reduced CLAM result")
    return logits, probabilities, weights


def _prefix_reductions(raw, z, sequence, counts, weights, full_logits, *, totals=None):
    """Reuse full-bag sums; recenter retained bags when subtraction is unsafe."""
    counts = sorted(set(counts))
    if not counts or counts[0] < 0 or counts[-1] >= len(raw):
        raise ValueError("Deletion must leave at least one full-bag window")
    indices = np.asarray(sequence[:counts[-1]], dtype=int)
    if len(indices) != counts[-1] or len(np.unique(indices)) != len(indices):
        raise ValueError("Deletion prefix contains missing or repeated windows")
    mass = np.vstack([np.zeros(4), np.cumsum(weights[indices], axis=0)])
    contribution = np.vstack([np.zeros(4), np.cumsum(weights[indices] * z[indices], axis=0)])
    total_mass, magnitude = (weights.sum(axis=0), (weights * np.abs(z)).sum(axis=0)) if totals is None else totals
    results = {}
    for count in counts:
        remaining = total_mass - mass[count]
        # This is a numerical error bound, not a scientific cutoff. Losing the
        # full-bag maximum can underflow every other weight; the fallback must
        # exponentiate again around the maximum of the retained bag.
        error_bound = 64 * np.finfo(float).eps * max(1, count) * magnitude
        unsafe = (remaining <= np.sqrt(np.finfo(float).eps)).any()
        unsafe = unsafe or (error_bound > 1e-9 * remaining).any()
        if unsafe:
            keep = np.ones(len(raw), bool)
            keep[indices[:count]] = False
            logits, probabilities, _ = reduce_statistics(raw, z, keep)
        else:
            logits = (full_logits - contribution[count]) / remaining
            probabilities = np.exp(logits - logits.max())
            probabilities /= probabilities.sum()
        results[count] = (logits, probabilities)
    return results


def equivalent(actual, expected, *, probabilities=True):
    actual, expected = np.asarray(actual), np.asarray(expected)
    atol = 1e-5 if probabilities else 1e-4
    return bool(
        actual.shape == expected.shape == (4,)
        and np.isfinite(actual).all() and np.isfinite(expected).all()
        and np.allclose(actual, expected, atol=atol, rtol=1e-4)
        and actual.argmax() == expected.argmax()
    )


def average_ranks(values):
    """One-based average ranks; patch IDs must not perturb Spearman ties."""
    values = np.asarray(values)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Ranks require a nonempty finite vector")
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    starts = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1]
    ends = np.r_[starts[1:], len(values)]
    ranked = np.repeat((starts + ends + 1) / 2.0, ends - starts)
    result = np.empty(len(values), np.float64)
    result[order] = ranked
    return result


def ranked_order(values, patch_ids):
    values = np.asarray(values)
    if (values.ndim != 1 or not len(values) or not np.isfinite(values).all()
            or len(set(patch_ids)) != len(patch_ids) or len(values) != len(patch_ids)):
        raise ValueError("Scores must be finite; patch IDs must be unique and aligned")
    return np.lexsort((np.asarray(patch_ids, dtype=str), -values))
