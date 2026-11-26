"""FP32 full-batch hint objectives with explicit zero-distance semantics."""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from .hint_models import teacher_for_mode

RKD_VERSION = "distance-offdiagonal-positive-mean-v1-centered-gram-repair-v1"
COSINE_VERSION = "cosine-fp32-mean-rows-eps1e-8-v1"
MEAN_EPS = 1e-12
COSINE_EPS = 1e-8


class HintNumericsError(FloatingPointError):
    """The caller must not commit an optimizer update for this batch."""

    def __init__(self, reason, addresses=None):
        self.reason = reason
        self.addresses = addresses
        super().__init__(f"Hint numerical failure: {reason}; addresses={addresses!r}")


class _PairwiseDistance(torch.autograd.Function):
    """Centered FP32 Gram, bounded cancellation repair, matrix-only backward.

    The repair handles equal/nearby rows with a large common offset without a
    positive floor. Its temporary differences are at most [B,D], never [B,B,D].
    Autograd saves [B,D] inputs, [B,B] distances and at most [B*B,2] repair indices.
    Backward uses GEMM plus bounded direct differences for repaired pairs; its
    derivative is chosen zero for coincident rows.
    """

    @staticmethod
    def forward(ctx, x):
        centered = x - x[:1]
        norm = centered.square().sum(dim=1)
        norm_sum = norm[:, None] + norm[None, :]
        squared = (norm_sum - 2 * (centered @ centered.T)).clamp_min_(0)
        squared.fill_diagonal_(0)
        # Only cancellation-susceptible pairs need direct subtraction. The
        # dimension-aware bound is an error detector, never a distance floor.
        bound = (16 + 2 * x.shape[1]) * torch.finfo(x.dtype).eps * norm_sum
        suspicious = (squared <= bound) & (norm_sum > 0)
        suspicious.fill_diagonal_(False)
        pairs = suspicious.nonzero(as_tuple=False)
        for start in range(0, pairs.shape[0], max(1, x.shape[0])):
            selected = pairs[start:start + x.shape[0]]
            delta = x[selected[:, 0]] - x[selected[:, 1]]
            squared[selected[:, 0], selected[:, 1]] = delta.square().sum(dim=1)
        distance = squared.sqrt_()
        ctx.save_for_backward(x, distance, pairs)
        return distance

    @staticmethod
    def backward(ctx, gradient):
        x, distance, pairs = ctx.saved_tensors
        centered = x - x[:1]
        positive = distance > 0
        denominator = torch.where(positive, distance, torch.ones_like(distance))
        weights = (gradient + gradient.T) / denominator
        weights = weights.masked_fill(~positive, 0)
        repaired_weights = weights[pairs[:, 0], pairs[:, 1]]
        weights[pairs[:, 0], pairs[:, 1]] = 0
        result = weights.sum(dim=1, keepdim=True) * centered - weights @ centered
        # The matrix expression can cancel for close pairs far from the anchor.
        # Repaired pairs use the same exact direct differences in backward.
        for start in range(0, pairs.shape[0], max(1, x.shape[0])):
            selected = pairs[start:start + x.shape[0]]
            delta = x[selected[:, 0]] - x[selected[:, 1]]
            contribution = repaired_weights[start:start + x.shape[0], None] * delta
            result.index_add_(0, selected[:, 0], contribution)
        return result


def pairwise_distances(x):
    """Euclidean distances; no pair subsampling or independent RKD groups."""
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 1:
        raise ValueError("Distances require nonempty [B,D] embeddings")
    with torch.autocast(device_type=x.device.type, enabled=False):
        return _PairwiseDistance.apply(x.float())


def _finite(values, addresses):
    # One compact synchronization is necessary to reject invalid data before
    # backward/step. Diagnostics remain tensors; there is no per-field .item().
    if not bool(torch.stack([torch.isfinite(value).all() for value in values]).all()):
        raise HintNumericsError("nonfinite embedding, distance or loss", addresses)


def _positive_mean(distance, mask):
    positive = mask & (distance > 0)
    count = positive.sum()
    # clamp handles the empty set without ever evaluating mean(empty) or 0/0.
    mean = distance.masked_fill(~positive, 0).sum() / count.clamp_min(1)
    return mean, count


def distance_rkd(student, target, *, addresses=None):
    """Return (loss, detached scalar diagnostics) for one complete real batch."""
    if (student.ndim != 2 or target.ndim != 2 or len(student) != len(target)
            or min(student.shape) < 1 or min(target.shape) < 1):
        raise ValueError("RKD student and teacher must have the same B rows")
    if student.device != target.device:
        raise ValueError("RKD teacher and student must be on the same device")
    with torch.autocast(device_type=student.device.type, enabled=False):
        student, target = student.float(), target.detach().float()
        zero = student[0, 0] * 0
        diagnostics = {
            "batch_lt_two": zero.detach(), "teacher_degenerate": zero.detach(),
            "student_mean_distance": zero.detach(),
            "teacher_mean_distance": zero.detach(),
        }
        if len(student) < 2:
            _finite((student, target), addresses)
            diagnostics["batch_lt_two"] = zero.detach() + 1
            return zero, diagnostics
        distances = pairwise_distances(student)
        teacher_distances = pairwise_distances(target)
        offdiagonal = ~torch.eye(len(student), dtype=torch.bool,
                                 device=student.device)
        student_mean, student_positive = _positive_mean(distances, offdiagonal)
        teacher_mean, teacher_positive = _positive_mean(teacher_distances, offdiagonal)
        diagnostics.update({
            "student_mean_distance": student_mean.detach(),
            "teacher_mean_distance": teacher_mean.detach(),
            "student_positive_pairs": student_positive.detach(),
            "teacher_positive_pairs": teacher_positive.detach(),
            "offdiagonal_pairs": offdiagonal.sum().detach(),
        })
        # One compact host transfer handles input/intermediate finite flags and
        # both policy branches. No backward/normalization/step precedes it.
        finite = torch.stack([torch.isfinite(value).all() for value in (
            student, target, distances, teacher_distances, student_mean, teacher_mean,
        )]).all()
        good, teacher_degenerate, student_degenerate = torch.stack((
            finite, teacher_mean <= MEAN_EPS, student_mean <= MEAN_EPS,
        )).detach().cpu().tolist()
        if not good:
            raise HintNumericsError("nonfinite embedding, distance or mean", addresses)
        if teacher_degenerate:
            diagnostics["teacher_degenerate"] = zero.detach() + 1
            return zero, diagnostics
        if student_degenerate:
            raise HintNumericsError("student mean distance <= 1e-12", addresses)
        loss = F.smooth_l1_loss(
            distances[offdiagonal] / student_mean,
            teacher_distances[offdiagonal] / teacher_mean,
            beta=1.0, reduction="mean",
        )
        # For finite nonnegative distances normalized by their positive mean,
        # every ratio is bounded by the number of positive pairs. Final combined
        # CE/hint/total finite validation is owned by hint_objective/the trainer.
        return loss, diagnostics


def hint_objective(model, z, y, target=None, *, mode, lambda_hint, addresses=None):
    """One encode; true labels always belong to the image recipient, even M5."""
    if not math.isfinite(lambda_hint) or lambda_hint < 0:
        raise ValueError("lambda_hint must be finite and nonnegative")
    teacher = teacher_for_mode(mode)
    if mode == "M0":
        raise ValueError("M0 has no classifier or training objective")
    if teacher is None and (lambda_hint != 0 or target is not None):
        raise ValueError("M1 consumes neither hint weight nor teacher targets")
    with torch.autocast(device_type=z.device.type, enabled=False):
        h = model.encode(z.float())
        logits = model.head(h)
        ce = F.cross_entropy(logits.float(), y, reduction="mean")
        finite_values = [h, logits, ce]
        norms = {"student_norm_mean": h.detach().norm(dim=1).mean()}
        diagnostics = {}
        if teacher is None:
            hint = h[0, 0] * 0
        else:
            if target is None or target.shape != (len(h), 256):
                raise ValueError("A ready teacher must supply [B,256] targets")
            target = target.detach().float()
            finite_values.append(target)
            norms["teacher_norm_mean"] = target.norm(dim=1).mean()
            if mode.startswith("M3-"):
                projected = model.projector(h)
                finite_values.append(projected)
                hint = (1 - F.cosine_similarity(
                    projected, target, dim=-1, eps=COSINE_EPS,
                )).mean()
                diagnostics = {
                    "projected_norm_mean": projected.detach().norm(dim=1).mean(),
                    "student_near_zero_norm":
                        (projected.norm(dim=1) <= COSINE_EPS).sum().detach(),
                    "teacher_near_zero_norm":
                        (target.norm(dim=1) <= COSINE_EPS).sum().detach(),
                }
            else:
                hint, diagnostics = distance_rkd(h, target, addresses=addresses)
        diagnostics.update(norms)
        total = ce + lambda_hint * hint
        _finite((*finite_values, hint, total, *diagnostics.values()), addresses)
        return {"logits": logits, "ce": ce, "hint": hint, "total": total,
                "diagnostics": diagnostics}
