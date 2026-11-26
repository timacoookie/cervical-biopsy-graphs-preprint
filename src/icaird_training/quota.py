"""Continuous class quotas with unique rounds and deferred wraparound addresses."""

from __future__ import annotations

import hashlib

import numpy as np

from .schema import CLASSES as LABELS
BATCH = 64  # native plan quantum

QUOTA_SCHEME = "class_quota_rotation_v1"
QUOTA_VERSION = 1
QUOTA_GENERATOR = "PCG64([seed,1,3,class_id,pass]); labels=PCG64([seed,1,4,round])"
QUOTA_ADDRESS_ORDER = (
    "canonical class pools; continuous class passes; defer current-round overlaps "
    "on wrap; shuffled round labels retain class queue order; continuous interval slices"
)


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _sha(values):
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<i8").tobytes()).hexdigest()


def quota_contract(labels):
    labels = np.asarray(labels)
    if (labels.ndim != 1 or not labels.size or labels.dtype.kind not in "iu"
            or labels.min() < 0 or labels.max() >= len(LABELS)):
        raise ValueError("Quota pools require one canonical integer class per TRAIN address")
    counts = np.bincount(labels, minlength=4).tolist()
    high = counts[2]
    quotas = [high, counts[1], high, high]
    if min(counts) < 1 or counts[1] > high or counts[0] < high or counts[3] < high:
        raise ValueError(f"Incompatible TRAIN class pools: counts={counts}; required 0<low<=high<=normal,malignant")
    return {"class_order": list(LABELS), "source_windows_by_class": counts,
            "quota_per_complete_round": quotas, "round_presentations": sum(quotas),
            "interval_presentations": BATCH * ((len(labels) + BATCH - 1) // BATCH)}


class ClassQueue:
    """A class pass visits every address once, even after a deferred wrap.

    At most one wrap occurs in a round because its quota is <= pool size.
    The new pass's overlapping addresses are stably moved behind all allowed
    addresses, never deleted. The reordered pass survives the next round.
    """

    def __init__(self, pool, *, seed, class_id, permutation=None):
        self.pool = np.ascontiguousarray(pool, dtype="<i8")
        if (self.pool.ndim != 1 or not self.pool.size or np.any(np.diff(self.pool) <= 0)
                or not _integer(seed) or not _integer(class_id) or class_id >= 4):
            raise ValueError("Class queue requires a sorted unique nonempty pool and canonical seed/class")
        self.seed, self.class_id, self.permutation = seed, class_id, permutation
        self.pass_id, self.offset, self.deferred = -1, 0, 0
        self.order = np.empty(0, dtype="<i8")

    def _new_pass(self, already):
        self.pass_id += 1
        if self.permutation is None:
            generator = np.random.Generator(np.random.PCG64([
                self.seed, QUOTA_VERSION, 3, self.class_id, self.pass_id,
            ]))
            order = generator.permutation(self.pool)
        else:
            order = np.asarray(self.permutation(self.pass_id), dtype="<i8")
        if order.shape != self.pool.shape or not np.array_equal(np.sort(order), self.pool):
            raise ValueError("Class pass must contain every pool address exactly once")
        delayed = np.isin(order, already) if len(already) else np.zeros(len(order), dtype=np.bool_)
        self.deferred += int(delayed.sum())
        self.order = np.ascontiguousarray(np.concatenate((order[~delayed], order[delayed])), dtype="<i8")
        self.offset = 0

    def take_round(self, count):
        if not _integer(count, 1) or count > len(self.pool):
            raise ValueError("One round quota must be positive and no larger than its class pool")
        if self.offset == len(self.order):
            self._new_pass(np.empty(0, dtype="<i8"))
        available = len(self.order) - self.offset
        first = self.order[self.offset:self.offset + min(count, available)].copy()
        self.offset += len(first)
        if len(first) == count:
            return first
        self._new_pass(first)
        remaining = count - len(first)
        second = self.order[:remaining].copy()
        self.offset = remaining
        return np.concatenate((first, second))

    def state(self):
        return {"class_id": self.class_id, "pass": self.pass_id, "offset": self.offset,
                "order_sha256": _sha(self.order), "deferred_addresses_total": self.deferred}


class QuotaStream:
    """Metadata-only stream; interval/VALID/readers/microbatches cannot reset it.

    A partial round is materialized ahead of its committed cursor. A compact
    replay receipt identifies that buffer and all four queue permutations.
    Restoring regenerates only metadata from seed, then compares every field.
    No global NumPy, Python or model RNG is read or changed.
    """

    def __init__(self, labels, *, seed):
        if not _integer(seed):
            raise ValueError("Quota sampler seed must be a nonnegative integer")
        self.labels = np.asarray(labels)
        self.contract = quota_contract(self.labels)
        self.seed, self.position, self.next_round = seed, 0, 0
        self.queues = [ClassQueue(np.flatnonzero(self.labels == class_id), seed=seed, class_id=class_id)
                       for class_id in range(4)]
        self.buffer = np.empty(0, dtype="<i8")
        self.buffer_position = 0
        self.window_counts = np.zeros(len(self.labels), dtype=np.int64)

    def _round(self):
        quotas = self.contract["quota_per_complete_round"]
        layout = np.repeat(np.arange(4, dtype=np.int8), quotas)
        generator = np.random.Generator(np.random.PCG64([self.seed, QUOTA_VERSION, 4, self.next_round]))
        generator.shuffle(layout)
        result = np.empty(len(layout), dtype="<i8")
        for class_id, queue in enumerate(self.queues):
            selected = queue.take_round(quotas[class_id])
            if len(np.unique(selected)) != len(selected):
                raise ValueError("Quota round repeated a window within its class")
            result[layout == class_id] = selected
        self.next_round += 1
        self.buffer, self.buffer_position = result, 0

    def _consume(self, count, destination):
        if not _integer(count):
            raise ValueError("Quota stream length must be a nonnegative integer")
        copied = 0
        while copied < count:
            if self.buffer_position == len(self.buffer):
                self._round()
            take = min(count - copied, len(self.buffer) - self.buffer_position)
            part = self.buffer[self.buffer_position:self.buffer_position + take]
            if destination is not None:
                destination[copied:copied + take] = part
            np.add.at(self.window_counts, part, 1)
            self.position += take
            self.buffer_position += take
            copied += take

    def read(self, count):
        if not _integer(count):
            raise ValueError("Quota stream length must be a nonnegative integer")
        result = np.empty(count, dtype="<i8")
        self._consume(count, result)
        return result
