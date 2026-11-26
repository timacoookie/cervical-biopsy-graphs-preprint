"""Short M1 quota cycles, using the established continuous class queues."""

from __future__ import annotations

import hashlib

import numpy as np

from .quota import ClassQueue

SCHEME = "adapter-m1-proportional-quota-cycles-v1"


def _sha(values):
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<i8").tobytes()).hexdigest()


class CycleSampler:
    """Only the trainer commits a consumed batch cursor; prefetch owns no state.

    A materialized cycle and the state *after* its generation are checkpointed
    together. Resume reuses the unconsumed suffix, then these same class queues.
    """

    def __init__(self, labels, seed, batch_size):
        labels = np.asarray(labels)
        if (labels.ndim != 1 or not len(labels) or labels.dtype.kind not in "iu"
                or labels.min() < 0 or labels.max() > 3):
            raise ValueError("Expected canonical TRAIN labels 0..3")
        if type(seed) is not int or seed < 0 or type(batch_size) is not int or batch_size < 1:
            raise ValueError("Explicit nonnegative sampler seed and positive batch required")
        self.labels = labels
        self.seed, self.batch_size, self.cycle = seed, batch_size, 0
        counts = np.bincount(labels, minlength=4)
        if (counts == 0).any():
            raise ValueError("All four TRAIN classes are required")
        maximum = int(max(counts[1:3]))
        self.quotas = np.array([maximum, counts[1], counts[2], maximum], dtype=np.int64)
        if (self.quotas > counts).any():
            raise ValueError("Accepted P invariant differs: normal/malignant pools smaller than quota")
        self.cycle_length = int(self.quotas.sum())
        self.queues = [ClassQueue(np.flatnonzero(labels == c), seed=seed, class_id=c)
                       for c in range(4)]

    def next_cycle(self):
        selected = [queue.take_round(int(count))
                    for queue, count in zip(self.queues, self.quotas, strict=True)]
        offsets = np.zeros(4, dtype=np.int64)
        remaining = self.quotas.copy()
        batches = []
        rng = np.random.Generator(np.random.PCG64([self.seed, 1, 401, self.cycle]))
        while remaining.sum():
            total = int(remaining.sum())
            size = min(self.batch_size, total)
            # Hamilton rounding of remaining quotas. Integer arithmetic avoids
            # platform-dependent ties and preserves the exact final short tail.
            numerators = remaining * size
            counts = numerators // total
            extras = size - int(counts.sum())
            priority = sorted(range(4), key=lambda c: (-int(numerators[c] % total), c))
            for c in priority[:extras]:
                counts[c] += 1
            batch = np.concatenate([
                selected[c][offsets[c]:offsets[c] + counts[c]] for c in range(4)
            ])
            rng.shuffle(batch)
            if len(np.unique(batch)) != len(batch):
                raise ValueError("A quota batch repeated a physical window")
            batches.append(np.ascontiguousarray(batch, dtype="<i8"))
            offsets += counts
            remaining -= counts
        self.cycle += 1
        return batches

    def state_dict(self):
        return {"scheme": SCHEME, "seed": self.seed, "batch_size": self.batch_size,
                "cycle": self.cycle, "labels_sha256": _sha(self.labels),
                "quotas": self.quotas.tolist(),
                "queues": [{"pass_id": q.pass_id, "offset": q.offset,
                            "deferred": q.deferred, "order": q.order.copy()}
                           for q in self.queues]}

    def load_state_dict(self, state):
        expected = self.state_dict()
        for key in ("scheme", "seed", "batch_size", "labels_sha256", "quotas"):
            if state.get(key) != expected[key]:
                raise ValueError(f"Incompatible sampler state: {key}")
        if type(state.get("cycle")) is not int or state["cycle"] < 0 or len(state["queues"]) != 4:
            raise ValueError("Invalid sampler cycle/queues")
        for queue, saved in zip(self.queues, state["queues"], strict=True):
            order = np.asarray(saved["order"], dtype="<i8")
            if state["cycle"] == 0:
                valid = len(order) == 0 and saved["pass_id"] == -1 and saved["offset"] == 0
            else:
                valid = (np.array_equal(np.sort(order), queue.pool)
                         and 0 <= saved["offset"] <= len(order) and saved["pass_id"] >= 0)
            if not valid or saved["deferred"] < 0:
                raise ValueError("Invalid saved continuous class queue")
            queue.order = order.copy()
            queue.pass_id, queue.offset, queue.deferred = (
                saved["pass_id"], saved["offset"], saved["deferred"],
            )
        self.cycle = state["cycle"]
