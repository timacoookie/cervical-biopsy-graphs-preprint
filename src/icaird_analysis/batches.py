"""Shared resident tensors and bounded reusable pinned transfer buffers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor


class TensorBatchSource:
    """Dense aligned cache consumer; no joins, Parquet or encoders in epochs.

    ``shared`` permits concurrent fits to reuse the same resident X/Y/mask.
    Pinned buffers are allocated once per iterator and recycled after their
    transfer event. Their number is the measured prefetch setting.
    """

    def __init__(self, data: dict, scheme: str, profile: dict, *, shared=None):
        import numpy as np
        import torch

        self.data = data
        self.profile = profile
        self.n = len(data["X"])
        self.weights = data["training_weights"].get(scheme)
        if self.weights is None:
            if data["training_weights"] or data.get("split") == "train":
                raise ValueError(f"Missing train weight scheme: {scheme}")
            self.weights = np.ones(self.n, dtype=np.float32)
        self.device = torch.device("cuda")
        self.shared = shared
        self.device_weights = None
        self._closed = False
        self._buffers = {}
        workers = profile["loader_workers"]
        self._executor = ThreadPoolExecutor(max_workers=workers) if workers else None
        if profile["data_residency"] == "resident":
            if shared is None:
                self.shared = {
                    "X": torch.as_tensor(np.asarray(data["X"]), device="cuda"),
                    "Y": torch.as_tensor(np.asarray(data["Y_scaled"]), device="cuda"),
                    "mask": torch.as_tensor(np.asarray(data["mask"]), device="cuda"),
                }
            self.device_weights = torch.as_tensor(
                np.asarray(self.weights), dtype=torch.float32, device="cuda",
            )

    def __len__(self):
        return self.n

    def iter_batches(self, order, microbatch: int):
        import numpy as np
        import torch

        if self._closed:
            raise RuntimeError("Cannot read a closed tensor batch source")
        if microbatch < 1:
            raise ValueError("Microbatch must be positive")
        if self.shared is not None:
            indices = torch.as_tensor(order, dtype=torch.int64, device="cuda")
            for begin in range(0, len(indices), microbatch):
                chosen = indices[begin:begin + microbatch]
                yield (self.shared["X"][chosen], self.shared["Y"][chosen],
                       self.device_weights[chosen], self.shared["mask"][chosen])
            return
        order = np.asarray(order, dtype=np.int64)
        depth = self.profile["prefetch"]
        if depth < 1:
            raise ValueError("Prefetch must be positive")
        buffers = self._buffers.setdefault(microbatch, [])
        for _ in range(depth - len(buffers)):
            tensors = (
                torch.empty((microbatch, self.data["X"].shape[1]),
                            dtype=torch.float32, pin_memory=True),
                torch.empty((microbatch, self.data["Y_scaled"].shape[1]),
                            dtype=torch.float32, pin_memory=True),
                torch.empty(microbatch, dtype=torch.float32, pin_memory=True),
                torch.empty((microbatch, self.data["mask"].shape[1]),
                            dtype=torch.bool, pin_memory=True),
            )
            buffers.append({"tensors": tensors, "event": None, "future": None})
        executor = self._executor

        def gather(slot, chosen):
            if slot["event"] is not None:
                slot["event"].synchronize()
            count = len(chosen)
            arrays = (self.data["X"], self.data["Y_scaled"], self.weights,
                      self.data["mask"])
            for destination, original in zip(slot["tensors"], arrays, strict=True):
                # Assignment casts the float64 weight vector without a full copy.
                destination[:count].numpy()[...] = original[chosen]
            return count

        def submit(index):
            slot = buffers[index % depth]
            chosen = order[index * microbatch:(index + 1) * microbatch]
            if executor:
                slot["future"] = executor.submit(gather, slot, chosen)
            else:
                slot["count"] = gather(slot, chosen)

        total = (len(order) + microbatch - 1) // microbatch
        try:
            for index in range(min(depth, total)):
                submit(index)
            for index in range(total):
                slot = buffers[index % depth]
                count = (slot["future"].result() if executor else slot["count"])
                batch = tuple(tensor[:count].to("cuda", non_blocking=True)
                              for tensor in slot["tensors"])
                slot["event"] = torch.cuda.Event()
                slot["event"].record()
                yield batch
                if index + depth < total:
                    submit(index + depth)
        finally:
            # No worker may retain a buffer when this iterator is abandoned.
            for slot in buffers:
                if slot["future"] is not None:
                    slot["future"].result()

    def prediction_batches(self, batch_size: int):
        import numpy as np

        order = np.arange(self.n, dtype=np.int64)
        start = 0
        for x, _, _, _ in self.iter_batches(order, batch_size):
            yield start, x
            start += len(x)

    def close(self):
        """Drop this owner's references without modifying borrowed tensor maps."""
        if self._closed:
            return
        try:
            if self._executor:
                self._executor.shutdown(wait=True)
            for buffers in self._buffers.values():
                for slot in buffers:
                    if slot["event"] is not None:
                        slot["event"].synchronize()
        finally:
            self._executor = None
            self._buffers.clear()
            # Other sources can still borrow this dictionary. Clearing the
            # dictionary itself would invalidate their live CUDA tensors.
            self.shared = None
            self.device_weights = None
            self.data = None
            self.weights = None
            self._closed = True
