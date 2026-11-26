"""Class-matched, different-slide donor permutation for M5."""
from numbers import Integral
from typing import Any

import numpy as np

ALGORITHM_VERSION = "m5-contiguous-wsi-rotation-v1"


class InfeasibleDonorPermutation(ValueError):
    """No complete permutation satisfies the requested constraints.

    ``class_counts`` contains every class; ``infeasible_classes`` identifies
    failures. Both contain Python scalars and can be serialized as JSON.
    No partial donor map is returned and no rows are removed or repeated.
    """

    def __init__(self, class_counts: list[dict[str, Any]]) -> None:
        self.class_counts = class_counts
        self.infeasible_classes = [
            row
            for row in class_counts
            if 2 * row["largest_wsi_count"] > row["window_count"]
        ]
        labels = [row["class_label"] for row in self.infeasible_classes]
        super().__init__(
            "Exact same-class/different-WSI permutation is infeasible for "
            f"classes {labels}: one WSI contains more than half the class."
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "error": type(self).__name__,
            "algorithm_version": ALGORITHM_VERSION,
            "reason": "largest_wsi_count_exceeds_half_class",
            "class_counts": self.class_counts,
            "infeasible_classes": self.infeasible_classes,
        }


def _integer_vector(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.dtype.kind not in "iu":
        raise TypeError(f"{name} must contain integers, not bool/float/object")
    return array


def _inputs(labels: Any, wsi: Any, split: str) -> tuple[np.ndarray, np.ndarray]:
    if split != "train":
        raise ValueError("M5 donors must come exclusively from split='train'")
    label_array = _integer_vector(labels, "labels")
    wsi_array = _integer_vector(wsi, "wsi")
    if label_array.size != wsi_array.size:
        raise ValueError("labels and wsi must have the same number of rows")
    if label_array.size == 0:
        raise ValueError("The TRAIN donor population must not be empty")
    return label_array, wsi_array


def validate_donor_map(
    labels: Any, wsi: Any, donor_map: Any, *, split: str
) -> None:
    """Raise on an invalid donor map; return None on success.

    Checks the entire population, including bijection and same-class/different-
    WSI constraints. Does not mutate inputs. It cannot detect an incorrect
    external row-ID binding or false TRAIN membership supplied by the caller.
    """
    label_array, wsi_array = _inputs(labels, wsi, split)
    donor = _integer_vector(donor_map, "donor_map")
    n = label_array.size
    if donor.size != n:
        raise ValueError("donor_map must have exactly one entry per TRAIN row")
    # Check before casting: an out-of-range uint64 must not wrap to int64.
    if np.any(donor < 0) or np.any(donor >= n):
        raise ValueError("donor_map contains an out-of-range row index")
    indices = donor.astype(np.int64, copy=False)
    if np.unique(indices).size != n:
        raise ValueError("donor_map must be a bijection, without repeated donors")
    if not np.array_equal(label_array, label_array[indices]):
        raise ValueError("Every donor must have the recipient's class")
    if np.any(wsi_array == wsi_array[indices]):
        raise ValueError("Every donor must belong to a different WSI")


def build_donor_map(
    labels: Any, wsi: Any, *, seed: int, split: str
) -> np.ndarray:
    """Return an exact int64 donor permutation over the supplied TRAIN rows.

    A full permutation exists iff each class's largest WSI group has at most
    half its rows. Shuffle contiguous WSI blocks and their internal row order;
    rotate by an offset in [largest_group, class_size - largest_group].
    Both circular displacements are at least any block's size, so no recipient
    receives a donor from its own WSI. This samples valid maps, not uniformly
    from the set of ALL valid maps.

    Uses only a private PCG64 generator. Complexity: O(N log N) time and O(N)
    storage; no adjacency matrix, repeated greedy matching, or population cap.
    Signed/unsigned integer labels and WSI IDs are opaque identifiers. The same
    seed is reproducible for the same canonical ordered rows and implementation.
    Save the actual map for resume; do not rely on row-order invariance.
    """
    label_array, wsi_array = _inputs(labels, wsi, split)
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral):
        raise TypeError("seed must be an explicit nonnegative integer")
    if seed < 0:
        raise ValueError("seed must be nonnegative")

    sorted_rows = np.lexsort((wsi_array, label_array))
    sorted_labels = label_array[sorted_rows]
    class_edges = np.concatenate(
        ([0], np.flatnonzero(sorted_labels[1:] != sorted_labels[:-1]) + 1,
         [sorted_rows.size])
    )
    plans: list[tuple[np.ndarray, np.ndarray, int]] = []
    class_counts: list[dict[str, Any]] = []
    for start, end in zip(class_edges[:-1], class_edges[1:]):
        rows = sorted_rows[start:end]
        sorted_wsi = wsi_array[rows]
        group_edges = np.concatenate(
            ([0], np.flatnonzero(sorted_wsi[1:] != sorted_wsi[:-1]) + 1,
             [rows.size])
        )
        counts = np.diff(group_edges)
        largest = int(counts.max())
        plans.append((rows, group_edges, largest))
        class_counts.append({
            "class_label": int(label_array[rows[0]]),
            "window_count": int(rows.size),
            "largest_wsi_count": largest,
            "wsi_counts": [
                {"wsi": int(sorted_wsi[left]), "window_count": int(count)}
                for left, count in zip(group_edges[:-1], counts)
            ],
        })

    if any(2 * row["largest_wsi_count"] > row["window_count"]
           for row in class_counts):
        raise InfeasibleDonorPermutation(class_counts)

    rng = np.random.Generator(np.random.PCG64(int(seed)))
    donor = np.empty(label_array.size, dtype=np.int64)
    for rows, group_edges, largest in plans:
        order = np.empty(rows.size, dtype=np.int64)
        cursor = 0
        for group in rng.permutation(group_edges.size - 1):
            block = rows[group_edges[group]:group_edges[group + 1]]
            size = block.size
            order[cursor:cursor + size] = rng.permutation(block)
            cursor += size
        offset = int(rng.integers(largest, rows.size - largest + 1))
        donor[order] = np.roll(order, -offset)
    return donor
