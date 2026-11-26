"""Unweighted full-TRAIN population moments."""
import numpy as np

def streaming_scale(array, *, block_rows=8192, floor=1e-6):
    """Unweighted full-TRAIN FP64 population moments; Chan merges avoid cancellation."""
    if array.ndim != 2 or not len(array):
        raise ValueError("Scaler requires a nonempty full TRAIN matrix")
    count = 0
    mean, m2 = np.zeros(array.shape[1]), np.zeros(array.shape[1])
    for start in range(0, len(array), block_rows):
        values = np.asarray(array[start:start + block_rows], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite feature before TRAIN scaling")
        batch_mean = values.mean(axis=0)
        batch_m2 = np.square(values - batch_mean).sum(axis=0)
        total = count + len(values)
        delta = batch_mean - mean
        m2 += batch_m2 + delta * delta * (count * len(values) / total)
        mean += delta * (len(values) / total)
        count = total
    scale = np.sqrt(np.maximum(m2 / count, 0))
    replaced = scale < floor
    scale[replaced] = 1
    return {"mean": mean.tolist(), "scale": scale.tolist(), "rows": count,
            "dtype": "float64", "ddof": 0, "fit_split": "train",
            "floor": floor, "replaced_columns": np.flatnonzero(replaced).tolist()}
