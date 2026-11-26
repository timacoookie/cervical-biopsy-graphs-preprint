import numpy as np
SIDE = 224

def pixel_indices(points: np.ndarray, origin: np.ndarray,
                  end: np.ndarray) -> np.ndarray:
    """Half-open pixel assignment with exact boundary checks, no epsilon/clip.

    Correct the floating quotient's candidate against the actual footprint
    boundaries. The correction is an exact comparison, not a changed point.
    """
    extent = end - origin
    if (not np.isfinite(points).all() or np.any(extent <= 0)
            or np.any(points < origin) or np.any(points >= end)):
        raise ValueError("QC query is outside its saved half-open target window")
    index = np.floor((points - origin) / extent * SIDE).astype(np.int64)
    step = extent / SIDE
    left = origin + index * step
    index -= (points < left).astype(np.int64)
    right = origin + (index + 1) * step
    index += (points >= right).astype(np.int64)
    if np.any(index < 0) or np.any(index >= SIDE):
        raise ValueError("QC pixel index is outside map; clipping is forbidden")
    if (np.any(points < origin + index * step)
            or np.any(points >= origin + (index + 1) * step)):
        raise ValueError("QC pixel membership disagrees with saved pixel footprints")
    return index
