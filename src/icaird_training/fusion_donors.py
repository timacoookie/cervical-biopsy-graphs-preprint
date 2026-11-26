"""Label-blind split-local bijection from the supplied negative-control reference."""

from __future__ import annotations

import numpy as np


def validate_donors(wsi_codes, donors):
    codes, donor = np.asarray(wsi_codes), np.asarray(donors)
    if codes.ndim != 1 or not len(codes) or codes.dtype.kind not in "iu":
        raise ValueError("Expected nonempty integer WSI codes")
    if donor.shape != codes.shape or donor.dtype.kind not in "iu":
        raise ValueError("Donors must be integer logical indices of this split")
    if np.any(donor < 0) or np.any(donor >= len(codes)):
        raise ValueError("Donor outside its split")
    counts = np.bincount(donor.astype(np.int64), minlength=len(codes))
    if np.any(counts != 1):
        raise ValueError("Donor map repeats or omits a logical row")
    if np.any(codes[donor] == codes):
        raise ValueError("Donor belongs to the recipient WSI")
    return {"rows": len(codes), "repeated_donors": 0, "missing_donors": 0,
            "same_wsi": 0}


def other_slide_permutation(wsi_codes, seed):
    """No label, ROI, prediction or metric may enter this fixed-map generator."""
    codes = np.asarray(wsi_codes)
    if codes.ndim != 1 or not len(codes) or codes.dtype.kind not in "iu":
        raise ValueError("Expected a nonempty vector of integer slide identifiers")
    _, counts = np.unique(codes, return_counts=True)
    if counts.max() * 2 > len(codes):
        raise ValueError("No complete cross-slide donor permutation exists")
    rng = np.random.Generator(np.random.PCG64(seed))
    donor = rng.permutation(len(codes))
    for row in np.flatnonzero(codes[donor] == codes):
        slide = codes[row]
        if codes[donor[row]] != slide:
            continue
        for _ in range(32):
            partner = int(rng.integers(len(codes)))
            if codes[partner] != slide and codes[donor[partner]] != slide:
                break
        else:
            candidates = np.flatnonzero((codes != slide) & (codes[donor] != slide))
            if not len(candidates):
                raise RuntimeError("Cross-slide swap invariant violated")
            partner = int(rng.choice(candidates))
        donor[row], donor[partner] = donor[partner], donor[row]
    validate_donors(codes, donor)
    return donor
