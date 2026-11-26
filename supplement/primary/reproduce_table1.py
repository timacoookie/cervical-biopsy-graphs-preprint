"""Reproduce Table 1 from primary_predictions.csv. Requires Python and NumPy.

Usage: python reproduce_table1.py
Class codes 0–3 are normal/inflammation, low grade, high grade and malignant.
Each slide has 18 predicted class columns, one per encoder, adapter and seed.
M4 uses lambda 0.3. The neutral slide_index preserves the frozen resampling
order. The three rows with all predictions blank remain on the coverage roster.
"""
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np

SEEDS = (20260426, 20260427, 20260428)
ENCODERS = ("phikon", "uni")
MODELS = ("M1", "M4-GINE", "M4-TC")
DRAWS = 20_000
DRAW_HASH = "7bd6419ecde36b0622542d06323fe26f7447f455bcc7a03d852f0a6432c33588"


def load_roster(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: int(row["slide_index"]))
    if len(rows) != 801 or len({row["slide_index"] for row in rows}) != 801:
        raise ValueError("Expected 801 distinct official test slides")
    columns = [f"{enc}_{model}_{seed}" for enc in ENCODERS for model in MODELS for seed in SEEDS]
    complete = []
    for row in rows:
        available = sum(row[c] != "" for c in columns)
        if available == len(columns):
            complete.append(row)
        elif available:
            raise ValueError("Partial set of primary predictions on a slide")
    truth = np.asarray([int(r["truth"]) for r in complete])
    preparation = np.asarray([int(r["preparation_group"]) for r in complete])
    predicted = np.asarray([[int(r[c]) for c in columns] for r in complete])
    if (len(truth) != 798 or not np.isin(predicted, range(4)).all()
            or not np.array_equal(np.bincount(truth), [190, 234, 208, 166])):
        raise ValueError("Unexpected primary cohort or class code")
    return truth, preparation, predicted


def replicate_scores(weights, events, support):
    # Stratification fixes the support of each true class in every draw.
    counts = (weights @ events).reshape(len(weights), 8, len(ENCODERS), len(MODELS), len(SEEDS))
    predicted_support = counts[:, :4]
    true_positive = counts[:, 4:]
    class_f1 = 2.0 * true_positive / (predicted_support + support[None, :, None, None, None])
    return class_f1.mean(axis=1).mean(axis=-1)


def compute(truth, preparation, predicted):
    strata = [np.flatnonzero((truth == y) & (preparation == s))
              for y, s in sorted(set(zip(truth.tolist(), preparation.tolist())))]
    probs = [np.full(len(ids), 1.0 / len(ids)) for ids in strata]
    hits = [predicted == c for c in range(4)]
    correct = [hits[c] & (truth[:, None] == c) for c in range(4)]
    events = np.column_stack(hits + correct).astype(np.float64)
    support = np.bincount(truth, minlength=4)
    original = replicate_scores(np.ones((1, len(truth))), events, support)[0]
    rng = np.random.Generator(np.random.PCG64(20261109))
    digest = hashlib.sha256()
    replicates = np.empty((DRAWS, len(ENCODERS), len(MODELS)))
    for start in range(0, DRAWS, 500):
        weights = np.empty((min(500, DRAWS - start), len(truth)), dtype="<i4")
        for row in weights:
            for indices, p in zip(strata, probs):
                row[indices] = rng.multinomial(len(indices), p)
        digest.update(weights.tobytes())
        replicates[start:start + len(weights)] = replicate_scores(weights, events, support)
    if digest.hexdigest() != DRAW_HASH:
        raise RuntimeError("Resampling draws differ from the recorded primary analysis")
    return original, replicates


def main():
    original, replicates = compute(*load_roster(Path(__file__).with_name("primary_predictions.csv")))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["encoder", "teacher", "M1_macro_F1", "M4_macro_F1", "delta_pp", "lower98.75_pp", "upper98.75_pp"])
    for e, encoder in enumerate(ENCODERS):
        for m, teacher in enumerate(("GINE", "TransformerConv"), 1):
            delta = 100 * (replicates[:, e, m] - replicates[:, e, 0])
            lower, upper = np.quantile(delta, [0.00625, 0.99375], method="linear")
            writer.writerow([encoder, teacher, original[e, 0], original[e, m],
                             100 * (original[e, m] - original[e, 0]), lower, upper])


if __name__ == "__main__":
    main()
