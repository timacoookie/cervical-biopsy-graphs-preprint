"""Four-class diagnosis metrics for training and scoring."""

import math
from itertools import groupby

import numpy as np

CLASSES = ("normal_inflammation", "low_grade", "high_grade", "malignant")


def confusion_metrics(confusion):
    matrix = np.asarray(confusion, dtype=np.float64)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    diagonal = np.diag(matrix)
    denominator = support + predicted
    f1 = np.divide(2 * diagonal, denominator, out=np.zeros(4),
                   where=denominator > 0)
    recall = np.divide(diagonal, support, out=np.zeros(4), where=support > 0)
    return f1, recall


def malignant_average_precision(rows):
    """Threshold AP with tied scores grouped, not an arbitrary ranking of ties."""
    positives = sum(row["label"] == 3 for row in rows)
    if not positives:
        return None
    ranked = sorted(((row["probabilities"][3], row["label"] == 3) for row in rows), reverse=True)
    true_positive = observed = 0
    contributions = []
    for _score, group in groupby(ranked, key=lambda item: item[0]):
        labels = [item[1] for item in group]
        gained = sum(labels)
        true_positive += gained
        observed += len(labels)
        contributions.append((gained / positives) * (true_positive / observed))
    return math.fsum(contributions)


def prediction_metrics(rows):
    """One observation per WSI; seed replicates never enter this denominator."""
    if not rows or len({row["wsi"] for row in rows}) != len(rows):
        raise ValueError("Complete VALID requires unique nonempty WSI predictions")
    matrix = [[0] * 4 for _ in range(4)]
    for row in rows:
        truth, predicted = row["label"], row["predicted"]
        if (type(truth) is not int or not 0 <= truth < 4
                or type(predicted) is not int or not 0 <= predicted < 4):
            raise ValueError(f"Saved VALID class ID is invalid: {row.get('wsi')}")
        matrix[truth][predicted] += 1
    support = [sum(row) for row in matrix]
    if any(value == 0 for value in support):
        raise ValueError("Complete four-class VALID has an absent true class")
    classes = []
    for index, name in enumerate(CLASSES):
        true_positive = matrix[index][index]
        selected = sum(matrix[truth][index] for truth in range(4))
        precision = true_positive / selected if selected else 0.0
        recall = true_positive / support[index]
        f1 = 2 * true_positive / (selected + support[index])
        classes.append({"class_id": index, "class": name, "support": support[index],
                        "precision": precision, "recall": recall, "sensitivity": recall, "f1": f1})
    losses = [row["slide_ce"] for row in rows]
    if any(type(value) not in {int, float} or not math.isfinite(value) or value < 0 for value in losses):
        raise ValueError("Saved VALID slide CE is not finite and nonnegative")
    return {"complete": True, "coverage_exactly_once": True, "observation_unit": "WSI",
            "wsis": len(rows), "class_order": list(CLASSES), "support": support,
            "confusion_matrix": matrix, "macro_f1": math.fsum(row["f1"] for row in classes) / 4,
            "slide_ce": math.fsum(losses) / len(losses),
            "balanced_accuracy": math.fsum(row["recall"] for row in classes) / 4,
            "malignant_to_normal_inflammation": matrix[3][0],
            "malignant_to_low_grade": matrix[3][1], "malignant_to_high_grade": matrix[3][2],
            "other_malignant_misses": matrix[3][1] + matrix[3][2],
            "malignant_misses": sum(matrix[3][:3]),
            "false_malignant": sum(matrix[truth][3] for truth in range(3)),
            "malignant_average_precision": malignant_average_precision(rows), "per_class": classes}
