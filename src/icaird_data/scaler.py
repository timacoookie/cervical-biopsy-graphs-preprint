"""Pooled population moments of the TRAIN nuclei in P."""
from __future__ import annotations
import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import polars as pl

from .dataset import publication, read_csv, require_stage, source_identity, write_json
from .summaries import MORPHOMETRY

@dataclass
class Moments:
    """Pooled node-record moments, ddof=0; missing records stay in denominators."""

    count: int = 0
    missing: int = 0
    nonfinite: int = 0
    mean: float = 0.0
    m2: float = 0.0
    minimum: float = math.inf
    maximum: float = -math.inf

    def update(self, values: np.ndarray | Iterable[float]) -> None:
        array = np.asarray(values, dtype=np.float64).reshape(-1)
        self.missing += int(np.count_nonzero(np.isnan(array)))
        self.nonfinite += int(np.count_nonzero(np.isinf(array)))
        finite = array[np.isfinite(array)]
        if not len(finite):
            return
        mean = float(np.mean(finite, dtype=np.float64))
        delta = finite - mean
        self.merge(Moments(count=len(finite), mean=mean,
                           m2=float(np.dot(delta, delta)),
                           minimum=float(finite.min()), maximum=float(finite.max())))

    def merge(self, other: Moments) -> None:
        self.missing += other.missing
        self.nonfinite += other.nonfinite
        if not other.count:
            return
        combined = self.count + other.count
        delta = other.mean - self.mean
        self.m2 += other.m2 + delta * delta * self.count * other.count / combined
        self.mean += delta * other.count / combined
        self.count = combined
        self.minimum = min(self.minimum, other.minimum)
        self.maximum = max(self.maximum, other.maximum)

    def to_dict(self) -> dict:
        std = math.sqrt(max(0.0, self.m2 / self.count)) if self.count else None
        return {"count": self.count, "missing": self.missing,
                "nonfinite": self.nonfinite,
                "total_records": self.count + self.missing + self.nonfinite,
                "mean": self.mean if self.count else None, "std": std, "ddof": 0,
                "min": self.minimum if self.count else None,
                "max": self.maximum if self.count else None,
                "m2": self.m2, "zero_std": std == 0 if std is not None else None}

    @classmethod
    def from_dict(cls, value: dict) -> Moments:
        return cls(count=int(value["count"]), missing=int(value["missing"]),
                   nonfinite=int(value["nonfinite"]),
                   mean=float(value["mean"] or 0.0), m2=float(value["m2"]),
                   minimum=float(value["min"]) if value["min"] is not None else math.inf,
                   maximum=float(value["max"]) if value["max"] is not None else -math.inf)


def train_scaler(features: dict[str, Moments], *, fit_split: str = "train") -> dict:
    if fit_split != "train":
        raise ValueError("node scaler can only fit on train")
    parameters = {name: moments.to_dict() for name, moments in features.items()}
    findings = []
    for name, value in parameters.items():
        if not value["count"]:
            findings.append({"feature": name, "reason": "no_finite_train_records"})
        elif value["zero_std"]:
            findings.append({"feature": name, "reason": "zero_train_std"})
        if value["nonfinite"] or value["missing"]:
            findings.append({"feature": name, "reason": "missing_or_nonfinite",
                             "missing": value["missing"], "nonfinite": value["nonfinite"]})
    return {"fit_split": "train", "unit_of_count": "eligible_P_node_record",
            "repeated_uid_occurrences": "counted_as_producer_records_not_deduplicated",
            "weighting": "pooled_unweighted_records", "ddof": 0,
            "transform": "(x-mean)/std; no_log_clip_winsorize_or_epsilon",
            "features": parameters, "findings": findings}



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    directory = args.root
    index = require_stage(directory, "index")
    slides = [r for r in read_csv(directory / "slides.csv")
              if r["split"] == "train" and r["image_status"] == "INCLUDED"]
    sources = [directory / "train" / row["slide_id"] for row in slides]
    bindings = [require_stage(p, "pairs") for p in sources]
    with publication(directory, "fit_scaler", [index, bindings, source_identity("fit_scaler")]) as temp:
        if temp is None:
            return
        moments = {name: Moments() for name in MORPHOMETRY}
        for p in sources:
            frame = pl.read_parquet(p / "nodes.parquet", columns=list(MORPHOMETRY))
            for name, accumulator in moments.items():
                accumulator.update(frame[name].to_numpy())
        scaler = train_scaler(moments)
        if scaler["findings"]:
            raise ValueError(f"Invalid TRAIN node population: {scaler['findings']}")
        features = scaler["features"]
        write_json(temp / "scaler_from_train.json", {
            "features": list(MORPHOMETRY), "mean": [features[n]["mean"] for n in MORPHOMETRY],
            "scale": [features[n]["std"] for n in MORPHOMETRY],
            "count": features[MORPHOMETRY[0]]["count"], "ddof": 0,
        })


if __name__ == "__main__":
    main()
