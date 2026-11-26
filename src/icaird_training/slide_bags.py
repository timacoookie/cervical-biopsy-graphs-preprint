"""Describe CLAM inputs using the ordered S windows and the selected adapter."""
import csv

from icaird_slide.io import atomic_json, sha256_file
from icaird_slide.statistics import canonical_sha


def write_bag_index(folder, records, selected_adapters):
    path = folder / "bags.csv"
    fields = ("wsi", "split", "label", "encoder", "variant", "features", "n_windows",
              "ordered_keys_sha256", "features_sha256", "adapter_best_sha256")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    atomic_json(folder / "bags.ready.json", {
        "schema": "icaird-clam-bags-v1", "manifest_sha256": sha256_file(path),
        "adapter_best_sha256": selected_adapters,
    })


def population_binding(splits):
    population = {}
    for split, bags in splits.items():
        rows = [[wsi, row["label"], row["n_windows"], row["ordered_keys_sha256"]]
                for wsi, row in sorted(bags.items())]
        population[split] = {"slides": len(rows), "windows": sum(row[2] for row in rows),
                             "ordered_bags_sha256": canonical_sha(rows)}
    return population


def representation_binding(rep, splits, population, selected_best):
    """The same scientific inputs apply to every CLAM seed for a representation."""
    arrays = [[s, w, row["features_sha256"]] for s, bags in sorted(splits.items())
              for w, row in sorted(bags.items())]
    return {"representation_id": rep, "population": population,
            "adapter_best_sha256": selected_best, "ordered_arrays_sha256": canonical_sha(arrays)}
