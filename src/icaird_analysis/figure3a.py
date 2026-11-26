"""Select the three display queries and compare their rank-one TRAIN fields for Fig. 3A."""
import csv
import math

from .io import read_csv
from .retrieval import REPRESENTATIONS


def select_queries(queries_path, qc_path):
    queries = read_csv(queries_path)
    rows = set()
    keys = set()
    ordered = []
    for query in queries:
        # The original export uses "row"; the repository retrieval command uses "query_row".
        index = int(query["query_row"] if "query_row" in query else query["row"])
        key = (query["wsi"], query["patch_id"])
        if query.get("split", "valid") != "valid" or not all(key) or index < 0:
            raise ValueError(f"Invalid VALID query: {index}, {key}")
        if index in rows or key in keys:
            raise ValueError(f"Duplicate VALID query row or window: {index}, {key}")
        rows.add(index)
        keys.add(key)
        ordered.append((index, key))

    fractions = {}
    with qc_path.open(encoding="utf-8-sig", newline="") as stream:
        for qc in csv.DictReader(stream):
            key = (qc["wsi"], qc["patch_id"])
            if key not in keys:
                continue
            fraction = float(qc["tissue_fraction"])
            if key in fractions or not 0 <= fraction <= 1:
                raise ValueError(f"Duplicate or invalid tissue fraction for {key}")
            fractions[key] = fraction

    selected = []
    for order, (index, key) in enumerate(ordered, 1):
        if key not in fractions:
            raise ValueError(f"Missing query tissue fraction at position {order}: {key}")
        if fractions[key] >= 0.75:
            selected.append((order, index, key, fractions[key]))
        if len(selected) == 3:
            return selected
    raise ValueError("Fewer than three queries reached 75% usable tissue")


def figure_rows(queries_path, qc_path, neighbors_path):
    selected = select_queries(queries_path, qc_path)
    selected_ids = {index for _, index, _, _ in selected}
    neighbors = {}
    with neighbors_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["rank"] != "1" or row["representation"] not in REPRESENTATIONS:
                continue
            index = int(row["query_row"])
            if index not in selected_ids:
                continue
            key = (index, row["representation"])
            if key in neighbors or row.get("repeat") or not row["donor_wsi"] or not row["donor_patch_id"]:
                raise ValueError(f"Invalid or duplicate rank-one neighbor for {key}")
            similarity = float(row["cosine"])
            if not math.isfinite(similarity) or abs(similarity) > 1 + 1e-12:
                raise ValueError(f"Invalid cosine for {key}")
            neighbors[key] = row

    output = []
    for display, (order, index, (wsi, patch), fraction) in enumerate(selected, 1):
        for encoder in ("phikon", "uni"):
            models = [name for name in REPRESENTATIONS if name.startswith(encoder + "/")]
            missing = [model for model in models if (index, model) not in neighbors]
            if missing:
                raise ValueError(f"Missing rank-one neighbors at query {index}: {missing}")
            hits = [neighbors[index, model] for model in models]
            donor_keys = [(hit["donor_wsi"], hit["donor_patch_id"]) for hit in hits]
            if donor_keys[1] != donor_keys[2]:
                raise ValueError(f"The two M4 teachers select different fields for {encoder} at query {index}")
            label = "Same neighbor" if donor_keys[0] == donor_keys[1] else "Different neighbors"
            for model, hit in zip(models, hits, strict=True):
                output.append({
                    "display_row": display, "stored_order": order, "query_row": index,
                    "query_wsi": wsi, "query_patch": patch, "tissue_fraction": fraction,
                    "encoder_model": model, "rank": 1, "donor_wsi": hit["donor_wsi"],
                    "donor_patch": hit["donor_patch_id"], "cosine": hit["cosine"],
                    "same_different_pair": label,
                })
    return output


def write_selection(queries, qc, neighbors, stream):
    records = figure_rows(queries, qc, neighbors)
    writer = csv.DictWriter(stream, records[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
