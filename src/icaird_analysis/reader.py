"""Compare blinded field ratings and final reader contours on the selected slides."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np

from .geometry import grid_geometry
from .io import digest, read_json, sha256, write_csv, write_json
from .native_clam import ranked_order
from .qupath_reference import ReaderReference
from .reader_export import DISPLAYED_RUN, RESPONSES
from .regions import slide_regions, rank_summary
from .retrieval import REPRESENTATIONS


SEED = 20260426


def reader_fields(wsi, windows, bounds, rankings):
    """Six model maxima with patch-ID tie breaks and one disjoint control per WSI."""
    names = [r["patch_id"] for r in windows]
    if set(rankings) != set(REPRESENTATIONS) or len(names) != len(set(names)):
        raise ValueError("Each reader slide needs six rankings on the same unique patches")
    hits = defaultdict(list)
    for rep in REPRESENTATIONS:
        hits[int(rankings[rep][0])].append(f"{rep}/seed-{SEED}")
    candidates = [i for i in range(len(names)) if i not in hits]
    if not candidates:
        raise ValueError("The reader slide has no accepted control outside the six model maxima")

    def shuffle_key(phase, index):
        return digest(["doctor-qupath-v1", 20261121, phase, wsi, names[index]])

    control = min(candidates, key=lambda i: shuffle_key("control", i))
    hits[control] = []
    return [{"patch_id": names[i], "bounds_l0": list(bounds[i]),
             "role": "random_control" if i == control else "model_top",
             "runs": sorted(hits[i])} for i in sorted(hits, key=lambda i: shuffle_key("patch-order", i))]


def run(config, output):
    from icaird_slide.io import read_json as read_bound_json

    root = Path(config["analysis_output"]) / "attention"
    manifest = read_json(root / "selected_cases.json")
    seal_sha = Path(config["prediction_seal_digest"]).read_text().split()[0]
    if seal_sha != manifest["prediction_seal_sha256"]:
        raise ValueError("Reader selection differs from the seal recorded at prediction")
    seal = read_bound_json(config["prediction_seal"], expected_sha256=seal_sha)
    historical = ReaderReference(config)
    cases = historical.readings
    if (manifest["forecasts_sha256"] != seal["forecasts_sha256"] or
            set(manifest["reader"]) != {r["wsi"] for r in cases} or len(cases) != 24 or
            len({r["wsi"] for r in cases}) != 24 or len({r["case"] for r in cases}) != 24):
        raise ValueError("The reading must cover the selected 24 distinct slides from the same prediction seal")
    paired, rows, field_rows, metrics = Counter(), [], [], defaultdict(list)
    touched, defined = Counter(), Counter()
    for case in cases:
        wsi = case["wsi"]
        proof = manifest["cases"][wsi]
        if (case["S_sha256"] != proof["S_sha256"] or case["label"] != proof["label"] or
                case["frame"] != "reader-L0" or wsi != proof["wsi"]):
            raise ValueError("The reading and accepted geometry refer to different slides, classes or frames")
        windows = read_json(Path(config["test_features"]) / wsi / "windows.json")
        ids = [r["patch_id"] for r in windows]
        if (digest(windows) != proof["S_sha256"] or digest(ids) != proof["patch_ids_sha256"] or
                len(windows) != proof["n_windows"] or any(r["wsi_id"] != wsi for r in windows)):
            raise ValueError("Changed WSI geometry or window order")
        cells = grid_geometry(windows)["footprints_l0"]
        areas = [(x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in cells]
        marks = case["contours"]
        if len({r["id"] for r in marks}) != len(marks):
            raise ValueError("Contour IDs must be unique within a case")
        union, individual = slide_regions([("current", marks, None)], cells, areas)["current"]
        rankings = {}
        for rep in REPRESENTATIONS:
            model_id = f"{rep}/seed-{SEED}"
            path = root / "units" / wsi / "maps" / model_id / "raw.npy"
            if sha256(path) != proof["maps"][model_id]:
                raise ValueError(f"Raw attention does not match the selected WSI and run: {wsi}/{model_id}")
            raw = np.load(path, allow_pickle=False, mmap_mode="r")
            if raw.shape != (len(cells), 4) or raw.dtype != np.float32:
                raise ValueError("Expected four FP32 attention branches in accepted-window order")
            logits = np.asarray(raw[:, proof["label"]], np.float64)
            logits, ranks = historical.compare(wsi,model_id,proof,cells,logits,seal["source_best_sha256"][model_id])
            rankings[rep] = ranked_order(logits, ids)
            weights = np.exp(logits - logits.max())
            weights /= weights.sum()
            cutoff = np.sort(ranks)[-((len(cells) + 9) // 10)]
            top = np.flatnonzero(ranks >= cutoff)
            for contour in individual.values():
                if contour.covered > 0:
                    defined[rep] += 1
                    touched[rep] += any(contour.intersections[i] > 0 for i in top)
            val = rank_summary(union, areas, ranks, weights, top)
            if union is not None and union.covered > 0:
                values = dict(attention_mass_in_roi=val["attention_mass_in_roi"],
                              uniform_patch_mass_in_roi=val["uniform_patch_mass_in_roi"],
                              top10_area_in_roi=val["top_overlap_l0px2"] / sum(areas[i] for i in top),
                              covered_roi_area_in_top10=val["top_overlap_l0px2"] / union.covered)
                metrics[rep].append(values)
            rows.append({"case": case["case"], "model": model_id, "n_accepted": len(cells),
                         "contours": len(marks), "top10_windows": len(top), **val})
        fields = reader_fields(wsi, windows, cells, rankings)
        answers = case["patch_answers"]
        if (fields != proof["reader_fields"] or fields != historical.fields[wsi] or
                {r["patch_id"] for r in fields} != set(answers) or
                any(a not in RESPONSES for a in answers.values())):
            raise ValueError("Every distinct field must have one rating bound to the selected physical patch")
        for field in fields:
            field_rows.append({"case": case["case"], **field, "answer": answers[field["patch_id"]]})
        maximum = next(r for r in fields if DISPLAYED_RUN in r["runs"])
        control = next(r for r in fields if r["role"] == "random_control")
        paired[answers[maximum["patch_id"]], answers[control["patch_id"]]] += 1
    write_csv(output / "slide_overlap.csv", rows)
    write_json(output / "field_readings.json", field_rows)
    write_json(output / "paired_counts.json", [{"top1_answer": a, "random_answer": b, "count": paired[a, b]}
               for a in RESPONSES for b in RESPONSES])
    write_csv(output / "model_summary.csv", [
        {"model": f"{rep}/seed-{SEED}", "n_slides": len(group),
         "n_defined_individual_contours": defined[rep], "n_defined_contours_touched_by_top10": touched[rep],
         **{"mean_slide_" + k + "_pct": 100 * fmean(x[k] for x in group) for k in group[0]}}
        for rep, group in metrics.items()])
