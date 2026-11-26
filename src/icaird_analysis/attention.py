"""Class-branch attention, matched seed stability and fixed-control window deletion."""
from collections import defaultdict
from itertools import combinations
import hashlib
import json
from pathlib import Path

import numpy as np

from .explanation import _seed, deletion_unit, stability_pair, summarize_pairs
from .geometry import grid_geometry, region_sequence
from .io import read_csv, read_json, write_json, digest, sha256
from .native_clam import export_statistics, equivalent, ranked_order, reduce_statistics
from .points import paired_points, summarize_points, SEEDS, PAIRS
from .retrieval import REPRESENTATIONS
from .reader import reader_fields


def select_cases(cohort, predictions, roster):
    rng = np.random.default_rng(20261114)
    doctor = []
    for label in range(4):
        for group in ("seen", "6", "8"):
            candidates = [wsi for wsi in cohort if int(roster[wsi]["label"]) == label and (roster[wsi]["site"] if roster[wsi]["site"] in {"6", "8"} else "seen") == group]
            selected = rng.permutation(sorted(candidates))[:2]
            doctor.extend(str(wsi) for wsi in selected)
    # Main illustrative pair is fixed by config before any new map exists.
    pair = ["phikon/M1", "phikon/M4-GINE-L0.3"]
    gallery = []
    left, right = (f"{value}/seed-20260426" for value in pair)
    for category in ("corrected", "worsened", "same_diagnosis"):
        choices = []
        for wsi in cohort:
            a, b = predictions[wsi].get(left), predictions[wsi].get(right)
            if a is None or b is None:
                continue
            truth = int(roster[wsi]["label"])
            match = {"corrected": a["predicted"] != truth and b["predicted"] == truth,
                     "worsened": a["predicted"] == truth and b["predicted"] != truth,
                     "same_diagnosis": a["predicted"] == b["predicted"]}[category]
            if match:
                choices.append(wsi)
        if choices:
            gallery.append({"wsi": str(rng.choice(sorted(choices))), "category": category, "pair": pair})
        else:
            gallery.append({"wsi": None, "category": category, "status": "UNAVAILABLE"})
    return doctor, gallery


def gallery_fields(wsi, rows, rankings):
    """The six-map, three-context illustration protocol."""
    rng = np.random.default_rng(_seed(wsi, "fixed_random_contexts"))
    candidates = set()
    for rank in range(len(rows)):
        candidates.update(int(order[rank]) for order in rankings)
        if len(candidates) >= min(3, len(rows)):
            break
    selected = rng.permutation(sorted(candidates))[:3].tolist()
    remaining = [i for i in range(len(rows)) if i not in selected]
    controls = rng.permutation(remaining)[:3].tolist()
    fields = []
    for role, indices in (("attention_context", selected), ("random_control", controls)):
        for index in indices:
            row = rows[index]
            cx = (row["x0_l0"] + row["x1_l0"]) / 2
            cy = (row["y0_l0"] + row["y1_l0"]) / 2
            dx, dy = 224 / row["mpp_x"], 224 / row["mpp_y"]
            fields.append({"role": role, "patch_id": row["patch_id"], "field_um": 448,
                           "bounds_l0": [cx - dx, cy - dy, cx + dx, cy + dy]})
    return fields


def analyze_slide(wsi, forecasts, truth, rows, counts, arrays, heads, adapters, config,
                  settings, device, output, *, is_reader, is_gallery):
    from icaird_slide.inference import adapt_bag
    from icaird_slide.scoring import SEEN

    selected = is_reader or is_gallery
    ids = [r["patch_id"] for r in rows]
    if ids != [r["patch_id"] for r in counts] or any(r["N"] <= 0 or not 0 <= r["T"] <= r["N"] for r in counts):
        raise ValueError("QC and accepted-window order differ")
    tissue = np.asarray([r["T"]/r["N"] for r in counts])
    if {f["S_sha256"] for f in forecasts.values()} != {digest(rows)} or {f["n_windows"] for f in forecasts.values()} != {len(rows)}:
        raise ValueError("Forecasts and geometry refer to different windows")
    geometry = grid_geometry(rows)
    label, site = truth[wsi]["label"], truth[wsi]["site"]
    meta = dict(wsi=wsi,label=label,site=site,group="seen" if site in SEEN else site)
    points, contrasts, proof = [], [], None
    units, averages, control_cache = {}, {}, {}
    map_files, rankings = {}, {}
    for encoder in ("phikon","uni"):
        base = arrays[encoder]
        for rep in [r for r in REPRESENTATIONS if r.startswith(encoder+"/")]:
            adapter = adapters[rep].to(device)
            features = adapt_bag(adapter,base,device,settings["runtime"]["adapter_batch_rows"])
            adapter.cpu()
            vectors = []
            for seed in SEEDS:
                name = f"{rep}/seed-{seed}"
                model = heads[name].to(device)
                raw, z = export_statistics(model,features,device=device)
                model.cpu()
                _,prob,_ = reduce_statistics(raw,z)
                if not equivalent(prob,forecasts[name]["probabilities"]):
                    raise ValueError(f"Reconstructed probabilities differ for {wsi}/{name}")
                vector = raw[:,label].copy()
                vectors.append(vector)
                sequence = region_sequence(ranked_order(vector,ids),geometry["neighbors"])
                unit = deletion_unit(raw,z,rows,tissue,seed=_seed(wsi,digest(sequence.tolist())),
                         settings={**config["deletion"],"label":label}, geometry=geometry,
                         sequence=sequence,control_cache=control_cache)
                units[name] = {key:unit[key] for key in ("n_windows","label","points","controls")}
                if selected and seed == SEEDS[0]:
                    folder = output/"maps"/name
                    folder.mkdir(parents=True)
                    np.save(folder/"raw.npy",raw)
                    map_files[name] = sha256(folder/"raw.npy")
                    rankings[rep] = ranked_order(vector, ids)
            three = [stability_pair(a,b,ids) for a,b in combinations(vectors,2)]
            averages[rep] = {"mean_spearman":None if any(x["spearman"] is None for x in three)
                             else float(np.mean([x["spearman"] for x in three])),
                             "mean_top10_jaccard":float(np.mean([x["top10_jaccard"] for x in three]))}
            del features
    if selected:
        proof = {"wsi": wsi, "S_sha256": digest(rows), "n_windows": len(rows), "label": label,
                 "maps": map_files, "patch_ids_sha256": digest(ids)}
        if is_reader:
            proof["reader_fields"] = reader_fields(wsi, rows, geometry["footprints_l0"], rankings)
        if is_gallery:
            proof["gallery_fields"] = gallery_fields(wsi, rows, rankings.values())
    for pair in PAIRS:
        encoder,teacher = pair.split("/")
        left,right = f"{encoder}/M1", f"{encoder}/M4-{teacher}-L0.3"
        six = [units[f"{r}/seed-{s}"] for s in SEEDS for r in (left,right)]
        for point in paired_points(six):
            points.append({**meta,"pair":pair,**point})
        for key,l in averages[left].items():
            r = averages[right][key]
            if l is not None and r is not None:
                contrasts.append({**meta,"pair":pair+"/"+key,"contrast":r-l})
    return {"meta":meta,"points":points,"stability":contrasts,"selected":proof}


def run(config, output):
    from icaird_slide.inference import load_clam, load_adapter
    from icaird_slide.bag_binding import adapter_sources, load_verified_bag
    from icaird_slide.study_v6 import admit_v6_cohort, admit_v6_metadata
    from .publication import generation, unit
    from .validate_native import validation_identity, validation_status
    from icaird_slide.scoring import _truth
    from icaird_slide.report import merge_sites
    from icaird_slide.io import read_json as read_bound_json

    settings = read_json(config["slide_method"])
    settings["native"]["repository"] = config["native_clam"]
    device = config["attention_device"]
    runs = [r for r in read_json(config["slide_runs"]) if r["representation_id"] in REPRESENTATIONS]
    prediction_file = Path(config["forecasts"])
    seal_sha = Path(config["prediction_seal_digest"]).read_text().split()[0]
    seal = read_bound_json(config["prediction_seal"], expected_sha256=seal_sha)
    predictions = defaultdict(dict)
    wanted = {r["run_id"] for r in runs}
    if len(wanted) != 18:
        raise ValueError("The six representations require three matched CLAM seeds")
    checksum = hashlib.sha256()
    with prediction_file.open("rb") as stream:
        for line in stream:
            checksum.update(line)
            row = json.loads(line)
            group = predictions[row["wsi"]]
            if row["run_id"] in group:
                raise ValueError("Duplicate slide/model prediction")
            group[row["run_id"]] = row
    if checksum.hexdigest() != seal["forecasts_sha256"]:
        raise ValueError("The neutral forecast file differs from its prediction seal")
    site_rows = read_csv(config["sites"])
    sites = {r["wsi"]:r for r in site_rows}
    if len(sites) != len(site_rows) or set(sites) != set(predictions):
        raise ValueError("Staining sites must match the sealed TEST roster")
    truth = _truth(merge_sites(read_csv(config["truth"]),sites), predictions)
    reference = read_json(config["v6_cohort"])
    checkpoints = read_json(config["v6_checkpoints"])
    cohort = admit_v6_cohort(predictions,seal,reference,checkpoints)
    native_inputs = validation_identity(read_json(config["analysis_reference"])["native_validation"],
                                        settings, runs, checkpoints, device)
    native_check = validation_status(config.get("native_validation_report"), native_inputs)
    print("Current implementation, independent VALID native check:", native_check["status"])
    if native_check["status"] == "FAIL":
        raise ValueError("The independent VALID native check failed for this implementation")
    admit_v6_metadata(truth,sites,reference)
    doctor, gallery = select_cases(cohort,predictions,truth)
    gallery_ids = {r["wsi"] for r in gallery if r["wsi"]}
    heads, adapters = {}, {}
    for run_info in runs:
        rep, run_id = run_info["representation_id"], run_info["run_id"]
        models, root = Path(config["models"]), Path(config["adapters"])
        heads[run_id] = load_clam(run_info, settings, models, "cpu", expected_sha256=seal["weights_sha256"][run_id])
        if rep not in adapters:
            adapters[rep] = load_adapter(run_info, root, "cpu", expected_sha256=seal["weights_sha256"][rep])
    files = ("attention.py","geometry.py","native_clam.py","explanation.py","points.py","statistics.py","reader.py")
    slide_src = Path(__file__).parents[1]/"icaird_slide"
    binding = {"prediction_seal":seal_sha, "truth":sha256(config["truth"]), "sites":sha256(config["sites"]),
               "deletion":config["deletion"], "device":device, "runtime":settings["runtime"],
               "source":{name:sha256(Path(__file__).with_name(name)) for name in files},
               "inference_source":{name:sha256(slide_src/name) for name in
                                   ("inference.py","model.py","bag_binding.py","study_v6.py")} | adapter_sources()}
    with generation(output,binding) as (stage, complete):
        point_rows, stability, accepted, excluded, exported = [], [], [], [], {}
        for wsi, forecasts in sorted(predictions.items()):
            bag_sha = seal["bag_bindings"][wsi]
            rows, counts, arrays, _ = load_verified_bag(config["test_features"],wsi,bag_sha)
            if (len(rows) != next(iter(forecasts.values()))["n_windows"] or
                    digest(rows) != next(iter(forecasts.values()))["S_sha256"]):
                raise ValueError(f"Verified bag and sealed forecasts differ for {wsi}")
            if not rows:
                excluded.append(wsi)
                continue
            unit_binding = {"generation":digest(binding),"wsi":wsi,"bag_sha256":bag_sha}
            with unit(stage/"units"/wsi,unit_binding) as (folder,saved):
                if complete and not saved:
                    raise ValueError("A completed analysis has lost a slide unit")
                if not saved:
                    result = analyze_slide(wsi,forecasts,truth,rows,counts,arrays,heads,adapters,config,
                                           settings,device,folder,is_reader=wsi in doctor,is_gallery=wsi in gallery_ids)
                    write_json(folder/"slide.json",result)
            if complete:
                continue
            result = read_json(stage/"units"/wsi/"slide.json")
            accepted.append(result["meta"])
            point_rows.extend(result["points"])
            stability.extend(result["stability"])
            if result["selected"]:
                exported[wsi] = result["selected"]
        if complete:
            return
        if (len(predictions),len(accepted),len(excluded)) != (801,798,3):
            raise ValueError("Published TEST coverage requires 801 slides, 798 predictions and three NO_TISSUE")
        write_json(stage/"selected_cases.json", {
            "reader": doctor, "gallery": gallery, "cases": exported,
            "prediction_seal_sha256": seal_sha,
            "forecasts_sha256": seal["forecasts_sha256"],
        })
        clusters = {r["wsi"]:r["wsi"] for r in accepted}
        write_json(stage/"deletion_points.json",summarize_points(point_rows,accepted,clusters,"WSI clusters; patient mapping unavailable"))
        write_json(stage/"stability.json",summarize_pairs({},stability,"contrast"))
        write_json(stage/"coverage.json",{"predicted":len(accepted),"NO_TISSUE":excluded,
                                          "native_validation_at_assembly":native_check})
