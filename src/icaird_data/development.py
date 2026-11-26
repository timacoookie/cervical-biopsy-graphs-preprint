"""Prepare ordered TRAIN/VALID windows, S bags, nuclear pairs and graph tensors."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path, PureWindowsPath

import numpy as np
import polars as pl

from .dataset import (CONFIGS, load_json, make_index, publication, read_csv, require_stage,
                      source_identity, write_json)
from .identity import file_sha, file_stat, payload
from .summaries import MORPHOMETRY, SUMMARY_COLUMNS


S_SCHEMA = {
    "slide_id": pl.String, "slide_category": pl.String, "split": pl.String, "patch_id": pl.String,
    "ordinal": pl.UInt64, "s_index": pl.Int64, "grid_row": pl.Int64, "grid_col": pl.Int64,
    **{key: pl.Float64 for key in ("x0_l0", "y0_l0", "x1_l0", "y1_l0", "mpp_x", "mpp_y")},
    **{key: pl.Int64 for key in ("wsi_width_l0", "wsi_height_l0", "T", "A", "B", "N")},
    "local_label": pl.String, "mixed": pl.Boolean, "local_eligible": pl.Boolean,
    "tissue_area_um2": pl.Float64, "density_area_um2": pl.Float64,
}

P_SCHEMA = {**S_SCHEMA, "N_pair": pl.UInt64, "N_density": pl.UInt64,
            **{name: pl.Float64 for name in SUMMARY_COLUMNS}}
NODE_SCHEMA = {"patch_id": pl.String, "record_uid": pl.String, "record_ordinal": pl.UInt64,
               **{key: pl.Float64 for key in (*MORPHOMETRY, "midpoint_x_um", "midpoint_y_um")}}


def exported_path(root, recorded, folder):
    path = Path(recorded.replace(chr(92), "/"))
    if path.is_absolute() or PureWindowsPath(recorded).is_absolute():
        return root / folder / path.name
    return root / path


def prepare_windows(temp, slide, wsi, annotation, mask, report, study, model, batch):
    from .contours import read_rois
    from .isyntax_geometry import ISyntaxGeometryReader
    from .local import LocalLabeler
    from .qc import map_output, prepare_context, qc_gate
    from .selection import select_geometry
    from .tissue_grid import load_tissue

    split, sid = slide["split"], slide["slide_id"]
    accepted = []
    with ISyntaxGeometryReader(wsi) as reader, (temp / "qc_map.u8").open("wb") as maps:
        metadata = reader.metadata()
        rois, _, _, problems = read_rois(annotation, sid)
        tissue, receipt = load_tissue(mask, report, metadata, sid, split=split)
        rows, roi = select_geometry(
            {"slide_id": sid, "category": slide["slide_category"], "split": split, "wsi_path": str(wsi)},
            metadata, rois, tissue, receipt, {**study["selection"], "allowed_splits": [split]},
            input_issues=problems,
        )
        labeler = LocalLabeler(roi)
        for start in range(0, len(rows), batch):
            portion = rows[start:start + batch]
            predictions = model.infer_batch([prepare_context(reader, r)[0] for r in portion])
            for row, classes in zip(portion, predictions, strict=True):
                mapped, support, info = map_output(classes, row)
                counts = info["counts"]
                gate = qc_gate(counts)
                if not gate["qc_pass"]:
                    continue
                local = labeler.derive(row, mapped, support, counts=counts, gate=gate)
                label = local["local_label"]
                density_area = (local["tissue_area_um2"] if slide["slide_category"] == "normal_inflammation"
                                else local["tissue_roi_category_areas_um2"].get(label))
                record = {**row, **counts, "ordinal": row["candidate_ordinal"], "s_index": len(accepted),
                          "B": counts["background"], "local_label": label, "mixed": local["mixed"],
                          "local_eligible": local["local_label_eligible"],
                          "tissue_area_um2": local["tissue_area_um2"], "density_area_um2": density_area}
                accepted.append({k: record[k] for k in S_SCHEMA})
                mapped.tofile(maps)
    write_json(temp / "roi.json", roi)
    pl.DataFrame(accepted, schema=S_SCHEMA).write_parquet(temp / "s.parquet")


def embeddings(temp, directory, wsi, encoders, batch):
    from .target_rgb import TargetRGBReader
    rows = pl.read_parquet(directory / "s.parquet").to_dicts()
    results = {
        k: np.lib.format.open_memmap(temp / (k + ".npy"), mode="w+", dtype=np.float32,
                                     shape=(len(rows), 1024)) for k in encoders
    }
    with TargetRGBReader(wsi) as reader:
        for start in range(0, len(rows), batch):
            portion = rows[start:start + batch]
            rgb = reader.read_batch(portion)
            for k, model in encoders.items():
                results[k][start:start + len(portion)] = model.encode(rgb.patch_ids, rgb.images).features
    for array in results.values():
        array.flush()


def qc_maps(directory, n_windows):
    path = directory / "qc_map.u8"
    if path.stat().st_size != n_windows * 224 * 224:
        raise ValueError("QC map count differs from the image manifest")
    if n_windows == 0:
        return np.empty((0, 224, 224), dtype=np.uint8)
    return np.memmap(path, dtype=np.uint8, mode="r", shape=(n_windows, 224, 224))


def nuclear_pairs(temp, directory, slide, csv_path, study, names, verified_source):
    from .geometry import ROIIndex
    from .kernel import prepare_pairs
    from .parser import parse_csv
    from .pixel_index import pixel_indices

    windows = pl.read_parquet(directory / "s.parquet")
    outcome = slide["halo_status"]
    if outcome == "ERROR" and len(windows) != 7961:
        raise ValueError("Unknown VALID source no longer corresponds to 7961 windows")
    if not len(windows) or outcome in {"EMPTY_SOURCE", "ERROR"}:
        pl.DataFrame(schema=P_SCHEMA).write_parquet(temp / "p.parquet")
        pl.DataFrame(schema=NODE_SCHEMA).write_parquet(temp / "nodes.parquet")
        write_json(temp / "pair_counts.json", {"status": outcome,
                   "known_P": None if outcome == "ERROR" else 0, "S": len(windows)})
        return
    maps = qc_maps(directory, len(windows))
    columns = windows.with_columns(*[pl.col(f"{a}{i}_l0").alias(f"{a}{i}") for a in "xy" for i in (0, 1)])
    raw, receipt = parse_csv(csv_path, verified_source=verified_source)

    def sample_tissue(assigned):
        coords = [pixel_indices(assigned[f"midpoint_{a}_l0"].to_numpy(),
                                assigned[f"{a}0"].to_numpy(), assigned[f"{a}1"].to_numpy())
                  for a in "xy"]
        # Outside support, map_classes may still return tissue. Reconstruct the
        # same pixel-centre support check used by real_pixel_mask.
        x, y = coords
        support = np.ones(len(assigned), dtype=bool)
        for axis, ids, extent in (("x", x, "wsi_width_l0"), ("y", y, "wsi_height_l0")):
            origin = assigned[f"{axis}0"].to_numpy()
            end = assigned[f"{axis}1"].to_numpy()
            centers = origin + (ids + 0.5) * (end - origin) / 224
            support &= (centers >= 0) & (centers < assigned[extent].to_numpy())
        return (maps[assigned["s_index"].to_numpy(), y, x] == 1) & support

    result = prepare_pairs(
        raw, names, columns, ROIIndex.from_document(load_json(directory / "roi.json")), sample_tissue,
        slide_category=slide["slide_category"], csv_sha256=receipt["source_sha256"],
        mpp_x=windows["mpp_x"][0], mpp_y=windows["mpp_y"][0], halo_to_reader_l0=[1, 0, 0, 0, 1, 0],
    )
    pairs = result.windows.filter(pl.col("is_P")).select(list(P_SCHEMA))
    original = len(pairs)
    for ex in study["exclude_from_p"]:
        if ex["index_row"] != int(slide["index_row"]):
            continue
        match = (pl.col("grid_row") == ex["grid_row"]) & (pl.col("grid_col") == ex["grid_col"])
        actual = pairs.filter(match).select("N_pair", "N_density").rows()
        if actual != [(ex["N_pair"], ex["N_density"])] or ex["split"] != slide["split"]:
            raise ValueError("Frozen exclusion differs from the measured pre-exclusion window")
        pairs = pairs.filter(~match)
    nodes = result.objects.join(pairs.select("patch_id"), on="patch_id", how="semi").sort("ordinal", "record_ordinal")
    nodes.select(list(NODE_SCHEMA)).write_parquet(temp / "nodes.parquet")
    pairs.write_parquet(temp / "p.parquet")
    write_json(temp / "pair_counts.json", {"status": "COMPLETE", "S": len(windows),
               "known_P_before_exclusions": original, "known_P": len(pairs), "nodes": len(nodes)})


def make_graphs(temp, directory):
    from .graphs import build_candidates, diagnose_edges, retained_mask
    from .graph_binding import graph_digest
    from .qc_geometry import real_pixel_mask

    pairs = pl.read_parquet(directory / "p.parquet")
    nodes = pl.read_parquet(directory / "nodes.parquet")
    counts = pairs["N_pair"].to_numpy().astype(np.int64)
    node_ptr = np.r_[0, np.cumsum(counts)]
    if node_ptr[-1] != len(nodes):
        raise ValueError("P and node counts disagree")
    maps = qc_maps(directory, pl.scan_parquet(directory / "s.parquet").select(pl.len()).collect().item())
    features = nodes.select(MORPHOMETRY).to_numpy().astype(np.float64, copy=False)
    xy = nodes.select("midpoint_x_um", "midpoint_y_um").to_numpy()
    ordinals = nodes["record_ordinal"].to_numpy().astype(np.int64)
    edge_ptr = [0]
    uid_prefix = nodes["record_uid"][0].rsplit(":", 1)[0] if len(nodes) else ""
    graph_keys = pairs["patch_id"].to_numpy().astype(str)
    signatures = []
    with (temp / "edge_bytes").open("wb") as indices, (temp / "attr_bytes").open("wb") as attrs:
        for i, row in enumerate(pairs.iter_rows(named=True)):
            s, e = node_ptr[i:i + 2]
            block = nodes.slice(int(s), int(e - s))
            if (len(block) < 10 or block["patch_id"].n_unique() != 1 or block["patch_id"][0] != row["patch_id"]
                    or np.any(np.diff(ordinals[s:e]) <= 0)):
                raise ValueError("Ordered HALO records differ from the P window")
            mpp = np.array([row["mpp_x"], row["mpp_y"]])
            origin = np.array([row["x0_l0"], row["y0_l0"]])
            end = np.array([row["x1_l0"], row["y1_l0"]])
            local = xy[s:e] - origin * mpp
            ids = block["record_uid"].to_list()
            if ids != [f"{uid_prefix}:{j}" for j in ordinals[s:e]]:
                raise ValueError("Ordered graph node IDs differ from the HALO source and row ordinals")
            graph, edges, lengths = build_candidates(local, ids)
            if graph.status != "COMPLETE":
                raise ValueError(f"{row['patch_id']}: {graph.reason}")
            context = {"mapped": maps[row["s_index"]], "support": real_pixel_mask(row),
                       "raster_origin_um": [0.0, 0.0], "raster_end_um": (end - origin) * mpp}
            bg = diagnose_edges(local, edges, context, buffer_bytes=8 * 1024**2)
            keep = retained_mask(lengths, bg)
            accepted = edges[keep]
            arcs = np.concatenate((accepted, accepted[:, ::-1])).astype(np.int64, copy=False)
            weights = (np.tile(lengths[keep], 2) / 112.0).astype(np.float32).reshape(-1, 1)
            signatures.append(graph_digest(row["patch_id"], uid_prefix, ordinals[s:e],
                                           features[s:e], arcs.T, weights))
            arcs.tofile(indices)
            weights.tofile(attrs)
            edge_ptr.append(edge_ptr[-1] + 2 * len(accepted))
    n_edges = edge_ptr[-1]
    if n_edges:
        edges = np.memmap(temp / "edge_bytes", mode="r", dtype=np.int64, shape=(n_edges, 2)).T
        attrs = np.memmap(temp / "attr_bytes", mode="r", dtype=np.float32, shape=(n_edges, 1))
    else:
        edges, attrs = np.empty((2, 0), np.int64), np.empty((0, 1), np.float32)
    np.savez(temp / "graph.npz", node_ptr=node_ptr, edge_ptr=np.asarray(edge_ptr, dtype=np.int64),
             features_raw=features, edge_index=edges, edge_attr=attrs,
             patch_id=graph_keys, node_uid_prefix=uid_prefix, node_ordinal=ordinals,
             graph_sha256=np.asarray(signatures, dtype="U64"))
    (temp / "edge_bytes").unlink()
    (temp / "attr_bytes").unlink()


def versions(stage):
    names = {
        "windows": ("numpy", "Pillow", "pyisyntax", "polars", "shapely"),
        "embeddings": ("numpy", "Pillow", "pyisyntax", "polars", "torch", "torchvision",
                       "timm", "transformers", "safetensors"),
        "pairs": ("numpy", "scipy", "polars", "shapely"),
        "graphs": ("numpy", "scipy", "polars"),
    }[stage]
    result = {}
    for name in names:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            pass
    return result


def run(stack):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("index", "windows", "embeddings", "pairs", "graphs"))
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "valid"))
    parser.add_argument("--slide-id", help="Process one included slide in the requested split")
    parser.add_argument("--qc-python", type=Path, help="Python executable from the GrandQC environment")
    parser.add_argument("--batch-size", type=int, help="Windows per QC or encoder forward")
    args = parser.parse_args()
    config = {k: (args.paths.resolve().parent / v).resolve() for k, v in load_json(args.paths).items()}
    root = config["output"]
    study = load_json(CONFIGS / "data_study.json")
    functions = {"index": (make_index, read_csv), "windows": (prepare_windows, exported_path),
                 "embeddings": (embeddings,), "pairs": (nuclear_pairs, qc_maps),
                 "graphs": (make_graphs, qc_maps)}
    code = source_identity(args.stage, *functions[args.stage])
    if args.stage == "index":
        make_index(config, root, code)
        return
    base = [require_stage(root, "index"), code, versions(args.stage)]
    slides = [r for r in read_csv(root / "slides.csv") if r["image_status"] == "INCLUDED"
              and (args.split is None or r["split"] == args.split)
              and (args.slide_id is None or r["slide_id"] == args.slide_id)]
    if not slides:
        parser.error("No included TRAIN/VALID slide meets this selection")
    batch = args.batch_size if args.batch_size is not None else (32 if args.stage == "windows" else 128)
    if batch < 1:
        parser.error("Batch size must be positive")
    if args.stage == "windows":
        from .qc_worker import open_worker
        if args.qc_python is None:
            parser.error("windows requires --qc-python")
        mask_rows = {}
        for split in sorted({r["split"] for r in slides}):
            path = config[split + "_tissue_manifest"]
            for item in read_csv(path):
                if item["split"] != split or item["slide_id"] in mask_rows:
                    raise ValueError("Unexpected split or duplicate slide in tissue manifest")
                mask_rows[item["slide_id"]] = item
        qc = stack.enter_context(open_worker(args.qc_python.resolve(), config["grandqc_weights"]))
        base += [batch, qc.versions, file_sha(config["grandqc_weights"]), study["selection"], str(S_SCHEMA)]
    elif args.stage == "embeddings":
        from .encoders import load_encoder
        encoders = {k: load_encoder(k, config[k + "_snapshot"]) for k in ("phikon", "uni")}
        base += [batch, {k: {field: v.identity[field] for field in ("revision", "sha256", "config_sha256")}
                         for k, v in encoders.items()}]
    elif args.stage == "pairs":
        names = load_json(CONFIGS / "data_halo_names.json")
        base += [names, str(P_SCHEMA), str(NODE_SCHEMA)]
    for slide in slides:
        sid, split = slide["slide_id"], slide["split"]
        directory = root / split / sid
        wsi = config["index"].parent / "slides" / slide["slide"]
        binding = [*base, slide]
        if args.stage == "windows":
            annotation = config["index"].parent / "annotations" / slide["annotation"]
            m = mask_rows[sid]
            if m["tissue_export_status"] not in {"geojson_ok", "geojson_existing"}:
                raise ValueError(f"Missing accepted tissue contour for {sid}")
            mask_root = config[split + "_tissue_manifest"].parent
            mask = exported_path(mask_root, m["tissue_geojson_path"], "tissue_geojson")
            report = exported_path(mask_root, m["per_slide_report_path"], "per_slide_reports")
            image_stamp = file_stat(wsi)
            image = payload(wsi)
            binding += [image, file_sha(annotation), file_sha(mask), file_sha(report)]
        else:
            binding.append(require_stage(directory, "windows"))
        if args.stage == "pairs":
            binding.append([r for r in study["exclude_from_p"] if r["index_row"] == int(slide["index_row"])])
            halo = config["halo_directory"] / (slide["slide"] + "_object_Data.csv")
            verified_source = None
            if slide["halo_status"] == "AVAILABLE":
                stamp = file_stat(halo)
                halo_id = payload(halo)
                verified_source = (stamp, halo_id["sha256"])
                binding.append(halo_id)
        elif args.stage == "embeddings":
            image_stamp = file_stat(wsi)
            image = payload(wsi)
            if image != load_json(directory / "window_source.json")["wsi"]:
                raise ValueError(f"H&E content differs from the accepted windows for {sid}")
            binding.append(image)
        elif args.stage == "graphs":
            binding.append(require_stage(directory, "pairs"))
        with publication(directory, args.stage, binding) as temp:
            if temp is None:
                continue
            if args.stage == "windows":
                prepare_windows(temp, slide, wsi, annotation, mask, report, study, qc, batch)
                write_json(temp / "window_source.json", {"wsi": image})
            elif args.stage == "embeddings":
                embeddings(temp, directory, wsi, encoders, batch)
            elif args.stage == "pairs":
                nuclear_pairs(temp, directory, slide, halo, study, names, verified_source)
            else:
                make_graphs(temp, directory)
            if args.stage in {"windows", "embeddings"} and file_stat(wsi) != image_stamp:
                raise ValueError(f"H&E file changed during {args.stage} for {sid}")


def main():
    with ExitStack() as stack:
        run(stack)


if __name__ == "__main__":
    main()
