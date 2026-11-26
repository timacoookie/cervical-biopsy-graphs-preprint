"""Manual content, teacher-selection and graph-key checks."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from icaird_data.dataset import publication, require_stage
from icaird_data.graph_binding import graph_digest, require_graph_binding
from icaird_training.bindings import (best_reference, checked_targets, checkpoint_binding,
                                      teacher_context, write_selection)
from icaird_training.data import receipt, seal


def expect_failure(action, reason):
    try:
        action()
    except ValueError as error:
        if reason not in str(error):
            raise
        return
    raise AssertionError("Expected rejection: " + reason)


def teacher_checks(temp):
    configs = temp / "configs"
    configs.mkdir()
    cfg = {"export_batch": {"gine": 512, "tc": 512}}
    (configs / "training_graph.json").write_text(json.dumps(cfg))
    split_rows = {s: {"windows": 2, "ordered_uid_sha256": s + "-order"} for s in ("train", "valid")}
    cache = {"identity": "tiny-cache", "binding": {"cohort": split_rows}}
    for kind in ("gine", "tc"):
        model = temp / "teachers" / kind
        model.mkdir(parents=True)
        (model / "best.pt").write_bytes(kind.encode())
        binding = checkpoint_binding(kind, cache, cfg)
        write_selection(model, binding, 1)
        _, _, ref = teacher_context(temp, cache, configs, kind)
        targets = temp / "targets" / kind
        targets.mkdir(parents=True)
        for split in ("train", "valid"):
            np.save(targets / (split + ".npy"), np.full((2, 256), float(kind == "gine"), np.float32))
        seal(targets, ref)
        checked_targets(temp, cache, configs, kind, ("train", "valid"))
    targets = temp / "targets"
    (targets / "tc").rename(targets / "holding")
    (targets / "gine").rename(targets / "tc")
    (targets / "holding").rename(targets / "gine")
    expect_failure(lambda: checked_targets(temp, cache, configs, "gine", ("train",)),
                   "Targets differ from the selected gine BEST")
    model = temp / "teachers/gine"
    revised = checkpoint_binding("gine", cache, {"export_batch": {"gine": 128, "tc": 512}})
    expect_failure(lambda: best_reference(model, revised), "Selected BEST has a different run")
    array = targets / "tc/train.npy"
    stamp = array.stat()
    with array.open("r+b") as stream:
        stream.seek(-1, os.SEEK_END)
        value = stream.read(1)[0]
        stream.seek(-1, os.SEEK_END)
        stream.write(bytes([value ^ 1]))
    os.utime(array, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    expect_failure(lambda: receipt(targets / "tc", ["train.npy"]), "Published array or table changed")


def graph_checks(temp):
    keys = np.array(["field-1", "field-2"])
    prefix = "a" * 64
    ordinals = np.arange(20)
    nodes = np.arange(60, dtype=np.float64).reshape(20, 3)
    edges = np.array([[0, 1, 0, 2], [1, 0, 2, 0]])
    attributes = np.ones((4, 1), np.float32)
    counts = np.array([0, 10, 20]), np.array([0, 2, 4])
    sig = [graph_digest(k, prefix, ordinals[10*i:10*i+10], nodes[10*i:10*i+10],
                        edges[:, 2*i:2*i+2], attributes[2*i:2*i+2]) for i,k in enumerate(keys)]
    path = temp / "graph.npz"
    np.savez(path, patch_id=keys, graph_sha256=sig, node_uid_prefix=prefix, node_ordinal=ordinals)
    with np.load(path, allow_pickle=False) as graph:
        require_graph_binding(graph, keys, counts, nodes, edges, attributes)
        expect_failure(lambda: require_graph_binding(graph, keys, counts, nodes,
                       edges[:, [2, 3, 0, 1]], attributes), "Graph contents")
        expect_failure(lambda: require_graph_binding(graph, keys[::-1], counts, nodes, edges, attributes),
                       "Graph identities")


def resume_checks(temp):
    folders = [temp / key for key in ("slide-a", "slide-b")]
    def prepare(fail_between):
        completed = []
        for i, folder in enumerate(folders):
            if fail_between and i == 1:
                raise InterruptedError("fixture interruption")
            with publication(folder, "windows", [folder.name, "input-version"]) as pending:
                if pending is not None:
                    (pending / "rows.txt").write_text(folder.name)
                    completed.append(folder.name)
        return completed
    try:
        prepare(True)
    except InterruptedError:
        pass
    if not (folders[0] / "windows.ready.json").exists() or (folders[1] / "windows.ready.json").exists():
        raise AssertionError("Unexpected state after interruption")
    if prepare(False) != [folders[1].name] or prepare(False):
        raise AssertionError("Unchanged completed slide was processed again")


def real_graph(prepared, reference):
    import pandas as pd

    ref = json.loads(reference.read_text())
    with (prepared / "slides.csv").open(newline="") as stream:
        matches = [r["slide_id"] for r in csv.DictReader(stream) if r["split"] == ref["split"]
                   and hashlib.sha256(r["slide_id"].encode()).hexdigest() == ref["wsi_sha256"]]
    if len(matches) != 1:
        raise ValueError("The reference WSI is absent or duplicated")
    folder = prepared / ref["split"] / matches[0]
    require_stage(folder, "pairs")
    require_stage(folder, "graphs")
    pairs = pd.read_parquet(folder / "p.parquet", columns=["patch_id", "ordinal"])
    compare_window_graph(folder / "graph.npz", pairs, ref)


def rebuild_window_graph(inputs, reference):
    """Build only the selected window from archived P, node and mapped-QC inputs."""
    import pandas as pd
    from icaird_data.development import make_graphs
    from icaird_data.identity import file_sha

    ref = json.loads(reference.read_text())
    files = json.loads((inputs / "SOURCE.json").read_text())["files"]
    for name in ("s.parquet", "p.parquet", "nodes.parquet", "qc_map.u8"):
        if file_sha(inputs / name) != files[name]:
            raise ValueError(f"Single-window input checksum differs for {name}")
    keys = ["slide_id", "split", "patch_id", "ordinal", "s_index"]
    pairs = pd.read_parquet(inputs / "p.parquet", columns=keys)
    windows = pd.read_parquet(inputs / "s.parquet", columns=keys)
    if len(pairs) != 1 or pairs.to_dict("records") != windows.to_dict("records"):
        raise ValueError("Expected one matching S and P window")
    row = pairs.iloc[0]
    if (row["s_index"] != 0 or row["split"] != ref["split"]
            or hashlib.sha256(row["slide_id"].encode()).hexdigest() != ref["wsi_sha256"]):
        raise ValueError("Single-window inputs belong to a different slide or split")
    with TemporaryDirectory() as scratch:
        output = Path(scratch)
        make_graphs(output, inputs)
        compare_window_graph(output / "graph.npz", pairs, ref)


def compare_window_graph(path, pairs, ref):
    hits = np.flatnonzero(pairs["ordinal"].to_numpy() == ref["candidate_ordinal"])
    if len(hits) != 1 or hashlib.sha256(pairs.iloc[hits[0]].patch_id.encode()).hexdigest() != ref["patch_id_sha256"]:
        raise ValueError("The archived P window differs")
    i = int(hits[0])
    with np.load(path, allow_pickle=False) as graph:
        n, e = graph["node_ptr"], graph["edge_ptr"]
        x, arcs, edge = graph["features_raw"], graph["edge_index"], graph["edge_attr"]
        require_graph_binding(graph, pairs.patch_id, (n, e), x, arcs, edge)
        ordinals = graph["node_ordinal"][n[i]:n[i+1]].tolist()
        prefix = graph["node_uid_prefix"].item()
        if ordinals != ref["ordered_node_ordinals"] or prefix != ref["source_uid_prefix"]:
            raise ValueError("Source HALO UID order differs")
        endpoint_pairs = [[ordinals[s], ordinals[t]] for s,t in arcs[:, e[i]:e[i+1]].T]
    original = ref["undirected_edges_by_ordinal"]
    expected = original + [pair[::-1] for pair in original]
    isolated = sorted(set(ordinals) - {u for pair in endpoint_pairs for u in pair})
    if endpoint_pairs != expected or isolated != ref["isolated_ordinals"]:
        raise ValueError("A directed endpoint, its order, or an isolated nucleus differs")
    print(f"Matched {len(ordinals)} node UIDs, {len(endpoint_pairs)} directed arcs and {len(isolated)} isolated nodes.")


def clam_export_checks(temp):
    from icaird_slide.io import atomic_json, read_json, sha256_file, write_table
    from icaird_training.slide_bags import write_bag_index
    from icaird_slide.training import bag_manifest, verify_bag_files, read_bag
    from icaird_slide.statistics import canonical_sha

    root = temp / "clam-fixture"
    root.mkdir()
    rows, parents, runs = [], {}, []
    for value, variant in enumerate(("M1", "M4-GINE-L0.3"), 1):
        rep = "phikon/" + variant
        parents[rep] = canonical_sha(["fixture BEST", rep])
        runs.append({"representation_id": rep})
        for split, labels in (("train", [1]), ("valid", range(4))):
            for label in labels:
                wsi = f"{split}-{label}"
                feature = Path(split, "phikon", wsi, variant + ".npy")
                path = root / feature
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, np.full((2, 1024), value, dtype=np.float32))
                rows.append({"wsi": wsi, "split": split, "label": label, "encoder": "phikon",
                             "variant": variant, "features": str(feature), "n_windows": 2,
                             "ordered_keys_sha256": canonical_sha([[wsi+"-a", 1], [wsi+"-b", 3]]),
                             "features_sha256": sha256_file(path), "adapter_best_sha256": parents[rep]})
    manifest = root / "bags.csv"
    write_bag_index(root, rows, parents)
    proof = read_json(root / "bags.ready.json")
    bags, bindings = bag_manifest(manifest, runs)
    verify_bag_files(bags["phikon/M1"])
    first = bags["phikon/M1"]["train"]["train-1"]
    assert (read_bag(first) == 1).all()
    expect_failure(lambda: bag_manifest(manifest, runs, study_reference={}), "expected CLAM cohort")

    original = first["path"].read_bytes()
    first["path"].write_bytes(bags["phikon/M4-GINE-L0.3"]["train"]["train-1"]["path"].read_bytes())
    expect_failure(lambda: verify_bag_files(bags["phikon/M1"]), "CLAM bag bytes")
    first["path"].write_bytes(original)
    rows[0]["features"], rows[5]["features"] = rows[5]["features"], rows[0]["features"]
    write_table(manifest, rows)
    expect_failure(lambda: bag_manifest(manifest, runs), "manifest differs")
    # The path-to-representation gate also rejects the exchange with a newly hashed index.
    atomic_json(root / "bags.ready.json", {**proof, "manifest_sha256": sha256_file(manifest)})
    expect_failure(lambda: bag_manifest(manifest, runs), "Feature path")
    return bindings["phikon/M1"]


def clam_parent_checks(temp, export_binding):
    import torch
    from icaird_slide.inference import _checkpoint
    from icaird_slide.io import atomic_json, sha256_file

    rep = "phikon/M1"
    name = rep + "/seed-20260426"
    run = {"run_id": name, "seed": 20260426, "branch": "M1",
           "representation_id": rep, "encoder": "phikon"}
    adapter_binding = {"kind": "adapter", "encoder": "phikon", "variant": "M1",
                       "protocol": {"variant": {"mode": "M1"}}}
    parents = []
    for step in (1, 2):
        root = temp / f"local-adapters-{step}"
        folder = root / rep
        folder.mkdir(parents=True)
        torch.save({"model": {"weight": torch.tensor([float(step)])}, "selection": "BEST",
                    "encoder": "phikon", "variant": "M1", "selection_step": step,
                    "binding": adapter_binding}, folder / "best.pt")
        write_selection(folder, adapter_binding, step)
        sources = {}
        _checkpoint(root, rep, "adapter", run, None, sources, None)
        parents.append(sources[rep])
    folder = temp / "clam-head" / name
    folder.mkdir(parents=True)
    training = {**export_binding, "adapter_best_sha256": parents[0]}
    torch.save({"model": {}, "features_binding": training, "run_id": name, "epoch": 1}, folder / "best.pt")
    atomic_json(folder / "best_valid.json", {"run": run, "epoch": 1, "features_binding": training,
                "checkpoint_role": "VALID-selected BEST", "source_best_sha256": sha256_file(folder / "best.pt")})
    def open_head(parent):
        return _checkpoint(temp / "clam-head", name, "clam", run, None, None, None, parent_best_sha256=parent)
    open_head(parents[0])
    expect_failure(lambda: open_head(parents[1]), "same adapter BEST")


def check_study_export(manifest, representation):
    from icaird_slide.training import bag_manifest, verify_bag_files
    from icaird_slide.io import read_json

    cfg = Path(__file__).resolve().parents[1] / "configs"
    bags, bindings = bag_manifest(manifest, read_json(cfg / "slide_runs.json"),
                                  study_reference=read_json(cfg / "slide_training_cohort_v6.json"))
    if representation:
        verify_bag_files(bags[representation])
        print(f"Verified the exported array contents for {representation}.")
    print("Matched the nonempty TRAIN/VALID rosters, labels, counts and ordered S keys for all representations.")
    print(json.dumps(next(iter(bindings.values()))["population"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("fixtures")
    graph = commands.add_parser("graph-example")
    source = graph.add_mutually_exclusive_group(required=True)
    source.add_argument("--prepared", type=Path, help="Prepared development slides with pairs and graph stage receipts")
    source.add_argument("--window-inputs", type=Path, help="One saved S/P window, its nodes and 224×224 QC raster")
    graph.add_argument("--reference", required=True, type=Path)
    study = commands.add_parser("clam-export", help="Compare the manifest with the independent V6 TRAIN/VALID roster")
    study.add_argument("--bags", required=True, type=Path)
    study.add_argument("--representation", help="Also hash the exported arrays of this representation")
    args = parser.parse_args()
    if args.action == "graph-example":
        if args.window_inputs is not None:
            rebuild_window_graph(args.window_inputs, args.reference)
        else:
            real_graph(args.prepared, args.reference)
    elif args.action == "clam-export":
        check_study_export(args.bags, args.representation)
    else:
        with TemporaryDirectory() as d:
            teacher_checks(Path(d))
            graph_checks(Path(d))
            resume_checks(Path(d))
            binding = clam_export_checks(Path(d))
            clam_parent_checks(Path(d), binding)
        print("Matched inputs accepted; changed teacher directory, recipe, payload, graph edges and key order rejected. Interrupted slide series resumed. CLAM bag and same-name adapter exchanges rejected.")


if __name__ == "__main__":
    main()
