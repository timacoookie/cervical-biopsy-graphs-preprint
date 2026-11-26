"""Bind recomputed window attention to the maps in the physician's QuPath package."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .io import read_json, sha256, digest
from .native_clam import average_ranks
from .reader_export import DISPLAYED_RUN, accepted_readings, check_decoded_readings


def pinned_json(path, expected):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Historical reference SHA-256 differs: {path}")
    return json.loads(data)


class ReaderReference:
    def __init__(self, config):
        anchors = read_json(config["analysis_reference"])["reader"]
        self.bundle = Path(config["qupath_bundle"])
        manifest = pinned_json(self.bundle/"manifest.json", anchors["manifest_sha256"])
        private = pinned_json(config["qupath_decoder"], anchors["decoder_sha256"])
        selector = pinned_json(config["qupath_selector"], anchors["selector_sha256"])
        key = private["key"]
        if (private["manifest_sha256"] != anchors["manifest_sha256"] or
                selector["manifest_sha256"] != anchors["manifest_sha256"] or
                key["ledger_sha256"] != anchors["ledger_sha256"] or
                private["package_id"] != selector["package_id"] or
                selector["model"] != DISPLAYED_RUN):
            raise ValueError("Reader references identify different QuPath packages or displayed models")
        ledger_path = Path(config["doctor_ledger"])
        files = pinned_json(ledger_path,anchors["ledger_sha256"])["files"]
        prepared = files["prepared"]
        if prepared["sha256"] != key["prepared_sha256"]:
            raise ValueError("Different attention preparation in the reader's package")
        self.cases = pinned_json(ledger_path.parent/Path(prepared["path"]).name,
                                 prepared["sha256"])["cases"]
        self.readings = accepted_readings(config["reader_export"], private, anchors)
        for case in self.readings:
            case["S_sha256"] = self.cases[case["wsi"]]["S_sha256"]
        if "reader_input" in config:
            supplied = read_json(config["reader_input"])
            check_decoded_readings(supplied, anchors["accepted_readings_sha256"])
            if any(row["S_sha256"] != self.cases[row["wsi"]]["S_sha256"] for row in supplied):
                raise ValueError("Previously decoded reading has a different accepted window order")
        self.fields = defaultdict(list)
        for field in manifest["patches"]:
            item = key["patches"][field["id"]]
            if field["slide"] != item["slide"] or field["bounds"] != item["bounds"]:
                raise ValueError("Displayed field and decoder have different slide or coordinates")
            self.fields[item["wsi"]].append({"patch_id": item["patch_id"], "bounds_l0": item["bounds"],
                                            "role": item["role"], "runs": sorted(item["models"])})
        grids = {g["id"]:g for g in manifest["maps"]}
        self.maps = {}
        manifest_hashes = []
        for map_id, info in key["maps"].items():
            wsi, model = info["wsi"], info["model"]
            grid = grids[map_id]
            if (grid["slide"] != info["slide"] or
                    (map_id == selector["maps"][grid["slide"]]) != (model == selector["model"])):
                raise ValueError("Mismatch between displayed map, slide and decoder")
            case = self.cases[wsi]
            entry = case["models"][model]
            rank_file = files[entry["ranks"]]
            if entry["ranks_sha256"] != rank_file["sha256"] or info["ranks_sha256"] != rank_file["sha256"]:
                raise ValueError("Reader map and original rank file differ")
            unit = Path(config["doctor_units"])/Path(rank_file["path"]).parent.name
            path = unit/"MANIFEST.json"
            contents = path.read_bytes()
            manifest_hashes.append([wsi, model, hashlib.sha256(contents).hexdigest()])
            self.maps[wsi,model] = (grid, unit, json.loads(contents), info, entry)
        if digest(sorted(manifest_hashes)) != anchors["unit_manifest_list_sha256"]:
            raise ValueError("A source attention receipt differs from the physician's reference")

    def compare(self, wsi, model, proof, cells, recalculated, source_best):
        grid_file, unit, receipt, info, entry = self.maps[wsi,model]
        label, n = proof["label"], proof["n_windows"]
        pred = entry["prediction"]
        if (receipt["status"] != "COMPLETE" or receipt["wsi"] != wsi or receipt["model"] != model or
                receipt["S_sha256"] != proof["S_sha256"] or receipt["n_windows"] != n or
                pred["S_sha256"] != proof["S_sha256"] or pred["run_id"] != model or
                pred["source_best_sha256"] != source_best or receipt["source_best_sha256"] != source_best or
                receipt["identity"]["model"] != pred["model_identity"] or info["label"] != label):
            raise ValueError("Reader reference differs in model, weights, branch or ordered S")
        grid = np.asarray(pinned_json(self.bundle/grid_file["file"],grid_file["sha256"]),dtype=np.float64)
        expected = receipt["files"]
        rank_path, raw_path = unit/"average_ranks.npy", unit/"raw_attention.npy"
        if (sha256(rank_path) != info["ranks_sha256"] or expected["average_ranks.npy"]["sha256"] != info["ranks_sha256"]
                or sha256(raw_path) != expected["raw_attention.npy"]["sha256"]):
            raise ValueError("Original attention or rank array differs from its source SHA")
        raw = np.load(raw_path, allow_pickle=False, mmap_mode="r")
        rank = np.load(rank_path, allow_pickle=False, mmap_mode="r")
        if raw.shape != (n,4) or rank.shape != raw.shape or raw.dtype != np.float32 or rank.dtype != np.float32:
            raise ValueError("Expected the original ordered FP32 rank and attention branches")
        native = raw[:,label].astype(np.float64)
        original_ranks = rank[:,label].astype(np.float64)
        if (grid.shape != (n,5) or not np.array_equal(grid[:,:4],cells)
                or not np.array_equal((original_ranks-.5)/n*100,grid[:,4])
                or not np.array_equal(average_ranks(native),original_ranks)
                or not np.array_equal(average_ranks(recalculated),original_ranks)
                or not np.allclose(recalculated,native,rtol=1e-4,atol=1e-4)):
            raise ValueError("Recomputed attention, order or tied ranks differ from the original QuPath grid")
        return native, grid[:,4]
