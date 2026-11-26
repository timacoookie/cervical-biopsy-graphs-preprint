"""The official split and per-slide publication of development artifacts."""

from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import inspect
import os
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from .identity import file_sha, payload

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def source_identity(stage, *entry_points):
    """Bind only code that can affect this stage’s scientific outputs."""
    modules = {
        "index": (),
        "contour": ("coarse",),
        "windows": ("contours", "isyntax_geometry", "local", "qc", "qc_geometry",
                    "qc_worker", "sampling", "selection", "tissue_grid"),
        "embeddings": ("target_rgb", "isyntax_geometry", "qc", "qc_geometry",
                       "encoders", "encoder_environment"),
        "pairs": ("parser", "geometry", "kernel", "summaries", "pixel_index"),
        "graphs": ("graphs", "graph_binding", "isyntax_geometry", "qc_geometry", "summaries"),
        "fit_scaler": ("scaler", "summaries"),
    }[stage]
    files = {name: file_sha(Path(__file__).with_name(name + ".py")) for name in modules}
    functions = {f.__name__: hashlib.sha256(inspect.getsource(f).encode()).hexdigest()
                 for f in entry_points}
    return {"modules": files, "functions": functions}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def require_stage(directory, stage, *, verify=True):
    saved = load_json(directory / (stage + ".ready.json"))
    if saved.get("schema") != "icaird-stage-v2":
        raise ValueError(f"Missing content hashes for {directory}/{stage}; regenerate this stage.")
    if saved["identity"] != digest([saved["binding"], saved["files"]]):
        raise ValueError(f"Inconsistent stage receipt: {directory}/{stage}")
    for name, signature in saved["files"].items():
        if Path(name).name != name:
            raise ValueError("Unexpected artifact name in stage receipt")
        if verify and payload(directory / name) != signature:
            raise ValueError(f"Published artifact changed: {directory / name}")
    return saved["identity"]


@contextmanager
def publication(directory, stage, binding):
    """Let identical completed stages resume and publish each completion marker last."""
    directory.mkdir(parents=True, exist_ok=True)
    receipt = directory / (stage + ".ready.json")
    input_id = digest(binding)
    with (directory / (stage + ".lock")).open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if receipt.exists():
            saved = load_json(receipt)
            require_stage(directory, stage)
            if input_id != saved["binding"]:
                raise ValueError(f"Inputs for {directory}/{stage} changed. Use a fresh output root.")
            yield None
            return
        with tempfile.TemporaryDirectory(dir=directory, prefix="." + stage + "-") as pending:
            temp = Path(pending)
            yield temp
            paths = sorted(temp.iterdir())
            if not paths:
                raise ValueError(f"Stage produced no artifact: {stage}")
            signatures = {p.name: payload(p) for p in paths}
            for p in paths:
                os.replace(p, directory / p.name)
            write_json(temp / "receipt.json", {
                "schema": "icaird-stage-v2", "binding": input_id, "files": signatures,
                "identity": digest([input_id, signatures]),
            })
            os.replace(temp / "receipt.json", receipt)


def make_index(config, root, code):
    index = config["index"]
    study = load_json(CONFIGS / "data_study.json")
    if file_sha(index) != study["index_sha256"]:
        raise ValueError("Expected the official, byte-identical iCAIRD index.csv")
    rows = read_csv(index)
    if Counter(r["split"] for r in rows) != study["split_counts"]:
        raise ValueError("Official split denominators differ")
    exclusions = set(study["excluded_image_index_rows"])
    output = []
    for i, row in enumerate(rows, 1):
        slide_file, annotation = row["slide"], row["annotation"]
        if Path(slide_file).name != slide_file or Path(annotation).name != annotation:
            raise ValueError("Expected dataset filenames in the official index")
        split = row["split"]
        status = "TEST" if split == "test" else "EXCLUDED" if i in exclusions else "INCLUDED"
        source = study["halo_status_by_index_row"].get(str(i), "AVAILABLE") if status == "INCLUDED" else "NA"
        output.append({
            "index_row": i, "slide_id": Path(slide_file).stem, "slide_category": row["category"],
            "split": split, "slide": slide_file, "annotation": annotation,
            "image_status": status, "halo_status": source,
        })
    if len({r["slide_id"] for r in output}) != len(output):
        raise ValueError("Duplicate slide ID in official index")
    index_settings = {k: study[k] for k in ("index_sha256", "split_counts", "excluded_image_index_rows",
                                             "halo_status_by_index_row")}
    with publication(root, "index", [index_settings, code]) as temp:
        if temp:
            with (temp / "slides.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(output[0])); w.writeheader(); w.writerows(output)
    return output
