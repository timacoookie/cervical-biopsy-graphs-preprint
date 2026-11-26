"""Generate development tissue contours from H&E using the LazySlide GrandQC model."""

import argparse
import csv
import os
from importlib.metadata import version
from pathlib import Path

from .dataset import (load_json, publication, read_csv, require_stage, source_identity,
                      write_json)
from .identity import file_sha, payload


def export(wsi_path, slide, temp):
    import lazyslide as zs
    from shapely.geometry import mapping
    from shapely.validation import make_valid
    from wsidata import open_wsi

    wsi = open_wsi(str(wsi_path), reader="isyntax", store=None, attach_images=False,
                   save_images=False, attach_thumbnail=True, thumbnail_size=2400,
                   save_thumbnail=False)
    try:
        width, height = wsi.reader.reader.dimensions
        zs.seg.tissue(wsi, model="grandqc", threshold=0.5, bbox_ratio=0.05, min_area=0.001,
                      min_hole_area=1e-5, detect_holes=True, device="cuda",
                      key_added="grandqc_tissue", mpp=8.0)
        layer = wsi["grandqc_tissue"]
        features = []
        area = 0.0
        for _, row in layer.iterrows():
            geometry = row.geometry
            if geometry is None or geometry.is_empty:
                continue
            if not geometry.is_valid:
                try:
                    geometry = make_valid(geometry)
                except Exception:
                    geometry = geometry.buffer(0)
            if geometry.is_empty:
                continue
            features.append({"type": "Feature", "geometry": mapping(geometry),
                             "properties": {"tissue_id": int(row["tissue_id"])}})
            area += float(geometry.area)
        if not features:
            raise ValueError("The included development slide has no usable tissue contour")
        write_json(temp / "tissue.geojson", {"type": "FeatureCollection", "features": features})
        write_json(temp / "report.json", {"manifest_row": {
            "isyntax_path": wsi_path.name, "slide_id": slide["slide_id"], "split": slide["split"],
            "slide_width": width, "slide_height": height, "tissue_mpp": 8.0,
            "tissue_export_status": "geojson_ok", "tissue_key": "grandqc_tissue", "tissue_area_sum": area,
        }})
    finally:
        close = getattr(wsi, "close", None)
        if close is not None:
            close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--split", required=True, choices=("train", "valid"))
    args = parser.parse_args()
    config = {k: (args.paths.resolve().parent / v).resolve() for k, v in load_json(args.paths).items()}
    registry = config[args.split + "_tissue_manifest"]
    out = registry.parent
    if registry.exists() and not (out / "coarse.ready.json").exists():
        raise FileExistsError("Choose a fresh tissue-manifest directory for regeneration")
    os.environ["HF_HUB_OFFLINE"] = "1"
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("RendeiroLab/LazySlide-models", "GrandQC/GrandQC_tissue_seg_jit.pt",
                           local_files_only=True)
    model_digest = file_sha(Path(path))
    if model_digest != "dc868f605da37b47483ed886f1f999b52a8f1937da59826c03772d8df371f1ae":
        raise ValueError("GrandQC tissue model digest differs")
    root = config["output"]
    identity = [require_stage(root, "index"), model_digest, source_identity("contour"),
                {n: version(n) for n in ("lazyslide", "wsidata", "torch", "shapely")}]
    rows, identifiers = [], []
    for slide in read_csv(root / "slides.csv"):
        if slide["image_status"] != "INCLUDED" or slide["split"] != args.split:
            continue
        sid = slide["slide_id"]
        rel = Path("records") / sid
        wsi_path = config["index"].parent / "slides" / slide["slide"]
        with publication(out / rel, "contour", [identity, payload(wsi_path), slide]) as temp:
            if temp is not None:
                export(wsi_path, slide, temp)
        identifiers.append(require_stage(out / rel, "contour", verify=False))
        rows.append({"slide_id": sid, "split": args.split, "tissue_export_status": "geojson_ok",
                     "tissue_geojson_path": str(rel / "tissue.geojson"),
                     "per_slide_report_path": str(rel / "report.json")})
    with publication(out, "coarse", [identity, identifiers]) as temp:
        if temp is not None:
            with (temp / registry.name).open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    main()
