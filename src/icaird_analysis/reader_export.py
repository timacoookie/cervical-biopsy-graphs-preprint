"""Read blinded field ratings and final level-zero polygons from the accepted QuPath CSV."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

from icaird_slide.io import read_json as read_bound_json
from .io import digest, read_json

DISPLAYED_RUN = "uni/M4-TC-L0.3/seed-20260426"
RESPONSES = ("yes", "no", "insufficient")
COLUMNS = ["protocol", "package_id", "phase", "item_id", "slide", "answer", "note",
           "blind_answer", "blind_note", "contours_json", "blind_contours_json"]


def reading_projection(cases):
    """Keep the scientific fields. Polygon vertices retain their measured order."""
    rows = []
    for case in sorted(cases, key=lambda c: c["case"]):
        marks = sorted(case["contours"], key=lambda mark: mark["id"])
        row = {name: case[name] for name in ("case", "wsi", "label", "frame", "patch_answers")}
        row["contours"] = [{"id": mark["id"], "ring": mark["ring"]} for mark in marks]
        rows.append(row)
    return rows


def check_decoded_readings(cases, expected_digest):
    if digest(reading_projection(cases)) != expected_digest:
        raise ValueError("Decoded ratings or final contour geometry differ from the accepted reader export")


def accepted_readings(export, private, reference):
    raw = Path(export).read_bytes()
    if hashlib.sha256(raw).hexdigest() != reference["accepted_export_sha256"]:
        raise ValueError("Different QuPath reader export SHA-256")
    if private["manifest_sha256"] != reference["manifest_sha256"]:
        raise ValueError("The decoder belongs to a different QuPath manifest")

    patches = private["key"]["patches"]
    maps = private["key"]["maps"]
    cases = {}
    expected = {(patch["slide"], "patch", item) for item, patch in patches.items()}
    for item, info in maps.items():
        if info["model"] == DISPLAYED_RUN:
            sid = info["slide"]
            cases[sid] = {"case": sid, "wsi": info["wsi"], "label": info["label"],
                          "frame": "reader-L0", "patch_answers": {}, "contours": []}
            expected.update(((sid, "map", item), (sid, "roi", "roi_" + sid)))

    stream = io.StringIO(raw.decode("utf-8-sig"), newline="")
    reader = csv.DictReader(stream, strict=True)
    if reader.fieldnames != COLUMNS:
        raise ValueError("Expected the one-map QuPath v3 export columns")
    for row in reader:
        sid, phase, item = row["slide"], row["phase"], row["item_id"]
        task = (sid, phase, item)
        if (row["protocol"] != "doctor-qupath-slide-v3" or row["package_id"] != private["package_id"]
                or task not in expected):
            raise ValueError("Unknown or duplicate QuPath export task")
        expected.remove(task)
        case = cases[sid]
        if phase == "patch":
            source = patches[item]
            answer = row["blind_answer"]
            if source["wsi"] != case["wsi"] or source["label"] != case["label"] or answer not in RESPONSES:
                raise ValueError("Field rating differs from the decoded slide or rating scale")
            case["patch_answers"][source["patch_id"]] = answer
        elif phase == "roi":
            current = json.loads(row["contours_json"])
            if (row["answer"] not in ("marked", "none", "unable")
                    or bool(current) != (row["answer"] == "marked")):
                raise ValueError("Final ROI response differs from the recorded polygon list")
            case["contours"] = [{"id": mark["id"], "ring": mark["ring"]} for mark in current]
        elif row["answer"] != "viewed":
            raise ValueError("The selected map has no observation of viewing")
    if expected:
        raise ValueError("The accepted reader export must cover every field, map and final ROI")
    readings = list(cases.values())
    check_decoded_readings(readings, reference["accepted_readings_sha256"])
    return readings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--decoder", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path("configs/analysis_reference_v6.json"))
    parser.add_argument("--decoded", type=Path, help="also compare a previously decoded reader JSON list")
    args = parser.parse_args()
    ref = read_json(args.reference)["reader"]
    private = read_bound_json(args.decoder, expected_sha256=ref["decoder_sha256"])
    cases = accepted_readings(args.export, private, ref)
    if args.decoded:
        check_decoded_readings(read_json(args.decoded), ref["accepted_readings_sha256"])
    print(f"{len(cases)} slides, {sum(len(c['patch_answers']) for c in cases)} blinded fields, "
          f"{sum(len(c['contours']) for c in cases)} final contours")


if __name__ == "__main__":
    main()
