"""Manual small-fixture checks for the H&E slide data path and interruption recovery."""

import argparse
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from icaird_data.identity import payload
from icaird_data.encoder_environment import get_spec, PHIKON_PROCESSOR, UNI_TRANSFORM
from icaird_slide.bag_binding import adapter_sources, check_image_bytes, checked_wsi, load_verified_bag, study_bindings
from icaird_slide.inference import feature_values, image_roster, _checkpoint
from icaird_slide.io import atomic_json, new_directory, read_json, read_rows, sha256_file, slide_job, slide_unit, write_table
from icaird_slide.pixels import accepted_windows, make_masks, SlideGeometry, _encode_pixels
from icaird_slide.statistics import canonical_sha


def make_bag(root):
    wsi = "example"
    dest = root / wsi
    dest.mkdir()
    geometry = {"width": 512, "height": 256, "mpp_x": 0.5, "mpp_y": 0.5, "level_dimensions": [[512, 256]]}
    rows = [
        {
            "wsi_id": wsi,
            "patch_id": f"{wsi}-{i}",
            "mpp_x": 0.5,
            "mpp_y": 0.5,
            "wsi_width_l0": 512,
            "wsi_height_l0": 256,
        }
        for i in range(2)
    ]
    qc = [{"patch_id": r["patch_id"], "T": 8, "N": 10, "A": 0, "tissue_fraction": 0.8} for r in rows]
    atomic_json(dest / "windows.json", rows)
    atomic_json(dest / "qc.json", qc)
    (dest / "image.bin").write_bytes(b"example image content")
    (dest / "mask.bin").write_bytes(b"example contour content")
    science = {
        "wsi": wsi,
        "image": payload(dest / "image.bin"),
        "mask_sha256": sha256_file(dest / "mask.bin"),
        "geometry": geometry,
        "S_sha256": canonical_sha(rows),
        "status": "COMPLETE",
        "n_windows": len(rows),
        "windows_sha256": sha256_file(dest / "windows.json"),
        "qc_sha256": sha256_file(dest / "qc.json"),
    }
    specs, index = {}, []
    for j, name in enumerate(("phikon", "uni")):
        arr = np.arange(2048, dtype=np.float32).reshape(2, 1024) + j
        np.save(dest / (name + ".npy"), arr)
        encoder = get_spec(name)
        specs[name] = {
            "encoder": name,
            "profile": {
                "name": name,
                "repo": encoder.repo,
                "revision": encoder.revision,
                "sha256": encoder.sha256,
                "preprocessing": PHIKON_PROCESSOR if name == "phikon" else UNI_TRANSFORM,
                "numerical_profile": {"profile": "fp16-sdpa-v1" if name == "phikon" else "fp32-sdpa-v1"},
                "stored_feature_dtype": "float32",
            },
            "file": payload(dest / (name + ".npy")),
            "S_sha256": science["S_sha256"],
        }
        index.append(
            {
                "wsi": wsi,
                "encoder": name,
                "features": f"{wsi}/{name}.npy",
                "status": "COMPLETE",
                "n_windows": 2,
                "S_sha256": science["S_sha256"],
            }
        )
    atomic_json(
        dest / "bag.json",
        {"schema": "icaird-bag-v2", "wsi": wsi, "window_binding": science, "encoders": specs},
    )
    expected = sha256_file(dest / "bag.json")
    for row in index:
        row["binding_sha256"] = expected
    return wsi, expected, index


def prepare_batch_example(source, destination):
    """Select at most two COMPLETE bags that cross the smaller UNI batch boundary."""
    import os
    from shutil import copyfile

    rows = read_rows(source)
    if len({checked_wsi(r["wsi"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate WSI in the window manifest")
    eligible = [r for r in rows if r["status"] == "COMPLETE" and int(r["n_windows"]) > 64]
    selected = sorted(eligible, key=lambda r: (int(r["n_windows"]), r["wsi"]))[:2]
    if not 1 <= len(selected) <= 2:
        raise ValueError("The example needs one or two COMPLETE WSI with more than 64 accepted windows")
    with new_directory(destination) as stage:
        windows = stage / "windows"
        windows.mkdir()
        for row in selected:
            wsi = row["wsi"]
            if row["windows"] != f"{wsi}/windows.json":
                raise ValueError(f"Window path differs from the selected WSI: {wsi}")
            folder = windows / wsi
            folder.mkdir()
            for name in ("window_binding.json", "windows.json", "qc.json"):
                copyfile(source.parent / wsi / name, folder / name)
            image = (source.parent / row["image"]).resolve(strict=True)
            row["image"] = os.path.relpath(image, destination.resolve() / "windows")
        write_table(windows / "windows.csv", selected)
        settings = read_json(Path("configs/slide_method.json"))
        if settings["runtime"]["encoder_batch_sizes"]["uni"] != 128:
            raise ValueError("Expected the study UNI batch size of 128")
        settings["runtime"]["encoder_batch_sizes"]["uni"] = 64
        atomic_json(stage / "uni64.json", settings)
    print(f"Selected {len(selected)} WSI:", ", ".join(row["wsi"] for row in selected))


class PhysicalBinding(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_same_shape_and_size_source_replacement(self):
        image = self.root / "slide.isyntax"
        image.write_bytes(b"identical-header A")
        original = payload(image)
        image.write_bytes(b"identical-header B")
        with self.assertRaisesRegex(ValueError, "image bytes changed"):
            check_image_bytes(image, original)

    def test_generated_mask_pair_exchange(self):
        slides = self.root / "input.csv"
        source = []
        for wsi in ("a", "b"):
            (self.root / wsi).write_text(wsi)
            source.append({"wsi": wsi, "image": wsi, "mask": "", "mask_sha256": ""})
        write_table(slides, source)
        masks = self.root / "masks"
        args = SimpleNamespace(slides=slides, output=masks, weights=None, device="cpu")
        settings = {"pixels": {"tissue_weights_sha256": "detector", "weights_sha256": "qc"},
                    "runtime": {"qc_batch_size": 1}}
        def contour(slide, _config, _detector):
            x = int(Path(slide["path"]).name == "b")
            return {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},
                    "geometry": {"type": "Polygon", "coordinates": [[[x,0],[x+1,0],[x+1,1],[x,0]]]}}]}
        with (patch("icaird_slide.pixels._load_tissue_detector"),
              patch("icaird_slide.pixels.build_mask", contour)):
            make_masks(args, settings)
        manifest = masks / "slides.csv"
        rows = read_rows(manifest)
        for field in ("mask", "mask_sha256"):
            rows[0][field], rows[1][field] = rows[1][field], rows[0][field]
        write_table(manifest, rows)
        args = SimpleNamespace(slides=manifest, output=self.root/"windows", weights=None,
                               device="cpu", historical_mask_registry=None)
        with self.assertRaisesRegex(ValueError, "Generated mask path"):
            accepted_windows(args, settings)
        rows[0]["mask"] = "a/tissue.geojson"
        (masks / "a/tissue.geojson").write_bytes((masks / "b/tissue.geojson").read_bytes())
        write_table(manifest, rows)
        with self.assertRaisesRegex(ValueError, "producer's contour"):
            accepted_windows(args, settings)

    def test_qc_and_adapter_batch_sizes(self):
        import torch
        class Identity(torch.nn.Module):
            def encode(self, values):
                return values

        features = np.arange(3*1024, dtype=np.float32).reshape(3,1024)
        adapter = Identity().eval()
        (self.root/"image").write_bytes(b"synthetic H&E")
        mask = self.root/"mask.json"
        atomic_json(mask, {"type":"FeatureCollection","features":[]})
        slides = self.root/"slides.csv"
        write_table(slides, [{"wsi":"a","image":"image","mask":"mask.json","mask_sha256":sha256_file(mask)}])
        args = SimpleNamespace(slides=slides, output=self.root/"windows", weights=None,
                               device="cpu", historical_mask_registry=None)
        settings = {"pixels":{"weights_sha256":"fixture"}, "runtime":{}}
        for size in (-1, 0, True, 1.5):
            with self.subTest(size=size):
                settings["runtime"]["qc_batch_size"] = size
                with self.assertRaisesRegex(ValueError, "qc_batch_size"):
                    accepted_windows(args, settings)
                self.assertFalse(args.output.exists())
                with self.assertRaisesRegex(ValueError, "adapter_batch_rows"):
                    feature_values(adapter, features, "cpu", size)
        settings["runtime"]["qc_batch_size"] = 1
        geometry = SlideGeometry(256,256,0.5,0.5,((256,256),))
        with (patch("icaird_slide.pixels._geometry", return_value=SimpleNamespace(is_empty=True)),
              patch("icaird_slide.pixels.full_grid", return_value=[]),
              patch("icaird_slide.pixels._open_geometry", return_value=(SimpleNamespace(close=lambda: None),geometry))):
            accepted_windows(args,settings)
        self.assertEqual(read_rows(args.output/"windows.csv")[0]["status"],"NO_TISSUE")
        np.testing.assert_array_equal(feature_values(adapter,features,"cpu",1),features)

    def test_resume_rejects_changed_mask_runtime_and_adapter_implementation(self):
        from icaird_slide.pixels import mask_runtime
        from icaird_training import adapter

        source = self.root/"adapter.py"
        def snapshot():
            return {"runtime": mask_runtime("cpu"), "adapter": adapter_sources()}
        with patch.object(adapter, "__file__", str(source)):
            source.write_text("first")
            with patch("importlib.metadata.version", return_value="1.0"):
                first = snapshot()
            out = self.root/"job"
            with slide_job(out, "fixture", first):
                with slide_unit(out, "a", {"wsi":"a"}) as fragment:
                    atomic_json(fragment/"mask.json", {"fixture":1})
            with patch("importlib.metadata.version", return_value="2.0"):
                with self.assertRaisesRegex(ValueError, "Different fixture inputs"):
                    with slide_job(out,"fixture",snapshot()):
                        self.fail("Changed detector dependency must reject resume before WSI b")
            source.write_text("other")
            with patch("importlib.metadata.version", return_value="1.0"):
                with self.assertRaisesRegex(ValueError, "Different fixture inputs"):
                    with slide_job(out,"fixture",snapshot()):
                        self.fail("Changed adapter encode implementation must reject resume before WSI b")

    def test_small_batch_roster_is_bounded(self):
        rows = []
        for wsi, count in (("first",200),("second",70),("third",65),("empty",0)):
            folder = self.root/wsi
            folder.mkdir()
            for name in ("window_binding.json","windows.json","qc.json"):
                atomic_json(folder/name, {})
            (folder/"image").write_text("fixture")
            rows.append({"wsi":wsi,"n_windows":count,"image":f"{wsi}/image",
                         "windows":f"{wsi}/windows.json","status":"COMPLETE" if count else "NO_TISSUE"})
        manifest, out = self.root/"windows.csv", self.root/"example"
        write_table(manifest,rows)
        prepare_batch_example(manifest,out)
        subset = read_rows(out/"windows/windows.csv")
        self.assertEqual([r["wsi"] for r in subset],["third","second"])
        for row in subset:
            self.assertEqual((out/"windows"/row["image"]).resolve(),self.root/row["wsi"]/"image")

    def test_encoder_paths_and_payloads(self):
        w, expected, index = make_bag(self.root)
        path = self.root / "bags.csv"
        write_table(path, index)
        self.assertEqual(image_roster(path)[w]["binding_sha256"], expected)
        load_verified_bag(self.root, w, expected)
        index[0]["features"], index[1]["features"] = index[1]["features"], index[0]["features"]
        write_table(path, index)
        with self.assertRaisesRegex(ValueError, "Invalid TEST bag identity"):
            image_roster(path)
        folder = self.root / w
        phikon, uni = (folder / (name + ".npy") for name in ("phikon", "uni"))
        phikon_bytes, uni_bytes = phikon.read_bytes(), uni.read_bytes()
        phikon.write_bytes(uni_bytes)
        uni.write_bytes(phikon_bytes)
        with self.assertRaisesRegex(ValueError, "Feature bytes differ"):
            load_verified_bag(self.root, w, expected)

    def test_window_row_permutation(self):
        w, expected, _ = make_bag(self.root)
        path = self.root / w / "phikon.npy"
        np.save(path, np.load(path)[::-1])
        with self.assertRaisesRegex(ValueError, "Feature bytes differ"):
            load_verified_bag(self.root, w, expected)

    def test_changed_qc_at_same_patch_ids(self):
        w, expected, _ = make_bag(self.root)
        path = self.root / w / "qc.json"
        qc = read_json(path)
        qc[0].update(T=6, tissue_fraction=0.6)
        atomic_json(path, qc)
        with self.assertRaisesRegex(ValueError, "JSON digest mismatch"):
            load_verified_bag(self.root, w, expected)

    def test_per_slide_commit_recovers_after_interruption(self):
        visits = []
        for attempt in range(2):
            try:
                with slide_job(self.root, "fixture", {"roster": ["a", "b"]}) as out:
                    for w in ("a", "b"):
                        with slide_unit(out, w, {"wsi": w}) as fragment:
                            if fragment is None:
                                continue
                            if w == "b" and attempt == 0:
                                raise InterruptedError
                            visits.append(w)
                            atomic_json(fragment / "mask.json", {"wsi": w})
                    atomic_json(out / "ready.json", {"roster": ["a", "b"]})
            except InterruptedError:
                self.assertFalse((self.root / "ready.json").exists())
        self.assertEqual(visits, ["a", "b"])
        self.assertTrue((self.root / "ready.json").is_file())
        with slide_job(self.root, "fixture", {"roster": ["a", "b"]}) as out:
            with self.assertRaisesRegex(ValueError, "different inputs"):
                with slide_unit(out, "a", {"wsi": "replacement"}):
                    self.fail("A changed slide must fail before entering its producer")

    def test_shared_pixels_with_independent_batch_sizes(self):
        class Encoder:
            def __init__(self, name):
                self.offset = name
                self.sizes = []

            def infer_batch(self, rgbs):
                self.sizes.append(len(rgbs))
                return np.repeat(
                    (np.asarray(rgbs, dtype=np.float32) + self.offset)[:, None], 1024, axis=1
                )

        sessions = {"phikon": Encoder(0), "uni": Encoder(100)}
        seen = []

        def rgb(_reader, row, _box, _side):
            seen.append(row)
            return row

        with (
            patch("icaird_data.qc_geometry.read_field", rgb),
            patch("icaird_data.qc_geometry.target_box", lambda r: r),
        ):
            _encode_pixels(self.root, list(range(5)), None, sessions, {"phikon": 2, "uni": 3})
        self.assertEqual(seen, list(range(5)))
        self.assertEqual(sessions["phikon"].sizes, [2, 2, 1])
        self.assertEqual(sessions["uni"].sizes, [3, 2])
        for name, enc in sessions.items():
            np.testing.assert_array_equal(
                np.load(self.root / (name + ".npy"))[:, 0], np.arange(5) + enc.offset
            )


    def test_original_csv_probabilities_and_refusals(self):
        import csv
        from copy import deepcopy

        path = self.root / "PREDICTIONS.csv"
        def write(p_refused=""):
            with path.open("w", newline="") as out:
                writer = csv.writer(out)
                writer.writerow(["wsi","run_id","status","predicted","n_windows","S_sha256",*N19_PROBABILITIES])
                writer.writerow(["slide1","head","COMPLETE",1,2,"grid1",.1,.6,.2,.1])
                writer.writerow(["slide2","head","NO_TISSUE","",0,"empty",p_refused,"","",""])
            return sha256_file(path)
        checksum = write()
        original = n19_rows(path, checksum)
        self.assertEqual(compare_rows(original, original), (1, 0))
        self.assertEqual(set(n19_rows(path,checksum,{"slide1"})), {("slide1","head")})
        changed = deepcopy(original)
        changed["slide1","head"]["probabilities"] = [.12,.58,.2,.1]
        with self.assertRaises(AssertionError):
            compare_rows(original, changed)
        changed = deepcopy(original)
        changed["slide1","head"]["S_sha256"] = "other-order"
        with self.assertRaisesRegex(ValueError, "S_sha256"):
            compare_rows(original, changed)
        changed = deepcopy(original)
        changed["slide2","head"]["probabilities"] = [.1,.6,.2,.1]
        with self.assertRaisesRegex(ValueError, "refusal"):
            compare_rows(original, changed)
        with self.assertRaisesRegex(ValueError,"matching"):
            compare_rows(original, n19_rows(path, checksum, {"slide1"}))
        modified = write("0")
        with self.assertRaisesRegex(ValueError, "study SHA-256"):
            n19_rows(path, checksum)
        with self.assertRaisesRegex(ValueError, "refused forecast"):
            n19_rows(path, modified)


def check_archive_exchange(assets):
    registry = study_bindings()["models"]
    names = ("phikon/M1/seed-20260426", "phikon/M1/seed-20260427")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, wrong in zip(names, reversed(names), strict=True):
            source = assets / ("clam-" + registry[wrong]["source_best_sha256"] + ".pt")
            if not source.is_file():
                raise FileNotFoundError(source)
            path = root / name / "best.pt"
            path.parent.mkdir(parents=True)
            path.symlink_to(source.resolve())
        for name in names:
            spec = registry[name]
            run = {"seed": spec["seed"], "representation_id": spec["representation_id"]}
            try:
                _checkpoint(root, name, "clam", run, {}, {}, None)
            except ValueError as error:
                if "Historical extracted weights" not in str(error):
                    raise
            else:
                raise AssertionError(f"Wrong historical CLAM admitted for {name}")
    print("Historical neutral checkpoint exchange rejected for both seeds")


def sealed_rows(seal_path):
    import hashlib

    seal = read_json(seal_path)
    rows = {}
    checksum = hashlib.sha256()
    with (seal_path.parent / "predictions.jsonl").open("rb") as stream:
        for line in stream:
            checksum.update(line)
            row = json.loads(line)
            key = row["wsi"], row["run_id"]
            if key in rows:
                raise ValueError(f"Duplicate prediction for {key}")
            rows[key] = row
    if checksum.hexdigest() != seal["forecasts_sha256"]:
        raise ValueError(f"Forecasts differ from {seal_path}")
    if len(rows) != seal["rows"] or len({wsi for wsi, _ in rows}) != seal["slides"]:
        raise ValueError("The prediction seal and its roster differ")
    return seal, rows


def compare_rows(old, new):
    if old.keys() != new.keys():
        raise ValueError("The comparison needs matching (WSI, run) keys")
    peak, completed = 0.0, 0
    for key, reference in old.items():
        row = new[key]
        for field in ("S_sha256", "status", "n_windows", "predicted"):
            if reference.get(field) != row.get(field):
                raise ValueError(f"{field} changed for {key}")
        if row["status"] != "COMPLETE":
            if any(record.get(field) is not None for record in (reference, row)
                   for field in ("probabilities", "predicted", "high_risk", "logits")):
                raise ValueError(f"Unexpected forecast for a refusal: {key}")
            continue
        p, q = (np.asarray(item["probabilities"], dtype=np.float64) for item in (reference, row))
        if any(a.shape != (4,) or not np.isfinite(a).all() or (a < 0).any() or (a > 1).any()
               or abs(a.sum()-1) > 1e-5 for a in (p, q)):
            raise ValueError(f"Invalid four-class prediction for {key}")
        if int(p.argmax()) != reference["predicted"] or int(q.argmax()) != row["predicted"]:
            raise ValueError(f"Argmax differs from the recorded class for {key}")
        np.testing.assert_allclose(q, p, atol=1e-5, rtol=1e-4, err_msg=str(key))
        completed += 1
        peak = max(peak, float(np.max(np.abs(p-q))))
    return completed, peak


def compare_predictions(reference, current):
    old_seal, old = sealed_rows(reference)
    new_seal, new = sealed_rows(current)
    for field in ("runs_sha256", "protocol_sha256", "weights_sha256"):
        if old_seal[field] != new_seal[field]:
            raise ValueError(f"The comparison needs the same {field}")
    completed, peak = compare_rows(old, new)
    if completed == 0:
        raise ValueError("The numerical comparison requires at least one scored slide")
    print(f"{completed} scored predictions compared. Maximum absolute probability difference {peak:g}")


N19_PROBABILITIES = ("p_normal_inflammation", "p_low_grade", "p_high_grade", "p_malignant")


def n19_rows(csv_path, expected_sha256, rosters=None):
    """Authenticate the original full CSV even when only selected WSI are compared."""
    import csv
    import hashlib
    import io

    # Authenticate and parse the same bytes, including when selecting a subset.
    data = csv_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("N19 PREDICTIONS.csv differs from the recorded study SHA-256")
    rows = {}
    with io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = {"wsi", "run_id", "status", "predicted", "n_windows", "S_sha256", *N19_PROBABILITIES}
        if not fields.issubset(reader.fieldnames or ()):
            raise ValueError("Missing N19 identification, coordinates or probability columns")
        for row in reader:
            if rosters is not None and row["wsi"] not in rosters:
                continue
            key = row["wsi"], row["run_id"]
            if key in rows:
                raise ValueError(f"Duplicate N19 prediction for {key}")
            predicted, probability = None, None
            if row["status"] == "COMPLETE":
                predicted = int(row["predicted"])
                probability = [float(row[name]) for name in N19_PROBABILITIES]
            elif (row["status"] != "NO_TISSUE" or row["predicted"] or
                  any(row[name] for name in N19_PROBABILITIES) or row.get("high_risk")):
                raise ValueError(f"Unexpected N19 refusal or nonempty refused forecast: {key}")
            rows[key] = {"status":row["status"], "predicted":predicted, "probabilities":probability,
                         "n_windows":int(row["n_windows"]), "S_sha256":row["S_sha256"]}
    return rows


def compare_n19(csv_path, seal_path, *, subset):
    from icaird_slide.study_v6 import admit_v6_cohort, admit_v6_inputs

    root = Path(__file__).resolve().parents[1]
    ref = read_json(root/"configs/slide_cohort_v6.json")
    weights = study_bindings()
    seal, current = sealed_rows(seal_path)
    grouped = {}
    for (wsi, run), record in current.items():
        grouped.setdefault(wsi, {})[run] = record
    if subset:
        if not 0 < len(grouped) < ref["counts"]["official"]:
            raise ValueError("A subset comparison requires a nonempty proper subset of the study WSI")
        runs = admit_v6_inputs(grouped, seal, ref, weights)
        if any(set(heads) != runs for heads in grouped.values()):
            raise ValueError("Subset comparison requires every historical head for each selected WSI")
    else:
        admit_v6_cohort(grouped, seal, ref, weights)
    original = n19_rows(csv_path, ref["predictions_csv_sha256"], set(grouped) if subset else None)
    completed, peak = compare_rows(original, current)
    scope = "SUBSET" if subset else "FULL historical TEST"
    difference = f"{peak:g}" if completed else "NA (no scored pair)"
    print(f"{scope}: {len(grouped)} WSI, {completed} scored and {len(current)-completed} refused "
          f"(WSI, run) pairs. Maximum absolute probability difference {difference}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--historical-assets", type=Path)
    mode.add_argument("--prepare-batch-example", nargs=2, type=Path, metavar=("WINDOW_MANIFEST", "OUTPUT_ROOT"))
    mode.add_argument("--compare-predictions", nargs=2, type=Path, metavar=("REFERENCE", "CURRENT"))
    mode.add_argument("--compare-n19", nargs=2, type=Path, metavar=("PREDICTIONS_CSV", "CURRENT_SEAL"))
    parser.add_argument("--subset", action="store_true", help="Compare only the WSI in the current N19 seal")
    args = parser.parse_args()
    if args.subset and not args.compare_n19:
        parser.error("--subset applies only to --compare-n19")
    if args.historical_assets:
        check_archive_exchange(args.historical_assets)
    elif args.prepare_batch_example:
        prepare_batch_example(*args.prepare_batch_example)
    elif args.compare_n19:
        compare_n19(*args.compare_n19, subset=args.subset)
    elif args.compare_predictions:
        compare_predictions(*args.compare_predictions)
    else:
        result = unittest.TextTestRunner(verbosity=2).run(
            unittest.defaultTestLoader.loadTestsFromTestCase(PhysicalBinding)
        )
        raise SystemExit(0 if result.wasSuccessful() else 1)
