"""Manual, CPU-only checks for the V6 scoring and public table contracts."""
import copy
import csv
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from icaird_slide.report import subgroup_memberships, merge_sites
from icaird_slide.scoring import _subgroups, _truth
from icaird_slide.statistics import canonical_sha
from icaird_slide.study_v6 import admit_v6_cohort, admit_v6_metadata
from icaird_slide.tables_v6 import write_v6_table

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open(encoding="utf-8",newline="") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def miniature_cohort():
    # Three fictitious identifiers exercise exactly the production admission code.
    checkpoints = {"models":{}, "adapters":{}, "mask_registry_sha256":"masks"}
    for head in ("head-A","head-B"):
        checkpoints["models"][head] = {
            "source_best_sha256":canonical_sha([head,"best"]),
            "weights_sha256":canonical_sha([head,"neutral"]),
        }
    slides = {"A":4, "B":7, "C":0}
    predictions = {w:{head:{"S_sha256":canonical_sha([w,count]),"n_windows":count,
                            "status":"COMPLETE" if count else "NO_TISSUE"}
                      for head in checkpoints["models"]} for w,count in slides.items()}
    ref = {"schema":"icaird-v6-test-v1","counts":{"official":3,"complete":2,"no_tissue":1,"heads":2},
           "official_sha256":canonical_sha(["A","B","C"]), "complete_sha256":canonical_sha(["A","B"]),
           "no_tissue_sha256":canonical_sha(["C"]),
           "window_counts_and_order_sha256":canonical_sha([[w,n,canonical_sha([w,n])] for w,n in sorted(slides.items())]),
           "runs_sha256":"runs", "protocol_sha256":"protocol"}
    seal = {"historical_mask_bindings":dict.fromkeys(slides,"masks"),"runs_sha256":"runs",
            "protocol_sha256":"protocol","checkpoint_roles":dict.fromkeys(checkpoints["models"],"VALID-selected BEST")}
    for k in ("weights_sha256","source_best_sha256"):
        seal[k] = {m:r[k] for m,r in checkpoints["models"].items()}
    return predictions,seal,ref,checkpoints


class TestDiagnosticRelease(unittest.TestCase):
    def test_extra_refusal_and_swapped_cohort(self):
        pred,seal,ref,weights = miniature_cohort()
        self.assertEqual(admit_v6_cohort(pred,seal,ref,weights),["A","B"])
        extra = copy.deepcopy(pred)
        for row in extra["A"].values():
            row.update(status="NO_TISSUE",n_windows=0)
        with self.assertRaisesRegex(ValueError,"NO_TISSUE rosters"):
            admit_v6_cohort(extra,seal,ref,weights)
        swapped = {**pred,"A":pred["C"],"C":pred["A"]}
        with self.assertRaisesRegex(ValueError,"NO_TISSUE rosters"):
            admit_v6_cohort(swapped,seal,ref,weights)

    def test_two_extracted_heads_cannot_trade_bindings(self):
        pred,seal,ref,weights = miniature_cohort()
        a,b = seal["weights_sha256"].values()
        seal["weights_sha256"] = {"head-A":b, "head-B":a}
        with self.assertRaisesRegex(ValueError,"extracted weights"):
            admit_v6_cohort(pred,seal,ref,weights)

    def test_absent_site_retains_overall(self):
        metadata = {"one":{"StainingSiteID":"UNKNOWN"}}
        truth = _truth(merge_sites([{"wsi":"one","label":"3"}],metadata),["one"])
        self.assertEqual(subgroup_memberships(truth["one"]["site"]),("all","unknown_site"))
        groups = _subgroups(["one"],truth)
        self.assertEqual(groups["all"],groups["unknown_site"])

    def test_general_sites_keep_distinct_groups_and_bootstrap_strata(self):
        from icaird_slide.statistics import resampling_plan

        sites = {"A": 9, "B": " Hospital_A ", "C": "2", "D": "8", "E": "unknown"}
        metadata = {w: {"StainingSiteID": site} for w, site in sites.items()}
        annotations = [{"wsi": w, "label": 1} for w in sites]
        merged = merge_sites(annotations, metadata, historical_v6=False)
        truth = _truth(merged, sites, historical_v6=False)
        groups = _subgroups(sites, truth, historical_v6=False)
        self.assertEqual(groups["all"], list(sites))
        expected = {"site_9": "A", "site_Hospital_A": "B", "seen_1_2_3_4_5_7": "C",
                    "held_6_8": "D", "unknown_site": "E"}
        for group, wsi in expected.items():
            self.assertEqual(groups[group], [wsi])
        strata = resampling_plan(truth.values())["strata"]
        self.assertEqual({json.loads(row["id"])[1] for row in strata},
                         {"9", "Hospital_A", "2", "8", "UNKNOWN"})
        with self.assertRaisesRegex(ValueError, "Unmapped staining site"):
            _truth(merged, sites)
        with self.assertRaisesRegex(ValueError, "Known truth site conflicts"):
            merge_sites([{"wsi": "A", "site": "Hospital_A"}], {"A": metadata["A"]},
                        historical_v6=False)

    def test_verified_patient_in_laboratory_metadata(self):
        from icaird_slide.statistics import resampling_plan, v6_resampling_roster

        sites = {"A":{"StainingSiteID":"2","verified_patient_id":"person"},
                 "B":{"StainingSiteID":"2","patient_id":"person","patient_id_verified":"true"}}
        source = [{"wsi":w,"label":"1"} for w in sites]
        truth = _truth(merge_sites(source,sites),list(sites))
        self.assertEqual(resampling_plan(truth.values())["unit"], "patient_cluster")
        with self.assertRaisesRegex(ValueError,"repeated patients"):
            admit_v6_metadata(truth,sites,{})
        with self.assertRaisesRegex(ValueError,"repeated patients"):
            v6_resampling_roster(truth)
        with self.assertRaisesRegex(ValueError,"Conflicting confirmed"):
            merge_sites([{**source[0],"verified_patient_id":"different"},source[1]],sites)
        sites["B"]["patient_id_verified"] = "false"
        truth = _truth(merge_sites(source,sites),list(sites))
        self.assertIsNone(truth["B"]["verified_patient_id"])
        self.assertEqual(resampling_plan(truth.values())["unit"], "WSI")

        sites = {w: {"StainingSiteID": "2"} for w in ("A", "B")}
        truth = _truth(merge_sites(source, sites), list(sites))
        original = resampling_plan(v6_resampling_roster(truth).values())
        sites["B"]["verified_patient_id"] = "only-B"
        truth = _truth(merge_sites(source, sites), list(sites))
        replay = resampling_plan(v6_resampling_roster(truth).values())
        self.assertEqual(replay, original)
        self.assertEqual(len(replay["strata"]), 1)
        indices = replay["strata"][0]["unit_indices"]
        self.assertEqual([replay["units"][i]["id"] for i in indices], ["A", "B"])
        self.assertEqual([replay["units"][i]["wsi_indices"] for i in indices], [[0], [1]])

    def test_study_metadata_rejects_confirmed_repeat(self):
        truth = {w:{"verified_patient_id":"confirmed","label":1,"site":"2"} for w in ["A","B"]}
        with self.assertRaisesRegex(ValueError,"repeated patients"):
            admit_v6_metadata(truth,{w:{"StainingProtocol":"P"} for w in truth},{})

    def test_saved_metric_rows_match_published_schema_and_values(self):
        fixture = json.loads((ROOT/"checks/fixtures/diagnostic_metric_rows.json").read_text())
        bindings = json.loads((ROOT/"configs/slide_checkpoints_v6.json").read_text())["models"]
        for table,cohort in (("official_test_metrics","available_known_truth"),("diagnostic_all_runs","C18")):
            selected = [r for r in fixture if r["cohort"] == cohort]
            if table=="diagnostic_all_runs":
                selected = [{**r,"source_best_sha256":bindings[r["run_id"]]["source_best_sha256"],
                             "checkpoint_role":"VALID-selected BEST","nSeeds":1} for r in selected]
            filename = table+".csv"
            headers,original = read_csv(ROOT/"supplement/diagnostic"/filename)
            keyed = {(r["run_id"],r["subgroup"]):r for r in original}
            with TemporaryDirectory() as td:
                output = Path(td)/filename
                write_v6_table(output,selected)
                observed_headers,rows = read_csv(output)
                self.assertEqual(observed_headers,headers)
                for row in rows:
                    self.assertEqual(row,keyed[row["run_id"],row["subgroup"]])


TABLE_KEYS = {
    "diagnostic_scores": ("representation_id", "subgroup"),
    "diagnostic_contrasts": ("left", "right", "subgroup"),
    "diagnostic/controls_all": ("left", "right", "control_family", "subgroup"),
    "diagnostic/diagnostic_all_runs": ("run_id", "subgroup"),
    "diagnostic/official_test_metrics": ("run_id", "subgroup"),
    "diagnostic/class_sensitivity": ("run_id", "subgroup", "class"),
    "diagnostic/paired_errors_per_seed": ("encoder", "variant", "seed", "subgroup", "class"),
    "diagnostic/high_risk_misses": ("run_id", "subgroup", "definition"),
}


def keyed_rows(rows, fields, source):
    result = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        if key in result:
            raise ValueError(f"Duplicate row in {source}: {key}")
        result[key] = row
    return result


def cell(value):
    # Decode equivalent numeric and nested JSON spellings. Empty CSV cells and
    # text-valued NA reasons remain distinct from every numerical value.
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def compare_score_tables(folder):
    for table, fields in TABLE_KEYS.items():
        path = (ROOT / "supplement" / table).with_suffix(".csv")
        expected_header, original = read_csv(path)
        header, calculated = read_csv(folder / path.name)
        if header != expected_header:
            raise ValueError(f"Different published columns: {path.name}")
        expected = keyed_rows(original, fields, path)
        observed = keyed_rows(calculated, fields, folder / path.name)
        if expected.keys() != observed.keys():
            raise ValueError(f"Row keys differ in {path.name}: "
                             f"{len(expected.keys()-observed.keys())} missing, "
                             f"{len(observed.keys()-expected.keys())} unexpected")
        for key, row in expected.items():
            for name in header:
                a, b = row[name], observed[key][name]
                if a != b and cell(a) != cell(b):
                    raise ValueError(f"{path.name}, {key}, {name}: study={a}, calculated={b}")
        print(f"{path.name}: {len(expected)} rows match")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--scores"]:
        if len(sys.argv) != 3:
            raise SystemExit("Usage: check_diagnostics.py --scores PATH_TO_V6_SCORE_OUTPUT")
        compare_score_tables(Path(sys.argv[2]))
    else:
        unittest.main()
