"""Manual checks for frozen query keys, a changed learning rate, and resumable fits."""
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from icaird_analysis.compare import compare
from icaird_analysis.fit_protocol import fit_binding, fit_protocol, readout_binding
from icaird_analysis.io import digest, read_json, write_json
from icaird_analysis.publication import generation, unit
from icaird_analysis.retrieval import frozen_queries
from icaird_training.data import seal


class AnalysisBindings(unittest.TestCase):
    def test_historical_receipt_cannot_certify_current_native_forward(self):
        from icaird_analysis.validate_native import case_digest, validation_status
        row = {"wsi":"toy", "model":"head", "block_rows":2, "target_branch":0,
               "removed_fraction":0, "pass":True}
        inputs = {"source_sha256":{"adapter.py":"first"}, "reference":{"cases_sha256":case_digest([row])}}
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"native.json"
            self.assertEqual(validation_status(path,inputs)["status"], "NOT RUN")
            write_json(path, {"status":"PASS","rows":[row]})
            with self.assertRaisesRegex(ValueError,"current implementation"):
                validation_status(path,inputs)
            write_json(path, {"schema":"icaird-manual-native-v1","inputs":inputs,"status":"PASS","rows":[row]})
            self.assertEqual(validation_status(path,inputs)["status"], "PASS")
            inputs["source_sha256"]["adapter.py"] = "changed"
            with self.assertRaisesRegex(ValueError,"current implementation"):
                validation_status(path,inputs)

    def test_n20_seed_and_interval_settings(self):
        from icaird_analysis.fit_protocol import study_bootstrap
        from icaird_analysis.metric import paired_intervals

        config = read_json("configs/analysis.json")
        original = fit_protocol(config, "class_equal")
        self.assertEqual(study_bootstrap(config)["replicates"], 1000)
        config["probe"]["bootstrap"]["replicates"] = 50
        self.assertEqual(fit_protocol(config, "class_equal"), original)
        with self.assertRaisesRegex(ValueError, "Unsupported N20 bootstrap"):
            compare(config, None, "class_equal")
        config["probe"]["probe_seeds"] = [2718, 2718, 2718]
        with self.assertRaisesRegex(ValueError, "three distinct seeds"):
            fit_protocol(config, "class_equal")
        with self.assertRaisesRegex(ValueError, "three distinct seeds"):
            compare(config, None, "class_equal")
        with self.assertRaisesRegex(ValueError, "distinct fits"):
            paired_intervals({}, ["a"]*3, ["b"]*3)

    def test_join_frozen_valid_indices(self):
        valid = [{"wsi":"slide-"+str(i//2),"patch_id":str(i),"local_class":"low_grade"}
                 for i in range(21)]
        indices = [17,2,11]
        keys = [[i,valid[i]["wsi"],valid[i]["patch_id"],"low_grade"] for i in indices]
        ref = {"queries":3,"slides":3,"ordered_keys_sha256":digest(keys)}
        queries = frozen_queries(valid,indices,ref)
        with TemporaryDirectory() as tmp:
            from icaird_analysis.io import write_csv,read_csv
            from icaird_analysis.retrieval import neighbor_rows
            path = Path(tmp)
            write_csv(path/"queries.csv",queries)
            # Match the writer used for the real file, including a sparse VALID index.
            selections = {"phikon/M1":[{"indices":[0],"cosine":[.8]} for _ in queries]}
            write_csv(path/"neighbors.csv",neighbor_rows(queries,valid,[[[1]]]*3,selections))
            lookup = {r["query_row"]:r for r in read_csv(path/"queries.csv")}
            self.assertEqual(len(lookup),3)
            neighbors = read_csv(path/"neighbors.csv")
            self.assertEqual(Counter(r["query_row"] for r in neighbors),{str(i):2 for i in indices})
            for row in neighbors:
                i = int(row["query_row"])
                self.assertEqual(lookup[row["query_row"]]["patch_id"],valid[i]["patch_id"])
        with self.assertRaisesRegex(ValueError,"frozen"):
            frozen_queries(valid,indices[::-1],ref)

    def test_compare_rejects_changed_mlp_learning_rate(self):
        from icaird_analysis.cohort import development_binding

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = read_json(Path("configs/analysis.json"))
            config.update(patch_cache=str(root/"cache"),patch_features=str(root/"features"),
                          analysis_output=str(root),pair_registry=str(root/"pairs.csv"))
            name, other = "phikon/M1","phikon/M4-TC-L0.3"
            for folder in (root/"cache",root/"features"):
                (folder/"train"/"phikon").mkdir(parents=True)
                (folder/"valid"/"phikon").mkdir(parents=True)
            for split in ("train","valid"):
                (root/"cache"/split/"p.parquet").write_bytes(b"unused: metadata-only comparison")
                for rep in (name,other):
                    (root/"features"/split/(rep+".npy")).write_bytes(b"unused: metadata-only comparison")
            cache = seal(root/"cache",{"cohort":{s:{"ordered_uid_sha256":s} for s in ("train","valid")}})
            seal(root/"features",{"cache":cache["identity"],"models":{name:"a",other:"b"}})
            (root/"pairs.csv").write_text("lhs,rhs,scheme\n"+f"{other},{name},class_equal\n")
            population, identities = development_binding(config,[name,other],verify_features=False)
            for rep in (name,other):
                fit_config = deepcopy(config)
                if rep == other:
                    fit_config["probe"]["mlp"]["learning_rate_by_scheme"]["class_equal"] *= 2
                binding = fit_binding(fit_protocol(fit_config,"class_equal"),population,rep,identities[rep])
                dest = root/"probes"/"class_equal"/rep
                with generation(dest,binding):
                    pass
            with self.assertRaisesRegex(ValueError,"Different fit protocol"):
                compare(config,root/"comparison","class_equal")

    def test_reader_export_checks_blind_answer_and_final_contour(self):
        import csv
        import json
        from icaird_analysis.io import sha256
        from icaird_analysis.reader_export import (COLUMNS, DISPLAYED_RUN, accepted_readings,
                                                    check_decoded_readings)

        sid, wsi = "case_001", "example"
        slide = {"slide": sid, "wsi": wsi, "label": 0}
        decoder = {"package_id": "example-package", "manifest_sha256": "example-manifest",
                   "key": {"maps": {"map1": {**slide, "model": DISPLAYED_RUN}},
                           "patches": {"p1": {**slide, "patch_id": "window1"}}}}
        final = {"id": "region1", "ring": [[0,0],[2,0],[1,1],[0,0]]}
        earlier = {"id": "region1", "ring": [[0,0],[1,0],[1,1],[0,0]]}
        expected = [{"case": sid, "wsi": wsi, "label": 0, "frame": "reader-L0",
                     "patch_answers": {"window1":"yes"}, "contours": [final]}]
        common = {"slide": sid, "package_id": decoder["package_id"], "protocol": "doctor-qupath-slide-v3"}
        rows = [{**common, "phase":"patch", "item_id":"p1", "blind_answer":"yes", "answer":"no"},
                {**common, "phase":"roi", "item_id":"roi_" + sid, "answer":"marked",
                 "contours_json":json.dumps([final]), "blind_contours_json":json.dumps([earlier])},
                {**common, "phase":"map", "item_id":"map1", "answer":"viewed"}]
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"doctor_review.csv"
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=COLUMNS)
                writer.writeheader()
                writer.writerows(rows)
            ref = {"accepted_export_sha256":sha256(path), "manifest_sha256":"example-manifest",
                   "accepted_readings_sha256":digest(expected)}
            self.assertEqual(accepted_readings(path, decoder, ref), expected)
            for changes in ({"patch_answers":{"window1":"no"}}, {"contours":[earlier]}):
                with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "accepted reader export"):
                    check_decoded_readings([{**expected[0], **changes}], ref["accepted_readings_sha256"])
            path.write_bytes(path.read_bytes().replace(b",yes,", b",no,"))
            with self.assertRaisesRegex(ValueError, "export SHA-256"):
                accepted_readings(path, decoder, ref)

    def test_reader_rejects_nonmaximum_rank_exchange(self):
        from icaird_analysis.io import sha256
        from icaird_analysis.qupath_reference import ReaderReference
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, wsi, n = "uni/M1/seed-20260426", "example", 4
            cells = [[i,0,i+1,1] for i in range(n)]
            raw = np.tile(np.array([[0],[1],[2],[3]],dtype=np.float32),(1,4))
            rank = raw + 1
            np.save(root/"average_ranks.npy",rank)
            np.save(root/"raw_attention.npy",raw)
            write_json(root/"grid.json",[c+[(i+.5)/n*100] for i,c in enumerate(cells)])
            files = {f:{"sha256":sha256(root/f)} for f in ("average_ranks.npy","raw_attention.npy")}
            grid = {"file":"grid.json","sha256":sha256(root/"grid.json")}
            receipt = {"status":"COMPLETE","wsi":wsi,"model":model,"S_sha256":"S","n_windows":n,
                       "source_best_sha256":"BEST","identity":{"model":"weights"},"files":files}
            info = {"label":0,"ranks_sha256":files["average_ranks.npy"]["sha256"]}
            entry = {"prediction":{"run_id":model,"source_best_sha256":"BEST","model_identity":"weights","S_sha256":"S"}}
            # Isolate the rank gate after package admission.
            reader = ReaderReference.__new__(ReaderReference)
            reader.bundle, reader.maps = root, {(wsi,model):(grid,root,receipt,info,entry)}
            proof = {"S_sha256":"S","label":0,"n_windows":n}
            reader.compare(wsi,model,proof,cells,raw[:,0],"BEST")
            with self.assertRaisesRegex(ValueError,"QuPath grid"):
                reader.compare(wsi,model,proof,cells,raw[[1,0,2,3],0],"BEST")

    def test_resume_first_missing_fit_and_reject_changed_seed(self):
        calls = []
        with TemporaryDirectory() as tmp:
            final = Path(tmp)/"representation"
            binding = {"model":"same","scheme":"class_equal"}
            with self.assertRaises(InterruptedError):
                with generation(final,binding) as (stage,_):
                    with unit(stage/"ridge",readout_binding(binding,None)) as (out,reused):
                        self.assertFalse(reused)
                        calls.append("ridge")
                        write_json(out/"scores.json",{"score":1})
                    raise InterruptedError("between fits")
            self.assertFalse(final.exists())
            with generation(final,binding) as (stage,done):
                self.assertFalse(done)
                for name,seed in (("ridge",None),("mlp-2718",2718)):
                    with unit(stage/name,readout_binding(binding,seed)) as (out,reused):
                        if not reused:
                            calls.append(name)
                            write_json(out/"scores.json",{"score":2})
            self.assertEqual(calls,["ridge","mlp-2718"])
            with self.assertRaisesRegex(ValueError,"Incompatible"):
                with unit(final/"mlp-2718",readout_binding(binding,31415)):
                    pass


if __name__ == "__main__":
    unittest.main()
