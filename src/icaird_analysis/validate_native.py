"""Manual agreement check on the three VALID bags of the archived native CLAM check."""
import argparse
from pathlib import Path

import numpy as np
import torch

from icaird_slide.inference import adapt_bag, load_adapter, load_clam, numerical_context
from .io import digest, read_json, sha256, write_json
from .native_clam import (_prefix_reductions, equivalent, export_statistics,
                          ranked_order, reduce_statistics, resolve_block_rows)
from .qupath_reference import pinned_json


def validation_identity(reference, settings, runs, checkpoints, device):
    """Identify the code, original bags, selected weights and numerical environment."""
    src = Path(__file__).resolve().parents[1]
    modules = ("icaird_analysis/validate_native.py", "icaird_analysis/native_clam.py",
               "icaird_slide/inference.py", "icaird_slide/model.py",
               "icaird_training/adapter.py", "icaird_training/hint_models.py")
    return {"reference":reference, "source_sha256":{n:sha256(src/n) for n in modules},
            "model_contract":settings["science"]["model"], "native_model_sha256":settings["native"]["model_sha256"],
            "heads":{r["run_id"]:checkpoints["models"][r["run_id"]]["weights_sha256"] for r in runs},
            "adapters":{r["representation_id"]:checkpoints["adapters"][r["representation_id"]]["weights_sha256"]
                        for r in runs}, "device":str(device),"torch":str(torch.__version__),"numpy":np.__version__}


def case_digest(rows):
    return digest(sorted([r["wsi"],r["model"],r["block_rows"],r["target_branch"],float(r["removed_fraction"])]
                         for r in rows))


def validation_status(path, identity):
    if path is None or not Path(path).exists():
        return {"status":"NOT RUN"}
    path = Path(path)
    report = read_json(path)
    if (report.get("schema") != "icaird-manual-native-v1" or report.get("inputs") != identity or
            case_digest(report["rows"]) != identity["reference"]["cases_sha256"]):
        raise ValueError("Native report does not cover the current implementation and archived VALID cases")
    passed = all(r["pass"] is True for r in report["rows"])
    if report["status"] != ("PASS" if passed else "FAIL"):
        raise ValueError("Inconsistent native report status")
    return {"status":report["status"], "report_sha256":sha256(path), "rows":len(report["rows"])}


def reference_forward(model, features, device):
    with numerical_context(device):
        tensor = torch.from_numpy(np.array(features, copy=True)).to(device)
        logits, prob, decision, raw, _ = model(tensor, label=None, instance_eval=False)
    return (logits.cpu().numpy().reshape(4), prob.cpu().numpy().reshape(4),
            int(decision.item()), raw.cpu().numpy().T)


def cached_file(record, relocated):
    original = Path(record["path"])
    return original if relocated is None else relocated / original.parent.name / original.name


def validate(args):
    ref = read_json(args.reference)["native_validation"]
    manifest = pinned_json(args.manifest,ref["xai_manifest_sha256"])
    old = pinned_json(args.receipt,ref["native_receipt_sha256"])
    v6 = read_json(args.checkpoints)
    source = {(r["wsi"],r["model"],r["block_rows"],r["target_branch"],r["removed_fraction"]): r for r in old["rows"]}
    bags = sorted(manifest["validation_bags"],key=lambda b:(b["n_windows"],b["wsi"]))
    if (sorted(b["n_windows"] for b in bags) != ref["validation_windows"] or
            len(source) != ref["rows"] or old["status"] != "PASS"):
        raise ValueError("Original VALID bags or verification receipt differ")
    runs = [r for r in read_json(args.runs) if r["run_id"] in manifest["model_bindings"]]
    if len(runs) != 18:
        raise ValueError("Expected the 18 matched VALID heads")
    settings = read_json(args.settings)
    settings["native"]["repository"] = str(args.clam)
    heads, adapters, base, patch_ids = {}, {}, {}, {}
    for run in runs:
        rid, rep = run["run_id"], run["representation_id"]
        record = manifest["model_bindings"][rid]
        if (record["source_best_sha256"] != v6["models"][rid]["source_best_sha256"] or
                record["weights_sha256"] != v6["models"][rid]["weights_sha256"] or
                record["adapter_sha256"] != v6["adapters"][rep]["source_best_sha256"]):
            raise ValueError("The VALID checkpoint source and V6 run differ")
        heads[rid] = load_clam(run,settings,args.models,"cpu",expected_sha256=record["weights_sha256"])
        if rep not in adapters:
            adapters[rep] = load_adapter(run,args.adapters,"cpu",expected_sha256=v6["adapters"][rep]["weights_sha256"])
    for bag in bags:
        wsi = bag["wsi"]
        geometry = pinned_json(cached_file(bag["S"],args.valid_cache),bag["S"]["sha256"])
        if digest(geometry["accepted_rows"]) != bag["S_sha256"]:
            raise ValueError("Different VALID patch order")
        patch_ids[wsi] = [r["patch_id"] for r in geometry["accepted_rows"]]
        for enc, files in bag["representations"].items():
            f = files["features"]
            path = cached_file(f,args.valid_cache)
            if sha256(path) != f["sha256"]:
                raise ValueError("Archived VALID base features differ")
            base[wsi,enc] = np.load(path,mmap_mode="r",allow_pickle=False)
    rows = []
    for rep, adapter in adapters.items():
        device = args.device
        group = [r for r in runs if r["representation_id"] == rep]
        adapted = {}
        adapter.to(device)
        for bag in bags:
            wsi = bag["wsi"]
            block, _ = resolve_block_rows(bag["n_windows"],device,operation="adapter")
            adapted[wsi] = adapt_bag(adapter,base[wsi,group[0]["encoder"]],device,block)
        adapter.cpu()
        for run in group:
            rid = run["run_id"]
            model = heads[rid].to(device)
            for wsi, features in adapted.items():
                n = len(features)
                counts = [min(n-1,int(n*f)) for f in (0,.2,.9)]
                for block in (257,8192):
                    raw,z = export_statistics(model,features,device=device,block_rows=block)
                    logits,_,weights = reduce_statistics(raw,z)
                    for branch in range(4):
                        order = ranked_order(raw[:,branch],patch_ids[wsi])
                        prefix = _prefix_reductions(raw,z,order,counts,weights,logits)
                        for fraction,count in zip((0,.2,.9),counts,strict=True):
                            if not fraction and branch:
                                continue
                            keep = np.ones(n,bool)
                            keep[order[:count]] = False
                            expected = source[wsi,rid,block,branch,fraction]
                            native_l,native_p,decision,native_a = reference_forward(model,features[keep],device)
                            ll,pp,_ = reduce_statistics(raw,z,keep)
                            pl,pr = prefix[count]
                            agree = (len(native_a) == expected["n_retained"] and
                                     np.allclose(raw[keep],native_a,rtol=1e-4,atol=1e-4) and
                                     all(equivalent(x,native_l,probabilities=False) for x in (ll,pl,expected["native_logits"])) and
                                     all(equivalent(x,native_p) for x in (pp,pr,expected["native_probabilities"])) and
                                     int(pp.argmax()) == decision == int(native_p.argmax()))
                            rows.append({"wsi":wsi,"model":rid,"target_branch":branch,
                                         "block_rows":block,"removed_fraction":fraction,"pass":bool(agree),
                                         "max_raw_error":float(np.max(np.abs(raw[keep]-native_a))),
                                         "max_logit_error":float(np.max(np.abs(ll-native_l))),
                                         "max_probability_error":float(np.max(np.abs(pp-native_p)))})
            model.cpu()
    if case_digest(rows) != ref["cases_sha256"]:
        raise ValueError("The new native run did not cover the archived set of VALID cases")
    passed = len(rows) == 972 and all(r["pass"] for r in rows)
    identity = validation_identity(ref, settings, runs, v6, args.device)
    write_json(args.output,{"schema":"icaird-manual-native-v1","inputs":identity,
                            "status":"PASS" if passed else "FAIL","rows":rows})
    if not passed:
        raise ValueError(f"Native validation differs; see {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","receipt","models","adapters","clam","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--reference",type=Path,default=Path("configs/analysis_reference_v6.json"))
    parser.add_argument("--settings",type=Path,default=Path("configs/slide_method.json"))
    parser.add_argument("--runs",type=Path,default=Path("configs/slide_runs.json"))
    parser.add_argument("--checkpoints",type=Path,default=Path("configs/slide_checkpoints_v6.json"))
    parser.add_argument("--valid-cache",type=Path,help="relocated group_cache directory")
    parser.add_argument("--device",default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path")
    validate(args)


if __name__ == "__main__":
    main()
