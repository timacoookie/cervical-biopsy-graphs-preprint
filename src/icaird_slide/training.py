"""Whole-slide CLAM-MB training and VALID checkpoint selection."""

import random
from pathlib import Path

import numpy as np
import torch

from icaird_training.slide_bags import population_binding, representation_binding

from .model import create_model, make_optimizer, objective
from .metrics import CLASSES as LABELS, confusion_metrics
from .io import atomic_json, new_directory, read_json, read_rows, sha256_file


def epoch_order(count, seed, epoch):
    if any(type(value) is not int for value in (count, seed, epoch)) or count < 1 or seed < 0 or epoch < 1:
        raise ValueError("Positive WSI count/epoch and a nonnegative seed are required")
    return np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(count).tolist()


def _features(values, device, *, finite_validated=False):
    if torch.is_tensor(values):
        tensor = values
    else:
        array = np.asarray(values)
        if array.dtype != np.float32:
            raise ValueError("Whole-WSI features must already be FP32")
        tensor = torch.as_tensor(array)
    if tensor.ndim != 2 or tensor.shape[1] != 1024 or len(tensor) < 1 or tensor.dtype != torch.float32:
        raise ValueError("Whole-WSI features must be nonempty FP32[N,1024]")
    if not finite_validated and not bool(torch.isfinite(tensor).all()):
        raise FloatingPointError("Nonfinite whole-WSI features")
    return tensor.to(device)


def _finite(values):
    # Adam's scalar step counters remain on CPU for ordinary CUDA Adam. Keep
    # these compact checks on their own devices instead of stacking mixed flags.
    groups = {}
    for value in values:
        if torch.is_tensor(value):
            groups.setdefault((value.device, value.dtype), []).append(value.detach().reshape(-1))
    return all(bool(torch.isfinite(torch.cat(parts)).all()) for parts in groups.values())


def _observations(result, rows):
    scalars = torch.stack([result[key].detach() for key in ("slide_ce", "instance_loss", "total_loss")])
    # One transfer/synchronization; concatenation does not change FP32 values.
    values = torch.cat((scalars, result["probabilities"].detach().reshape(4),
                        result["logits"].detach().reshape(4))).cpu().tolist()
    ce, inst, total = values[:3]
    probabilities, logits = values[3:7], values[7:11]
    return {"slide_ce": ce, "instance_loss": inst, "total_loss": total,
            "instance_enabled": result["instance_enabled"], "small_bag": result["small_bag"],
            "rows": rows, "probabilities": probabilities, "logits": logits,
            "prediction": int(np.argmax(logits))}


def train_step(model, optimizer, features, label, device, *, finite_validated=False):
    """One complete bag, one Adam update. Any exception requires durable replay."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    values = _features(features, device, finite_validated=finite_validated)
    result = objective(model, values, int(label), instance=True)
    if not _finite(result[key] for key in ("logits", "slide_ce", "instance_loss", "total_loss")):
        raise FloatingPointError("Nonfinite CLAM objective")
    result["total_loss"].backward()
    if not _finite(parameter.grad for parameter in model.parameters() if parameter.grad is not None):
        raise FloatingPointError("Nonfinite CLAM gradients")
    optimizer.step()
    if not _finite([*model.parameters(), *(value for state in optimizer.state.values() for value in state.values())]):
        raise FloatingPointError("Nonfinite CLAM/Adam after update")
    observation = _observations(result, len(values))
    optimizer.zero_grad(set_to_none=True)
    return observation


def valid_step(model, features, label, device, *, finite_validated=False):
    model.eval()
    with torch.inference_mode():
        values = _features(features, device, finite_validated=finite_validated)
        result = objective(model, values, int(label), instance=False)
        if not _finite(result[key] for key in ("logits", "probabilities", "slide_ce")):
            raise FloatingPointError("Nonfinite CLAM VALID prediction")
        return _observations(result, len(values))


def validation_metrics(rows):
    """One equal-weight observation per WSI, with no absent-class macro shortcut."""
    if not rows or len({row["wsi"] for row in rows}) != len(rows):
        raise ValueError("VALID must contain each unique WSI exactly once")
    truth = np.asarray([row["label"] for row in rows], dtype=np.int64)
    predicted = np.asarray([row["predicted"] for row in rows], dtype=np.int64)
    losses = np.asarray([row["slide_ce"] for row in rows], dtype=np.float64)
    probabilities = np.asarray([row["probabilities"] for row in rows], dtype=np.float64)
    if (np.any(truth < 0) or np.any(truth > 3) or np.any(predicted < 0) or np.any(predicted > 3)
            or probabilities.shape != (len(rows), 4) or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0) or not np.allclose(probabilities.sum(1), 1, atol=1e-6, rtol=0)
            or not np.array_equal(predicted, probabilities.argmax(1))
            or not np.isfinite(losses).all() or np.any(losses < 0)):
        raise ValueError("Invalid official WSI labels, argmax probabilities or slide CE")
    support = np.bincount(truth, minlength=4)
    if np.any(support == 0):
        missing = [LABELS[index] for index in np.flatnonzero(support == 0)]
        raise ValueError(f"Missing true VALID classes; four-class BEST is refused: {missing}")
    matrix = np.bincount(truth * 4 + predicted, minlength=16).reshape(4, 4)
    f1, recall = confusion_metrics(matrix)
    return {"complete": True, "coverage_exactly_once": True, "observation_unit": "WSI",
            "wsis": len(rows), "class_order": list(LABELS), "support": support.tolist(),
            "confusion_matrix": matrix.tolist(), "macro_f1": float(f1.mean()),
            "slide_ce": float(losses.mean()), "balanced_accuracy": float(recall.mean()),
            "malignant_to_normal_inflammation": int(matrix[3, 0]),
            "per_class": [{"class_id": i, "class": LABELS[i], "support": int(support[i]),
                           "f1": float(f1[i]), "recall": float(recall[i])} for i in range(4)]}


def improves(candidate, incumbent):
    """Exact lexicographic order, with no epsilon and no rounded comparisons."""
    def key(value):
        metrics = value["metrics"]
        if (not np.isfinite(metrics["macro_f1"]) or not np.isfinite(metrics["slide_ce"])
                or metrics["slide_ce"] < 0):
            raise ValueError("BEST requires finite unrounded WSI F1 and slide CE")
        return metrics["macro_f1"], -metrics["slide_ce"], -value["epoch"]

    candidate_key = key(candidate)
    return incumbent is None or candidate_key > key(incumbent)


def validation_transition(state, candidate, patience):
    improved = improves(candidate, state["best_validation"])
    state["bad_epochs"] = 0 if improved else state["bad_epochs"] + 1
    if improved:
        state["best_validation"] = candidate
    state["last_validation"] = candidate
    state["early_stopped"] = state["bad_epochs"] >= patience
    return improved


def file_stamp(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def bag_manifest(path, runs, *, study_reference=None):
    ready_path = path.with_name("bags.ready.json")
    if not ready_path.is_file():
        raise ValueError("Missing CLAM bag provenance. Re-export TRAIN/VALID bags from the prepared S windows.")
    ready = read_json(ready_path)
    stamp = file_stamp(path)
    if ready.get("schema") != "icaird-clam-bags-v1" or sha256_file(path) != ready.get("manifest_sha256"):
        raise ValueError("CLAM manifest differs from its feature export")
    records = read_rows(path)
    if file_stamp(path) != stamp:
        raise ValueError("CLAM manifest changed while reading")
    expected = {r["representation_id"] for r in runs}
    parents = ready["adapter_best_sha256"]
    if set(parents) != {rep for rep in expected if not rep.endswith("/M0")}:
        raise ValueError("CLAM inputs require the selected BEST for every learned representation")
    per_variant, bindings = {}, {}
    for row in records:
        split = row["split"]
        label, count = int(row["label"]), int(row["n_windows"])
        wsi, encoder, variant = row["wsi"], row["encoder"], row["variant"]
        rep = f"{encoder}/{variant}"
        if (split not in {"train", "valid"} or label not in range(4) or count < 1 or not wsi
                or rep not in expected or (row["adapter_best_sha256"] or None) != parents.get(rep)):
            raise ValueError("Incorrect WSI, split, representation or parent BEST in CLAM manifest")
        for field in ("ordered_keys_sha256", "features_sha256", "adapter_best_sha256"):
            if field == "adapter_best_sha256" and variant == "M0":
                continue
            if len(row[field]) != 64 or len(bytes.fromhex(row[field])) != 32:
                raise ValueError(f"Invalid {field} for {wsi}/{rep}")
        feature = Path(row["features"])
        if feature.is_absolute() or (variant != "M0" and feature != Path(split, encoder, wsi, variant+".npy")):
            raise ValueError(f"Feature path does not belong to the exported CLAM bag: {wsi}/{rep}")
        bags = per_variant.setdefault(rep, {"train": {}, "valid": {}})[split]
        if wsi in bags:
            raise ValueError(f"Repeated whole slide: {rep}/{wsi}")
        bags[wsi] = {**row, "label": label, "n_windows": count, "path": path.parent / feature}
    if set(per_variant) != expected:
        raise ValueError("The training manifest must cover all configured representations")
    reference = study_reference
    for rep, splits in per_variant.items():
        if not splits["train"] or not splits["valid"] or splits["train"].keys() & splits["valid"].keys():
            raise ValueError("TRAIN and VALID require nonempty disjoint rosters")
        if {r["label"] for r in splits["valid"].values()} != set(range(4)):
            raise ValueError("VALID must include all four classes")
        population = population_binding(splits)
        if reference is not None and population != reference:
            raise ValueError("WSI roster, labels, counts or S order differ from the expected CLAM cohort")
        reference = population
        bindings[rep] = representation_binding(rep, splits, population, parents.get(rep))
    return per_variant, bindings


def verify_bag_files(splits):
    for bags in splits.values():
        for row in bags.values():
            path = row["path"]
            stamp = file_stamp(path)
            if sha256_file(path) != row["features_sha256"] or file_stamp(path) != stamp:
                raise ValueError(f"CLAM bag bytes differ from the feature export: {path}")
            row["stamp"] = stamp


def read_bag(row):
    path = row["path"]
    if file_stamp(path) != row["stamp"]:
        raise ValueError(f"Verified CLAM bag changed before use: {path}")
    values = np.load(path, allow_pickle=False)
    if (values.shape != (row["n_windows"], 1024) or values.dtype != np.float32
            or file_stamp(path) != row["stamp"]):
        raise ValueError(f"CLAM bag differs from ordered S: {path}")
    return values


def train_branches(args, settings, runs):
    ref_path = Path(__file__).resolve().parents[2] / "configs" / "slide_training_cohort_v6.json"
    reference = read_json(ref_path) if args.cohort == "v6" else None
    by_variant, bindings = bag_manifest(args.bags, runs, study_reference=reference)
    requested = [r for r in runs if args.run_id is None or r["run_id"] == args.run_id]
    if not requested:
        raise ValueError("Unknown run ID")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    verified = set()
    for run in requested:
        rep = run["representation_id"]
        bags = by_variant[rep]
        if rep not in verified:
            verify_bag_files(bags)
            verified.add(rep)
        seed = run["seed"]
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed)
        model = create_model(settings, seed).to(args.device)
        optimizer = make_optimizer(model, settings)
        # Apply each epoch permutation to the lexical WSI order.
        train = sorted(bags["train"].items())
        valid = sorted(bags["valid"].items())
        state = {"best_validation": None, "bad_epochs": 0}
        history = []
        science = settings["science"]
        with new_directory(args.output / run["run_id"]) as out:
            for epoch in range(1, science["max_epochs"] + 1):
                for index in epoch_order(len(train), seed, epoch):
                    _, bag = train[index]
                    train_step(model, optimizer, read_bag(bag), bag["label"], args.device)
                predictions = []
                for wsi, bag in valid:
                    result = valid_step(model, read_bag(bag), bag["label"], args.device)
                    predictions.append({"wsi": wsi, "label": bag["label"], "predicted": result["prediction"],
                                        **{k: result[k] for k in ("probabilities", "logits", "slide_ce")}})
                record = {"epoch": epoch, "metrics": validation_metrics(predictions)}
                history.append(record)
                if validation_transition(state, record, science["patience"]):
                    torch.save({"model": model.state_dict(), "run_id": run["run_id"], "epoch": epoch,
                                "features_binding": bindings[rep]},
                               out / "best.pt")
                    atomic_json(out / "best_valid.json", {"run": run, "features_binding": bindings[rep],
                                                          **record, "predictions": predictions})
                if state["early_stopped"]:
                    break
            selected = read_json(out / "best_valid.json")
            selected.update(checkpoint_role="VALID-selected BEST", source_best_sha256=sha256_file(out/"best.pt"))
            atomic_json(out / "best_valid.json", selected)
            atomic_json(out / "valid_history.json", history)
