"""Select a teacher or adapter by its run, scientific recipe and BEST checkpoint."""
import hashlib
import io
import json
from pathlib import Path

from icaird_data.identity import file_sha

from .data import config, identity, receipt
from .hint_models import teacher_for_mode

STUDY_CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def checkpoint_binding(kind, cache, cfg, *, encoder=None, variant=None, teacher=None):
    if kind == "adapter":
        protocol = {key: value for key, value in cfg.items() if key != "variants"}
        protocol["variant"] = cfg["variants"][variant]
    else:
        protocol = cfg
    return {"kind": kind, "cache": cache["identity"], "encoder": encoder,
            "variant": variant, "protocol": protocol, "teacher": teacher}


def write_selection(folder, binding, step):
    selected = {"format": "icaird-local-best-v2", "selection": "BEST", "binding": binding,
                "selection_step": int(step), "source_best_sha256": file_sha(folder / "best.pt")}
    (folder / "selected.json").write_text(json.dumps(selected, indent=2) + "\n")


def best_reference(folder, binding, *, checksum=None):
    """A recorded original uses the checksum of that run’s selected source BEST."""
    path = folder / "best.pt"
    if checksum is None:
        checksum = file_sha(path)
    pointer = folder / "selected.json"
    if pointer.is_file():
        ref = json.loads(pointer.read_text())
        if (ref.get("format") != "icaird-local-best-v2" or ref.get("selection") != "BEST"
                or ref.get("binding") != binding or ref.get("source_best_sha256") != checksum):
            raise ValueError(f"Selected BEST has a different run, recipe, teacher or file: {folder}")
        return ref

    key = (f"{binding['encoder']}/{binding['variant']}" if binding["kind"] == "adapter"
           else binding["kind"])
    original = config(STUDY_CONFIGS, "historical").get(key)
    if (not original or original["source_best_sha256"] != checksum
            or original["protocol_sha256"] != identity(binding["protocol"])):
        raise ValueError(f"Missing selected.json or an exact historical BEST binding for {key}")
    teacher = binding["teacher"]
    if original.get("teacher_best_sha256") != (teacher["source_best_sha256"] if teacher else None):
        raise ValueError(f"Historical adapter {key} used another teacher BEST")
    return {"format": "historical-original", "selection": "BEST", "run": key, **original}


def selected_model(folder, binding):
    import torch

    # Verify the exact byte buffer passed to the loader, including for historical
    # snapshots which may contain optimizer and RNG objects.
    data = (folder / "best.pt").read_bytes()
    ref = best_reference(folder, binding, checksum=hashlib.sha256(data).hexdigest())
    local = ref["format"] == "icaird-local-best-v2"
    saved = torch.load(io.BytesIO(data), map_location="cpu", weights_only=local)
    if local and (saved.get("binding") != binding or saved.get("selection") != "BEST"
                  or saved.get("selection_step") != ref["selection_step"]):
        raise ValueError(f"BEST metadata differs from the selected run: {folder}")
    return ref, saved["model"]


def split_bindings(cache, batch):
    return {s: {"file": s + ".npy", "rows": cache["binding"]["cohort"][s]["windows"],
                "ordered_uid_sha256": cache["binding"]["cohort"][s]["ordered_uid_sha256"],
                "columns": 256, "dtype": "float32", "export_batch": batch}
            for s in ("train", "valid")}


def teacher_context(run, cache, configs, kind, *, weights=False):
    cfg = config(configs, "mlp15" if kind == "mlp15" else "graph")
    binding = checkpoint_binding(kind, cache, cfg)
    folder = run / "teachers" / kind
    if weights:
        best, state = selected_model(folder, binding)
    else:
        best, state = best_reference(folder, binding), None
    batch = cfg["export_batch"] if kind == "mlp15" else cfg["export_batch"][kind]
    export_binding = {"cache": cache["identity"], "kind": kind, "best": best,
                      "splits": split_bindings(cache, batch)}
    return state, best, export_binding


def checked_targets(run, cache, configs, kind, splits):
    """Select the expected teacher from the recipe, independently of the target directory."""
    _, best, expected = teacher_context(run, cache, configs, kind)
    root = run / "targets" / kind
    records = receipt(root, [s + ".npy" for s in splits])
    if records["binding"] != expected or set(records["files"]) != {"train.npy", "valid.npy"}:
        raise ValueError(f"Targets differ from the selected {kind} BEST, split or P order")
    return {"kind": kind, "source_best_sha256": best["source_best_sha256"],
            "targets_sha256": records["identity"]}


def adapter_binding(cache, cfg, encoder, variant, teachers):
    kind = teacher_for_mode(cfg["variants"][variant]["mode"])
    return checkpoint_binding("adapter", cache, cfg, encoder=encoder, variant=variant,
                              teacher=teachers[kind] if kind else None)
