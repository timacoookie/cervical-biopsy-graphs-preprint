"""Access the eligible development windows in their original order."""
from pathlib import Path

import numpy as np
import polars as pl


def development_binding(config, names, *, verify_features=True):
    from icaird_training.data import receipt

    sources = {}
    splits = ("train", "valid")
    cache_files = [s + "/p.parquet" for s in splits]
    adapted_files = []
    for name in names:
        encoder, variant = name.split("/")
        members = ([f"{s}/{encoder}.npy" for s in ("train", "valid")] if variant == "M0"
                   else [f"{s}/{name}.npy" for s in ("train", "valid")])
        sources[name] = members
        (cache_files if variant == "M0" else adapted_files).extend(members)
    cache = receipt(Path(config["patch_cache"]), files=cache_files if verify_features else ())
    adapted = None
    if adapted_files:
        adapted = receipt(Path(config["patch_features"]), files=adapted_files if verify_features else ())
        if adapted["binding"]["cache"] != cache["identity"]:
            raise ValueError("The feature export is bound to a different ordered patch cache")
    identities = {}
    for name, members in sources.items():
        base = name.endswith("/M0")
        record = cache if base else adapted
        identities[name] = {"files": {m:record["files"][m] for m in members},
                            "encoder_or_adapter": name.split("/")[0] if base else adapted["binding"]["models"][name]}
    population = {s: {"table": cache["files"][f"{s}/p.parquet"],
                      "order": cache["binding"]["cohort"][s]["ordered_uid_sha256"]} for s in splits}
    return population, identities


def development(config):
    target_names = [t["name"] for t in config["targets"]]
    data = {}
    for split in ("train", "valid"):
        frame = pl.read_parquet(Path(config["patch_cache"]) / split / "p.parquet")
        if frame.height != config["eligible_rows"][split]:
            raise ValueError(f"Eligible {split} denominator differs")
        if frame.select("wsi", "patch_id").is_duplicated().any():
            raise ValueError("Duplicate eligible window")
        local = frame["local_label"].to_numpy()
        if set(local) != set(config["classes"]):
            raise ValueError("Local diagnosis differs from the four study classes")
        y = np.asarray(frame.select(target_names).to_numpy(), dtype=np.float64)
        if not np.isfinite(y).all():
            raise ValueError("Retrieval and reported probes require all 15 targets on eligible windows")
        data[split] = dict(y=y, classes=local, wsi=frame["wsi"].to_numpy(),
                           patch=frame["patch_id"].to_numpy())
    if set(data["train"]["wsi"]) & set(data["valid"]["wsi"]):
        raise ValueError("TRAIN and VALID overlap by slide")
    return data


def features(config, data, name, split):
    encoder, variant = name.split("/")
    if variant == "M0":
        path = Path(config["patch_cache"]) / split / (encoder + ".npy")
    else:
        path = Path(config["patch_features"]) / split / encoder / (variant + ".npy")
    x = np.load(path, mmap_mode="r", allow_pickle=False)
    if x.dtype != np.float32 or x.shape != (len(data[split]["y"]), 1024):
        raise ValueError(f"Expected ordered FP32 window features at {path}")
    return x
