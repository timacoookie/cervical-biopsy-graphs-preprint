"""Export residual features on S and their matched P rows using each selected adapter."""
import os

import numpy as np
import pandas as pd
import torch

from icaird_data.identity import file_stat, payload
from icaird_slide.io import read_json, sha256_file
from icaird_slide.statistics import canonical_sha

from .data import Population, config, make_matrix, new_directory, population_receipt, prep_identity, read_matrix, roster, seal
from .bindings import adapter_binding, checked_targets, selected_model
from .hint_models import create_hint_model
from .schema import CLASSES
from .slide_bags import write_bag_index
from .updates import configure_precision


def slide_orders(prepared, group, split):
    orders = {}
    for slide in group.itertuples(index=False):
        root = prepared / split / slide.slide_id
        path = root / "s.parquet"
        signature = read_json(root / "windows.ready.json")["files"]["s.parquet"]
        stamp = file_stat(path)
        if payload(path) != signature:
            raise ValueError(f"Changed S window table for {slide.slide_id}")
        frame = pd.read_parquet(path, columns=["slide_id", "slide_category", "split", "s_index", "patch_id", "ordinal"])
        if (not np.array_equal(frame.s_index, np.arange(len(frame))) or
                not (frame.slide_id == slide.slide_id).all() or not (frame.split == split).all() or
                not (frame.slide_category == slide.slide_category).all() or
                frame.patch_id.duplicated().any() or frame.ordinal.duplicated().any() or file_stat(path) != stamp):
            raise ValueError(f"WSI, split or S window order differs for {slide.slide_id}")
        order = [[patch, int(ordinal)] for patch, ordinal in zip(frame.patch_id, frame.ordinal, strict=True)]
        orders[slide.slide_id] = {"n_windows": len(order), "ordered_keys_sha256": canonical_sha(order)}
    return orders


@torch.inference_mode()
def export(prepared, cache, run, configs, device):
    configure_precision({"tf32": False})
    spec = config(configs, "adapters")
    variants = spec["variants"]
    slides = roster(prepared)
    source = population_receipt(cache)
    if prep_identity(prepared, slides, verify_stages=("index",)) != source["binding"]["prepared"]:
        raise ValueError("The S slide arrays and eligible P cache refer to different preparation runs")
    # Validate the three target-generation receipts once, before loading any dependent adapters.
    teachers = {t: checked_targets(run, source, configs, t, ()) for t in ("gine", "tc", "mlp15")}
    models, selected = {}, {}
    for encoder in ("phikon", "uni"):
        models[encoder] = {}
        for variant, details in variants.items():
            net = create_hint_model(0, mode=details["mode"])
            folder = run / "adapters" / encoder / variant
            binding = adapter_binding(source, spec, encoder, variant, teachers)
            best, weights = selected_model(folder, binding)
            net.load_state_dict(weights)
            del weights
            selected[f"{encoder}/{variant}"] = {"binding": binding, "best": best}
            models[encoder][variant] = net.eval().to(device)
    with new_directory(run / "bags") as bags, new_directory(run / "patch_features") as patches:
        records = []
        for split, group in slides.groupby("split"):
            pop = Population(cache, split, source)
            orders = slide_orders(prepared, group, split)
            addresses = pop.table.groupby("wsi", sort=False).indices
            for encoder in ("phikon", "uni"):
                nets = models[encoder]
                patch_dir = patches / split / encoder
                patch_dir.mkdir(parents=True)
                outputs = {variant: make_matrix(patch_dir / f"{variant}.npy", (len(pop.y), 1024))
                           for variant in variants}
                # Save M1's native head logits for direct fusion.
                base_logits = make_matrix(patch_dir / "M1_local_logits.npy", (len(pop.y), 4))
                for slide in group.itertuples(index=False):
                    root = prepared / split / slide.slide_id
                    raw_path = root / f"{encoder}.npy"
                    stamp = file_stat(raw_path)
                    source_array = payload(raw_path)
                    if source_array != read_json(root / "embeddings.ready.json")["files"][raw_path.name]:
                        raise ValueError(f"Changed {encoder} source array for {slide.slide_id}")
                    raw = read_matrix(raw_path)
                    order = orders[slide.slide_id]
                    if raw.shape != (order["n_windows"], 1024) or raw.dtype != np.float32:
                        raise ValueError(f"{encoder} array differs from ordered S for {slide.slide_id}")
                    if not len(raw):
                        continue
                    record = dict(wsi=slide.slide_id, split=split, label=CLASSES.index(slide.slide_category),
                                  encoder=encoder, **order)
                    records.append(dict(record, variant="M0", adapter_best_sha256="",
                                        features_sha256=source_array["sha256"],
                                        features=os.path.relpath(raw_path.resolve(), (run / "bags").resolve())))
                    addr = addresses.get(slide.slide_id, np.empty(0, dtype=np.int64))
                    local = pop.table.s_index.to_numpy()[addr]
                    bag_dir = bags / split / encoder / slide.slide_id
                    bag_dir.mkdir(parents=True)
                    slide_arrays = {}
                    for variant in variants:
                        path = bag_dir / f"{variant}.npy"
                        slide_arrays[variant] = make_matrix(path, raw.shape)
                    for start in range(0, len(raw), spec["valid_batch"]):
                        stop = min(start + spec["valid_batch"], len(raw))
                        z = torch.from_numpy(np.array(raw[start:stop], dtype=np.float32, copy=True)).to(device)
                        select = (local >= start) & (local < stop)
                        offset = local[select] - start
                        for variant, net in nets.items():
                            features = net.encode(z)
                            if not torch.isfinite(features).all():
                                raise ValueError("Nonfinite adapter output")
                            value = features.cpu().numpy()
                            slide_arrays[variant][start:stop] = value
                            outputs[variant][addr[select]] = value[offset]
                            if variant == "M1":
                                base_logits[addr[select]] = net.head(features).cpu().numpy()[offset]
                    if file_stat(raw_path) != stamp:
                        raise ValueError(f"Source array changed during export for {slide.slide_id}")
                    for variant, matrix in slide_arrays.items():
                        matrix.flush()
                        path = bag_dir / f"{variant}.npy"
                        best = selected[f"{encoder}/{variant}"]["best"]["source_best_sha256"]
                        records.append(dict(record, variant=variant, features=str(path.relative_to(bags)),
                                            features_sha256=sha256_file(path), adapter_best_sha256=best))
                for matrix in [*outputs.values(), base_logits]:
                    matrix.flush()
        if prep_identity(prepared, slides, verify_stages=()) != source["binding"]["prepared"]:
            raise ValueError("Preparation records changed during slide-bag export")
        write_bag_index(bags, records, {name: entry["best"]["source_best_sha256"] for name, entry in selected.items()})
        seal(patches, {"cache": source["identity"], "variants": variants, "models": selected})
