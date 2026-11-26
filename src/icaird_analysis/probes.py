"""Fit frozen-representation readouts on TRAIN and evaluate them on VALID."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import probe_math as pm
from .batches import TensorBatchSource
from .cohort import development, features
from .io import write_json
from .fit_protocol import readout_binding, study_seeds
from .publication import unit as publish_fit
from .metric import StatisticsContext
from .probe_cuda import build_mlp, build_optimizer, train_epoch, ridge_solve
from .ridge import LAMBDAS, ridge_statistics_cpu, ridge_solve_cpu


def _moments(values):
    block = np.array(values, dtype=np.float64, copy=True)
    mean = block.mean(axis=0)
    block -= mean
    return {"count": len(block), "mean": mean.tolist(),
            "m2": np.einsum("ij,ij->j", block, block).tolist()}


def _transform_block(values, scaler):
    """Stage1 transform arithmetic with one FP64 scratch instead of 3 copies."""
    result = np.array(values, dtype=np.float64, copy=True)
    result -= np.asarray(scaler["mean"], dtype=np.float64)
    result /= np.asarray(scaler["scale"], dtype=np.float64)
    output = result.astype(np.float32)
    if not np.isfinite(output).all():
        raise ValueError("Nonfinite regressor-standardized representation")
    return output


def _scaler(parts):
    count, mean, m2 = 0, np.zeros(1024, np.float64), np.zeros(1024, np.float64)
    for part in parts:
        value = part["moments"]
        n, other = value["count"], np.asarray(value["mean"], np.float64)
        delta, total = other - mean, count + n
        m2 += np.asarray(value["m2"], np.float64) + delta * delta * count * n / total
        mean += delta * n / total
        count = total
    variance = m2 / count
    scale = np.sqrt(variance)
    scale[scale == 0] = 1
    return {"mean": mean.tolist(), "scale": scale.tolist(), "count": [count] * 1024,
            "zero_variance": (variance == 0).tolist(), "unavailable": [False] * 1024,
            "dtype": "float64", "ddof": 0, "fit_split": "train", "weighting": "unweighted",
            "algorithm": "chunked_chan_population"}




def standardized(raw, scaler, path, block):
    result = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=raw.shape)
    for start in range(0, len(raw), block):
        section = slice(start, start + block)
        result[section] = _transform_block(raw[section], scaler)
    result.flush()
    return result


def fit_ridge(x, scaled_y, weights, train_mask, valid, context, scaler, settings, output):
    device = settings["ridge_device"]
    stats = ridge_statistics_cpu(x, scaled_y, weights, train_mask, device=device,
                                 batch_size=settings["ridge_block"])
    models = ridge_solve_cpu(stats) if device == "cpu" else ridge_solve(stats, LAMBDAS)
    coef = torch.cat([m["coef"] for m in models], dim=1)
    bias = torch.cat([m["intercept"] for m in models])
    buffer = np.lib.format.open_memmap(output / "grid.npy", mode="w+", dtype=np.float64,
                                       shape=(len(valid), len(models), 15))
    for start in range(0, len(valid), settings["block"]):
        section = slice(start, start + settings["block"])
        batch = torch.tensor(valid[section], dtype=torch.float64, device=device)
        estimate = (batch @ coef + bias).reshape(len(batch), len(models), 15)
        buffer[section] = pm.inverse_transform(estimate.cpu().numpy(), scaler)
    metrics = [context.evaluate(buffer[:, j]) for j in range(len(models))]
    selection = pm.select_ridge(LAMBDAS, [[t["primary"] for t in m["targets"]] for m in metrics])
    selected = [v["lambda_index"] for v in selection]
    prediction = np.column_stack([buffer[:, k, j] for j, k in enumerate(selected)])
    torch.save({"coef": torch.stack([models[k]["coef"][:, j].cpu() for j,k in enumerate(selected)], 1),
                "intercept": torch.stack([models[k]["intercept"][j].cpu() for j,k in enumerate(selected)]),
                "selection": selection}, output / "ridge.pt")
    del buffer
    (output / "grid.npy").unlink()
    return prediction


def fit_mlp(train, weights, scheme, valid, context, scaler, settings, seed, output):
    lr = settings["mlp"]["learning_rate_by_scheme"][scheme]
    model, _, shuffle = build_mlp(seed)
    optimizer = build_optimizer(model, "SGD", lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200, eta_min=lr * .01)
    stopping = pm.EarlyStopping()
    source = TensorBatchSource({**train, "training_weights": {scheme: weights}}, scheme,
                               {"data_residency":"pinned", "prefetch":2, "loader_workers":1})
    masses = torch.tensor(pm.target_mass(weights, train["mask"]), dtype=torch.float32, device="cuda")
    try:
        for epoch in range(1, settings["mlp"]["max_epochs"] + 1):
            model.train()
            train_epoch(model, optimizer, q=masses, shuffle_generator=shuffle,
                        source=source, precision="float32", microbatch=4096,
                        effective_batch=4096, loss_name="Huber")
            model.eval()
            prediction = np.empty((len(valid), 15), dtype=np.float64)
            with torch.inference_mode():
                for start in range(0, len(valid), settings["block"]):
                    section = slice(start, start + settings["block"])
                    batch = torch.tensor(valid[section], dtype=torch.float32, device="cuda")
                    prediction[section] = pm.inverse_transform(model(batch).cpu().numpy(), scaler)
            best, stop = stopping.update(context.evaluate(prediction)["primary_score"], epoch)
            scheduler.step()
            if best:
                np.save(output / "prediction.npy", prediction)
                torch.save({"model": model.state_dict(), "seed":seed, "epoch":epoch}, output / "mlp.pt")
            if stop:
                break
    finally:
        source.close()
    return np.load(output / "prediction.npy", mmap_mode="r")


def prepare_probes(config, scheme):
    settings = config["probe"]
    torch.use_deterministic_algorithms(False)
    torch.backends.cuda.matmul.allow_tf32 = settings["tf32"]
    torch.backends.cudnn.allow_tf32 = settings["tf32"]
    data = development(config)
    train, valid = data["train"], data["valid"]
    masks = {part: np.ones(d["y"].shape, dtype=bool) for part, d in data.items()}
    targets = config["targets"]
    ys = pm.fit_scaler(train["y"], masks["train"])
    contract = pm.evaluation_contract(valid["y"], masks["valid"], valid["classes"], valid["wsi"],
                  [t["name"] for t in targets], [t["family"] for t in targets], config["classes"])
    ctx = pm.build_evaluation_context(valid["y"], masks["valid"], valid["classes"], valid["wsi"],
                                      contract, ys["scale"], within_class=False)
    moments = StatisticsContext(valid["y"], masks["valid"], valid["wsi"], valid["classes"], ys["mean"])
    weights = pm.sample_weights(train["classes"], train["wsi"], scheme, class_values=config["classes"])
    return data, ys, masks["train"], pm.transform(train["y"],ys), weights, ctx, moments


def fit(config, output, representation, scheme, shared, binding):
    seeds = study_seeds(config)
    settings = config["probe"]
    data, ys, train_mask, scaled_y, weights, ctx, moments = shared
    raw_train = features(config, data, representation, "train")
    if representation.endswith("/M0"):
        xs = pm.fit_scaler(raw_train)
    else:
        block = settings["scaler_block"]
        xs = _scaler({"moments":_moments(raw_train[i:i+block])} for i in range(0,len(raw_train),block))
    write_json(output/"scalers.json", {"X":xs, "Y":ys})
    with TemporaryDirectory(dir=output.parent) as scratch:
        raw = {"train":raw_train,"valid":features(config,data,representation,"valid")}
        x = {split:standardized(array,xs,Path(scratch)/(split+".npy"),settings["block"])
             for split,array in raw.items()}
        train_arrays = {"X":x["train"], "Y_scaled":scaled_y, "mask":train_mask}
        for seed in [None, *seeds]:
            destination = output / ("ridge" if seed is None else f"mlp-{seed}")
            with publish_fit(destination, readout_binding(binding, seed)) as (unit, saved):
                if saved:
                    continue
                if seed is None:
                    pred = fit_ridge(x["train"], train_arrays["Y_scaled"], weights, train_mask,
                                     x["valid"], ctx, ys, settings, unit)
                    np.save(unit / "prediction.npy", pred)
                else:
                    pred = fit_mlp(train_arrays, weights, scheme, x["valid"], ctx, ys, settings, seed, unit)
                _, stats = moments.summarize(pred)
                np.save(unit / "statistics.npy", stats)
                write_json(unit / "scores.json", ctx.evaluate(pred))
        write_json(output/"groups.json", moments.keys)
