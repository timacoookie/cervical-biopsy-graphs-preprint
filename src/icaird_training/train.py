"""Train local teachers and image adapters on the official TRAIN/VALID P populations."""
import hashlib
import json

import numpy as np
import torch
from torch.nn import functional as F

from . import graph_metrics
from .bindings import (adapter_binding, checked_targets, checkpoint_binding,
                       teacher_context, write_selection)
from .adapter import make_optimizer, make_scheduler
from .cycles import CycleSampler
from .data import Population, checkpoint, config, make_matrix, new_directory, population_receipt, read_matrix, seal
from .donors import build_donor_map, validate_donor_map
from .gine import GINEClassifier, MODEL_CONTRACT
from .graph_policy import decision, model_sha
from .hint_models import create_hint_model, morphology_model, teacher_for_mode
from .metrics import ValidationMetrics
from .quota import QuotaStream
from .schema import CLASSES
from .transformer import TransformerClassifier
from .updates import configure_precision, train_update, valid_forward, validation_transition


def batches(length, size):
    for start in range(0, length, size):
        yield np.arange(start, min(length, start + size))


def graph_groups(pop):
    frame = pop.table.iloc[pop.order].reset_index(drop=True)
    return {label: {wsi: np.asarray(indices) for wsi, indices in frame[frame.local_label == label]
                    .groupby("wsi", sort=True).groups.items()} for label in CLASSES}


def graph_model(kind, settings):
    init = settings["initialization"][kind]
    torch.manual_seed(init["seed"])
    norm = settings["normalization"]
    model = GINEClassifier(norm, MODEL_CONTRACT) if kind == "gine" else TransformerClassifier(norm)
    if model_sha(model) != init["expected_model_sha256"]:
        raise ValueError("Initial graph model differs from the recorded tensor fingerprint")
    return model


@torch.inference_mode()
def validate_graph(net, graphs, groups, size, device):
    net.eval()
    pop = graphs.pop
    metric = graph_metrics.ValidationMetrics(groups, len(pop.y))
    for addr in batches(len(pop.y), size):
        batch = graphs.batch(pop.order[addr], device)
        logits = net(batch)
        metric.update(addr, batch["y"].cpu().numpy(), logits.argmax(1).cpu().numpy(),
                      F.cross_entropy(logits, batch["y"], reduction="sum").item())
    return metric.finish()["balanced_macro_f1"]


def fit_graph(tr, va, out, kind, cfg, device, binding):
    configure_precision({"tf32": False})
    net = graph_model(kind, cfg).to(device)
    hyper = cfg["training"]
    opt = torch.optim.AdamW(net.parameters(), lr=hyper["lr"], betas=tuple(hyper["betas"]),
                            eps=hyper["eps"], weight_decay=hyper["weight_decay"], foreach=False, fused=False)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, **cfg["plateau"])
    stream = QuotaStream(tr.y[tr.order], seed=cfg["sampling"]["seed"])
    train, valid = tr.graphs(), va.graphs()
    groups = graph_groups(va)
    best, best_epoch, last_drop = -np.inf, 0, None
    history = []
    for epoch in range(1, cfg["epochs"] + 1):
        net.train()
        addresses = stream.read(stream.contract["interval_presentations"])
        if epoch == 1 and hashlib.sha256(addresses.astype("<i8").tobytes()).hexdigest() != cfg["first_plan_sha256"]:
            raise ValueError("The TRAIN class queues differ from the recorded first graph interval")
        for batch_slice in batches(len(addresses), cfg["batch_size"]):
            batch = train.batch(tr.order[addresses[batch_slice]], device)
            opt.zero_grad(set_to_none=True)
            logits = net(batch)
            loss = F.cross_entropy(logits, batch["y"], reduction="sum") / len(logits)
            loss.backward()
            if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in net.parameters()
                                                  if p.grad is not None):
                raise FloatingPointError("Nonfinite graph-teacher update")
            opt.step()
        score = validate_graph(net, valid, groups, cfg["batch_size"], device)
        if score > best:
            best, best_epoch = score, epoch
            checkpoint(out / "best.pt", net, kind=kind, interval=epoch, valid_score=score, cache=tr.identity,
                       selection="BEST", selection_step=epoch, binding=binding)
        lr = opt.param_groups[0]["lr"]
        scheduler.step(score)
        if opt.param_groups[0]["lr"] < lr:
            if epoch <= cfg["constant_intervals"]:
                raise ValueError("TRAIN/VALID replay differs from the saved initial constant-rate intervals")
            last_drop = epoch
        history.append({"interval": epoch, "learning_rate": lr, "valid_macro_f1": score})
        if decision(epoch, best_epoch, last_drop, cfg["stop"])["finished"]:
            break
    return history


def fit_image(tr, va, out, run, encoder, variant, cfg, device, binding):
    morphology = variant == "mlp15"
    configure_precision(cfg["precision"])
    if morphology:
        mean, scale = np.array(cfg["scaler"]["mean"]), np.array(cfg["scaler"]["scale"])
        std = tr.morph.std(axis=0)
        if not (np.allclose(tr.morph.mean(axis=0), mean, rtol=1e-9, atol=1e-10) and
                np.allclose(np.where(std == 0, 1, std), scale, rtol=1e-9, atol=1e-10)):
            raise ValueError("TRAIN morphology does not match the saved population scaler")
        net = morphology_model(cfg["model_seed"], mean, scale)
        train, valid, params, target = tr.morph, va.morph, None, None
    else:
        params = cfg["variants"][variant]
        net = create_hint_model(cfg["model_seed"], mode=params["mode"])
        train = read_matrix(tr.root / f"{encoder}.npy")
        valid = read_matrix(va.root / f"{encoder}.npy")
        teacher = teacher_for_mode(params["mode"])
        target = read_matrix(run / "targets" / teacher / "train.npy") if teacher else None
        if target is not None and (target.dtype != np.float32 or target.shape != (len(tr.y), 256)):
            raise ValueError("Teacher target matrix must use eligible P order")
    net.to(device)
    opt = make_optimizer(net, cfg["optimizer"])
    sched = make_scheduler(opt, cfg["scheduler"])
    sampler = CycleSampler(tr.y, cfg["sampler_seed"], cfg["train_batch"])
    if sampler.quotas.tolist() != cfg["train_cycle_quota"]:
        raise ValueError("TRAIN quota differs from the experiment")
    donor = None
    if params and params["mode"].startswith("M5"):
        donor = build_donor_map(tr.y, tr.wsi, seed=cfg["donor_seed"], split="train")
        validate_donor_map(tr.y, tr.wsi, donor, split="train")
    state = dict(best_score=None, completed_validation_ids=[], valid_history=[], early_stopped=False,
                 early={"reference_score": None, "bad_evaluations": 0})
    dtype = "float64" if morphology else "float32"
    history = []
    for cycle in range(1, cfg["max_cycles"] + 1):
        for idx in sampler.next_cycle():
            batch = dict(z=train[idx], y=tr.y[idx], indices=idx, input_dtype=dtype)
            if target is not None:
                batch["targets"] = target[idx if donor is None else donor[idx]]
            train_update(net, opt, batch, device, cfg["precision"], hint=params)
        metric = ValidationMetrics(va.y, va.wsi)
        for idx in batches(len(va.y), cfg["valid_batch"]):
            batch = dict(z=valid[idx], y=va.y[idx], input_dtype=dtype)
            metric.update(idx, valid_forward(net, batch, device, cfg["precision"]))
        result = {"validation_id": cycle, "full_valid": True, "metrics": metric.finish()}
        if validation_transition(state, result, sched, cfg["early_stopping"]):
            checkpoint(out / "best.pt", net, cycle=cycle, variant=variant, encoder=encoder,
                       valid_score=state["best_score"], cache=tr.identity,
                       selection="BEST", selection_step=cycle, binding=binding)
        history.append({"cycle": cycle, "valid_macro_f1": result["metrics"]["macro_f1_class_wsi_equal"]})
        if state["early_stopped"]:
            break
    return history


def train(cache, run, configs, kind, encoder, variant, device):
    source = population_receipt(cache, graphs=kind in ("gine", "tc"),
                                encoder=encoder if kind == "adapter" else None)
    tr, va = (Population(cache, split, source) for split in ("train", "valid"))
    if kind == "adapter":
        cfg = config(configs, "adapters")
        if encoder not in ("phikon", "uni") or variant not in cfg["variants"]:
            raise ValueError("Choose a learned encoder/variant listed in training_adapters.json")
        teacher = teacher_for_mode(cfg["variants"][variant]["mode"])
        teachers = {teacher: checked_targets(run, source, configs, teacher, ("train",))} if teacher else {}
        binding = adapter_binding(source, cfg, encoder, variant, teachers)
        dest = run / "adapters" / encoder / variant
    else:
        cfg = config(configs, "mlp15" if kind == "mlp15" else "graph")
        binding = checkpoint_binding(kind, source, cfg)
        variant, dest = kind, run / "teachers" / kind
    with new_directory(dest) as out:
        if kind in ("gine", "tc"):
            history = fit_graph(tr, va, out, kind, cfg, device, binding)
        else:
            history = fit_image(tr, va, out, run, encoder, variant, cfg, device, binding)
        field = "interval" if kind in ("gine", "tc") else "cycle"
        winner = max(history, key=lambda item: item["valid_macro_f1"])
        write_selection(out, binding, winner[field])
        (out / "validation.json").write_text(json.dumps(history, indent=2) + "\n")


@torch.inference_mode()
def export_teacher(cache, run, configs, kind, device):
    configure_precision({"tf32": False})
    graph = kind in ("gine", "tc")
    cfg = config(configs, "graph" if graph else "mlp15")
    net = (graph_model(kind, cfg) if graph else
           morphology_model(cfg["model_seed"], cfg["scaler"]["mean"], cfg["scaler"]["scale"]))
    source = population_receipt(cache, graphs=graph)
    weights, _, target_binding = teacher_context(run, source, configs, kind, weights=True)
    net.load_state_dict(weights)
    del weights
    net.eval().to(device)
    with new_directory(run / "targets" / kind) as out:
        for split in ("train", "valid"):
            pop = Population(cache, split, source)
            graphs = pop.graphs() if graph else None
            matrix = make_matrix(out / f"{split}.npy", (len(pop.y), 256))
            size = cfg["export_batch"][kind] if graph else cfg["export_batch"]
            for rows in batches(len(pop.y), size):
                if graph:
                    value = net(graphs.batch(rows, device), return_embedding=True)[1]
                else:
                    value = net.encode(torch.from_numpy(pop.morph[rows]).to(device))
                if not torch.isfinite(value).all():
                    raise FloatingPointError("Nonfinite teacher output")
                matrix[rows] = value.cpu().numpy()
            matrix.flush()
        seal(out, target_binding)
