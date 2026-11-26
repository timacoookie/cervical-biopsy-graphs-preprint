"""Paired development-set uncertainty from matched VALID sufficient statistics."""
import numpy as np

from .cohort import development_binding
from .fit_protocol import fit_binding, fit_protocol, readout_binding, study_bootstrap
from .publication import require_files, require_unit
from .io import read_csv, read_json, write_json
from .metric import bootstrap_many, paired_intervals


def compare(config, output, scheme):
    from pathlib import Path

    protocol = fit_protocol(config, scheme)
    bootstrap = study_bootstrap(config)
    registry = [(r["lhs"],r["rhs"]) for r in read_csv(config["pair_registry"])
                if r["scheme"] == scheme]
    pairs = sorted(set(registry))
    names = sorted({n for pair in pairs for n in pair})
    if not pairs:
        raise ValueError("No registered pairs for this scheme")
    root = Path(config["analysis_output"]) / "probes" / scheme
    population, identities = development_binding(config, names, verify_features=False)
    bindings = {rep:fit_binding(protocol,population,rep,identities[rep]) for rep in names}
    for rep in names:
        ref = root / rep
        proof = read_json(ref/"generation.json")
        if proof["binding"] != bindings[rep]:
            raise ValueError(f"Different fit protocol, population or representation: {rep}")
        require_files(ref,proof["files"])
    summaries, contrasts, keys, y_scaler = [], [], None, None
    for method in ("ridge","mlp"):
        replicas = ["ridge"] if method == "ridge" else [f"mlp-{s}" for s in config["probe"]["probe_seeds"]]
        statistics, points = {}, {}
        for rep in names:
            ref = root / rep
            groups = read_json(ref/"groups.json")
            scaler = read_json(ref/"scalers.json")["Y"]
            if keys is None:
                keys, y_scaler = groups, scaler
            if groups != keys or y_scaler != scaler:
                raise ValueError("Group order or TRAIN target scaler differs across fits")
            for seed in replicas:
                seed_value = None if method == "ridge" else int(seed.split("-")[1])
                require_unit(ref/seed,readout_binding(bindings[rep],seed_value),("scores.json","statistics.npy"))
                key = rep+"/"+seed
                statistics[key] = np.load(ref/seed/"statistics.npy",mmap_mode="r")
                scores = read_json(ref/seed/"scores.json")
                points[key] = scores["primary_score"]
                summaries.append({"representation":rep,"readout":method,"fit":seed,"score":points[key],
                                  "family_R2":scores["family_scores"],
                                  "target_R2":{t["name"]:t["primary"]["R2"] for t in scores["targets"]}})
        draws = bootstrap_many(keys,statistics,config["targets"],scaler["scale"],
                               class_values=config["classes"], model_block_size=1,
                               replicates=bootstrap["replicates"], seed=bootstrap["seed"])
        for lhs,rhs in pairs:
            left, right = [[rep+"/"+seed for seed in replicas] for rep in (lhs,rhs)]
            delta = [points[a]-points[b] for a,b in zip(left,right,strict=True)]
            contrasts.append({"lhs":lhs,"rhs":rhs,"scheme":scheme,"probe":method,
                              "delta":float(np.mean(delta)),"per_seed":delta,
                              "intervals":paired_intervals(draws,left,right)})
    write_json(output/"bootstrap_protocol.json",bootstrap)
    write_json(output/"probe_scores.json",summaries)
    write_json(output/"probe_differences.json",contrasts)
