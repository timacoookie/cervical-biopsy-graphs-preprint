"""Scientific identities shared by fitting, resume and matched VALID comparison."""
from pathlib import Path

from .io import sha256

FIT_SOURCES = ("fit_protocol.py", "cohort.py", "probes.py", "probe_math.py",
               "probe_cuda.py", "ridge.py", "batches.py", "metric.py", "moments.py")


STUDY_SEEDS = (2718, 31415, 161803)
STUDY_BOOTSTRAP = {
    "confidence_level": 0.95, "interval": "percentile", "paired": True,
    "replicates": 1000, "resample_windows_independently": False,
    "reuse_cluster_sufficient_statistics": True, "seed": 20261021, "unit": "WSI",
}


def study_bootstrap(config):
    requested = config["probe"]["bootstrap"]
    if (requested != STUDY_BOOTSTRAP or
            any(type(requested[k]) is not type(v) for k,v in STUDY_BOOTSTRAP.items())):
        raise ValueError("Unsupported N20 bootstrap settings for the reported paired WSI intervals")
    return requested


def study_seeds(config):
    seeds = config["probe"]["probe_seeds"]
    if tuple(seeds) != STUDY_SEEDS or any(type(seed) is not int for seed in seeds):
        raise ValueError("The historical N20 MLP requires the three distinct seeds 2718, 31415 and 161803")
    return STUDY_SEEDS


def fit_protocol(config, scheme):
    study_seeds(config)
    home = Path(__file__).parent
    settings = {k:v for k,v in config["probe"].items() if k != "bootstrap"}
    return {"probe": settings, "weighting": scheme, "targets": config["targets"],
            "classes": config["classes"], "eligible_rows": config["eligible_rows"],
            "source_sha256": {name: sha256(home / name) for name in FIT_SOURCES}}


def fit_binding(protocol, population, representation, identity):
    return {"protocol": protocol, "population": population,
            "representation": representation, "features": identity}


def readout_binding(binding, seed):
    return {"fit": binding, "method": "ridge" if seed is None else "mlp", "seed": seed}
