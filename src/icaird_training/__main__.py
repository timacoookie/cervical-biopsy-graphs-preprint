"""Manual commands for local supervision and development-set features."""
import argparse
from pathlib import Path

from .data import prepare
from .export import export
from .fusion import fusion
from .train import export_teacher, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", type=Path, default=Path("configs"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    stages = parser.add_subparsers(dest="stage", required=True)
    cache = stages.add_parser("cache")
    cache.add_argument("--prepared", type=Path, required=True)
    fit = stages.add_parser("train")
    fit.add_argument("kind", choices=["gine", "tc", "mlp15", "adapter"])
    fit.add_argument("--encoder", choices=["phikon", "uni"])
    fit.add_argument("--variant")
    target = stages.add_parser("targets")
    target.add_argument("kind", choices=["gine", "tc", "mlp15"])
    export_stage = stages.add_parser("features")
    export_stage.add_argument("--prepared", type=Path, required=True)
    stages.add_parser("fusion")
    args = parser.parse_args()
    if args.stage == "cache":
        prepare(args.prepared, args.cache, args.configs)
    elif args.stage == "train":
        train(args.cache, args.run, args.configs, args.kind, args.encoder, args.variant, args.device)
    elif args.stage == "targets":
        export_teacher(args.cache, args.run, args.configs, args.kind, args.device)
    elif args.stage == "features":
        export(args.prepared, args.cache, args.run, args.configs, args.device)
    else:
        fusion(args.cache, args.run, args.configs, args.device)


if __name__ == "__main__":
    main()
