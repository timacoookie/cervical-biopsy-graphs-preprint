"""Run one analysis from user-supplied study inputs."""
import argparse
from contextlib import contextmanager
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory

from .io import read_json, read_csv


@contextmanager
def publish(destination):
    destination.parent.mkdir(parents=True,exist_ok=True)
    with (destination.parent/("."+destination.name+".lock")).open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if destination.exists():
            raise FileExistsError(f"Choose a new output directory or retain the completed result: {destination}")
        with TemporaryDirectory(dir=destination.parent) as scratch:
            stage = Path(scratch)/"result"
            stage.mkdir()
            yield stage
            stage.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=Path("configs/analysis.json"))
    commands = parser.add_subparsers(dest="command",required=True)
    probes = commands.add_parser("fit",help="fit Ridge and three MLP seeds per representation")
    probes.add_argument("--representation",help="one encoder/variant; omit for the complete registry")
    for sub in (probes, commands.add_parser("compare",help="aggregate saved VALID readouts")):
        sub.add_argument("--scheme",choices=("class_equal","class_wsi_equal"),required=True)
    for name in ("retrieval","attention","reader"):
        commands.add_parser(name)
    gallery = commands.add_parser("figure3a", help="select the final Figure 3A from saved retrieval outputs")
    gallery.add_argument("--queries", type=Path, required=True, help="VALID queries in saved file order")
    gallery.add_argument("--qc", type=Path, required=True, help="usable tissue fraction by WSI and patch ID")
    gallery.add_argument("--neighbors", type=Path, required=True, help="saved ranked TRAIN neighbors")
    args = parser.parse_args()
    if args.command == "figure3a":
        import sys
        from .figure3a import write_selection
        write_selection(args.queries, args.qc, args.neighbors, sys.stdout)
        return
    config = read_json(args.config)
    paths = config.pop("paths")
    config.update({key:str((args.config.resolve().parent/value).resolve()) for key,value in paths.items()})
    root = Path(config["analysis_output"])
    if args.command == "fit":
        from .probes import fit, prepare_probes
        names = {x[side] for x in read_csv(config["pair_registry"]) for side in ("lhs","rhs")}
        if args.representation and args.representation not in names:
            parser.error("Representation is absent from the study registry")
        from .cohort import development_binding
        from .fit_protocol import fit_binding, fit_protocol, readout_binding
        from .publication import generation, require_unit
        selected = [args.representation] if args.representation else sorted(names)
        protocol = fit_protocol(config, args.scheme)
        population, identities = development_binding(config, selected)
        shared = None
        for name in selected:
            binding = fit_binding(protocol, population, name, identities[name])
            with generation(root/"probes"/args.scheme/name, binding) as (output, complete):
                if complete:
                    for seed in [None, *config["probe"]["probe_seeds"]]:
                        readout = "ridge" if seed is None else f"mlp-{seed}"
                        require_unit(output / readout, readout_binding(binding, seed))
                    continue
                if shared is None:
                    shared = prepare_probes(config,args.scheme)
                fit(config,output,name,args.scheme,shared,binding)
    elif args.command == "compare":
        from .compare import compare
        with publish(root/"comparison"/args.scheme) as output:
            compare(config,output,args.scheme)
    else:
        if args.command == "retrieval":
            from .retrieval import run
        elif args.command == "reader":
            from .reader import run
        else:
            from .attention import run
        if args.command == "attention":
            run(config,root/args.command)
        else:
            with publish(root/args.command) as output:
                run(config,output)


if __name__ == "__main__":
    main()
