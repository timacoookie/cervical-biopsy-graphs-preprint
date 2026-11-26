"""Train the diagnostic heads, predict whole slides, or score sealed forecasts."""

import argparse
from pathlib import Path

from .io import read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/slide_method.json"))
    parser.add_argument("--runs", type=Path, default=Path("configs/slide_runs.json"))
    parser.add_argument("--device", default="cuda")
    stages = parser.add_subparsers(dest="stage", required=True)
    masks = stages.add_parser("masks", help="Build tissue masks on new H&E images")
    qc = stages.add_parser("windows", help="Apply the full TEST grid and GrandQC gate")
    encode = stages.add_parser("encode", help="Encode each accepted TEST window with both image encoders")
    train = stages.add_parser("train", help="Fit the 96 configured CLAM heads to TRAIN bags")
    predict = stages.add_parser("predict", help="Apply frozen adapters and heads, then seal predictions")
    score = stages.add_parser("score", help="Verify a study prediction seal and join TEST labels and sites")
    for command in (masks, qc, encode, train, predict, score):
        command.add_argument("--output", type=Path, required=True)
    for command in (masks, qc):
        command.add_argument("--slides", type=Path, required=True)
        command.add_argument("--weights", type=Path, required=True)
    qc.add_argument("--historical-mask-registry", type=Path,
                    help="Verify study masks against the archived registry and adjacent evidence JSON")
    for field in ("windows", "phikon", "uni"):
        encode.add_argument("--" + field, type=Path, required=True)
    for command in (train, predict):
        command.add_argument("--bags", type=Path, required=True)
        command.add_argument("--clam", type=Path, required=True)
    train.add_argument("--cohort", choices=("v6", "local"), default="v6",
                       help="Use the recorded TRAIN/VALID population or an independent local export")
    train.add_argument("--run-id", help="Train a single run from slide_runs.json")
    predict.add_argument("--models", type=Path, required=True)
    predict.add_argument("--adapters", type=Path, required=True)
    score.add_argument("--mode", choices=("v6","general"), default="v6")
    score.add_argument("--sites", type=Path, help="Laboratory metadata for the sealed WSI roster")
    for field in ("seal", "truth"):
        score.add_argument("--" + field, type=Path, required=True)
    score.add_argument("--seal-sha256", required=True)
    args = parser.parse_args()
    settings = read_json(args.config)
    if args.stage in {"train", "predict", "score"}:
        from .scoring import _normalize_model
        runs = [_normalize_model(r) for r in read_json(args.runs)]
        if len(runs) != 96 or len({row["run_id"] for row in runs}) != 96 or sum(row["c18"] for row in runs) != 18:
            raise ValueError("Expected 96 unique model identities and 18 primary cohort heads")
    if args.stage in {"train", "predict"}:
        settings["native"]["repository"] = str(args.clam)
    if args.stage == "train":
        from .training import train_branches
        train_branches(args, settings, runs)
    elif args.stage == "predict":
        from .inference import predict_bags
        predict_bags(args, settings, runs)
    elif args.stage == "score":
        from .report import score_seal
        score_seal(args, settings, runs)
    else:
        from .pixels import make_masks, accepted_windows, encode_windows
        {"masks": make_masks, "windows": accepted_windows, "encode": encode_windows}[args.stage](args, settings)


if __name__ == "__main__":
    main()
