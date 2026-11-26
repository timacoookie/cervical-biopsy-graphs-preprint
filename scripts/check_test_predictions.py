"""Check the 96-fit TEST release ZIP against the repository's roster and model registry."""
import argparse
import csv
import io
import json
import math
import zipfile
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROBABILITIES = ("p_normal_inflammation", "p_low_grade", "p_high_grade", "p_malignant")


def match(observed, expected, location):
    if observed != expected:
        raise ValueError(f"{location}: expected {expected!r}, found {observed!r}")


def check(archive):
    settings = json.loads((ROOT / "configs/slide_runs.json").read_text())
    models = {m["run_id"]: m for m in settings}
    match(len(models), 96, "configured fits")
    primary = {key: f"{m['encoder']}_{m['branch']}_{m['seed']}"
               for key, m in models.items() if m["c18"]}
    match(len(primary), 18, "primary fits")
    with (ROOT / "supplement/primary/primary_predictions.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    slides = {r["slide_index"]: r for r in rows}
    match(len(rows), 801, "roster length")
    match(set(slides), {str(i) for i in range(1, 802)}, "slide indices")
    slide_status = {}
    for slide, ref in slides.items():
        available = sum(bool(ref[col]) for col in primary.values())
        if available not in (0, len(primary)):
            raise ValueError(f"Incomplete primary roster for slide {slide}")
        slide_status[slide] = "COMPLETE" if available else "NO_TISSUE"
    with zipfile.ZipFile(archive) as z:
        match(sorted(z.namelist()), ["README.md", "model_registry.csv", "slide_predictions.csv"], "ZIP files")
        match(z.testzip(), None, "ZIP CRC")
        with io.TextIOWrapper(z.open("model_registry.csv"), encoding="utf-8", newline="") as f:
            registry = list(csv.DictReader(f))
        match(len(registry), len(models), "asset registry length")
        match({r["run_id"] for r in registry}, set(models), "asset registry keys")
        for r in registry:
            m = models[r["run_id"]]
            identity = (m["representation_id"], {"phikon": "Phikon-v2", "uni": "UNI"}[m["encoder"]],
                        m["branch"], "" if m["adapter_lambda"] is None else str(m["adapter_lambda"]),
                        str(m["seed"]), str(int(m["c18"])))
            match(tuple(r[k] for k in ("configuration", "encoder", "adapter", "adapter_lambda",
                                       "classifier_seed", "primary_fit")), identity, r["run_id"])
        seen = set()
        counts = Counter()
        with io.TextIOWrapper(z.open("slide_predictions.csv"), encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                slide, fit = key = (row["slide_index"], row["run_id"])
                if key in seen or slide not in slides or fit not in models:
                    raise ValueError(f"Duplicate or unknown slide/fit: {key}")
                seen.add(key)
                ref = slides[slide]
                match((row["truth"], row["preparation_group"]), (ref["truth"], ref["preparation_group"]), key)
                if fit in primary:
                    match(row["predicted_class"], ref[primary[fit]], key)
                status = slide_status[slide]
                match(row["status"], status, key)
                counts[status] += 1
                if status == "NO_TISSUE":
                    match([row[k] for k in ("predicted_class", *PROBABILITIES)], [""] * 5, key)
                    continue
                probs = [float(row[k]) for k in PROBABILITIES]
                if not all(0 <= p <= 1 for p in probs) or not math.isclose(sum(probs), 1, abs_tol=1e-6):
                    raise ValueError(f"Invalid four-class probabilities: {key}")
                match(int(row["predicted_class"]), max(range(4), key=probs.__getitem__), key)
    match(len(seen), len(slides) * len(models), "unique slide/fit pairs")
    match(counts, {"COMPLETE": 76608, "NO_TISSUE": 288}, "status counts")
    print(f"{len(models)} fits x {len(slides)} slides: {len(seen)} distinct rows, "
          f"{counts['COMPLETE']} predictions, {counts['NO_TISSUE']} NO_TISSUE. All 18 primary columns agree.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    check(parser.parse_args().archive)
