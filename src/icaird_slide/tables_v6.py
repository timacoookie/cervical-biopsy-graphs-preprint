"""Project newly calculated diagnostic records to the published CSV columns."""
import csv
import json
from pathlib import Path


def column_value(row, name):
    # Control contrasts already contain flattened per-seed and interval fields.
    if name in row:
        value = row[name]
    else:
        value = row
        for part in name.split("."):
            if not isinstance(value, dict) or part not in value:
                if name == "refusal_reason_counts.NO_TISSUE" or name.startswith("bonferroni_98_75"):
                    return None
                raise ValueError(f"Missing published diagnostic field {name}")
            value = value[part]
    if isinstance(value, (list,dict)):
        return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    return value


def write_v6_table(path, rows):
    # The accepted files define the column order. Their numerical rows are never
    # read or used as a substitute for the newly calculated records.
    supplement = Path(__file__).resolve().parents[2] / "supplement"
    template = supplement / path.name if path.name in {"diagnostic_scores.csv", "diagnostic_contrasts.csv"} else supplement / "diagnostic" / path.name
    with template.open(newline="", encoding="utf-8-sig") as f:
        fields = next(csv.reader(f))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for row in rows:
            writer.writerow([column_value(row,name) for name in fields])
