"""One projected native CSV parse; source SHA is a separate timed byte pass.

The native parser is not an independent complete RFC4180 structural validator.
Unselected fields and short records retain the documented Polars limitations.
All selected strings use strict UTF-8, errors are fatal, and no repair is enabled.
Missing selected numeric fields remain invalid values for the scientific ledger.
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path
from typing import Any

from .identity import file_sha, file_stat

COLUMNS = {
    "Object Id": "object_id",
    "Analysis Region": "analysis_region",
    "Algorithm Name": "algorithm_name",
    "XMin": "bbox_xmin",
    "YMin": "bbox_ymin",
    "XMax": "bbox_xmax",
    "YMax": "bbox_ymax",
    "Cell Area": "cell_area",
    "Nucleus Area": "nucleus_area",
    "Nucleus Perimeter": "nucleus_perimeter",
    "Nucleus Roundness": "nucleus_roundness",
}
# The saved HALO registry records these exact unit-bearing headers.
UNIT_ALIASES = {
    "Cell Area (µm²)": "Cell Area",
    "Nucleus Area (µm²)": "Nucleus Area",
    "Nucleus Perimeter (µm)": "Nucleus Perimeter",
}


def read_header(path: Path) -> list[str]:
    with path.open("rb") as stream:
        def lines():
            first = True
            while True:
                line = stream.readline()
                if not line:
                    return
                yield line.decode("utf-8-sig" if first else "utf-8", errors="strict")
                first = False

        previous_field_limit = csv.field_size_limit()
        try:
            csv.field_size_limit(sys.maxsize)
            header = next(csv.reader(lines(), strict=True), None)
        finally:
            csv.field_size_limit(previous_field_limit)
    if not header or len(header) != len(set(header)):
        raise ValueError(f"CSV missing/duplicate header: {path}")
    return header


def parse_csv(path: Path, *, batch_rows: int = 65536, verified_source=None) -> tuple[Any, dict]:
    import polars as pl

    path = Path(path)
    before = file_stat(path)
    started = time.perf_counter()
    if verified_source is None:
        source_sha = file_sha(path)
    else:
        stamp, source_sha = verified_source
        if before != stamp:
            raise ValueError("HALO source changed since its content check")
    hash_seconds = time.perf_counter() - started
    if file_stat(path) != before:
        raise ValueError("HALO changed during its identity byte pass")
    header = read_header(path)
    normalized = [UNIT_ALIASES.get(name, name) for name in header]
    if len(normalized) != len(set(normalized)):
        raise ValueError("Ambiguous unit-bearing HALO column aliases")
    missing = set(COLUMNS) - set(normalized)
    if missing:
        raise ValueError(f"Missing required HALO columns: {sorted(missing)}")
    actual = {name: header[normalized.index(name)] for name in COLUMNS}
    renamed = {actual[name]: output for name, output in COLUMNS.items()}
    started = time.perf_counter()
    frame = pl.read_csv(
        path, columns=list(renamed), infer_schema=False,
        encoding="utf8", separator=",", quote_char='"',
        null_values=None, missing_utf8_is_empty_string=True,
        ignore_errors=False, truncate_ragged_lines=False, try_parse_dates=False,
        row_index_name="record_ordinal", row_index_offset=1,
        batch_size=batch_rows, low_memory=True, rechunk=False, glob=False,
        use_pyarrow=False, raise_if_empty=True,
    ).rename(renamed).with_columns(
        pl.col("record_ordinal").cast(pl.UInt64),
        pl.col("algorithm_name").cast(pl.Categorical),
    )
    parse_seconds = time.perf_counter() - started
    if file_stat(path) != before:
        raise ValueError("HALO changed during native CSV parsing")
    return frame, {
        "source_stat": before, "source_sha256": source_sha,
        "source_hash_seconds": hash_seconds, "csv_parse_seconds": parse_seconds,
        "logical_csv_parses": 1, "identity_byte_passes": 1,
        "input_records": frame.height, "input_bytes": before["bytes"],
        "parser": "polars-native-projected-utf8-strict-errors",
        "record_ordinal": "1-based native data record, before filtering; not text line",
        "structural_limit": (
            "No separate full CSV grammar/fixed-width validation. Short records "
            "may yield empty selected fields; errors outside projection and blank "
            "record ordinal semantics follow Polars 1.32.3. No repair or truncate."
        ),
    }
