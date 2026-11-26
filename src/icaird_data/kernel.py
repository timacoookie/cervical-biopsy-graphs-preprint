"""Whole-CSV exact cleaning followed by S-window named-to-Tiles selection.

The public boundary is in-memory columnar data. No filesystem reads, image
admission, pipeline recovery, or side effects occur in this module.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from .geometry import CATEGORIES, CATEGORY_IDS, ROIIndex, grid_indices
from .summaries import SUMMARY_COLUMNS, summarize

BBOX = ("bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax")
MEASUREMENTS = (
    "cell_area",
    "nucleus_area",
    "nucleus_perimeter",
    "nucleus_roundness",
)
NUMERIC = BBOX + MEASUREMENTS
NUMERIC_PATTERN = r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$"


@dataclass
class KernelResult:
    objects: pl.DataFrame
    sources: pl.DataFrame
    window_sources: pl.DataFrame
    windows: pl.DataFrame
    counters: dict[str, Any]


def _exact_decimal_keys(frame: pl.DataFrame) -> pl.DataFrame:
    """Canonical decimal strings, with vector expressions and no Float64 keys.

    1, 1.00 and 100e-2 compare equal; distinct decimals that round to the same
    binary float remain distinct. Zero sign/exponent are immaterial. Original
    source strings remain available until numeric storage conversion below.
    """
    for field in NUMERIC:
        text = pl.col(field).cast(pl.String).str.strip_chars()
        frame = frame.with_columns(text.alias("_number_text"))
        value = pl.col("_number_text")
        frame = frame.with_columns(
            value.str.contains(NUMERIC_PATTERN).fill_null(False).alias("_syntax"),
            value.str.extract(r"^[+-]?([^eE]+)", 1).alias("_mantissa"),
            value.str.extract(r"[eE]([+-]?\d+)$", 1)
            .fill_null("0")
            .cast(pl.Int64, strict=False)
            .alias("_exponent"),
        )
        mantissa = pl.col("_mantissa")
        frame = frame.with_columns(
            mantissa.str.extract(r"\.(\d*)$", 1)
            .fill_null("")
            .str.len_chars()
            .cast(pl.Int64)
            .alias("_fraction_length"),
            mantissa.str.replace_all(r"\.", "")
            .str.strip_chars_start("0")
            .alias("_digits"),
        )
        frame = frame.with_columns(
            pl.col("_digits").str.strip_chars_end("0").alias("_significant")
        )
        exponent = (
            pl.col("_exponent")
            - pl.col("_fraction_length")
            + pl.col("_digits").str.len_chars().cast(pl.Int64)
            - pl.col("_significant").str.len_chars().cast(pl.Int64)
        )
        sign = pl.when(value.str.starts_with("-")).then(pl.lit("-")).otherwise(
            pl.lit("")
        )
        key = (
            pl.when(~pl.col("_syntax") | pl.col("_exponent").is_null())
            .then(pl.lit(None, dtype=pl.String))
            .when(pl.col("_digits") == "")
            .then(pl.lit("0"))
            .otherwise(
                pl.concat_str(
                    sign, pl.col("_significant"), pl.lit("e"),
                    exponent.cast(pl.String),
                )
            )
        )
        frame = frame.with_columns(key.alias(f"exact_{field}"))
        frame = frame.drop(
            "_number_text", "_syntax", "_mantissa", "_exponent",
            "_fraction_length", "_digits", "_significant",
        )
    return frame


def _mapping_tables(
    mapping: Sequence[Mapping[str, Any]],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Small (90-name) dictionaries only; never loop over nuclear objects."""
    names = set()
    ids = set()
    entries = []
    sources = [{
        "source_key": 0, "source_id": "tiles", "name_id": None,
        "analysis_region_exact": None, "kind": "tiles", "category_id": 0,
    }]
    for index, row in enumerate(sorted(mapping, key=lambda item: item["name_id"]), 1):
        name, identifier = row["analysis_region_exact"], row["name_id"]
        category = row["canonical_category"]
        if not isinstance(name, str) or name in names or identifier in ids:
            raise ValueError("Exact mapping names and name_id must be unique")
        names.add(name)
        ids.add(identifier)
        is_tile = row["decision"] == "CONTEXT_DEPENDENT"
        if is_tile != (category is None):
            raise ValueError(f"Invalid contextual mapping: {name!r}")
        if not is_tile and category not in CATEGORY_IDS:
            raise ValueError(f"Unknown mapped category for {name!r}: {category!r}")
        key = 0 if is_tile else index
        entries.append({
            "analysis_region": name, "name_id": identifier,
            "source_key": key, "mapped_category_id": CATEGORY_IDS.get(category, 0),
        })
        if not is_tile:
            sources.append({
                "source_key": key, "source_id": identifier, "name_id": identifier,
                "analysis_region_exact": name, "kind": "named",
                "category_id": CATEGORY_IDS[category],
            })
    overrides = {"source_key": pl.UInt16, "mapped_category_id": pl.UInt8}
    lookup = pl.DataFrame(entries, schema_overrides=overrides)
    dictionary = pl.DataFrame(sources, schema_overrides={
        "source_key": pl.UInt16, "category_id": pl.UInt8,
        "name_id": pl.String, "analysis_region_exact": pl.String,
    })
    return lookup, dictionary


def _numeric_validation(frame: pl.DataFrame) -> pl.DataFrame:
    # Only numeric data enters the optional GPU island; provenance Enum/string
    # columns stay on CPU. The original row identity rejoins the GPU result.
    numeric = frame.select(
        "record_ordinal",
        *[pl.col(field).cast(pl.String).str.strip_chars().alias(field)
          for field in NUMERIC],
        pl.all_horizontal([
            pl.col(f"exact_{field}").is_not_null() for field in NUMERIC
        ]).alias("_valid_numeric_syntax"),
    )
    plan = numeric.lazy().with_columns(
        pl.col(field).cast(pl.Float64, strict=False).alias(field)
        for field in NUMERIC
    ).with_columns(
        pl.all_horizontal([
            pl.col(field).is_finite().fill_null(False)
            for field in NUMERIC
        ]).and_(pl.col("_valid_numeric_syntax")).alias("finite_required"),
        (pl.col("nucleus_area") > 0).fill_null(False).alias("positive_area"),
        (pl.col("nucleus_perimeter") > 0).fill_null(False).alias("positive_perimeter"),
    ).with_columns(
        (pl.col("finite_required") & pl.col("positive_area")
         & pl.col("positive_perimeter")).alias("mandatory_valid")
    )
    validated = plan.collect()
    return frame.drop(*NUMERIC).join(
        validated.drop("_valid_numeric_syntax"),
        on="record_ordinal", how="left", validate="1:1",
    )


def _validate_windows(windows: pl.DataFrame, mpp_x: float, mpp_y: float) -> None:
    required = {
        "patch_id", "ordinal", "grid_col", "grid_row", "x0", "y0", "x1", "y1",
        "local_label", "mixed", "local_eligible", "density_area_um2",
    }
    if required - set(windows.columns):
        raise ValueError(f"Missing S fields: {sorted(required - set(windows.columns))}")
    if windows["patch_id"].n_unique() != len(windows):
        raise ValueError("Duplicate S patch_id")
    if windows["ordinal"].n_unique() != len(windows):
        raise ValueError("Duplicate S original ordinal")
    if windows.select("grid_col", "grid_row").n_unique() != len(windows):
        raise ValueError("Two S rows describe one physical window")
    if windows.filter(
        pl.col("local_label").is_not_null()
        & ~pl.col("local_label").is_in(CATEGORIES)
    ).height:
        raise ValueError("Unknown saved local category is not an extra diagnosis")
    if windows["mixed"].null_count() or windows["local_eligible"].null_count():
        raise ValueError("Saved eligibility and mixed flags must be explicit")
    for axis, index, mpp in (("x", "grid_col", mpp_x), ("y", "grid_row", mpp_y)):
        expected = windows[index].to_numpy().astype(np.float64) * 112.0 / mpp
        actual = windows[f"{axis}0"].to_numpy()
        upper = (windows[index].to_numpy() + 1) * 112.0 / mpp
        if not np.array_equal(expected, actual) or not np.array_equal(
            upper, windows[f"{axis}1"].to_numpy()
        ):
            raise ValueError("S geometry differs from accepted physical112um grid")


def prepare_pairs(
    raw: pl.DataFrame,
    mapping: Sequence[Mapping[str, Any]],
    windows: pl.DataFrame,
    roi: ROIIndex,
    sample_tissue: Callable[[pl.DataFrame], np.ndarray],
    *,
    slide_category: str,
    csv_sha256: str,
    mpp_x: float,
    mpp_y: float,
    halo_to_reader_l0: Sequence[float],
    geometry_batch_rows: int = 100_000,
) -> KernelResult:
    """Process one complete CSV, no independent per-chunk global decisions.

    ``record_ordinal`` is UInt64, one-based CSV DATA RECORD (quoted embedded
    newlines do not create records). Exact cleanup uses canonical decimal keys;
    Float64 is used only for geometry and summary storage. ``sample_tissue``
    receives in-S objects plus their saved window metadata, in row order.
    """
    if slide_category not in CATEGORY_IDS:
        raise ValueError(f"Unknown WSI diagnostic category: {slide_category!r}")
    if slide_category == CATEGORIES[0] and roi.categories:
        raise ValueError(
            "Unsupported unexpected input: normal WSI has diagnostic ROI; "
            "the accepted normal density domain is specified only without ROI. "
            "S is preserved; a normal-with-ROI domain has not been established."
        )
    if len(csv_sha256) != 64 or any(char not in "0123456789abcdef" for char in csv_sha256):
        raise ValueError("Expected complete CSV SHA256, not a diagnostic prefix")
    affine = np.asarray(halo_to_reader_l0, dtype=np.float64)
    if affine.shape != (6,) or not np.isfinite(affine).all():
        raise ValueError("Explicit HALO-to-reader-L0 affine requires six finite values")
    if affine[0] * affine[4] - affine[1] * affine[3] == 0:
        raise ValueError("HALO-to-reader-L0 affine is singular")
    for mpp in (mpp_x, mpp_y):
        grid_indices(np.empty(0), mpp)
    _validate_windows(windows, mpp_x, mpp_y)
    lookup, dictionary = _mapping_tables(mapping)
    raw_names = raw.select("analysis_region").unique()
    unknown = raw_names.join(lookup, on="analysis_region", how="anti")
    if not unknown.is_empty():
        examples = raw.join(unknown, on="analysis_region", how="semi", nulls_equal=True)
        raise ValueError(f"Unresolved exact Analysis Region: {examples.select('record_ordinal', 'analysis_region').head(20).to_dicts()}")
    if raw["record_ordinal"].null_count() or raw["record_ordinal"].n_unique() != len(raw):
        raise ValueError("CSV record ordinals must be nonnull and unique")
    if len(raw) and raw["record_ordinal"].min() < 1:
        raise ValueError("CSV data record ordinals are one-based")
    frame = raw.with_columns(
        pl.col("record_ordinal").cast(pl.UInt64),
        pl.col("algorithm_name").cast(pl.Categorical),
    ).join(lookup, on="analysis_region", how="left", validate="m:1")
    frame = frame.with_columns(
        pl.col("analysis_region").cast(pl.Enum(lookup["analysis_region"].to_list()))
    )
    frame = _numeric_validation(_exact_decimal_keys(frame))
    raw_counts = frame.group_by("source_key").agg(
        pl.len().cast(pl.UInt64).alias("raw_count"),
        pl.col("mandatory_valid").sum().cast(pl.UInt64).alias("valid_count"),
        (~pl.col("finite_required")).sum().cast(pl.UInt64).alias("invalid_required"),
        (~pl.col("positive_area")).sum().cast(pl.UInt64).alias("nonpositive_area"),
        (~pl.col("positive_perimeter")).sum().cast(pl.UInt64).alias("nonpositive_perimeter"),
    )
    valid = frame.filter("mandatory_valid").drop(
        "finite_required", "positive_area", "positive_perimeter", "mandatory_valid"
    )
    del frame
    # Mandatory geometry cannot be repaired, clipped or guessed.
    if valid.filter((pl.col("bbox_xmax") < pl.col("bbox_xmin"))
                    | (pl.col("bbox_ymax") < pl.col("bbox_ymin"))).height:
        raise ValueError("Reversed mandatory bbox geometry; source requires review")
    midpoint_x = valid["bbox_xmin"].to_numpy() / 2 + valid["bbox_xmax"].to_numpy() / 2
    midpoint_y = valid["bbox_ymin"].to_numpy() / 2 + valid["bbox_ymax"].to_numpy() / 2
    x = affine[0] * midpoint_x + affine[1] * midpoint_y + affine[2]
    y = affine[3] * midpoint_x + affine[4] * midpoint_y + affine[5]
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("HALO affine produced nonfinite reader-L0 coordinates")
    roi_bits, roi_unique = roi.memberships(x, y, geometry_batch_rows)
    valid = valid.with_columns(
        pl.Series("midpoint_x_l0", x), pl.Series("midpoint_y_l0", y),
        pl.Series("roi_bits", roi_bits), pl.Series("roi_unique_category_id", roi_unique),
    ).with_columns(
        pl.when(pl.col("source_key") != 0).then(pl.col("mapped_category_id"))
        .otherwise(pl.lit(1, dtype=pl.UInt8) if slide_category == CATEGORIES[0]
                   else pl.col("roi_unique_category_id")).alias("category_id")
    )
    geometry_flags = valid.group_by("source_key").agg(
        ((pl.col("source_key") != 0) & (pl.col("roi_bits") == 0)
         & pl.lit(slide_category != CATEGORIES[0])).sum().cast(pl.UInt64)
        .alias("named_without_ROI_valid_global_flags"),
        ((pl.col("source_key") != 0) & (pl.col("roi_bits") != 0)
         & (pl.col("roi_unique_category_id") == 0)
         & pl.lit(slide_category != CATEGORIES[0])).sum().cast(pl.UInt64)
        .alias("named_ambiguous_ROI_valid_global_flags"),
    )
    # Axis-aligned reader-L0 envelope of the transformed raw bbox. Its
    # boundary-crossing flag is descriptive and never excludes an object.
    for target, first, second, shift in (
        ("x", affine[0], affine[1], affine[2]),
        ("y", affine[3], affine[4], affine[5]),
    ):
        corners = [
            pl.col(xfield) * first + pl.col(yfield) * second + shift
            for xfield in ("bbox_xmin", "bbox_xmax")
            for yfield in ("bbox_ymin", "bbox_ymax")
        ]
        valid = valid.with_columns(
            pl.min_horizontal(corners).alias(f"bbox_{target}min_l0"),
            pl.max_horizontal(corners).alias(f"bbox_{target}max_l0"),
        )
    del midpoint_x, midpoint_y, x, y, roi_bits, roi_unique
    bbox_keys = [f"exact_{name}" for name in BBOX]
    measurement_keys = [f"exact_{name}" for name in MEASUREMENTS]
    source_bbox = ["source_key", *bbox_keys]
    full_key = [*source_bbox, *measurement_keys]
    conflicts = valid.filter(pl.col("category_id") != 0).group_by(bbox_keys).agg(
        pl.col("category_id").n_unique().alias("category_count")
    ).filter(pl.col("category_count") > 1).select(bbox_keys).with_columns(
        pl.lit(True).alias("cross_category_conflict")
    )
    within = valid.group_by(source_bbox).agg(
        pl.struct(measurement_keys).n_unique().alias("measurement_versions")
    )
    valid = valid.join(within, on=source_bbox, how="left", validate="m:1").join(
        conflicts, on=bbox_keys, how="left", validate="m:1"
    ).with_columns(
        pl.col("cross_category_conflict").fill_null(False),
        pl.col("record_ordinal").min().over(full_key).alias("first_record_ordinal"),
    ).with_columns(
        pl.when(pl.col("cross_category_conflict")).then(pl.lit("cross_category_conflict"))
        .when(pl.col("measurement_versions") > 1).then(pl.lit("within_source_conflict"))
        .when(pl.col("record_ordinal") != pl.col("first_record_ordinal"))
        .then(pl.lit("exact_duplicate")).otherwise(pl.lit("kept")).alias("clean_reason")
    )
    losses = valid.group_by("source_key").agg([
        (pl.col("clean_reason") == reason).sum().cast(pl.UInt64).alias(reason)
        for reason in ("cross_category_conflict", "within_source_conflict", "exact_duplicate", "kept")
    ])
    clean = valid.filter(pl.col("clean_reason") == "kept").drop(
        "measurement_versions", "cross_category_conflict",
        "first_record_ordinal", "clean_reason", "mapped_category_id",
    )
    del valid, within, conflicts
    sources = dictionary.join(raw_counts, on="source_key", how="inner").join(
        losses, on="source_key", how="left"
    ).join(
        geometry_flags, on="source_key", how="left"
    ).with_columns(
        pl.col("cross_category_conflict", "within_source_conflict", "exact_duplicate", "kept").fill_null(0),
        pl.col("named_without_ROI_valid_global_flags", "named_ambiguous_ROI_valid_global_flags").fill_null(0),
        (pl.col("raw_count") - pl.col("valid_count")).alias("invalid_count"),
    ).with_columns(pl.col("kept").alias("clean_count")).with_columns(
        pl.when(pl.col("kind") == "named").then(pl.col("clean_count"))
        .otherwise(pl.lit(None, dtype=pl.UInt64)).alias("N_source_clean")
    ).sort(["category_id", "N_source_clean", "name_id"], descending=[False, True, False])
    sources = sources.with_columns(
        pl.when(pl.col("kind") == "named")
        .then(pl.col("source_key").cum_count().over("category_id"))
        .otherwise(pl.lit(None, dtype=pl.UInt32)).alias("source_rank")
    ).with_columns(
        pl.col("category_id").replace_strict(
            {value: key for key, value in CATEGORY_IDS.items()},
            default=None, return_dtype=pl.String,
        ).alias("category")
    )
    clean = clean.with_columns(
        pl.Series("grid_col", grid_indices(clean["midpoint_x_l0"].to_numpy(), mpp_x)),
        pl.Series("grid_row", grid_indices(clean["midpoint_y_l0"].to_numpy(), mpp_y)),
    )
    window_table = windows.with_columns(
        pl.col("grid_col", "grid_row").cast(pl.Int64),
        pl.col("local_label").cast(pl.String).replace_strict(
            CATEGORY_IDS, default=0, return_dtype=pl.UInt8
        )
        .alias("local_category_id"),
    )
    assigned = clean.join(window_table, on=["grid_col", "grid_row"], how="inner", validate="m:1")
    outside_s = len(clean) - len(assigned)
    del clean
    if assigned.filter(
        (pl.col("midpoint_x_l0") < pl.col("x0"))
        | (pl.col("midpoint_x_l0") >= pl.col("x1"))
        | (pl.col("midpoint_y_l0") < pl.col("y0"))
        | (pl.col("midpoint_y_l0") >= pl.col("y1"))
    ).height:
        raise ValueError("Assigned point disagrees with saved S half-open bounds")
    tissue = np.asarray(sample_tissue(assigned)) if len(assigned) else np.empty(0, dtype=bool)
    if tissue.dtype != np.bool_ or tissue.shape != (len(assigned),):
        raise ValueError("T sampler must return one Boolean per assigned object")
    normal = slide_category == CATEGORIES[0]
    assigned = assigned.with_columns(pl.Series("in_tissue", tissue)).with_columns(
        (pl.lit(not normal) & (pl.col("source_key") != 0)
         & (pl.col("roi_unique_category_id") != 0)
         & (pl.col("category_id") != pl.col("roi_unique_category_id")))
        .alias("named_roi_conflict"),
        ((pl.col("category_id") != 0)
         & (pl.col("category_id") == pl.col("local_category_id"))).alias("category_matches_window"),
        (~pl.col("mixed") & pl.col("local_eligible")
         & (pl.col("local_category_id") != 0)).fill_null(False).alias("window_eligible"),
    ).with_columns(
        (pl.col("in_tissue") & ~pl.col("named_roi_conflict")
         & pl.col("category_matches_window") & pl.col("window_eligible"))
        .alias("object_eligible"),
    )
    unexpected = assigned.filter((pl.col("source_key") != 0)
                                & (pl.col("roi_bits") == 0)).height if not normal else 0
    alternatives = assigned.group_by("patch_id", "source_key").agg(
        pl.len().cast(pl.UInt64).alias("N_assigned_clean"),
        pl.col("in_tissue").sum().cast(pl.UInt64).alias("N_after_T"),
        (pl.col("in_tissue") & ~pl.col("named_roi_conflict"))
        .sum().cast(pl.UInt64).alias("N_after_named_ROI_conflict"),
        (pl.col("in_tissue") & ~pl.col("named_roi_conflict") & pl.col("category_matches_window"))
        .sum().cast(pl.UInt64).alias("N_after_category"),
        pl.col("object_eligible").sum().cast(pl.UInt64).alias("N_window_eligible"),
        pl.col("named_roi_conflict").sum().cast(pl.UInt64).alias("named_roi_conflict_flags"),
    ).join(sources.select("source_key", "source_id", "kind", "source_rank"),
           on="source_key", how="left", validate="m:1")
    selected = alternatives.filter(pl.col("N_window_eligible") >= 10).with_columns(
        (pl.col("kind") == "tiles").cast(pl.UInt8).alias("kind_priority")
    ).sort(["patch_id", "kind_priority", "source_rank"], nulls_last=True).unique(
        subset="patch_id", keep="first", maintain_order=True
    ).select("patch_id", "source_key", "source_id", "kind", "source_rank")
    objects = assigned.filter("object_eligible").join(
        selected.select("patch_id", "source_key", "source_id", "kind"),
        on=["patch_id", "source_key"], how="inner", validate="m:1",
    ).sort(["ordinal", "record_ordinal"])
    del assigned
    bits = objects["roi_bits"].to_numpy()
    category = objects["local_category_id"].to_numpy()
    density_members = np.ones(len(objects), dtype=bool) if normal else (
        bits & np.left_shift(np.uint8(1), category - np.uint8(1))
    ) != 0
    objects = objects.with_columns(
        pl.Series("density_member", density_members),
        (pl.col("midpoint_x_l0") * mpp_x).alias("midpoint_x_um"),
        (pl.col("midpoint_y_l0") * mpp_y).alias("midpoint_y_um"),
        pl.concat_str(pl.lit(csv_sha256 + ":"), pl.col("record_ordinal").cast(pl.String)).alias("record_uid"),
        pl.col("category_id").replace_strict(
            {value: key for key, value in CATEGORY_IDS.items()},
            default=None, return_dtype=pl.String,
        ).alias("category"),
        (
            pl.lit("slide_inherited") if normal else
            pl.when(pl.col("kind") == "tiles").then(pl.lit("roi_midpoint"))
            .otherwise(pl.lit("named_exact_mapping"))
        ).alias("label_source"),
        pl.when(pl.col("kind") == "named")
        .then(pl.lit("named_exact_mapping"))
        .otherwise(pl.lit("slide_inherited" if normal else "roi_midpoint"))
        .alias("category_assignment_source"),
        ((pl.col("bbox_xmin_l0") < pl.col("x0"))
         | (pl.col("bbox_ymin_l0") < pl.col("y0"))
         | (pl.col("bbox_xmax_l0") > pl.col("x1"))
         | (pl.col("bbox_ymax_l0") > pl.col("y1"))).alias("bbox_crosses_window"),
    )
    statistics = summarize(objects)
    ledger = window_table.join(selected.rename({
        "source_key": "selected_source_key", "source_id": "selected_source_id",
        "kind": "selected_kind", "source_rank": "selected_source_rank",
    }), on="patch_id", how="left", validate="1:1").join(
        statistics, on="patch_id", how="left", validate="1:1"
    ).with_columns(
        pl.col("N_pair", "N_density").fill_null(0),
        pl.col("selected_source_id").is_not_null().alias("is_P"),
    ).with_columns(
        pl.when(pl.col("density_area_um2").is_null() | ~pl.col("density_area_um2").is_finite())
        .then(pl.lit("unknown_omega_area"))
        .when(pl.col("density_area_um2") <= 0).then(pl.lit("nonpositive_omega_area"))
        .when(~pl.col("is_P")).then(pl.lit("no_P"))
        .otherwise(pl.lit(None, dtype=pl.String)).alias("density_missing_reason"),
        pl.when(pl.col("mixed")).then(pl.lit("mixed_window"))
        .when(~pl.col("local_eligible") | (pl.col("local_category_id") == 0))
        .then(pl.lit("local_label_ineligible"))
        .when(~pl.col("is_P")).then(pl.lit("no_source_reaches_10"))
        .otherwise(pl.lit(None, dtype=pl.String)).alias("no_P_reason"),
    ).with_columns(
        pl.when(pl.col("density_missing_reason").is_null())
        .then(pl.col("N_density") / (pl.col("density_area_um2") / 1_000_000.0))
        .otherwise(pl.lit(None, dtype=pl.Float64)).alias("density_per_mm2"),
        pl.when(pl.col("is_P")).then(pl.lit(None, dtype=pl.String))
        .otherwise(pl.lit("no_P")).alias("morphometry_missing_reason"),
    ).sort("ordinal")
    # Fixed final schema: exact numeric keys survive for selected objects only;
    # duplicate window metadata and temporary eligibility flags are omitted.
    object_columns = [
        "record_uid", "record_ordinal", "object_id", "analysis_region", "algorithm_name",
        "name_id", "source_id", "source_key", "kind", "category", "label_source",
        "category_assignment_source",
        "patch_id", "ordinal", *NUMERIC, *bbox_keys, *measurement_keys,
        "midpoint_x_l0", "midpoint_y_l0",
        "midpoint_x_um", "midpoint_y_um", "bbox_xmin_l0", "bbox_ymin_l0",
        "bbox_xmax_l0", "bbox_ymax_l0", "bbox_crosses_window", "density_member",
    ]
    objects = objects.select(object_columns)
    return KernelResult(
        objects=objects, sources=sources.sort("source_key"),
        window_sources=alternatives.sort(["patch_id", "source_key"]), windows=ledger,
        counters={
            "raw_records": len(raw), "clean_records": int(sources["clean_count"].sum() or 0),
            "outside_S_clean_objects": outside_s, "S_windows": len(windows),
            "P_windows": len(selected), "P_objects": len(objects),
            "pathological_named_without_ROI_in_S": unexpected,
            "pathological_named_without_ROI_global": int(
                sources["named_without_ROI_valid_global_flags"].sum() or 0
            ),
            "summary_columns": list(SUMMARY_COLUMNS), "numeric_storage": "Float64",
            "exact_comparison": "canonical_decimal_string_full_keys",
            "std_ddof": 0, "iqr_interpolation": "linear",
            "roi_point_predicate": "boundary_inclusive_covers",
            "record_ordinal_base": 1,
        },
    )
