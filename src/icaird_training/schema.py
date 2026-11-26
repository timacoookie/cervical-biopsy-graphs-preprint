TARGETS = tuple(
    f"{field}_{statistic}"
    for field in ("nucleus_area", "nucleus_perimeter", "nucleus_roundness")
    for statistic in ("mean", "median", "std", "iqr")
) + ("density_per_mm2", "nn_median_um", "nn_iqr_um")

CLASSES = ("normal_inflammation", "low_grade", "high_grade", "malignant")
