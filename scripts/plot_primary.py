"""Plot the four primary slide-level contrasts from the published result table."""

import argparse
import csv
import hashlib
import io
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple


ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "supplement" / "diagnostic_contrasts.csv"
TABLE_SHA256 = "ad62d090da206b677dd0935a175fdcfffd3753068240ff55bd9c277f7acd6f64"
COMPARISONS = {
    "phikon/M4-GINE-L0.3": "Phikon-v2 · GINE",
    "phikon/M4-TC-L0.3": "Phikon-v2 · TransformerConv",
    "uni/M4-GINE-L0.3": "Original UNI · GINE",
    "uni/M4-TC-L0.3": "Original UNI · TransformerConv",
}


class Contrast(NamedTuple):
    label: str
    estimate: float
    lower: float
    upper: float


def read_primary(path):
    # Normalize line endings so a Windows checkout has the same table identity.
    text = path.read_text(encoding="utf-8")
    reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
    required = {
        "subgroup", "analysis_role", "encoder", "left", "right", "n_wsi",
        "n_seeds", "mean_left_minus_right_pp", "ci_level", "ci_low_pp",
        "ci_high_pp", "ci_na_reason",
    }
    missing = required.difference(reader.fieldnames or ())
    if missing:
        raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")

    primary = {}
    for row in reader:
        if (row["subgroup"], row["analysis_role"]) != ("all", "primary"):
            continue
        left, right = row["left"], row["right"]
        encoder = row["encoder"]
        if left not in COMPARISONS or encoder != left.split("/")[0] or right != f"{encoder}/M1":
            raise ValueError(f"Row {reader.line_num}: expected M4 (λ = 0.3) minus matched M1, got {left} minus {right}")
        if left in primary:
            raise ValueError(f"Duplicate primary comparison: {left} minus {right}")
        if (row["n_wsi"], row["n_seeds"], row["ci_level"]) != ("798", "3", "0.9875"):
            raise ValueError(f"{left}: expected 798 slides, 3 seeds and a 98.75% interval")
        try:
            values = [float(row[key]) for key in ("mean_left_minus_right_pp", "ci_low_pp", "ci_high_pp")]
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{left}: expected a numeric estimate and both interval bounds") from exc
        estimate, lower, upper = values
        if row["ci_na_reason"] or not all(map(math.isfinite, values)) or not lower <= estimate <= upper:
            raise ValueError(f"{left}: invalid estimate or confidence interval")
        primary[left] = Contrast(COMPARISONS[left], estimate, lower, upper)

    missing = COMPARISONS.keys() - primary.keys()
    if missing:
        raise ValueError(f"Missing primary comparisons: {', '.join(sorted(missing))}")
    # This also detects numerical sign reversals that still fall inside a saved interval.
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != TABLE_SHA256:
        raise ValueError("The contrasts table differs from the archived study table. Check the signed estimates, interval bounds and source file.")
    return [primary[left] for left in COMPARISONS]


def draw(contrasts, output):
    from matplotlib import font_manager, rc_context
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    # Use the two 10-point faces from the manuscript. Outlined SVG text will
    # look the same on a reader's machine even when the fonts are not installed.
    font_files = {Path(path).name: path for path in font_manager.findSystemFonts()}
    try:
        regular = font_manager.FontProperties(fname=font_files["lmroman10-regular.otf"])
        bold = font_manager.FontProperties(fname=font_files["lmroman10-bold.otf"])
    except KeyError as exc:
        raise ValueError("Install the Latin Modern OpenType fonts (fonts-lmodern on Debian or Ubuntu).") from exc

    ink, muted, grid = "#080F26", "#4E596D", "#D8DDE6"
    phikon, uni = "#6D28D9", "#F04A2D"
    width, height = 578, 131
    with rc_context({"svg.fonttype": "path", "svg.hashsalt": "icaird-figure-2a",
                     "savefig.bbox": None, "text.usetex": False}):
        figure = Figure(figsize=(width / 72, height / 72), facecolor="white")
        panel = figure.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
        panel.set_axis_off()

        def label(x, y, value, size, font=regular, color=ink, align="left"):
            panel.text(x, y, value, fontproperties=font, fontsize=size, color=color,
                       ha=align, va="baseline")

        # Positions are in manuscript points, with an extra numeric column
        # to the right of the original panel's common -2.2 to +2.2 pp axis.
        def axis_x(effect):
            return 282 + 80 * effect

        panel.add_patch(Rectangle((3, 2.2), width - 6, 14.2, color="#5B2AC2", linewidth=0))
        panel.add_patch(Rectangle((3, 2.2), 15.5, 14.2, color="#C81D76", linewidth=0))
        label(10.75, 13, "A", 11, bold, "white", "center")
        label(21, 13, "Graph supervision versus diagnosis alone", 11.3, bold, "white")
        label(3, 27, "M4 − M1  ·  798 evaluable test slides  ·  mean of three paired runs", 8.6, color=muted)
        label(3, 44, "Encoder", 8.45, bold)
        label(57, 44, "M4 teacher", 8.45, bold)
        label(282, 44, "Change in macro-F1 (pp), adjusted 98.75% CI", 8.65, bold, align="center")
        label(472, 44, "Estimate [98.75% CI]", 8.45, bold)

        for tick in (-2, -1, 0, 1, 2):
            x = axis_x(tick)
            panel.plot([x, x], [51, 112], color=ink if tick == 0 else grid,
                       linewidth=0.85 if tick == 0 else 0.45,
                       linestyle=(0, (2.2, 2.0)) if tick == 0 else "-")
            label(x, 125, f"{tick:+d}".replace("-", "−") if tick else "0",
                  7.6, color=muted, align="center")

        description = []
        for y, contrast in zip((57, 72, 92, 107), contrasts, strict=True):
            encoder, teacher = contrast.label.split(" · ")
            is_phikon = encoder == "Phikon-v2"
            color = phikon if is_phikon else uni
            if teacher == "GINE":
                label(3, y + 2.8, "Phikon-v2" if is_phikon else "UNI", 8.2, bold, color)
            label(57, y + 2.8, "TC" if teacher == "TransformerConv" else teacher, 8.2, color=muted)
            left, middle, right = map(axis_x, (contrast.lower, contrast.estimate, contrast.upper))
            panel.plot([left, right], [y, y], color=color, linewidth=1.45, solid_capstyle="butt")
            panel.vlines([left, right], y - 2.83, y + 2.83, color=color, linewidth=1.05)
            panel.plot(middle, y, linestyle="none", marker="o" if is_phikon else "s", markersize=5.8,
                       markerfacecolor=color, markeredgecolor=ink, markeredgewidth=0.48)
            estimate, low, high = (f"{v:+.3f}".replace("-", "−")
                                   for v in (contrast.estimate, contrast.lower, contrast.upper))
            label(472, y + 2.8, f"{estimate}  [{low}, {high}]", 8.4)
            description.append(f"{contrast.label}: {estimate} [{low}, {high}].")

        metadata = {"Date": None, "Title": "Figure 2A. Graph supervision versus diagnosis alone",
                    "Description": "M4 minus M1 in percentage points with adjusted 98.75% confidence intervals. "
                                   + " ".join(description)}
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as temp:
            svg = Path(temp) / "figure.svg"
            figure.savefig(svg, format="svg", backend="svg", metadata=metadata)
            lines = svg.read_text(encoding="utf-8").splitlines()
            svg.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
            svg.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "figures" / "primary_diagnostic.svg",
                        help="SVG output path (default: figures/primary_diagnostic.svg)")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".svg":
        parser.error("--output must be an SVG file (.svg)")
    try:
        draw(read_primary(TABLE), args.output)
    except (ValueError, OSError, csv.Error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
