# Nuclear graph supervision for H&E representation learning and whole-slide classification of cervical biopsies

When nuclear graphs guide training, does a model diagnose cervical biopsies more accurately from H&E slides? Can it find fields with more similar nuclear morphology?

[Reproduce the results](#quick-starts) · [Open the 24-slide atlas](https://timacoookie.github.io/cervical-biopsy-graphs-preprint/supplement/pathologist_review/atlas.html) · [Find the 21 companion data files](supplement/TABLES.md#companion-data)

![The four columns show normal or inflamed tissue, low-grade disease, high-grade disease and malignancy. Each H&E field appears again directly below with its nuclear graph overlaid.](figures/figure-1a-training-fields.png)

**Figure 1A.** Each field measures 112 × 112 µm. Dots mark the centres of nuclear bounding boxes, and lines connect neighbouring nuclei that meet the distance and tissue criteria. These graphs guided training. The model used H&E alone to predict the diagnosis of a test slide. [Image and measurement credits](NOTICE.md#figure-1-training-fields-and-nuclear-graphs)

## Whole-slide diagnosis

**On the official iCAIRD test set, the four primary estimates ranged from −0.738 to +0.262 percentage points in slide-level macro-F1.** All four adjusted 98.75% confidence intervals included zero. The study did not establish a diagnostic gain. Equivalence was not tested.

![Four estimates of the change in test macro-F1. Violet circles show Phikon-v2 and orange squares show UNI. All four confidence intervals cross the zero line.](figures/figure-2a-diagnostic-contrasts.png)

**Figure 2A.** Each point compares a graph-supervised adapter (M4, λ = 0.3) with the diagnosis-only adapter (M1) for the same frozen encoder. Positive values favour M4. Estimates average three matched CLAM seeds on 798 evaluable test slides. TC denotes TransformerConv. [Estimates and confidence intervals](supplement/numbered/Table_1.csv) · [Unrounded results](supplement/diagnostic_contrasts.csv)

## Nuclear morphology in retrieved fields

For Phikon-v2, the mean standardized nuclear descriptor distance between 11,538 validation queries (563 slides) and their same-class training matches fell by **0.82% with GINE** and **1.01% with TransformerConv** relative to M1. For UNI, both changes were small and their paired 95% confidence intervals included zero. [Table 2](supplement/numbered/Table_2.csv) · [Paired differences and intervals](supplement/retrieval_gallery/retrieval_contrasts.csv)

## Inside the pathologist’s atlas

[![Case 20. The slide overview locates the two reviewed fields. Adjacent views show the pathologist’s outlines and the model’s attention map. Below them are the selected and random fields with their ratings.](figures/figure-5b-reviewed-fields.png)](https://timacoookie.github.io/cervical-biopsy-graphs-preprint/supplement/pathologist_review/atlas.html#case_020)

**Figure 5B · Case 20.** All six models selected the same field (T, atlas F02). The pathologist recognized features of the slide’s reference diagnosis, normal/inflammation, in that field. The random field (R, atlas F01) received an *insufficient* rating. The pathologist knew the slide diagnosis and rated both fields with their selection source concealed. [Explore Case 20](https://timacoookie.github.io/cervical-biopsy-graphs-preprint/supplement/pathologist_review/atlas.html#case_020)

The atlas pairs 53 outlined regions and 77 individual field ratings with H&E images from 24 test slides. [Atlas PDF](https://github.com/timacoookie/cervical-biopsy-graphs-preprint/releases/download/v9.8.7/atlas_24.pdf) · [Offline HTML](https://github.com/timacoookie/cervical-biopsy-graphs-preprint/releases/download/v9.8.7/atlas.html) · [Atlas guide and image credits](supplement/pathologist_review/README.md#image-credits)

## Quick starts

Run these commands from the repository root in a Python 3.12 environment on Linux or WSL. Once the dependencies are installed, all three examples run offline on a CPU.

### 1. Recalculate Table 1 from slide predictions

Install NumPy 1.22 or later in the Python environment, then run the script.

```bash
python supplement/primary/reproduce_table1.py
```

The script reads the 18 fitted classifiers’ predicted classes for 801 slides. It uses the 798 complete slides, checks the frozen sequence of 20,000 paired bootstrap draws and prints the four effects and their eight 98.75% interval endpoints in percentage points. [Slide-level inputs](supplement/primary/primary_predictions.csv) · [Table 1 at printed precision](supplement/numbered/Table_1.csv)

### 2. Plot the four Figure 2A contrasts from the saved table

The script reads the estimates and interval bounds from [the four primary contrasts](supplement/diagnostic_contrasts.csv) and draws them in the paper’s Figure 2A style. The SVG also prints the values beside each row. Rendering uses Matplotlib 3.10.8 and the Latin Modern Roman OpenType fonts (package `fonts-lmodern` on Debian and Ubuntu).

```bash
python -m pip install -r requirements.txt
python scripts/plot_primary.py --output runs/figure2a.svg
```

### 3. Predict from synthetic window features

The example needs NumPy and PyTorch. It creates two 1,024-dimensional feature vectors and a fixed demonstration head in memory. It also passes an empty set of windows with the upstream status `NO_TISSUE` through the same per-slide predictor. No slide images or model downloads are needed. [PyTorch installation commands by version](https://pytorch.org/get-started/previous-versions/)

```bash
python -m pip install numpy
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
PYTHONPATH=src python -B -m icaird_slide.cpu_example
```

The two-window result is class 2 (high grade), with probabilities `[0.090909, 0.090909, 0.727273, 0.090909]`. The empty set returns `NO_TISSUE` with no class or probabilities. [Inputs, weights and derivation](docs/slides.md#cpu-example-with-synthetic-windows)

## Run the unit tests

The 25 unit tests cover slide processing, diagnostic scoring and analysis. They run on a CPU using local test fixtures. In a Python 3.12 environment on Linux or WSL, install the test dependencies once.

```bash
python -m pip install numpy pandas polars Pillow
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
```

Run the full suite from the repository root.

```bash
python -m unittest discover -v
```

## Experiment

Phikon-v2 and original UNI each encoded the accepted H&E windows. For each encoder, M1 learned the local diagnosis. M4 learned the same diagnosis and also matched distances between training windows in the representation of a nuclear-graph teacher, either GINE or TransformerConv. Slide prediction used H&E alone. A CLAM-MB classifier pooled the windows for each slide and predicted one of four diagnoses (normal/inflammation, low grade, high grade or malignant).

The four primary comparisons were fixed after validation and before four-class TEST prediction. The same test split had previously been used to evaluate a separate binary classifier in the author’s thesis. Table S4 of the preprint instead groups the four-class model outputs when counting high-risk misses. Of the 801 official TEST slides, 798 yielded predictions for every model and three had a recorded `NO_TISSUE` outcome. Only the CLAM classifier varied across the three matched seeds. The effect is the mean of their paired M4−M1 differences. The study used 20,000 paired whole-slide bootstrap resamples stratified by diagnosis and iCAIRD preparation group (`StainingSiteID`). Bonferroni adjustment across the four comparisons gave 98.75% intervals at a 95% familywise level.

## Reproduction checks

| Material checked | Observed result |
|---|---|
| Two historical TEST slides with 23 and 31 accepted windows | From the images and archived tissue masks, the code reproduced the window counts and order, predicted classes and four probabilities for all 96 models per slide. Across 192 slide–model pairs, the maximum absolute probability difference was 0. |
| One historical VALID window | The graph rebuilt from saved HALO measurements and the GrandQC raster matched all 29 node identifiers in order, both endpoints of all 136 directed edges in order, and the identity of the one isolated nucleus. |
| One practicing pathologist’s export for 24 slides | The decoder and export reproduced 77 blinded field ratings and 53 final contours and matched the recorded digest of the responses and contour geometry. This was a descriptive single-reader evaluation. |
| Four primary contrasts in Figure 2A | The plotting script reproduced all four estimates and both ends of each 98.75% interval at the three decimal places printed in Table 1. |

The four tables contain the [77 field ratings and notes](supplement/pathologist_review/tables/reviewed_fields.csv), [24 model–control pairs](supplement/pathologist_review/tables/paired_fields.csv), [contour labels](supplement/pathologist_review/tables/contour_labels.csv) and [whole-slide map comments](supplement/pathologist_review/tables/slide_map_comments.csv). Field and contour identifiers are local to each case.

The figure and CPU example were checked with Python 3.12.3, Matplotlib 3.10.8 for the figure, and NumPy 2.5.3 and PyTorch 2.10.0 for prediction. The two-slide replay used CUDA, FP16 for Phikon-v2 and FP32 for UNI. The study's CUDA environment recorded an NVIDIA GeForce RTX 4080 Laptop GPU. [Stage-specific environments](docs/data.md#inputs-and-environments)

## Run the study pipeline

[The 21 Companion data files listed on page 17 of the preprint](supplement/TABLES.md#companion-data)

The supplement contains 43 CSV files. The 13 numbered tables follow the paper’s row order, units and printed precision. The 20 analysis CSVs give diagnostics, validation checks, direct fusion, retrieval, attention, deletion and aggregate reader results at the precision of their exports. One file contains slide-level predictions for the 18 primary fits. Three small input files reproduce the example selection for Fig. 3A. Four tables provide the case records for Fig. 5. A fifth maps the atlas case numbers to [public iCAIRD TEST slide identifiers](supplement/pathologist_review/tables/test_slide_identifiers.csv). A separate checksum table identifies the embedded field images. [Index by manuscript table number](supplement/PAPER_TABLES.md) · [Analysis files and column definitions](supplement/TABLES.md) · [Fig. 3A example selection](docs/analysis.md#select-the-examples-in-figure-3a)

Both TEST datasets come as ZIP files. A clone includes them in `release_assets/`, and each archive can also be downloaded separately from the [GitHub Release](https://github.com/timacoookie/cervical-biopsy-graphs-preprint/releases/tag/v9.8.7).

| Archive | Contents | Instructions |
|---|---|---|
| [ICAIRD_TEST_predictions_96_fits.zip](release_assets/ICAIRD_TEST_predictions_96_fits.zip) | Slide-level predictions for all 96 classifiers on the 801-slide TEST roster. | [Verify and read predictions](docs/test-predictions.md) |
| [ICAIRD_TEST_tissue_masks_and_accepted_windows.zip](release_assets/ICAIRD_TEST_tissue_masks_and_accepted_windows.zip) | Tissue contours and coordinates of 1,216,552 accepted windows in their recorded order. | [Use masks and windows](docs/test-release-assets.md) |

| Task | Inputs and outputs |
|---|---|
| [Prepare development data](docs/data.md) | iCAIRD iSyntax slides, diagnostic annotations and tissue masks yield quality-controlled H&E windows and frozen features. HALO measurements supply the nuclear descriptors and graphs. |
| [Train the models](docs/training.md) | Development windows and their graphs supply the teachers, adapters, controls and feature bags for the slide classifiers. |
| [Predict and score whole slides](docs/slides.md) | H&E windows and frozen weights yield slide probabilities. Scoring joins saved predictions to diagnoses and sites. See also [study masks and checkpoint inputs](docs/test-inputs.md). |
| [Reproduce the analyses](docs/analysis.md) | Development features, saved predictions and attention maps supply the morphology, retrieval, deletion and reader summaries. |

The access guide lists the original data deposits, the separate GrandQC and encoder weights, and the inputs needed for an exact replay with the selected study checkpoints. [Data and weights](docs/access.md) · [Attribution and terms](NOTICE.md)

## Cite the study

This repository accompanies the November 2026 preprint by Albina Timchenko, *Nuclear graph supervision for H&E representation learning and whole-slide classification of cervical biopsies*. [Citation metadata](CITATION.cff)
