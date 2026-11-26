# Morphology, retrieval and attention

Run the commands from the repository root. They use the paths in `configs/analysis.json`, resolved relative to that file. Set the paths to the products of the data, training and whole-slide stages. For a different location, pass `--config path/to/analysis.json` before the subcommand. A completed analysis has its own output directory. Use a new directory for a separate run.

## Frozen window representations and morphology

The development cache supplies `{train,valid}/p.parquet`. Each row identifies one slide and window, its local diagnosis and 15 measured targets. The targets describe distributions of nuclear area, perimeter and roundness, nuclear density and nearest-neighbor distance. The study used 1,025,657 eligible TRAIN windows from 1,134 slides and 490,322 VALID windows from 563 slides. M0 reads the original frozen H&E features in the cache. For the other representations, the adapter export supplies FP32 arrays of shape [windows, 1024] at `patch_features/{split}/{encoder}/{variant}.npy` in the same row order.

The probe scales each input feature and target with its TRAIN population mean and standard deviation. It selects a Ridge penalty for each target from seven candidates on VALID. The MLP has one 256-unit ReLU hidden layer. Its three fits use seeds 2718, 31415 and 161803. Huber loss assigns equal total weight to each of five target families. The MLP fits require CUDA. For Ridge, `ridge_device` in the analysis configuration selects the device for the FP64 calculations. Array processing uses NumPy and Polars.

For one representation, the command below writes TRAIN scalers, a Ridge model, three best-epoch MLP checkpoints, VALID predictions in the original target units and grouped statistics for paired comparisons.

```bash
PYTHONPATH=src python -m icaird_analysis fit --scheme class_equal --representation phikon/M1
```

For a complete run, omit the representation. Repeating the command reuses completed fits with matching inputs and resumes at the first missing readout. A changed learning rate, weighting, series of seeds, implementation or feature export requires a new output root. Fit both weighting schemes to reproduce the full registry. Comparison reads the saved VALID statistics and the ordered representation pairs in the published registry. It uses common whole-slide resamples across models and matched MLP seeds (1,000 draws, seed 20261021). VALID served for model selection and evaluation. The intervals condition on the fitted models and the observed TRAIN set.

```bash
PYTHONPATH=src python -m icaird_analysis fit --scheme class_equal
PYTHONPATH=src python -m icaird_analysis compare --scheme class_equal
PYTHONPATH=src python -m icaird_analysis fit --scheme class_wsi_equal
PYTHONPATH=src python -m icaird_analysis compare --scheme class_wsi_equal
```

The comparison command checks the order of the three MLP seeds and the bootstrap settings against the study protocol and records the settings with its results.

Each fit records the shared scientific protocol and the identity of its own representation, readout and seed. Comparison checks these records before reading the saved statistics. Fits are written to `probes/{scheme}/{encoder}/{variant}/` under the analysis output. The `comparison/{scheme}/` directory contains per-fit scores and paired differences with percentile intervals. Fig. 3B and Table S8 use M4 at λ = 0.3 minus the same encoder’s M1. Table S7 compares M4 at λ = 1 with the variant named in each row. [Table and row index](../supplement/TABLES.md)

## Same-class retrieval

```bash
PYTHONPATH=src python -m icaird_analysis retrieval
```

The donor catalog uses eligible TRAIN windows. Queries come from eligible VALID windows on different slides. Each comparison uses the raw adapted features for the same representation on both sets. The code checks the ordered list of 11,538 queries from 563 VALID slides against the study reference. Both `queries.csv` and `retrieval_neighbors.csv` use `query_row`, the zero-based position in the original VALID array. Each query searches within its known local diagnosis. The study drew at most 20 queries per slide and category, kept the five nearest donor slides where available, and chose one window per donor. Within one donor slide, equal cosine similarities select the lexicographically smallest patch ID. Between donor slides with equal best similarity, the lexicographically smaller slide ID ranks first. Each query also has 20 random control draws. Absolute descriptor differences use TRAIN target standard deviations and equal weight for each of five families. Lower values indicate more similar morphology.

The `retrieval/` directory contains the query list, donor window keys, per-target distances, overall and category summaries, contrasts, paired bootstrap draws and `RETRIEVAL_GALLERY.json`, the historical gallery of the first three saved queries (positions 1–3). Table 2 and Table S9 summarize the full search. The exploratory 95% intervals resample VALID slides 5,000 times with the TRAIN catalog fixed.

### Select the examples in Figure 3A

Run this command from the repository root with Python and NumPy. It writes the 18 rank-one matches and their six panel labels to standard output. All inputs for this selection are included. [Ordered queries](../supplement/retrieval_gallery/figure3a/queries.csv) · [Accepted query QC](../supplement/retrieval_gallery/figure3a/query_qc.csv) · [Rank-one TRAIN neighbors](../supplement/retrieval_gallery/figure3a/rank1.csv)

```bash
fields=supplement/retrieval_gallery/figure3a
PYTHONPATH=src python -m icaird_analysis figure3a \
  --queries "$fields/queries.csv" --qc "$fields/query_qc.csv" \
  --neighbors "$fields/rank1.csv" > figure3a_selection.csv
```

The bundled queries cover the first four positions in the saved VALID order. Their usable tissue fractions are 3966/12544, 1, 1 and 11623/12544. The first three at or above 0.75 occupy positions 2, 3 and 4 (`query_row` 9, 10 and 16). The neighbor input contains all six rank-one hits for each of the four queries. Within an encoder both M4 teachers chose the same TRAIN patch for every displayed query. Comparing that patch with the M1 patch gives Same/Different/Different for Phikon-v2 and Same/Same/Same for UNI.

To use the complete retrieval output, pass its `queries.csv` and `retrieval_neighbors.csv` in place of the two corresponding inputs. Keep query file order and the original VALID-array `query_row` (called `row` in the original export). Supply query QC as `wsi,patch_id,tissue_fraction` for each query examined through the third qualifying field. In the development window output these columns come from `slide_id`, `patch_id` and `T/N` in the accepted VALID `s.parquet` records. Here `T` counts usable tissue and `N` counts all target pixels. Only query QC determines eligibility. The selector reads rank 1 of each learned representation from the matching retrieval run.

To open a field on H&E, obtain the original iSyntax slide identified by `wsi` or `donor_wsi`. The bundled query and neighbor CSVs give the half-open rectangle in reader level-zero pixels and the source calibration in µm/pixel. Each published crop covers 112 × 112 µm and is displayed at 224 × 224 pixels. Original images are available separately. [iCAIRD image deposit](https://doi.org/10.5281/zenodo.10276838)

## Attention stability and deletion

```bash
PYTHONPATH=src python -m icaird_analysis attention
```

Use the SHA-256 record saved at prediction in `runs/test_predictions.sha256`. The analysis checks the seal against this record before reading site or diagnosis metadata. The analysis verifies the historical roster of 801 test slides, including the three with empty tissue masks, and checks the forecasts for all 96 classifiers. It evaluates attention for the 18 fits used in the primary comparisons. Each slide is committed independently. After an interruption, rerun the same command to reuse compatible slide outputs. The final summaries become available after the full roster is accounted for. A confirmed repeat patient requires review of the resampling unit before a historical replay. This stage reads the sealed TEST predictions, reference diagnoses and staining sites, the frozen CLAM and adapter checkpoints, the ordered TEST feature bags, window rectangles and QC tissue counts. It requires the same external CLAM checkout and PyTorch model environment as prediction. Each of the six primary representations has three matched CLAM heads. The code rebuilds all four full-bag probabilities from the exported attention and class-head values and checks them against the saved prediction before computing the explanation. Attention uses the reference-diagnosis branch.

For Fig. S1, the code compares the three pairs of classifier seeds using Spearman correlation and top-decile Jaccard overlap. The paired M4−M1 contrast uses the mean over seed pairs on each slide. For deletion, a region grows from the full-bag ordering on the four-neighbor window grid. Translated controls must match the region’s shape and satisfy the tissue criterion using the sum of nominal window areas weighted by QC tissue fraction, divided by the total clipped area. A contrast requires valid controls across both models and all three seeds up to the requested budget.

Outputs in `attention/` include `stability.json`, `deletion_points.json`, the 798-slide coverage and three recorded refusals in `coverage.json`, and the case selection and seed-20260426 attention arrays for the reader and diagnostic illustrations. Fig. S3B plots the minimum and maximum eligible counts across four contrasts at each nominal budget. Table S11 reports the mean paired contrast and available interval endpoints in percentage points (100 times the probability scale) through 10%. At the nominal 20% budget it reports one or two individual slide effects per contrast. The integrated curve uses distinct actual fractions k/n. A single slide has no estimated interval.

## Pathologist review

To inspect the fields and annotations used for Figure 5, open the [printable atlas](https://github.com/timacoookie/cervical-biopsy-graphs-preprint/releases/download/v9.8.7/atlas_24.pdf) or the [atlas guide and individual records](../supplement/pathologist_review/README.md). For offline use, download the [standalone HTML](https://github.com/timacoookie/cervical-biopsy-graphs-preprint/releases/download/v9.8.7/atlas.html) and open it in a browser. All images are embedded. Select a case and a field to see its H&E image, rating and any translated note. Match cases to contours or fields using both identifiers. The case-level tables distinguish ratings made before the map was shown from comments recorded after it was shown.

```bash
PYTHONPATH=src python -m icaird_analysis reader
```

One practicing pathologist reviewed 24 slides, six per reference diagnosis. The study sampled two slides per diagnosis from each of three groups, comprising preparation groups represented in training, group 6 and group 8. The pathologist knew the slide diagnosis, marked representative tissue on H&E, scored the shuffled fields with their sources concealed, then viewed the UNI–M4–TransformerConv attention map. This model had the highest recorded VALID macro-F1 of the six at seed 20260426. The pathologist could revise the contours during field review and after viewing the map. The analysis uses final markings of example tissue.

Historical ROI comparison requires the QuPath map bundle, its original private decoder and map selector, the doctor export ledger with its sibling `doctor_prepared.json`, and the original directory of attention units. Set `qupath_bundle`, `qupath_decoder`, `qupath_selector`, `doctor_ledger` and `doctor_units` in the analysis configuration. The reader command verifies these files against the study references and compares each reconstructed reference-class ranking with the ordered level-zero rectangles and percentiles in the six original maps. It uses the authenticated full-bag attention scores for the area comparison.

The preceding `attention` command writes case and field selections in `runs/analysis/attention/selected_cases.json`. For the reader, each of the six models supplies the maximum of its reference-class attention branch at seed 20260426. Patch IDs break ties in ascending order. Model maxima at the same location share one field and one rating. The original seeded hash order selects one control per slide outside all six maxima and determines the shuffled within-slide field order. The pathologist saw 53 distinct model-selected fields and 24 controls. For the paired analysis, the top field belongs to UNI–M4–TransformerConv. Negative and insufficient responses both count as nonpositive in the binary comparison.

Diagnostic gallery illustrations for Fig. S2 use a separate field selector. Fig. 4C shows two of the three slides, the corrected and newly incorrect cases. For each of the three preselected diagnostic examples, it pools the six maxima, extends rankings if needed to obtain three locations, and samples up to three pooled locations plus three disjoint controls. `gallery_fields` records the patch IDs and 448 µm context rectangles for those illustrations. The reader selection uses the accepted 112 µm fields.

Use the accepted private one-map QuPath CSV (`doctor_review.csv`, protocol `doctor-qupath-slide-v3`) as `reader_export`. It contains one ROI row and one map-view row per slide and one row per separately rated patch. The decoder maps blinded item IDs to physical slides and patch IDs. For each patch the analysis reads `blind_answer` (yes, no or insufficient). For each ROI it takes the contour IDs and ordered level-zero vertices from `contours_json`, the final annotation. The code verifies the export SHA-256 and the decoded content against the accepted snapshot of field ratings and final GeoJSON polygons.

To check these private inputs without loading models, attention maps or slides, run:

```bash
PYTHONPATH=src python -m icaird_analysis.reader_export \
  --export inputs/reader_reference/doctor_review.csv --decoder inputs/reader_reference/decoder.json
```

The expected output is 24 slides, 77 blinded fields and 53 final contours. To verify a previously decoded case list, add `--decoded inputs/reader.json`. Each object must identify the original `case`, `wsi`, integer `label`, `reader-L0` frame, `patch_answers` and final `contours` with their IDs and rings. The full `reader` stage reads the accepted export directly. If its configuration also includes `reader_input`, it verifies that case list and its per-slide `S_sha256` before calculating overlap.

The command derives clipped cells from the checked window file, reads the six raw attention arrays from their WSI/run directories, checks their digests and compares the recomputed field order, window identities, coordinates and model assignments with all 77 physical fields recorded in the original QuPath decoder before pairing the answers. Its `reader/` output contains field readings, the 3 × 3 paired counts, per-slide contour overlap and six model summaries. The contour calculation includes ties at the top-decile cutoff, distributes each window’s attention over its visible area and weights slides equally. Of the 53 final contours, 52 intersected an accepted window. The [public atlas and case tables](../supplement/pathologist_review/README.md) show the field ratings, comments and final contours. Recomputing the overlap from the original QuPath session requires the private export, decoder and attention records described above.

## Manual native CLAM validation on VALID

The historical verification used three fixed VALID bags containing 269, 1,052 and 24,497 windows. To run the public implementation on those bags, provide the original XAI manifest, the original native-equivalence receipt, the VALID feature cache and the historical neutral model files. Use the CLAM checkout and PyTorch environment described in the whole-slide guide. [Whole-slide diagnosis](slides.md)

```bash
PYTHONPATH=src python -m icaird_analysis.validate_native \
  --manifest inputs/validation/xai_manifest.json \
  --receipt inputs/validation/native_equivalence.json \
  --valid-cache inputs/validation/group_cache \
  --models inputs/inference_assets --adapters inputs/inference_assets \
  --clam external/CLAM --device cuda --output runs/native_validation.json
```

The expected report has 972 passing records. Each of 18 heads is checked with block sizes 257 and 8,192. For each block size, the check evaluates the full bag once and removes 20% and 90% of the windows separately for each of four reference branches. It compares the independently executed native forward, the full and prefix reductions, and the archived native logits and probabilities. The relative tolerance is 1e−4. Absolute tolerances are 1e−4 for logits and raw attention and 1e−5 for probabilities. Class decisions must agree exactly.

The local validation report records the code digests, model weights, original validation sources, device and numerical environment for the current execution. Attention reports `NOT RUN` when the local report is absent. It accepts a matching local result over the exact archived cases and records its status at cohort assembly in `coverage.json`. The original native-equivalence receipt supplies the historical reference. Run the validation command before attention to include its result at assembly.
