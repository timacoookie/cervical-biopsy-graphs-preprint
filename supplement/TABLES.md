# Result tables

Find the 13 tables in manuscript order, with printed units and precision, in the [numbered table index](PAPER_TABLES.md).

Paths are relative to this directory. The row keys identify one record within a file. WSI means whole-slide image. Empty numeric cells and JSON nulls preserve unavailable or inapplicable values. A reported zero is a measured count or value.

## Companion data

The 21 files named on page 17 of the preprint are linked below in manuscript order. The diagnostic CSVs share the archive’s row order and values for the columns supplied here. The diagnostic reading guide describes these public columns. At 20% window deletion, only one or two slides qualified per comparison. Table S11 reports the [seven individual effects](deletion/deletion_20pct.csv).

| Contents | Files |
|---|---|
| Primary predictions and Table 1 | [primary_predictions.csv](primary/primary_predictions.csv) · [reproduce_table1.py](primary/reproduce_table1.py) |
| Patch validation and fusion | [validation_checks.csv](validation_checks.csv) · [direct_fusion.csv](direct_fusion.csv) |
| Scores and paired contrasts | [diagnostic_scores.csv](diagnostic_scores.csv) · [diagnostic_contrasts.csv](diagnostic_contrasts.csv) |
| Coverage, runs and errors | [official_test_metrics.csv](diagnostic/official_test_metrics.csv) · [diagnostic_all_runs.csv](diagnostic/diagnostic_all_runs.csv) · [class_sensitivity.csv](diagnostic/class_sensitivity.csv) · [paired_errors_per_seed.csv](diagnostic/paired_errors_per_seed.csv) · [high_risk_misses.csv](diagnostic/high_risk_misses.csv) |
| Training controls and morphology readouts | [controls_all.csv](diagnostic/controls_all.csv) · [n20_summary.csv](diagnostic/n20_summary.csv) · [pair_registry.csv](diagnostic/pair_registry.csv) · [README.md](diagnostic/README.md) |
| Patch retrieval | [retrieval_summary.csv](retrieval_gallery/retrieval_summary.csv) · [retrieval_contrasts.csv](retrieval_gallery/retrieval_contrasts.csv) |
| Attention agreement by model and paired differences | [attention_stability.csv](attention_stability.csv) |
| Pathologist’s field ratings | [pathologist_field_ratings.csv](pathologist_field_ratings.csv) |
| Window deletion | [deletion_points_summary.csv](deletion/deletion_points_summary.csv) · [deletion_20pct.csv](deletion/deletion_20pct.csv) |

The same page of the preprint points to the [illustrated review atlas](pathologist_review/README.md) for the individual field ratings, contour labels and map comments.

## Whole-slide diagnosis

[Primary slide predictions](primary/primary_predictions.csv) give one row per official TEST slide and one predicted class per primary fit. The [Table 1 script](primary/reproduce_table1.py) uses these rows to compute the reported effects and intervals. Four-class probabilities for all 96 fits are in the separate [TEST predictions asset](../docs/test-predictions.md).

The official TEST roster contains 801 slides. The evaluable cohort (`C18`) contains the 798 slides with predictions from all 18 fitted classifiers contributing to the primary comparisons. All 96 runs predicted those same slides. Among the 798, 187 came from preparation groups represented in development and 611 from held-out groups 6 and 8. Pooled categories overlap their constituent groups. The `unknown_site` group is empty. Where present, the lowercase `c18` flag marks one of the 18 primary runs. The `cohort` field identifies the slides used for the row.

| Paper result | File | One row and its keys | Population and missing values |
|---|---|---|---|
| Table 1, Fig. 4A and Table S2. Absolute macro-F1 | [diagnostic_scores.csv](diagnostic_scores.csv) | One representation in a site group, keyed by `representation_id, subgroup`. Mean, minimum and maximum across three seed-specific scores, on a 0–1 scale. | C18 by group. A missing true class leaves macro-F1 undefined. See `NA_reason`. |
| Table 1, Fig. 2, site contrasts and Table S5. Paired macro-F1 | [diagnostic_contrasts.csv](diagnostic_contrasts.csv) | One ordered pair in a group, keyed by `subgroup, encoder, left, right`. Effect and endpoints are in percentage points. | C18 by group. Only the four `all, primary` rows use 98.75% intervals. The other rows use descriptive 95% intervals. See `ci_na_reason` for undefined intervals. |
| Table S1 and §S1.1. Coverage, per-run metrics and refusals | [official_test_metrics.csv](diagnostic/official_test_metrics.csv) | One classifier run in a group, keyed by `run_id, subgroup`. Includes the accepted-slide confusion matrix, the matrix with a refusal column, and metrics counting refusals as false negatives. | Official roster by group. For `all`, 798/801 yielded predictions. Class-dependent metrics can be undefined in an empty group. |
| Table S2. Four-class macro-F1 for the 96 runs | [diagnostic_all_runs.csv](diagnostic/diagnostic_all_runs.csv) | One representation and slide-classifier seed, keyed by `run_id`, with the selected checkpoint hash. | All 798 C18 slides per row. The CSV also includes binary metrics calculated from these four-class scores. Coverage in this file uses the evaluable cohort. |
| Table S3. Class recall and F1 for the 18 primary fits | [class_sensitivity.csv](diagnostic/class_sensitivity.csv) | One reference class per run and group, keyed by `run_id, subgroup, class`. | The CSV covers all 96 fits and also includes one-vs-rest AUROC and class support. Zero support leaves recall undefined. |
| Fig. 4B and Table S4. Paired diagnostic errors | [paired_errors_per_seed.csv](diagnostic/paired_errors_per_seed.csv) | One M4–M1 pair at one seed within a group and reference class, keyed by `encoder, variant, seed, subgroup, class`. | The four joint counts sum to `nWSI`. For Fig. 4B select `variant=M4-GINE-L0.3`, `subgroup=all` and `class=all` (two encoders, three seeds each). Table S4 also includes the corresponding TransformerConv rows. |
| Table S4. High-risk misses | [high_risk_misses.csv](diagnostic/high_risk_misses.csv) | One miss definition for a run and group, keyed by `run_id, subgroup, definition`. | Table S4 counts a miss when the most probable class is normal/inflammation or low grade, or under a second rule when the summed high-grade and malignant probability is below 0.5. The CSV also counts malignant slides predicted as normal/inflammation. There are 374 high-grade or malignant slides in C18, including 166 malignant slides. A zero denominator leaves the rate blank. |
| Fig. 2B–C and Table S5. Diagnostic controls | [controls_all.csv](diagnostic/controls_all.csv) | One ordered comparison, keyed by `left, right, subgroup`, with paired seed differences and descriptive 95% limits. | On all 798 evaluable slides, Fig. 2B compares M4 with M5 and Fig. 2C compares M4 with M2 at λ = 0.3. Table S5 combines all 64 rows in this file with four M4−M1 contrasts at λ = 1 from [diagnostic_contrasts.csv](diagnostic_contrasts.csv). |

M0 denotes the frozen encoder alone and M1 the diagnosis-only adapter. M2 uses a teacher trained on aggregate nuclear descriptors. M3 aligns projected image and graph features by cosine similarity. M4 matches distances between windows using their own graphs. M5 uses a graph from a different training slide of the same local class. In model names, `TC` stands for TransformerConv, and `L0.3` and `L1.0` specify the adapter loss weight.

## Morphology and retrieval

[Validation checks](validation_checks.csv) report adapter distance errors and class/slide-balanced local macro-F1 on 490,322 VALID windows. [Direct fusion](direct_fusion.csv) gives paired contrasts for own-graph, donor-graph and image-only models in percentage points.

The paired data comprise 1,025,657 training windows from 1,134 slides and 490,322 validation windows from 563 slides. VALID contributed to model selection as well as evaluation. Morphology scores average over five families of nuclear descriptors. The MLP settings were selected on M0 and fixed across representations. Its reported score averages the readouts trained with seeds 2718, 31415 and 161803.

| Paper result | File | One row and its keys | Population and missing values |
|---|---|---|---|
| Table 2 and Table S6. Recovery of 15 window-level descriptors | [n20_summary.csv](diagnostic/n20_summary.csv) | One representation, training-weight scheme and readout, keyed by `id, scheme, probe, evaluation`. Includes target-level scores and units. | All eligible VALID windows. The paper uses `scheme=class_equal, evaluation=class_wsi_equal`. Ridge has a single score and no across-seed SD. |
| Fig. 3B and Tables S7–S8. Paired readout differences | [pair_registry.csv](diagnostic/pair_registry.csv) | One ordered pair for a given readout and weighting, keyed by `lhs, rhs, scheme, probe, evaluation`. | Use `scheme=class_equal` and `evaluation=class_wsi_equal`. For Fig. 3B and Table S8 select M4 at λ = 0.3 as `lhs` and M1 for the same encoder as `rhs`. For Table S7 select M4 at λ = 1 as `lhs` and the comparator named in the table row as `rhs`. Bounds are descriptive paired 95% WSI intervals from 1,000 resamples. Across-seed SD applies to MLP. |
| Table 2 and Table S9. Same-class retrieval distances | [retrieval_summary.csv](retrieval_gallery/retrieval_summary.csv) | One retrieval representation or random baseline and descriptor family, keyed by `representation, family`. `family=all` gives the overall distance. | 11,538 VALID queries from 563 slides against a fixed TRAIN catalog. Smaller values mean closer morphological matches. All 42 intervals are defined. |
| Fig. 3B. Paired change in retrieval distance | [retrieval_contrasts.csv](retrieval_gallery/retrieval_contrasts.csv) | One ordered pair, keyed by `lhs, rhs`. The difference is left minus right in TRAIN-standardized descriptor units. | Same 11,538 queries. All ten descriptive 95% intervals are defined, using 5,000 resamples of VALID slides. |

The public morphology tables retain both loss weights. They omit auxiliary slide-classifier records and internal comparison labels. Select readout contrasts by the two model identifiers, including the loss weight, and use the run table above for whole-slide diagnosis.

## Attention and deletion

| Paper result | File | One row and its keys | Population and missing values |
|---|---|---|---|
| Fig. S1. Change in cross-seed stability of reference-class attention | [attention_stability.csv](attention_stability.csv) | One row per encoder, graph teacher and agreement measure, keyed by `encoder, teacher, metric`. Plot `mean_difference_M4_minus_M1` with its `lower95` and `upper95` bounds. | The eight comparisons cover 798 evaluable TEST slides. The same file gives absolute agreement for M1 and M4 in `m1_mean` and `m4_mean`. |
| Fig. S3B. Eligible slides. Table S11. Control-adjusted probability drop | [deletion_points_summary.csv](deletion/deletion_points_summary.csv) | One encoder–teacher pair at a nominal deletion budget, keyed by `pair, requested_fraction, group`. Multiply `estimate_probability_units`, `lower95` and `upper95` by 100 for the percentage-point estimates and limits shown through 10% in Table S11. | Fig. S3B shows the minimum and maximum `n_wsi` across pairs at each nominal budget (`n_total=798`). At 20%, the interval columns are empty and `interval_reason` is `individual_effects_reported`. |

At nominal 20% removal, [deletion_20pct.csv](deletion/deletion_20pct.csv) contains seven individual contrast–slide effects in percentage points. A and B identify the same two normal/inflammation slides across contrasts. Actual fractions were 12/58 and 5/23. For each contrast, the mean of `individual_effect_pp` equals 100 times `estimate_probability_units` in the point summary.

## Pathologist review

Figure 5 is accompanied by a [24-slide printable atlas](https://github.com/timacoookie/cervical-biopsy-graphs-preprint/releases/download/v9.8.7/atlas_24.pdf) and a [guide to the interactive atlas and four individual tables](pathologist_review/README.md). The [Figure 5B example](https://timacoookie.github.io/cervical-biopsy-graphs-preprint/supplement/pathologist_review/atlas.html#case_020) shows the two fields from the illustrated slide. Each field rating and contour label is keyed by case plus local field or contour number.

### Figure 5A. Paired field ratings

[Counts by field source](pathologist_field_ratings.csv) gives yes, no and insufficient ratings for each of six methods and the random control, each across 24 slides.

One practicing pathologist reviewed 24 test slides. The pathologist knew the reference diagnosis and rated each field before seeing the attention map, with the source of the field concealed. In each X/Y pair, X is the rating for the highest-ranked field from UNI–M4–TransformerConv and Y is the rating for a randomly selected field from the same slide. The response categories were yes, no, and insufficient to judge.

In the CSV, `no` records a negative rating and `insufficient` means the pathologist could not judge the field. The label `all` gives a row or column total. There were 24 pairs, one per slide (`all/all`). The pathologist recognized features of the known diagnosis in 17 of 24 model-selected fields (`yes/all`) and 11 of 24 control fields (`all/yes`). The `distinct_fields` row counts all 77 unique fields rated across the review. [reader_paired_counts.csv](reader/reader_paired_counts.csv)

### Figure 5C–D. Attention and contour overlap

Each row summarizes one model across the same 24 slides, with equal weight per slide. All six models were compared computationally against the same final contours. The pathologist saw one full attention map per slide, from UNI–M4–TransformerConv, after rating the fields.

For the displayed model, 18.49% of the slide’s total attention fell inside the final contours on average (`mean_slide_attention_mass_in_roi_pct`). Windows in the top decile of attention covered an average of 28.78% of the marked area accessible to the model (`mean_slide_covered_roi_area_in_top10_pct`). The contours marked examples of informative tissue. These percentages describe spatial overlap. Lesion-detection sensitivity and pathologist accuracy were outside the scope of this review. [reader_model_summary.csv](reader/reader_model_summary.csv)
