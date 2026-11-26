# Companion data by manuscript table

The numbered CSVs follow the final audited preprint. They use the same row order, signs, units and decimal precision as the printed tables. The analysis files contain results at the precision stored by the pipeline. The full descriptions of their columns and cohorts are in [Result tables](TABLES.md).

| Manuscript table | Result | Analysis files |
|---|---|---|
| [Table 1](numbered/Table_1.csv) | Whole-slide macro-F1 and four primary M4−M1 contrasts | [diagnostic_scores.csv](diagnostic_scores.csv), [diagnostic_contrasts.csv](diagnostic_contrasts.csv), [reproduce Table 1](primary/reproduce_table1.py) |
| [Table 2](numbered/Table_2.csv) | Descriptor readouts and same-class retrieval | [n20_summary.csv](diagnostic/n20_summary.csv), [retrieval_summary.csv](retrieval_gallery/retrieval_summary.csv) |
| [Table S1](numbered/Table_S1.csv) | Evaluable and official slide counts by preparation group and reference class | [official_test_metrics.csv](diagnostic/official_test_metrics.csv) |
| [Table S2](numbered/Table_S2.csv) | Per-seed macro-F1 on all evaluable slides and three-seed means for all, development and held-out preparation groups | [diagnostic_all_runs.csv](diagnostic/diagnostic_all_runs.csv), [diagnostic_scores.csv](diagnostic_scores.csv) |
| [Table S3](numbered/Table_S3.csv) | Class-specific recall and F1 in 18 primary slide-classifier fits | [class_sensitivity.csv](diagnostic/class_sensitivity.csv) |
| [Table S4](numbered/Table_S4.csv) | Paired slide outcomes and misses under two high-risk rules | [paired_errors_per_seed.csv](diagnostic/paired_errors_per_seed.csv), [high_risk_misses.csv](diagnostic/high_risk_misses.csv) |
| [Table S5](numbered/Table_S5.csv) | Diagnostic controls and sensitivity of macro-F1 to the distillation weight | [diagnostic_contrasts.csv](diagnostic_contrasts.csv), [controls_all.csv](diagnostic/controls_all.csv) |
| [Table S6](numbered/Table_S6.csv) | Descriptor readout scores for 32 representations | [n20_summary.csv](diagnostic/n20_summary.csv) |
| [Table S7](numbered/Table_S7.csv) | Differences in validation readout R-squared at lambda=1 | [pair_registry.csv](diagnostic/pair_registry.csv) |
| [Table S8](numbered/Table_S8.csv) | Primary differences in validation readout R-squared | [pair_registry.csv](diagnostic/pair_registry.csv) |
| [Table S9](numbered/Table_S9.csv) | Retrieval distances for five descriptor families and the overall mean | [retrieval_summary.csv](retrieval_gallery/retrieval_summary.csv) |
| [Table S10](numbered/Table_S10.csv) | Predicted diagnoses and reference-class probabilities of three illustrated test cases | Three cases shown in Figure S2. The case table reports the displayed diagnoses and reference-class probabilities. |
| [Table S11](numbered/Table_S11.csv) | Eligibility and control-adjusted reference probability drop by deletion fraction | [deletion_points_summary.csv](deletion/deletion_points_summary.csv), [deletion_20pct.csv](deletion/deletion_20pct.csv) |

Table 1 reports multiplicity-adjusted 98.75% intervals. Table S5 reports descriptive 95% intervals. For Table S11 at 20% deletion, [individual effects](deletion/deletion_20pct.csv) are reported for the few eligible slides. The numbered S11 file displays these results in percentage points.

[Primary slide predictions](primary/primary_predictions.csv) and the [NumPy script](primary/reproduce_table1.py) reproduce the four Table 1 comparisons. From the repository root run `python supplement/primary/reproduce_table1.py`.

Additional reported results include [validation checks](validation_checks.csv), [direct fusion](direct_fusion.csv), [attention stability](attention_stability.csv) and [aggregate pathologist ratings](pathologist_field_ratings.csv). For individual Figure 5 fields, outlines and translated comments, see the [pathologist review atlas](pathologist_review/README.md).
