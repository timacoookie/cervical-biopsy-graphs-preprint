# Tables in the preprint

The 13 CSV files reproduce Tables 1–2 and S1–S11 of the November 2026 preprint. The 223 data rows follow the order in the paper. To find a table by number, use the [index of tables and analysis files](../PAPER_TABLES.md).

The values use the precision printed in the manuscript. Use the analysis data files for calculations at full precision. The order of the rows, signs of differences, interval bounds, and paired quantities within cells follow the published tables. Each CSV gives the full column names, including units where relevant. The encoder is repeated on continuation rows in `Table_S11.csv` to allow filtering. TC denotes TransformerConv. An en dash in the adapter loss weight column indicates an inapplicable weight. One percentage point (pp) corresponds to 0.01 on the macro-F1 or probability scale.

Table S4 reports two counts of missed high-risk slides for each model, in the order given by the four-class argmax and the summed-probability rule. In Table S10 arrows run from M1 to M4-GINE for both the diagnosis and the probability of the reference class. At the 20% removal target in Table S11 the parenthesized values are individual effects in percentage points; A and B identify the same slides across comparisons. At smaller removal targets the table reports a mean and its pointwise 95% interval.
