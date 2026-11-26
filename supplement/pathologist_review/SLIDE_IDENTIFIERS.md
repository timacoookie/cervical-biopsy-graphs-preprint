# Slide identifiers

Each `case_id` is the review case used in the atlas. The corresponding `public_slide_id` is the exact filename stem in the iCAIRD dataset index. Retain the full code, including any leading zeros and the suffix. To locate the original scan, append `.isyntax` and search the `slide` column of `cervical/index.csv` in the [iCAIRD dataset](https://doi.org/10.5281/zenodo.10276838). All 24 images belong to the official test split.

The index includes a split for each image and supplies no separate test-set sequence number. The atlas therefore displays the dataset slide ID together with its review case label. Case 02 corresponds to IC-CX-01854-01. Case 20, shown in Figure 5B, corresponds to IC-CX-00965-01. The identifier refers to a digitized slide.

The 24 pairs were checked independently against both the accepted field-rating records and the slide-level attention-map review. Each pair matches exactly one test image in the 2,539-row index, with the same reference class. The index contains 801 test slides. The SHA-256 of the original `cervical/index.csv` is `1c8944ac3ea7c3e42cc77cd81132b5182bdf89298d86429452182cd63b121f89`.
