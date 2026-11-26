# Whole-slide diagnosis

Run the commands from the repository root with `PYTHONPATH=src`. The primary study endpoint is four-class macro-F1 on complete whole slides. The class IDs in order are 0 normal/inflammation, 1 low grade, 2 high grade and 3 malignant.

## CPU example with synthetic windows

Run from the repository root with Python 3.12, NumPy and PyTorch. All inputs are generated in memory.

```bash
PYTHONPATH=src python -m icaird_slide.cpu_example
```

The example supplies two synthetic 1,024-dimensional FP32 window features, their ordered IDs and a fixed demonstration head. A second bag supplies an empty window list and the upstream `NO_TISSUE` status. The example starts after QC and encoding. It calls the same per-slide predictor as `predict` and reads back its forecast records. It uses the M0 path without an adapter and processes one window per block.

The first two feature coordinates are `(0, 0)` and `(4, ln(3))`. All other coordinates are zero. For class 2, the second coordinate gives attention weights in a 1 to 3 ratio, so the pooled first coordinate is 3. The classifier multiplies it by ln(2). The other three logits are zero, giving probabilities `[1, 1, 8, 1] / 11`. The example checks these values to an absolute tolerance of 0.000001 and verifies that the empty bag has no class or probabilities. Expected output rounded to six decimal places follows.

```text
two-windows COMPLETE windows=2 class=2 probabilities=[0.090909, 0.090909, 0.727273, 0.090909]
empty NO_TISSUE windows=0 class=null probabilities=null
```

## Dependencies and inputs

The classifier uses the native CLAM-MB architecture at commit `53e2409d4a8189c682c173382964a85f114f923c`. Place that checkout under `external/CLAM` or pass its directory with `--clam`. The loader checks `models/model_clam.py` against the SHA-256 in `configs/slide_method.json`. CLAM is an external GPLv3 dependency. [CLAM study revision](https://github.com/mahmoodlab/CLAM/tree/53e2409d4a8189c682c173382964a85f114f923c)

The slide commands use Python 3.12. The saved model environment used PyTorch 2.10.0+cu128 and torchvision 0.25.0+cu128. The encoder stage uses transformers 4.57.1 for Phikon-v2 and timm 1.0.19 for original UNI. The GrandQC window model uses a separate environment with segmentation-models-pytorch 0.3.1, timm 0.4.12 and NumPy 1.26.4. The grid requires Shapely 2.1 with GEOS linework repair. The predictor reads iSyntax via pyisyntax 0.1.7. The post-seal analysis used NumPy 2.5.3. Run each command with the Python environment for its stage. The [TEST release](test-release-assets.md) provides the tissue masks and accepted window coordinates for all 801 study slides. The original slide images, upstream model weights and selected study checkpoints are separate inputs. [Data and weight access](access.md)

## Train and select CLAM

`runs/bags/bags.csv` is the full-S export from adapter training. Its columns include `wsi,split,encoder,variant,features,label`. Each `features` path is relative to the manifest and points to a finite float32 NumPy array of shape `[N,1024]` with one row per accepted image window in candidate order. Keep the adjacent `bags.ready.json` from the same export. For each bag the manifest records the window count, ordered S keys (patch ID and candidate ordinal), array SHA-256 and, for a learned representation, the source adapter BEST SHA-256. The training command admits the original nonempty rosters of 1,162 TRAIN and 573 VALID slides, their labels and ordered windows against `configs/slide_training_cohort_v6.json`. For an independent cohort, append `--cohort local`; this retains the per-bag checks and requires the same splits, labels and ordered window keys across representations. The slide label is an integer from 0 to 3. The image representation comes from the original encoder for M0 and from the frozen adapter for M1–M5.

```bash
PYTHONPATH=src python -m icaird_slide train \
  --bags runs/bags/bags.csv --clam external/CLAM --output runs/clam
```

The 96 entries in `configs/slide_runs.json` combine 16 representations per encoder with CLAM seeds 20260426, 20260427 and 20260428. A seed changes the CLAM initialization and TRAIN bag permutation. Each step takes one complete bag. The basic loss is 0.7 slide cross entropy plus 0.3 instance loss. Bags with 1–15 windows use the full slide loss. Adam uses learning rate 0.0002 and weight decay 0.00001. Validation runs after each epoch. The selection rule maximizes unrounded macro-F1, then minimizes mean slide cross entropy, then selects the earliest epoch. The limit is 50 epochs with patience 10. Each `runs/clam/<run_id>/` receives `best.pt`, `best_valid.json` and `valid_history.json`. The selected checkpoint and its record identify the two populations, the bag array content and the source adapter. Prediction checks this parent against the adapter loaded for that representation. Local heads made with an earlier unbound export require re-export and training to establish this lineage. To train one head, append `--run-id phikon/M4-GINE-L0.3/seed-20260426`.

## Select windows on H&E

Prepare a neutral CSV with columns `wsi,image,mask,mask_sha256`. Use a unique WSI identifier, the iSyntax image path and the path and SHA-256 of its tissue-only GeoJSON in level-0 pixel coordinates. Paths are relative to the manifest. The reported TEST used saved tissue masks for 798 slides and recorded empty masks for three slides. Exact replay requires those contours. No local diagnosis, ROI annotation, HALO table or site metadata enters this command.

On a new H&E image, the following optional step generates the coarse tissue mask at 8 µm/pixel using LazySlide, WSIData with the iSyntax reader and the local LazySlide GrandQC tissue model. The input CSV has the same columns with empty `mask` and `mask_sha256` fields. For a new slide, pass the resulting `runs/new_masks/slides.csv` to `windows` and omit `--historical-mask-registry`.

```bash
PYTHONPATH=src python -m icaird_slide masks \
  --slides inputs/new_images.csv --weights weights/grandqc_tissue.pt --output runs/new_masks
```

The TEST grid starts at the level-0 origin. Each candidate spans 112 µm and has positive-area overlap with the tissue mask. A GrandQC 1 µm/pixel context supplies the QC map. A window passes when tissue covers at least 25% of the 224 × 224 target, tissue plus artifacts is positive and artifacts make up at most 10% of tissue plus artifacts. Padding contributes to the target denominator. Empty masks retain their WSI identifier and `NO_TISSUE` status.

```bash
PYTHONPATH=src python -m icaird_slide windows \
  --slides inputs/test_slides.csv --weights weights/GrandQC_MPP1.pth \
  --historical-mask-registry inputs/v6_masks/COMBINED_TISSUE_MASK_REGISTRY.json --output runs/test_windows

PYTHONPATH=src python -m icaird_slide encode \
  --windows runs/test_windows/windows.csv \
  --phikon weights/phikon-v2/2ae989a9c40cffaa27f0a6cb29cc94d1d6f9a5fd \
  --uni weights/UNI/b55a5ec6cade1a39edfe6534189a9b8ca7a022f0 \
  --output runs/test_bags
```

`windows` writes the accepted level-0 rectangles in grid row/column order to `<wsi>/windows.json`. The matching `qc.json` entries give tissue pixels T, artifact pixels A, denominator N and T/N. `encode` reads each accepted RGB target once and applies each encoder's own preprocessing. Phikon-v2 uses FP16 autocast, original UNI uses FP32 and both use SDPA with TF32 disabled. The output includes both ordered window files, `<wsi>/phikon.npy`, `<wsi>/uni.npy` for nonempty bags and the neutral `bags.csv` containing `wsi,encoder,features,status,S_sha256,n_windows,binding_sha256`.

The archived study replay uses the original internal mask registry. The public TEST masks can also be used with the four-column slide manifest from the release. [Use the released masks](test-release-assets.md) · [Historical inputs and resuming a run](test-inputs.md)

## Predict and seal

```bash
PYTHONPATH=src python -m icaird_slide predict \
  --bags runs/test_bags/bags.csv --clam external/CLAM --models inputs/inference_assets \
  --adapters inputs/inference_assets --output runs/test_predictions
sha256sum runs/test_predictions/seal.json > runs/test_predictions.sha256
```

The 30 learned representations use the same encoder-specific adapter weights across the three CLAM seeds. At inference each adapter reads only frozen image features. CLAM pools the complete bag with FP32 class-specific softmax attention in blocks of 8,192 windows. The four probabilities are stored separately for each seed. Equal probabilities use the first maximum in class order. The command writes one record per WSI and run in `predictions.jsonl` and prints the SHA-256 of `seal.json`. Save that digest before adding truth. The command accepts an existing bag export with the documented schema.

Prediction also accepts one WSI or a subset of slides. The seal records both the bytes of the loaded model file and the identity of its VALID-selected BEST. For the archived study predictions, supply the original inference weight directory for both model roots. For newly trained models, use `--models runs/clam --adapters runs/adapters`. A run-specific `best.pt` pathname identifies the local slot. The content digest and model binding identify the model, seed and source checkpoint. The historical identifiers appear in `configs/slide_checkpoints_v6.json`.

## Score the study TEST roster

Supply `test_truth.csv` with a unique `wsi,label` row for each study WSI and `test_sites.csv` with `wsi,StainingSiteID,StainingProtocol`. Preserve available overlap and verified patient metadata from the study roster. Both rosters must match the sealed forecasts. The scorer retains label values and requires known sites to agree across inputs.

```bash
read -r SEAL_SHA256 _ < runs/test_predictions.sha256
PYTHONPATH=src python -m icaird_slide score --mode v6 \
  --seal runs/test_predictions/seal.json --seal-sha256 "$SEAL_SHA256" \
  --truth inputs/test_truth.csv --sites inputs/test_sites.csv --output runs/test_scores
```

`SEAL_SHA256` is the digest recorded at prediction. The scorer verifies the seal, 96 run identities and complete prediction matrix before it opens truth. The study produced 76,896 status rows for 801 WSI. The common primary cohort (C18) contained 798 WSI with known truth and successful predictions for all 18 primary-cohort heads. All 96 heads produced predictions on the same 798 slides. Coverage and refusal-as-false-negative metrics use the full roster where indicated.

The `--mode v6` option reproduces the historical scoring protocol used for the results in this preprint. It requires the original 801 WSI identifiers, the common 798 successful slides for all 96 heads, the three original NO_TISSUE slides, the ordered window counts and digests, the historical masks and checkpoints, and the complete diagnosis, site and protocol assignments. `configs/slide_cohort_v6.json` records the population hashes. A confirmed repeated patient requires a revised resampling specification before historical replay. The eight diagnostic CSV exports follow the published columns, including expanded binary-high-risk metrics, empty interval cells and source-BEST digests.

For each of two encoders and two graph teachers, the primary comparison subtracts M1 macro-F1 from M4 macro-F1 at λ = 0.3 within each seed and averages the three differences. The four comparisons share 20,000 paired draws of whole slides within true class and iCAIRD preparation group (`StainingSiteID`), using PCG64 seed 20261109. Each primary interval uses the 0.00625 and 0.99375 quantiles. The adjusted interval covers 98.75% per comparison. The remaining contrasts use descriptive 95% intervals. A missing true class yields an undefined four-class score. The analysis preserves counts of defined draws. Groups 6 and 8 were absent from development. Each shares its staining protocol with a development group (5 and 7, respectively). The dataset records both section thicknesses within each of the eight groups. Group comparisons are descriptive. The validation-based choice of representations and hint strength limits interpretation, and an interval crossing zero does not establish equivalence.

| Output in `runs/test_scores/` | Measurement |
|---|---|
| `ANALYTIC_COHORTS.json`, `COVERAGE.csv` | Paired rosters, observed truth and per-slide status |
| `PER_SEED.csv`, `BOOTSTRAP_PROVENANCE.json`, `diagnostic_contrasts.csv` | Per-seed components, shared draws, signed effects and interval bounds |
| `diagnostic_all_runs.csv`, `diagnostic_scores.csv` | C18 scores for 96 heads, and mean/min/max across matched seeds per representation and site subgroup |
| `official_test_metrics.csv`, `protocol_descriptive.json` | Available-known-truth metrics, coverage and separate descriptive protocol summaries |
| `controls_all.csv`, `class_sensitivity.csv`, `high_risk_misses.csv`, `paired_errors_per_seed.csv` | Oriented controls, true-class denominators, high-risk errors and matched M4/M1 error counts |

Argmax high-risk misses and the thresholded endpoint p(high grade) + p(malignant) ≥ 0.5 have separate rows. The four primary rows of [diagnostic_contrasts.csv](../supplement/diagnostic_contrasts.csv) supply the estimates and interval bounds for the [SVG plot](../figures/primary_diagnostic.svg). The command below regenerates it using Matplotlib 3.10.8 and Latin Modern Roman. See the [plotting instructions](../README.md#2-plot-the-four-figure-2a-contrasts-from-the-saved-table).

```bash
python scripts/plot_primary.py
```


### Score other sealed cases

Use `--mode general` for other slide populations and locally trained weights. Supply the known reference diagnoses. Slides with missing diagnoses still contribute to coverage. Confirmed repeated patients share a resampling cluster.

Supply `StainingSiteID` in the truth CSV or in a separate CSV passed with `--sites`. A local identifier such as `9` or `Hospital_A` contributes to the overall results and its own site subgroup (`site_9` or `site_Hospital_A`). Slides with a missing site contribute to the overall and `unknown_site` groups. Codes `1` through `8` retain their iCAIRD preparation-group assignments. If a local centre uses one of those numbers for a different site, give it a distinct identifier such as `Hospital_1`.

```bash
PYTHONPATH=src python -m icaird_slide score --mode general \
  --seal runs/new_predictions/seal.json \
  --seal-sha256 "$(sha256sum runs/new_predictions/seal.json | cut -d' ' -f1)" \
  --truth inputs/new_truth.csv --output runs/new_scores
```

### Manual diagnostic contract checks

From the repository root in the analysis environment, run the following command. It checks a changed refusal roster, exchanged head identities, local and missing staining sites, and a confirmed repeated patient. It also projects three aggregate saved records to the corresponding published column, key, value and empty-cell conventions.

```bash
PYTHONPATH=src python checks/check_diagnostics.py -v
```

To compare a full V6 scoring output with the eight published diagnostic tables, run the following command. It checks column order, unique scientific row keys, all values and empty cells. Numeric and nested JSON values are compared after parsing.

```bash
PYTHONPATH=src python checks/check_diagnostics.py --scores runs/test_scores
```

## Compare predictions with the archived N19 CSV

Place the original `data/PREDICTIONS.csv` from the study's N19 package under `inputs/n19/data/`. For a historical subset, use a seal covering all 96 heads on the selected slides. For the complete TEST, use the seal for all 801 slides.

```bash
PYTHONPATH=src python checks/test_slide_bindings.py --compare-n19 inputs/n19/data/PREDICTIONS.csv runs/test_predictions/seal.json
```

For a subset, add `--subset` and use the subset prediction directory. The command authenticates the original CSV, matches every selected WSI/run and checks status, window count, ordered S digest, argmax and the four probabilities (absolute tolerance 1e−5, relative tolerance 1e−4). All four probability cells and the class decision must be empty for a refused slide. The N19 CSV contains probabilities. Native VALID comparisons use a separate source for logits.

Truth or site metadata can supply `verified_patient_id`, or `patient_id` with `patient_id_verified=true`. Confirmed identifiers must agree across the two inputs. In general scoring, a repeated confirmed patient forms a cluster. The historical V6 replay stops on a confirmed repeat so the study's WSI resampling unit can be reviewed. An unverified identifier has no effect on resampling.
