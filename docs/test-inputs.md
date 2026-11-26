# TEST slide identity and manual checks

The H&E path uses one identifier for each physical slide. The window record includes the image SHA-256 and byte size, tissue mask SHA-256, level-zero dimensions, pyramid dimensions, MPP along both axes, accepted coordinates in row order and QC counts. Each encoder record links its name, checkpoint revision and SHA-256, preprocessing configuration, numerical profile and FP32 array bytes to that ordered window record.

## Use the recorded study masks

The masks and accepted-window coordinates for all 801 official TEST slides are packaged with a portable four-column slide manifest. The release guide gives the extraction layout and the command for this manifest. The historical registry procedure below applies to the original internal study receipts. [Use the TEST release asset](test-release-assets.md)

Place the original `COMBINED_TISSUE_MASK_REGISTRY.json`, `HISTORICAL_TEST_MASK_EVIDENCE.json` and `DERIVED_EMPTY_MASKS.json` together under `inputs/v6_masks/`. Supply the images and masks listed in a private `inputs/test_slides.csv` with `wsi,image,mask,mask_sha256`. Use the original iSyntax filenames. The mask registry pins the individual contour files. The adjacent evidence provides the original detector status, source identity, reported dimensions and report checksum. The three empty contours also require the recorded derivation from the detector’s empty result. The historical mask production records contain file names and sizes for the source images. Full-image SHA-256 is established during the window stage.

```bash
PYTHONPATH=src python -m icaird_slide windows \
  --slides inputs/test_slides.csv --weights weights/GrandQC_MPP1.pth \
  --historical-mask-registry inputs/v6_masks/COMBINED_TISSUE_MASK_REGISTRY.json \
  --output runs/test_windows
```

For new images, pass the `slides.csv` written by `masks` in its original output directory. Keep the adjacent `job.json` and the `unit.json`, `mask.json` and `tissue.geojson` under each WSI. Before QC, `windows` checks the WSI, source image bytes and contour against the mask producer's receipts. The mask job records the device and installed detector and reader versions. Previously generated five-column manifests can be used with their original receipts.

For an independently supplied contour, prepare a four-column CSV with `wsi,image,mask,mask_sha256` in a separate input directory. The supplied contour must be tissue-only GeoJSON in level-zero pixel coordinates. The corresponding image and mask are bound together during window preparation. Omit `--historical-mask-registry` for new slides.

```bash
PYTHONPATH=src python -m icaird_slide encode \
  --windows runs/test_windows/windows.csv \
  --phikon weights/phikon-v2/2ae989a9c40cffaa27f0a6cb29cc94d1d6f9a5fd \
  --uni weights/UNI/b55a5ec6cade1a39edfe6534189a9b8ca7a022f0 \
  --output runs/test_bags
```

Encoding verifies the source image bytes, opened geometry, window record and ordered QC values. It reads each 224-pixel RGB field once and feeds it to each encoder in that encoder’s configured batch size. `bags.csv` includes `binding_sha256`, the digest of `<wsi>/bag.json`. The record identifies the corresponding Phikon-v2 and original UNI files. Prediction and attention verify the files against this record. Older bag directories without these source and payload bindings require window preparation and encoding from the original inputs.

## Load selected weights

The study’s inference-only weight directory contains `clam-<source_best_sha256>.pt` and `adapter-<source_best_sha256>.pt`. The registry in `configs/slide_checkpoints_v6.json` identifies the historical run, seed, representation, binding, original BEST checksum and extracted tensor-file checksum. With that directory under `inputs/inference_assets/`, one command uses both sets of weights.

```bash
PYTHONPATH=src python -m icaird_slide predict \
  --bags runs/test_bags/bags.csv --clam external/CLAM \
  --models inputs/inference_assets --adapters inputs/inference_assets \
  --output runs/test_predictions
sha256sum runs/test_predictions/seal.json > runs/test_predictions.sha256
```

Freshly trained models use the directories in the whole-slide guide. A local CLAM needs the selected epoch, run and file checksum in `best_valid.json`. A local adapter needs its source file checksum, selection step and scientific binding in `selected.json`. If an older local output lacks this evidence, use the corresponding bound study export or regenerate the local BEST with the training command. The prediction seal records both the original BEST digest and the digest of the actual file loaded.

Window preparation, encoding and prediction commit each completed slide individually. Repeat an interrupted command with the same inputs and output directory. It verifies the completed slides, resumes the missing slides, and publishes `windows.csv`, `bags.csv` or `seal.json` once the complete roster is ready. An incompatible job requires a new output directory.

## Manual checks

From the repository root, run the small fixtures with Python, NumPy, Pillow and PyTorch installed. They exercise same-size image replacement, exchanged mask–checksum pairs, encoder paths and array order, changed QC counts, invalid QC and adapter batch sizes, independent encoder batching and interrupted runs with changed dependencies. Fixtures use temporary files.

```bash
PYTHONPATH=src python checks/test_slide_bindings.py
```

For the two actual Phikon/M1 extracted heads at seeds 20260426 and 20260427, use the private study weight directory. The check exposes each file under the other run’s name in a temporary directory. Both loads must reject the mismatch.

```bash
PYTHONPATH=src python checks/test_slide_bindings.py --historical-assets inputs/inference_assets
```

To compare numerical output, supply two prediction directories from the same slides, heads, adapters and protocol. Use the seal from the reference run and its accompanying forecast file. The check matches each WSI and run, verifies status, ordered S, window count and predicted class, and compares the four probabilities with absolute tolerance 0.00001 and relative tolerance 0.0001. It prints the largest absolute difference. Place the reference seal and its adjacent `predictions.jsonl` under `inputs/reference_predictions/`.

```bash
PYTHONPATH=src python checks/test_slide_bindings.py --compare-predictions \
  inputs/reference_predictions/seal.json runs/test_predictions/seal.json
```

### Compare encoder batches on one or two study slides

Start with a completed window manifest. The command below creates a new directory, selects up to two of the smallest COMPLETE slides with more than 64 windows and prints their WSI identifiers. The example stops if the selection is empty. It copies each selected window record and its QC and binding JSON, uses the existing H&E image, and writes a second configuration with UNI batch size 64.

```bash
PYTHONPATH=src python checks/test_slide_bindings.py --prepare-batch-example \
  runs/test_windows/windows.csv runs/batch_check
```

Both runs below read the same selected roster. The reference uses the study UNI batch size of 128. Each encoding and prediction has its own output directory.

```bash
(
  export PYTHONPATH=src
  small=runs/batch_check
  for profile in baseline uni64; do
    cfg=configs/slide_method.json
    if [ "$profile" = uni64 ]; then cfg="$small/uni64.json"; fi
    python -m icaird_slide --config "$cfg" encode \
      --windows "$small/windows/windows.csv" \
      --phikon weights/phikon-v2/2ae989a9c40cffaa27f0a6cb29cc94d1d6f9a5fd \
      --uni weights/UNI/b55a5ec6cade1a39edfe6534189a9b8ca7a022f0 \
      --output "$small/$profile/bags" || exit $?
    python -m icaird_slide predict --bags "$small/$profile/bags/bags.csv" \
      --clam external/CLAM --models inputs/inference_assets --adapters inputs/inference_assets \
      --output "$small/$profile/predictions" || exit $?
  done
  python checks/test_slide_bindings.py --compare-predictions \
    "$small/baseline/predictions/seal.json" "$small/uni64/predictions/seal.json"
)
```

The independent VALID check compares the numerical forward paths under the exposure and deletion settings used in the study. See the analysis guide for its inputs and tolerances. [Whole-slide diagnosis](slides.md) · [Analyses](analysis.md)
