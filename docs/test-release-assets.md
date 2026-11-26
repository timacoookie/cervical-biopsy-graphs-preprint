# Official TEST tissue masks and accepted windows

The tissue masks and window coordinates used in the study are in `release_assets/` at the repository root. The archive contains one manifest row per official TEST slide, 798 original nonempty tissue-mask files, three recorded empty geometries and the 1,216,552 windows that passed QC. If you only need the recorded boxes, read `accepted_windows.csv` from the attachment. Each row gives the public iCAIRD slide identifier, patch identifier, zero-based order within that slide and the four level-zero coordinates. The CSV preserves the N19 acceptance order. [ICAIRD_TEST_tissue_masks_and_accepted_windows.zip](../release_assets/ICAIRD_TEST_tissue_masks_and_accepted_windows.zip)

Run the following commands from the repository root.

```bash
mkdir -p inputs/test_release
unzip -q release_assets/ICAIRD_TEST_tissue_masks_and_accepted_windows.zip -d inputs/test_release
(cd inputs/test_release && sha256sum -c SHA256SUMS)
head -2 inputs/test_release/slides.csv
```

The original iSyntax files are available in the iCAIRD deposit. Place the corresponding files under `inputs/test_release/images/` with their published filenames, or link this directory to the downloaded dataset's `cervical/slides/`. The manifest uses only relative paths. For example, the row for `IC-CX-00008-01` joins `images/IC-CX-00008-01.isyntax` to `masks/IC-CX-00008-01.geojson` and its recorded file SHA-256. [Dataset and terms](access.md)

The `windows` command accepts the four-column `wsi,image,mask,mask_sha256` manifest. To run window QC again with the supplied contours and separately obtained artifact weights:

```bash
PYTHONPATH=src python -m icaird_slide windows \
  --slides inputs/test_release/slides.csv \
  --weights weights/GrandQC_MPP1.pth \
  --output runs/test_windows
```

All mask geometry and window coordinates use level-zero pixels. Pixel coordinates increase rightward and downward from the top left. Window intervals include x0 and y0 and exclude x1 and y1. A nominal 112 µm field can extend past the physical edge and retain its padding. The four-column `slides.csv` supplies the inputs to the command above. The separate `manifest.csv` records both axis resolutions in µm per pixel, raw image dimensions and the window counts before and after QC. The coarse tissue contours were generated at 8 µm/pixel. Three archived empty FeatureCollections represent the original detector's no-tissue outcomes.

The four-column mode verifies each mask digest and records the identity of the local image during window preparation. The historical mode additionally requires the three original internal JSON files and checks their original digests. Its invocation and the later encoding and prediction steps are documented separately. [Historical mode and slide inputs](test-inputs.md)
