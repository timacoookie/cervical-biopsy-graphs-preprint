# Development slides, image bags and nuclear graphs

The development pipeline takes iCAIRD H&E slides, the official split index, tissue contours and diagnostic ROI annotations. It produces a bag of frozen image embeddings (S) for each included slide. HALO measurements supply the nuclear subset (P), the 15 descriptors per window and the graphs used to train the nuclear teachers. A new slide needs only H&E for prediction.

## Inputs and environments

Keep the original `index.csv` beside `slides/` and `annotations/`. Its columns are `slide,annotation,category,subcategory,split`. The index assigns 1,164 slides to TRAIN, 574 to VALID and 801 to TEST. Supply the original iSyntax files and their annotation files from the iCAIRD deposit. HALO input files are the original, unedited UTF-8 object CSVs named `<slide>.isyntax_object_Data.csv`. HALO bbox midpoints use the study's identity transform into reader level-zero coordinates. This transform was not independently verified on every slide. [iCAIRD](https://doi.org/10.5281/zenodo.10276838) · [HALO object exports](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD1168)

Set the input and output paths in [configs/data_paths.json](../configs/data_paths.json). Relative paths resolve against the configuration file. If you edit a copy, pass its path with `--paths` in the commands below. Use separate output directories for the two tissue manifests. For existing coarse contours, supply the split-specific `grandqc_tissue_only_manifest.csv`, its `tissue_geojson/` directory and its `per_slide_reports/` directory. The reader checks the slide identity, split, dimensions, contour area and native coordinate frame. The original contours and per-slide data are external study inputs.

Use Linux, Python 3.12 and CUDA for the recorded model profiles. Install the dependencies in the appropriate environment. The table gives the versions recorded for the main computational paths.

| Environment | Dependencies |
| --- | --- |
| Geometry, pairs and graphs | NumPy 2.5.3, SciPy 1.17.1, Shapely 2.1.2, Polars 1.32.3, Pillow 12.3.0, pyisyntax 0.1.7 |
| Frozen encoders in the geometry environment | PyTorch 2.10.0 with CUDA 12.8, torchvision 0.25.0, Transformers 4.57.1, safetensors 0.6.2, timm 1.0.19 |
| Window QC, separate interpreter | PyTorch 2.10.0, torchvision 0.25.0, segmentation-models-pytorch 0.3.1, timm 0.4.12, NumPy 1.26.4, Pillow 12.3.0 |
| Optional coarse-contour regeneration | LazySlide 0.10.1, WSIData 0.9.0 with its iSyntax reader, PyTorch 2.10.0, Shapely and huggingface_hub |

For window QC, use the published `GrandQC_MPP1.pth` artifact checkpoint. For Phikon-v2, keep `model.safetensors`, `config.json` and `preprocessor_config.json` in a directory named `2ae989a9c40cffaa27f0a6cb29cc94d1d6f9a5fd`. For the original UNI use `pytorch_model.bin` in `b55a5ec6cade1a39edfe6534189a9b8ca7a022f0`. Obtain the models under the conditions of their respective releases. The loaders verify their SHA-256 values. [GrandQC](https://zenodo.org/records/14041538) · [Phikon-v2](https://huggingface.co/owkin/phikon-v2/tree/2ae989a9c40cffaa27f0a6cb29cc94d1d6f9a5fd) · [UNI](https://huggingface.co/MahmoodLab/UNI/tree/b55a5ec6cade1a39edfe6534189a9b8ca7a022f0)

## Manual stages

Run the commands from the repository root with the geometry and encoder environment active. Set `QC_PYTHON` to the Python executable in the window QC environment. If you regenerate coarse tissue contours, also set `COARSE_PYTHON` to the Python executable in the LazySlide environment. The runtime uses one QC worker for the whole invocation. `--split train` and `--split valid` restrict processing. `--slide-id` addresses one included development slide.

```sh
export PYTHONPATH="$PWD/src"
python -m icaird_data.development index --paths configs/data_paths.json
```

1. **Fixed index.** The input is the byte-identical official index. The command writes `slides.csv` in source order. The image cohort excludes two TRAIN slides. Public configuration identifies these by one-based data-row numbers, counting from the first row after the header. A separate list records the subsequent P exclusions. TEST rows are recorded in the index and skipped by the development stages.
2. **Coarse contours.** For the reported selections, use the saved split-specific tissue exports. To generate new contours from the original H&E files, run the commands below in the LazySlide environment after the index stage. Supply its official GrandQC tissue checkpoint `GrandQC/GrandQC_tissue_seg_jit.pt` in the Hugging Face cache. The command verifies the cached bytes and writes each contour, its report and the split manifest under the configured tissue-manifest directory. Use fresh directories for regeneration. The published experiment consumed the saved exports. A regenerated mask near an ROI or tissue boundary can affect window selection. [LazySlide models](https://huggingface.co/RendeiroLab/LazySlide-models/tree/main/GrandQC)

```sh
"$COARSE_PYTHON" -m icaird_data.coarse --paths configs/data_paths.json --split train
"$COARSE_PYTHON" -m icaird_data.coarse --paths configs/data_paths.json --split valid
```

3. **Window selection and GrandQC.** The input is the WSI, official ROI and coarse contour. The coarse stage uses 8 µm/px. The selection grid uses 112 × 112 µm windows and a 112 µm stride. For pathological slides it includes every distinct positive-area ROI window and up to 500 additional tissue windows. Normal/inflammation slides contribute up to 4,000 tissue windows. Additional windows come from a component-first spatial sample with a 16-window stratum side and seed 42. Positions keep their original order through QC. Rejected windows are not replaced.

```sh
python -m icaird_data.development windows --paths configs/data_paths.json --qc-python "$QC_PYTHON"
```

   GrandQC reads centred 512 × 512 RGB pixels at 1 µm/px. The predicted classes are mapped to the 224 × 224 target by nearest centre. A window passes when T/N ≥ 0.25 and A/(T+A) ≤ 0.10 with T+A > 0. T counts usable tissue, A counts artifact and N is 224², including padded pixels. Use the optional positive `--batch-size` to match available GPU memory. Each slide yields `s.parquet`, `qc_map.u8` and `roi.json`. The byte file stores one 224 × 224 uint8 map per S row in row-major order. The real-image support follows the target pixel centres and the recorded level-zero slide dimensions.

4. **Frozen embeddings.** Inputs are S and the H&E slide. Both encoders consume the same ordered RGB fields and produce one array per encoder. Phikon-v2 uses the native slow BitImageProcessor, FP16 weights and autocast, and the CLS token. Original UNI uses the timm ViT-L/16 with bilinear antialiased resize, ImageNet normalization and FP32. Both use SDPA with TF32 disabled.

```sh
python -m icaird_data.development embeddings --paths configs/data_paths.json --batch-size 128
```

   `phikon.npy` and `uni.npy` are FP32 arrays with shape `(len(S), 1024)`. Row `s_index` corresponds to the same row of `s.parquet`. The separate `ordinal` is the original candidate position before QC and can have gaps. Coordinates `x0_l0,y0_l0,x1_l0,y1_l0` are half-open level-zero bounds. The stored split, slide category, local label, QC counts and native axis-specific MPP accompany every retained row. The reported bags contain 1,489,089 TRAIN and 732,843 VALID windows. One VALID slide has an empty bag.

5. **Nuclear pairs.** The inputs are S, the saved class maps and ROI, the exact HALO region-name mapping and a full object CSV per WSI. The parser preserves one-based logical CSV record numbers. The kernel resolves duplicates and class conflicts before assigning objects to windows. Local eligibility requires an unambiguous label. Pathological windows require at least 90% coverage of usable tissue by the local class ROI. Mixed windows remain in S. A named HALO source with at least ten eligible nuclei takes priority over Tiles. Named sources are ranked by decreasing cleaned count and stable name ID.

```sh
python -m icaird_data.development pairs --paths configs/data_paths.json
```

   `p.parquet` retains original S keys and positions, the local label, `N_pair`, `N_density` and the 15 window descriptors. These are four summaries (median, IQR, mean and population SD) of each of nucleus area, perimeter and exported roundness, plus density per mm² and median/IQR nearest-neighbour distance in µm. The normal density domain is usable tissue. The pathological density domain is the intersection of usable tissue and local-class ROI. `nodes.parquet` stores records in numeric HALO record order within each window, with their bounding-box midpoint coordinates in µm, UID and three HALO measurements. `pair_counts.json` records the population status. Four development slides have empty HALO sources. For one VALID slide with 7,961 windows, the source could not be parsed and P remains unknown. Its S rows remain available to the slide models.

   The frozen analysis mask checks the pre-exclusion nuclear counts and removes 8 TRAIN and 18 VALID windows from P. Eleven windows across the two splits had no selected nuclei within the density domain. The other 15 VALID exclusions had extensive near-complete overlap. The final populations are 1,025,657 TRAIN windows from 1,134 slides and 490,322 VALID windows from 563 slides.

6. **Graphs.** Inputs are the final P table, ordered node records and each S window's mapped QC classes and real-image support. Delaunay candidates use UID ordering and FP64 geometry. The final graph keeps edges of length ≤39.461413114585746 µm with ≤2 µm of observed GrandQC background along the segment. The background calculation partitions the segment at every raster boundary. Each retained edge contributes two directed messages. Isolated nodes remain in the graph.

```sh
python -m icaird_data.development graphs --paths configs/data_paths.json
```

   In `graph.npz`, graph *i* belongs to row *i* of `p.parquet`. Slice `features_raw` with `node_ptr[i:i+2]` and the columns of `edge_index` with `edge_ptr[i:i+2]`. The corresponding `edge_attr` rows hold edge length in µm divided by the 112 µm field width. Node indices are local to the window. The arrays `patch_id`, `node_ordinal` and scalar `node_uid_prefix` identify each P window and its HALO records. The UID for a node is the prefix, a colon and its decimal record ordinal. For each window, `graph_sha256` binds these keys to the raw node features, directed edges and edge attributes.

   The columns of `features_raw` are nuclear area (µm²), perimeter (µm) and roundness (unitless), in that order. Use the values as exported by HALO. For the graph geometry, the pipeline converts level-zero midpoint coordinates to µm using the slide's micrometres per pixel (MPP) on each axis. These positions determine the distances between nuclei. Raw node features use FP64. Model inputs use FP32 after standardization. `configs/data_scaler.json` holds the TRAIN means and population SDs pooled over 74,762,757 node records. To recompute the same statistics from the generated TRAIN records, run the following command using the output path in `data_paths.json`. It writes `scaler_from_train.json`. Floating-point reductions are grouped by WSI in this command.

```sh
python -m icaird_data.scaler --root derived
```

The graph builder retains the complete ordered node roster, including records with no incident edges. A matching content receipt and the graph identity fields are required to reuse existing graphs. For an older graph archive without these bindings, regenerate the graph stage from the ordered P table and its measured node records in a fresh output directory.

The development stages publish their per-slide outputs under `<output>/<split>/<slide_id>/`. Each stage writes a completion record after its files have been published. An interrupted invocation can be repeated with the same inputs and settings. Each completion record covers the content of its declared outputs and the inputs, code and settings consumed by the stage. A change to a downstream model leaves the official split index reusable. Regenerate an affected stage in a fresh output root if its scientific inputs or implementation change.

## Compare one archived VALID window

For a prepared development directory, run `checks/training_bindings.py graph-example --prepared derived --reference inputs/graph_reference.json` with `PYTHONPATH=src` and Python. To rebuild just one graph, provide the saved S and P row for the same window, its ordered node table and its mapped 224 × 224 GrandQC raster. Index the raster at `s_index=0` in both tables and retain the original candidate ordinal and level-zero geometry. In the input directory, `SOURCE.json` records the SHA-256 of `s.parquet`, `p.parquet`, `nodes.parquet` and `qc_map.u8` under `files`, keyed by filename.

```sh
PYTHONPATH=src python checks/training_bindings.py graph-example \
  --window-inputs inputs/valid_window --reference inputs/graph_reference.json
```

The single-window command calls the graph builder in a temporary directory. It compares the ordered HALO UIDs, both directions of every retained edge and the isolated nuclei against the independent reference. The historical example has 29 UIDs, 136 directed edges and one isolated nucleus.
