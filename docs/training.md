# Local teachers, adapters and patch-level controls

Run the commands below from the repository root. They use the completed development artifacts under `derived/`. Set `prepared` to the output directory configured for that stage. The graph and adapter runs used Python 3.12, PyTorch 2.10.0+cu128, PyTorch Geometric 2.8.1 and NumPy 2.5.3. The input reader also requires pandas and PyArrow. [Data preparation commands](data.md#manual-stages)

```bash
export PYTHONPATH=src
prepared=derived
cache=cache
run=runs
local_stage() {
    python -m icaird_training --configs configs --cache "$cache" --run "$run" --device cuda "$@"
}
```

## Assemble the local training data

```bash
local_stage cache --prepared "$prepared"
```

The input slide index supplies the official splits and slide labels. For each included slide, the reader matches eligible local windows (P) to the retained H&E windows (S) by their saved patch ID, candidate ordinal and embedding row. It reads the slide's two `[S,1024]` encoder matrices, morphology table and packed graphs. The nucleus area, perimeter and roundness scaler was fitted on 74,762,757 eligible TRAIN node records. Node standardization uses float64 arithmetic before conversion to float32. Each graph retains its original nodes and directed arcs.

| Output under `cache/<split>/` | Unit and order |
| --- | --- |
| `p.parquet` | One eligible window, sorted by slide ID and candidate ordinal. Columns include `wsi`, `patch_id`, `ordinal`, `s_index`, `local_label` and the 15 morphology measurements. |
| `phikon.npy`, `uni.npy` | Original M0 float32 image vectors in P table order. |
| `nodes.bin`, `arcs.bin`, `edge_attr.bin`, `nodes_ptr.npy`, `arcs_ptr.npy` | Packed graph inputs and the offsets of each complete graph in P table order. |
| `graph_order.npy` | Row numbers into the P table, in the graph teacher's sampling order (slide ID, patch ID). |

The development P population contains 1,025,657 TRAIN windows from 1,134 slides and 490,322 VALID windows from 563 slides. The cache checks both ordered key lists against the reported populations. Each graph has its P window key, ordered HALO ordinals and a digest covering node features and final directed arcs. The cache reader checks the graph and its content before writing standardized features. Completed inputs and cache files carry local identities. Repeating the cache command reuses a matching cache.

## Fit teachers and export their targets

```bash
(
    for teacher in gine tc mlp15; do
        local_stage train "$teacher" || exit $?
        local_stage targets "$teacher" || exit $?
    done
)
```

GINE and TransformerConv each apply two graph layers of width 128. TransformerConv uses four heads of width 32. Each graph readout concatenates mean and maximum pooling with a TRAIN-standardized density scalar and projects to 256 dimensions. Each optimizer step consumes up to 1,024 consecutive draws from the continuing class queues. One evaluation interval contains 1,025,664 presentations. The model with the highest unrounded class- and slide-balanced macro-F1 over the full VALID set supplies the targets. The reported GINE and TransformerConv checkpoints were selected at intervals 5 and 6, respectively.

MLP15 uses the 15 measurements in the order defined in `src/icaird_training/schema.py`. The reader checks their TRAIN population moments against the saved float64 scaler. MLP15 predicts the same four local diagnoses as the graph teachers. Its 256-dimensional output is taken after the second GELU and before the classification head. The reported checkpoint was selected at cycle 14.

Each local fit produces `runs/teachers/<teacher>/best.pt`, the selection record `selected.json` and `validation.json`. The selection record identifies the selection step, the complete scientific recipe, the prepared cache and the SHA-256 of the selected checkpoint. The target command reads that checkpoint and writes `runs/targets/<teacher>/{train,valid}.npy`, float32 matrices of shape `[P,256]` in P table order.

## Fit image adapters

```bash
(
for encoder in phikon uni; do
    for variant in M1 M2-L0.3 M2-L1.0 \
        M{3,4,5}-{GINE,TC}-L{0.3,1.0}; do
        local_stage train adapter --encoder "$encoder" --variant "$variant" || exit 1
    done
done
)
```

Use Bash for the brace expansion. A single fit can be run with, for example, `local_stage train adapter --encoder phikon --variant M4-GINE-L0.3`. Completed fit directories are retained. Select a new run directory for an independent fit.

Each image encoder supplies a frozen 1,024-dimensional CLS vector. M0 uses that vector directly. M1 learns a residual bottleneck with a four-class cross-entropy loss. M2 adds a relational distance loss against MLP15. M3 uses a projection and cosine loss against the window's graph representation. M4 matches the normalized pairwise distances of image and graph representations in the batch. M5 uses the M4 loss with a bijection that assigns each TRAIN window a donor of the same local class on a different slide. The adapter table in `configs/training_adapters.json` lists both hint weights (0.3 and 1.0) for each applicable model.

Each training cycle uses 37,773 normal/inflammation, 31,995 low-grade, 37,773 high-grade and 37,773 malignant windows. AdamW uses float32, and selection uses the full VALID class- and slide-balanced macro-F1 after each cycle. A fit writes its `best.pt` and `validation.json` under `runs/adapters/<encoder>/<variant>/`. At slide inference, the adapter uses only the image vector.

## Export slide bags and matched probe features

```bash
local_stage features --prepared "$prepared"
```

This command reads the selected adapter weights and each slide's S matrix. The adapter is applied once to every S vector. The corresponding P rows are also written in probe order. `runs/bags/bags.csv` lists nonempty TRAIN and VALID bags, slide labels and relative feature paths for all 32 representations. The adjacent `bags.ready.json` binds the index to the selected adapters. Each row identifies the ordered S windows, array checksum and source BEST for that representation. M0 rows point to the original encoder matrices. All learned bags contain the residual 1,024-dimensional vectors. The whole-slide classification commands take this manifest as input. [Whole-slide diagnosis](slides.md)

The probe input for a learned representation is `runs/patch_features/<split>/<encoder>/<variant>.npy`. Row `i` belongs to row `i` of `cache/<split>/p.parquet`. The corresponding M0 features are `cache/<split>/<encoder>.npy`. The M1 output also includes `M1_local_logits.npy` for the fusion experiment. The full export stores one float32 vector (4,096 bytes) per learned representation per S window, plus the matched P matrices. Write the run and cache directories to storage sized for these arrays.

## Direct fusion on VALID

```bash
local_stage fusion
```

This patch-level control uses the frozen M1 representation and its unstandardized head logits, along with the selected graph targets. All feature scalers use TRAIN only. Five residual heads per encoder receive the image representation with either a zero graph input, its own GINE or TransformerConv vector, or a graph vector from a different slide. The fusion donor is label-blind and assigned separately within each split. Three head seeds give 30 fits. Each fit uses the final update of epoch 16. The paired contrast averages over encoders, graph teachers and seeds on VALID. The percentile interval uses 2,000 shared whole-slide resamples.

The command writes the fitted heads and `paired_effects.csv` under `runs/fusion/`. Select `scope=overall` and `contrast=own_minus_image_only` for the primary fusion effect in percentage points. This control uses the four local classes on 490,322 eligible VALID windows. The primary slide-level comparisons in Figure 2A use the separate TEST results.


## Input identity and selected weights

Each exported teacher target has a SHA-256 content manifest. It binds the two 256-dimensional matrices to the teacher kind, selected BEST, split and ordered P identifiers. Adapter training records its encoder, variant, scientific configuration and selected teacher in each BEST and its selection record. The feature export verifies these bindings before loading the weights. The direct fusion stage verifies the source of the M1 image features and logits for each encoder and admits each graph teacher independently.

For a locally trained model, keep both `best.pt` and `selected.json` in its training directory. To use an original study BEST, place a byte-identical copy at the corresponding `runs/teachers/<teacher>/best.pt` or `runs/adapters/<encoder>/<variant>/best.pt` in a separate run directory. Original file SHA-256 values and their run-specific selection evidence are in `configs/training_historical.json`. The target exporter checks the recorded recipe for the requested teacher. Historical adapter export also requires the corresponding teacher targets exported from the recorded source BEST. Earlier public outputs without sufficient provenance must be regenerated from the prepared P population and the selected weights.

To check the bindings on small files in a temporary directory, run the following command in the local training environment. It checks whole teacher directory exchange, a recipe change, a same-size array edit with restored mtime, mismatched graph keys and endpoints, continuation of an interrupted two-slide series, exchanged CLAM bag paths and an exchanged same-name adapter at inference.

```bash
PYTHONPATH=src python checks/training_bindings.py fixtures
```


To check the exported index against the historical CLAM roster, run the following command. It checks every representation's WSI identifiers, split labels, bag sizes and ordered S keys. Adding `--representation phikon/M1` also verifies the bytes of that representation's exported bags.

```bash
PYTHONPATH=src python checks/training_bindings.py clam-export --bags runs/bags/bags.csv
```
