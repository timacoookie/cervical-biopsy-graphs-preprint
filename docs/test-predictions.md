# TEST predictions for all 96 fitted classifiers

The predictions archive is included in `release_assets/` at the repository root. It is 3,386,722 bytes. Its SHA-256 is `a142fa6b456049dd5a3a90ba02d6526cad51fbe4a0df4c4fcd9bf17d0f23fc2d`. Run these checks from the repository root with Python 3. [ICAIRD_TEST_predictions_96_fits.zip](../release_assets/ICAIRD_TEST_predictions_96_fits.zip)

```bash
sha256sum release_assets/ICAIRD_TEST_predictions_96_fits.zip
python scripts/check_test_predictions.py release_assets/ICAIRD_TEST_predictions_96_fits.zip
```

The check reads the ZIP directly. It verifies 96 fit identifiers, 801 slide indices, 76,608 complete predictions and 288 empty outputs. It matches reference classes and preparation groups to the compact roster, checks probability normalization and argmax, and compares the saved class calls for all 18 primary fits. [Model registry](../configs/slide_runs.json) · [Primary slide predictions](../supplement/primary/primary_predictions.csv)

To inspect the files locally, extract the archive into a dedicated directory.

```bash
mkdir -p inputs/test_predictions_96
unzip release_assets/ICAIRD_TEST_predictions_96_fits.zip -d inputs/test_predictions_96
```

Use `inputs/test_predictions_96/slide_predictions.csv` for slide-level analyses. The key is `slide_index,run_id`. Join `slide_index` to the compact primary roster and `run_id` to the accompanying `model_registry.csv`. Each complete row contains the reference class, preparation group, predicted class and all four probabilities at the precision exported by the model. The class order is normal/inflammation, low grade, high grade and malignant. Each of the three slides with an empty tissue mask retains one row per fit with status `NO_TISSUE`. Include these rows in the coverage denominator of 801.

Table S4 uses the four-class outputs to count misses among slides with high-grade or malignant reference labels. Its two rules use the predicted class and the sum of the high-grade and malignant probabilities, respectively. The README inside the ZIP gives the exact threshold. [Diagnostic counts by rule](../supplement/diagnostic/high_risk_misses.csv) · [Numbered tables](../supplement/PAPER_TABLES.md)
