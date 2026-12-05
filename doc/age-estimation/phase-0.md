# Phase 0 technical report

Base checkout `fa7c741fbb3`, branch `thesis/paper-reproduction`. Decision record dated 2026-11-29. [Dataset selection and access](datasets.md) covers the six requested collections and both additional GATE training benchmarks.

## What the existing framework measures

* `ab/nn/loader/utkface.py` filtered the Hugging Face mirror to decodable entries with ages in [0,116], then used five-year strata, a local seed of 42 and approximately 70/10/20 image splits. Assignment depends on upstream row order and the mirror revision was unpinned. At the thesis fork point its three Subsets pointed to one augmented dataset. Upstream subsequently introduced a deterministic 224×224 bilinear evaluation resize. Validation and final test now use a separate dataset view over the same records. The original indices, training augmentation, sampling weights and loader tuple are preserved.
* The historical run used `Resize_ColorJit_Flip_Blur`. It includes random cropping, flipping, jitter, blur and erasing. The thesis manifest evaluation for this transform resizes the shorter side to 256, center crops to 224, converts to a tensor and applies ImageNet normalization. `age_eval.for_training_transform` keeps supported PIL resize/center-crop geometry and replaces random crop stages with center crops. Custom transforms with other geometry, multiple views or custom normalization require an explicit matching evaluation policy before comparison.
* `ab/nn/metric/mae.py::get_mae()` returns years. Its `result()` returns max(0, 1 − MAE/15) for higher-is-better search. The score loses information at MAE ≥ 15. `Train.eval` resets metrics, uses evaluation mode and disables gradients, but these safeguards do not disable random dataset transforms.
* On the historical thesis checkout, UTKFace returned validation as the fourth tuple element and the trainer scored it each epoch. The upstream UTKFace interface returns the test subset there and exposes validation through `test.val_set`. This integration preserves its default bilinear preprocessing and accepts an explicit evaluation transform. The archived MobileAgeNet latest-final-run summary records `test_accuracy=0.68069456` and `test_mae=4.78958161`. These are historical fields from the saved trial, with no evidence here of a locked final test or repeatedly deterministic preprocessing.
* The generic trainer determines its tracking loss before `train_setup`, looking for `criterion` or `loss_fn` and defaulting to MSE for regression. MobileAgeNet creates `criteria[0]` later and optimizes SmoothL1 on clamped targets. The displayed tracking loss can therefore differ in formula, units and target values from the optimized loss. GATE also needs two views, intermediate tokens, trainable queries and a labeled reference bank. Its dedicated evaluation entry point avoids feeding embeddings to the regression metric.
* `train_age_estimation.py` resets its database by default. `train_final.py` fixes a stochastic transform. Inspection used Git objects for these scripts and archived results. Neither script was run. A seeded splitter alone does not seed model initialization, shuffling or worker augmentation in future training.

## Reproducible manifests and real metadata audit

`ab/nn/util/age_manifest.py` accepts a UTF-8 CSV with relative POSIX `path`, non-negative finite `age_years` and optional `subject_id`. Keep one release per manifest. A frozen manifest adds `split` with train, val or test. Assign whole subjects in seeded SHA-256 order, or whole images if every identity is unknown. Mixed identity coverage blocks generation of a new split. Fractions apply to groups, so image proportions can vary. File paths must be unique even on a case-insensitive filesystem. Keep seed, input revision/digest, output audit and manifest together. The audit of a supplied official fold reports known overlaps without rewriting membership.

The public DIR metadata input has SHA-256 `ab9f8d4c7099a9d74ec5094c42b6fe9f1927a166a48d2ab800a88b2fd6081252`. Parsed person names from filenames, checked all filename ages against CSV ages and found 16,488 unique numeric image IDs. There were 567 distinct filename name strings, compared with 568 people often reported for AgeDB. Unresolved aliases or metadata discrepancies limit any claim about the true identity count. The public DIR index is independently verifiable. Equivalence with the authors' private GATE AgeDB CSV is unverified. [Pinned AgeDB-DIR input](https://github.com/YyzHarry/imbalanced-regression/blob/a6fdc45d45c04e6f5c40f43925bc66e580911084/agedb-dir/data/agedb.csv)

| Protocol | Train images / IDs | Validation images / IDs | Test images / IDs | IDs crossing splits | Manifest SHA-256 |
|---|---:|---:|---:|---:|---|
| Imported AgeDB-DIR | 12,208 / 567 | 2,140 / 541 | 2,140 / 544 | 559 | `0d431a6ce11a2e058a404d20715517ec4a431393667291c3040f5dce1080adc3` |
| Thesis subject split, seed 42 | 11,481 / 397 | 1,708 / 57 | 3,299 / 113 | 0 | `ad461ad9c312296a5fde4d6a01f4f44c5f733c1f8c52ab479ac6f487221a5cdb` |

Local manifests are in Git-ignored `out/age-phase0/{dir,subjects}.csv`. Commands below assume an existing private output directory. The importer preserves DIR membership unless a new subject split is explicitly selected.

```sh
python -m ab.nn.util.age_manifest agedb-dir agedb.csv private/dir.csv
python -m ab.nn.util.age_manifest agedb-dir agedb.csv private/subjects.csv --new-subject-split --seed 42
python -m ab.nn.util.age_manifest split metadata.csv private/other.csv --seed 42
python -m ab.nn.util.age_manifest audit private/subjects.csv
```

## Running a thesis evaluation

Set `AGE_MANIFEST` to the subject manifest and `AGE_IMAGE_ROOT` to the directory that contains its relative paths. Select the LEMUR loader `agemanifest`, for example in `age-regression_agemanifest_mae_MobileAgeNet`. It exposes ordered `rows` for each dataset, returns labels of shape [1] in years and returns the held-out test dataset in the fourth tuple position. Use `loaded.val_set` for validation. Direct loader callers can use `test.val_set`. During final inference use the frozen checkpoint, model evaluation mode, disabled gradients, deterministic preprocessing and sequential sampling. Use `ab.nn.util.age_evaluation.predict_split(model, test, device)` to collect keyed predictions from a frozen model on the same device. Pass the returned rows to `evaluate` and `export`, or save them as a two-column CSV for the command below. Store weight hash, library versions, transform and device with the run.

```sh
python -m ab.nn.util.age_evaluation private/subjects.csv model_predictions.csv private/final-run --split test --tolerances 1 3 5 --edges 13 20 35 50 65
```

The scorer joins predictions by path, checks full and unique coverage, and writes per-image truth, prediction and absolute error. Summary JSON gives image-weighted MAE, median absolute error, RMSE and fractions with error ≤ each threshold, overall and in ground-truth age intervals closed on the left. Empty groups have count zero. Metrics retain fractional predictions and operate in years. For an integer-year benchmark, multiplying MAE by 12 only converts units. Per-subject weighting, confidence intervals and pair metrics are outside this phase.

## Validation and limits

Final targeted suite on Windows CPU: six Phase 0 tests and five Phase 1 tests passed in 27.445 seconds, with the official checkpoint and both upstream sources enabled. All edited Python modules compiled. An independent rerun of the real seed-42 split produced the same manifest SHA-256. The repository-wide database and network-dependent suites were outside this targeted run.

`test/test_age_foundation.py` covers split order independence, seeds, identity coverage, overlap, bad paths and labels, AgeDB import, both held-out UTKFace views, deterministic LEMUR loading, keyed exports and metric arithmetic. For truth [10,20,35,65] and predictions [10,19,38,71] the measured MAE was 2.5 years, median 2 years, RMSE √11.5 years and fractions within 1/3/5 years were 0.50/0.75/0.75. These numbers validate the scorer.

Only public metadata and generated pixels were available for Phase 0. Content duplicates, label correctness, physical subject identity, crop quality and the intersection between celebrity corpora still need examination with authorized data. The historical HF download path needs the optional datasets dependency and LEMUR installation/version metadata. Its split-view behavior was exercised with a local fixture. The manifest loader and scorer run without network or a training database.
