# B2.1 readiness — MobileAgeNet on AgeDB

**Decision, 2026-11-30.** The trained export and the identity-grouped metadata are ready. A real AgeDB evaluation is blocked on an authorized image root matching that metadata. **AgeDB images decoded or scored in this audit: 0.** The inspected branch was `thesis/paper-reproduction` at `1904147eec0`.

## What is available

| Asset or result | Evidence and interpretation |
|---|---|
| MobileAgeNet | The LEMUR model uses MobileNetV3-Large features, global pooling and a 960→256→64→1 regression head. The April 18 UTKFace trial recorded 3,234,481 parameters and a sigmoid output scaled to **1–95 years**. Current constructor defaults are 0–116. The bounds live in the exported graph and must be supplied explicitly for a future native reconstruction. AgeDB includes labels above the upper bound. [Model](../../ab/nn/nn/MobileAgeNet.py) |
| Trained weights | The local Git object database contains the latest-final-run ONNX (12,943,384 bytes, SHA-256 `efc23bce25533e028c88f9dbb90ba76060f3892ae631e7f5dfcbb8746bdb0a08`) and TFLite (12,971,056 bytes, SHA-256 `c088599fda6a879e1d7ffa1b26ede06289a5756b445fae74059a71c5703e06b9`). The conversion report links them to the UTKFace trial. The native age-trained PyTorch checkpoint and its digest were not found in the inspected locations. The separately archived cluster and statistics exports have different Git object IDs. Use the hashed latest-final-run export. [Conversion record](https://github.com/Arun03k/nn-dataset/blob/1904147eec0/results/age-estimation/model%20results/latest-final-run/conversion_report.json) |
| Historical UTKFace results | Best validation MAE **4.7452** years at epoch 82, final validation MAE **4.7896** at epoch 100. Archived ONNX and TFLite conversion checks each report **4.8453** on **2,372 validation images**. Historical `test_accuracy=0.68069` is a transformed search score. The trainer received the loader's validation partition under its test label and evaluated it repeatedly. Historical validation shared random training augmentation. The image-level split used seed 42 and five-year age bins. UTKFace provides no reliable identity key for this split. Its provider describes DEX-assisted, human-checked labels and non-commercial research use. [Training summary](https://github.com/Arun03k/nn-dataset/blob/1904147eec0/results/age-estimation/model%20results/latest-final-run/tensorboard/utkface/MobileAgeNet/trial_0_20260418-134000/training_summary.json) · [Phase 0 findings](phase-0.md) · [UTKFace provider](https://susanqq.github.io/UTKFace/) |
| AgeDB access | iBUG provides a password-protected release for non-commercial research and restricts annotation redistribution. No authorized pixel release, access record, or configured `AGE_IMAGE_ROOT` was found in the inspected workspace, standard user download/document locations or visible dataset caches. Cluster storage was outside the local audit. Provenance, decode completeness, duplicates, and crop/alignment quality of the actual images remain open. A public metadata index and a ChaLearn image archive are available locally. [AgeDB terms](https://ibug.doc.ic.ac.uk/resources/agedb/) · [AgeDB paper](https://ibug.doc.ic.ac.uk/media/uploads/documents/agedb.pdf) |

## AgeDB split audit

Both local manifests cover the same 16,488 paths. All ages are whole years, range 1–101. All rows have a filename-derived person identifier. The source supplies no day-level birth/capture dates for this evaluation. We regenerated the seed-42 assignments in memory and reproduced every row and its order. [Pinned DIR index](https://github.com/YyzHarry/imbalanced-regression/blob/a6fdc45d45c04e6f5c40f43925bc66e580911084/agedb-dir/data/agedb.csv) · [Manifest implementation](../../ab/nn/util/age_manifest.py)

| Manifest | Train images / IDs | Validation images / IDs | Test images / IDs | IDs in multiple splits |
|---|---:|---:|---:|---:|
| Original DIR | 12,208 / 567 | 2,140 / 541 | 2,140 / 544 | 559 |
| Thesis seed 42 | 11,481 / 397 | 1,708 / 57 | 3,299 / 113 | **0** |

Use `out/age-phase0/subjects.csv`, SHA-256 `ad461ad9c312296a5fde4d6a01f4f44c5f733c1f8c52ab479ac6f487221a5cdb`. Its 567 distinct name strings have no additional collisions under case, accent and punctuation normalization. The larger AgeDB release is commonly reported as 568 people. Aliases, cross-split duplicate photos and possible UTKFace–AgeDB training identity overlap remain unverified. Report the scope of disjointness as **within AgeDB by recorded person ID**.

## Preprocessing and compatibility

For the frozen export, use the conversion script's **PIL RGB → direct resize to 224×224 → float32 / 255 → ImageNet mean and standard deviation**. Feed ONNX NCHW and retain its continuous year output. The historical transform's corrected Phase 0 evaluation uses a shorter-side resize to 256 and a 224 center crop. That gives different geometry. Pass the export transform explicitly to `agemanifest.loader(..., eval_transform_fn=...)`. Record the upstream face crop provenance separately. [Conversion script](https://github.com/Arun03k/nn-dataset/blob/1904147eec0/util/py/age/convert_onnx_to_tflite_age.py) · [Loader](../../ab/nn/loader/agemanifest.py) · [Scorer](../../ab/nn/util/age_evaluation.py)

OpenCV DNN 5.1.0 loaded the ONNX bytes directly from Git on CPU. An all-zero normalized input produced a finite `[1,1]` output that repeated exactly. A second check passed a generated RGB image through the manifest loader, an in-memory batch-one ONNX adapter, and the path-keyed scorer. All six Phase 0 tests passed. The TFLite file header and digest were verified. TFLite inference was not exercised. These checks establish software compatibility only.

## B2.2 plan and commands

1. Locate the authorized release locally or on the university cluster and record its source, permission, crop variant and checksum. Supply the parent directory containing `AgeDB/`. Run the following PowerShell commands from the repository root. The pixel check reads every listed file and fails on a missing or undecodable image.

   ```powershell
   $py = '..\.conda-env\python.exe'
   $env:AGE_MANIFEST = (Resolve-Path 'out/age-phase0/subjects.csv').Path
   & $py -B -m ab.nn.util.age_manifest audit $env:AGE_MANIFEST
   $env:AGE_IMAGE_ROOT = Read-Host 'Authorized parent directory containing AgeDB'
   @'
   import csv, os
   from pathlib import Path
   from PIL import Image
   root = Path(os.environ["AGE_IMAGE_ROOT"])
   with open(os.environ["AGE_MANIFEST"], encoding="utf-8-sig", newline="") as stream:
       rows = list(csv.DictReader(stream))
   for row in rows:
       with Image.open(root / row["path"]) as image:
           image.convert("RGB").load()
   print(len(rows), "images decoded")
   '@ | & $py -B -
   ```

2. Audit decoded-pixel duplicates across splits, near-duplicate crops, alias candidates and image geometry. Review any conflicts before opening test predictions. Freeze the manifest, checkpoint digest, resize policy and exclusions. Retain the source images and individual records in private storage.
3. Implement a small frozen-ONNX entry point using the existing OpenCV runtime, batch size one, an explicit evaluation transform and `val.held_out_test`. Validate against the conversion preprocessing on a nonsquare fixture. Export unrounded, path-keyed predictions. No training is needed for this **UTKFace-trained, external AgeDB** baseline.
4. Score those predictions once, in years. The existing scorer command below becomes runnable once B2.2 produces `out/b2-agedb-predictions.csv`. It requires a fresh output directory and checks exact test coverage. Record hardware, runtime and software versions alongside the scores.

   ```powershell
   & $py -B -m ab.nn.util.age_evaluation $env:AGE_MANIFEST out/b2-agedb-predictions.csv out/b2-agedb-eval-01 --split test --tolerances 1 3 5 --edges 13 20 35 50 65
   ```
