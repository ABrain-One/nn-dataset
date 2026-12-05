# Preparing AgeDB for the frozen MobileAgeNet benchmark

## Metadata verified on 2026-11-30

The community mirror at revision `b7bc0fa52ece28e00631341b00d3f6001f1b8872` matched all **16,488** frozen records by original filename, age and identity. The Hub file listing contained all 16,488 corresponding image paths. Only the CSV and repository metadata were retrieved. **Real AgeDB images downloaded, decoded or scored in this run: 0.** The metadata-only report is under `out/agedb-hf/inspection-03.json`. [Pinned mirror](https://huggingface.co/datasets/marcelohaps/agedb/tree/b7bc0fa52ece28e00631341b00d3f6001f1b8872) · [Frozen protocol](mobileagenet-b2-1.md)

| Frozen partition | Images | Recorded identities |
|---|---:|---:|
| Train | 11,481 | 397 |
| Validation | 1,708 | 57 |
| Test | 3,299 | 113 |

The manifest has zero missing identities and zero identity strings crossing partitions. Its SHA-256 is `ad461ad9c312296a5fde4d6a01f4f44c5f733c1f8c52ab479ac6f487221a5cdb`. The mirror CSV SHA-256 is `6ab877e4d9d6f464e464b6577f6554c28507818181571e162c42e318ead5013a`. The target is the `age` column in whole chronological years (1–101). The `label` column indexes identities. The mirror packages everything under `train/`; the thesis CSV supplies every split assignment.

There are 567 distinct identity strings. The discrepancy with published descriptions of 568 people remains open. In 69 filenames the person field has outer whitespace. The comparison follows the Phase 0 stripped subject ID and preserves the exact filename, including that whitespace. Two similar-name pairs and five identities with varying filename gender codes were flagged for review. These findings do not establish identity errors. Raw rows and candidate names are in the private report only. Duplicate images and cross-dataset identity overlap remain unverified.

## Access and prerequisites

The mirror is labeled `other`. iBUG specifies non-commercial research use and limits copying and redistribution. Confirm that your access covers the **particular source** you intend to use. A provenance argument records the operator's account of that access. It cannot confer permission or verify the mirror's distribution rights. Use an already authorized extracted official release for offline import, or use the mirror's image command after explicit source-specific authorization. Keep caches, images, detailed audit reports and per-image predictions private. [iBUG terms](https://ibug.doc.ic.ac.uk/resources/agedb/) · [Hub download API](https://huggingface.co/docs/huggingface_hub/guides/download)

Run these blocks from the sparse repository root in PowerShell. Use fresh report filenames for each invocation. Existing reports are protected. The example uses Git-ignored storage. Hub modes use the optional `agedb-hub` project dependency. The verified environment already had Python 3.12.10, huggingface_hub 2.4.0 and Pillow 13.0.0. Local import, audit and ordinary LEMUR loading have no Hub dependency.

```powershell
$py = '..\.conda-env\python.exe'
$env:AGE_MANIFEST = (Resolve-Path 'out/age-phase0/subjects.csv').Path
$env:AGE_IMAGE_ROOT = Join-Path (Get-Location) 'out/agedb-private'
$cache = 'out/agedb-hf/cache'
$inspect = 'out/agedb-hf/inspect-next.json'
```

### 1. Inspect metadata and pin the source

```powershell
& $py -B -m ab.nn.util.agedb_prepare inspect --manifest $env:AGE_MANIFEST --revision main --cache $cache --report $inspect
if ($LASTEXITCODE -ne 0) { throw 'AgeDB inspection failed. Review the report.' }
$record = Get-Content -Raw -LiteralPath $inspect | ConvertFrom-Json
$revision = $record.source_revision
$record | Select-Object status,source_revision,metadata_sha256,manifest_sha256,matched_metadata_records,matched_remote_image_paths
```

The command resolves the requested ref with `HfApi.dataset_info`, then pins the CSV fetch and file listing to its full commit SHA. To repeat the measurement above, replace `main` with the recorded 40-character SHA. The image download command requires a full SHA and repeats the reconciliation before requesting the first image. Any name, age, subject, split-manifest hash, or image-tree disagreement stops the operation.

### 2. Import an already authorized local release, offline

```powershell
$release = Read-Host 'Directory containing the extracted original AgeDB JPEGs'
$access = Read-Host 'Local release and institutional access reference (no passwords or tokens)'
$prepared = 'out/agedb-hf/local-preparation-01.json'
& $py -B -m ab.nn.util.agedb_prepare local --source $release --manifest $env:AGE_MANIFEST --image-root $env:AGE_IMAGE_ROOT --provenance $access --report $prepared
```

Point to one release/crop variant. The importer inventories original basenames recursively and checks exact membership before copying. The local metadata digest covers its sorted filename list. Both import paths write original JPEG bytes to `<AGE_IMAGE_ROOT>/AgeDB/<source_filename>`. Matching files can be reused. A byte conflict stops the run and preserves the prior file. Use a separate root when comparing release variants.

### 3. Prepare the mirror images after authorization

Use this route only after confirming research access to this mirror. It is an alternative to the local import above. The Hub client caches files by revision and handles supported transfer retries/resumption. After interruption, repeat the same pinned command with the same cache and image root and a fresh report filename.

```powershell
$access = Read-Host 'Research access reference for this specific mirror (no credentials)'
$prepared = 'out/agedb-hf/mirror-preparation-01.json'
& $py -B -m ab.nn.util.agedb_prepare download --manifest $env:AGE_MANIFEST --revision $revision --cache $cache --image-root $env:AGE_IMAGE_ROOT --provenance $access --report $prepared
```

### 4. Validate the prepared inputs

Both preparation commands run the full decode audit. To repeat it offline and compare the JPEG inventory digest with the original preparation report:

```powershell
& $py -B -m ab.nn.util.age_manifest audit $env:AGE_MANIFEST
& $py -B -m ab.nn.util.agedb_prepare audit --manifest $env:AGE_MANIFEST --image-root $env:AGE_IMAGE_ROOT --provenance $access --preparation-report $prepared --report out/agedb-hf/pixel-audit-01.json
```

The report covers expected and observed membership, format, dimensions, decode errors, exact JPEG and RGB pixel matches, and cross-split duplicate groups. RGB hashes include dimensions. Near-duplicate screening compares 64-bit horizontal difference hashes with Hamming distance ≤2. Similar spelling (normalized-name similarity ≥0.90) and inconsistent gender codes are review signals. These methods can miss recrops, aliases and unrelated spellings. Inspect flagged pairs before scoring. A successful decode audit can still contain review candidates. Record any exclusion or membership change as a separate protocol revision.

### 5. Select AgeDB in LEMUR and prepare B2.2

Use `age-regression_agedb_mae_MobileAgeNet` as the task/dataset/metric/model configuration. The ordinary LEMUR entry point selects the training transform, and the AgeDB loader supplies a deterministic evaluation transform. The following loads the local split views without training or querying the training database:

```powershell
& $py -B -c "from ab.nn.util.Loader import load_dataset; loaded=load_dataset('age-regression','agedb','Resize_ColorJit_Flip_Blur','ab/nn/transform'); _,_,train,test=loaded; print(len(train),len(loaded.val_set),len(test))"
```

Expected sizes are 11,481 / 1,708 / 3,299. Dataset construction is lazy. Use the pixel audit to establish image readability. For the frozen export, keep the default AgeDB evaluation transform: PIL RGB → direct bicubic resize to 224×224 → float32 / 255 → ImageNet normalization → CHW, batched to NCHW. The generic center-crop transform uses different geometry. The output remains bounded to 1–95 years while AgeDB includes older targets. Keep those targets intact. In B2.2 pass the returned `test` dataset to `age_evaluation.predict_split` with the frozen ONNX adapter, then score the resulting path-keyed predictions with the Phase 0 scorer. See the [B2.1 checkpoint and scoring procedure](mobileagenet-b2-1.md).

### Integration tests

```powershell
& $py -B -m unittest discover -s test -p test_agedb_integration.py -v
& $py -B -m unittest discover -s test -p test_age_foundation.py -v
```

The integration fixtures exercise the pinned Hub client, private imports and repeat audits, failures, duplicate detection and loader-to-scorer compatibility, including pixel-for-pixel agreement with the archived MobileAgeNet PIL preprocessing on a nonsquare image. Fixture results are separate from the real metadata inspection above.
