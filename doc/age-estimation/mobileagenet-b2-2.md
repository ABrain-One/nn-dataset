# B2.2 — frozen MobileAgeNet on the AgeDB chronological-age test split

**2026-11-30 status.** Metadata verified, frozen export verified, inference tested on generated pixels. **AgeDB test images scored: 0 of 3,299.** Real-data MAE, RMSE, median absolute error, age-group errors, latency and per-image predictions remain pending. The historical UTKFace validation result and the GATE apparent-age benchmark measure different datasets and targets. [Checkpoint evidence](mobileagenet-b2-1.md)

## Data access

The live Hub metadata check resolved `main` to the pinned `b7bc0fa52ece28e00631341b00d3f6001f1b8872`. All 16,488 filenames, ages and identity strings matched the frozen manifest, as did the remote file inventory. The mirror labels its license `other` and refers readers to the original terms. iBUG provides a non-commercial research route, specifies restrictions on further distribution, and directs researchers to request the archive password. No inspected source links the mirror to an iBUG redistribution authorization. [Mirror](https://huggingface.co/datasets/marcelohaps/agedb/tree/b7bc0fa52ece28e00631341b00d3f6001f1b8872) · [iBUG terms and contact](https://ibug.doc.ic.ac.uk/resources/agedb/)

The public JMU Würzburg library catalogue returned zero results for the exact query “AgeDB” with its local and free resource filters. The public search cannot establish whether a supervisor or research group has a private agreement. The local search covered the thesis workspace, likely dataset folders, standard user download/document locations and Hugging Face caches. Only AgeDB metadata was located. Cluster storage was outside the local search. The official access request was sent from the JMU student mailbox on 30 November 2026. Permission for this project and its storage locations remains pending. [JMU DBIS query](https://dbis.ur.de/UBW/results?q=AgeDB&availability-filter-free=on&availability-filter-local=on) · [JMU library access](https://www.bibliothek.uni-wuerzburg.de/suchen-ausleihen/elektronische-medien-nutzen/)

## Metadata review and output range

The authors' paper reports 568 subjects for 16,488 images. The mirror and the frozen thesis manifest agree on the image count and yield 567 name IDs. An authoritative mapping would be needed to identify the cause. [AgeDB paper, §2](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w33/papers/Moschoglou_AgeDB_The_First_CVPR_2017_paper.pdf)

* The manifest digest remains `ad461ad9c312296a5fde4d6a01f4f44c5f733c1f8c52ab479ac6f487221a5cdb`. It has 567 recorded identity strings and zero shared name IDs across splits. Raw filename person fields also have 567 distinct values. Trimming 69 whitespace-affected filenames leaves the count unchanged. This rules out that normalization step as the explanation for the published count of 568. Authoritative identity mapping remains unresolved.
* Both similar-name candidate pairs lie entirely in training. In each of the five identities with varying filename gender codes, both codes have identical age-frequency distributions. Three of the five are in training, one in validation and one in test. This is a reason to compare the actual image bytes and decoded pixels; it does not establish duplicated images or the subjects' identities. No rows were removed or reassigned.
* The 3,299 test labels span **5–95 years** across 113 recorded IDs, including **593** images aged 65 or older and **three** aged exactly 95. All nine full-dataset labels above 95 are in training. Consequently, the model's 1–95-year output bounds impose **zero unavoidable absolute error from out-of-range targets on this split**. Older-subject underestimation can still occur within range. The runner reports MAE and signed prediction-minus-label bias for ages 65+ and separately counts ages above 95.

Private metadata reports are `out/agedb-hf/b22-access-check-01.json` and `out/agedb-hf/b22-identity-review-01.json`. Real-image readability, crop provenance and cross-split duplicate review remain pending. [Preparation and audit procedure](agedb-hf-integration.md)

### Held-out age groups

These are counts from the SHA-256-verified manifest, grouped by chronological age using the Phase 0 scorer boundaries. Each image contributes to one row. A person photographed at multiple ages can contribute to several rows.

| Age in years | Test images | Distinct recorded identities |
| --- | ---: | ---: |
| 0–12 | 13 | 11 |
| 13–19 | 94 | 40 |
| 20–34 | 811 | 103 |
| 35–49 | 997 | 109 |
| 50–64 | 791 | 104 |
| 65 and older | 593 | 77 |
| **All ages** | **3,299** | **113** |

The youngest group contains only 13 observations. Report its count alongside its eventual error estimate.

### Duplicate evidence available before image access

We queried the pinned Hub file tree for LFS SHA-256 identifiers, matched each path to its frozen split, and grouped equal identifiers. All 16,488 paths had an identifier. The server lists 16,331 distinct objects. Across 156 repeated-object groups (313 paths), zero groups crossed split or recorded identity. Of these groups, 132 had different filename gender codes and 16 had conflicting age labels. These are server-reported content digests. The authorized JPEGs still require a local decode, pixel-hash and near-duplicate audit. An official release could differ from the mirror. [Pinned mirror](https://huggingface.co/datasets/marcelohaps/agedb/tree/b7bc0fa52ece28e00631341b00d3f6001f1b8872)

The 3,299 test paths represent 3,275 distinct remote objects. One repeated test object has two ages 29 years apart. On these mirror bytes a deterministic predictor must incur at least 29 total absolute-error years across that pair, or 0.00879 years when averaged over the full test split. This is a label-based lower bound. No model predictions entered the calculation. Keep all frozen rows in the primary metric and record the conflict at review. Private group memberships are in `out/agedb-hf/b22-remote-object-review-01.json`.

### Access through JMU

If a JMU research group already holds the release, its data custodian can confirm whether the agreement covers this student, project and storage site. JMU's RDM team (rdm@uni-wuerzburg.de) offers advice on storage and legal or ethical questions. [iBUG instructions](https://ibug.doc.ic.ac.uk/resources/agedb/) · [JMU research data services](https://www.uni-wuerzburg.de/en/rdm/services/)

## Executed software check

The runner loaded Git blob `06e54b68d99c6209ec6a7d21d7bb9e0f51aa006d` directly from the sparse repository and verified B2.1 SHA-256 `efc23bce25533e028c88f9dbb90ba76060f3892ae631e7f5dfcbb8746bdb0a08`. It uses the committed AgeDB RGB/direct bicubic 224×224/ImageNet transform and the Phase 0 path-keyed scorer. Predictions remain unrounded. On six generated nonsquare JPEG queries, two independent model loads produced identical per-image predictions. On the first run, median forward latency was **15.96 ms** (mean 15.65 ms, p95 17.10 ms). This measures the Windows CPU/OpenCV software fixture, batch one, one OpenCV thread, two warm-ups. It times synchronous setInput and forward, excluding JPEG decoding and preprocessing. The six-image scoring loop including loading and preprocessing took 0.121 seconds. These timings do not establish AgeDB or on-device performance. The fixture summary and CSV are under `out/b22-mobileage-synthetic-01/`.

The end-to-end fixture audited four generated JPEGs and scored only the two assigned to test. The test read the exported CSV and independently recalculated MAE, RMSE, median absolute error, older-group MAE and median forward latency. It also checked the test paths, group counts, checkpoint and audit digests, source permissions and review record. A separate run against the actual frozen manifest and the metadata-only inspection report stopped before inference and created no results directory.

All 15 focused tests passed in the existing Windows Conda environment. Run the three suites in separate Python processes. In a combined Windows test process, an environment mock in the earlier suites can leave Git unable to read the archived blob.

```powershell
$py = '..\.conda-env\python.exe'
$env:TEST_MOBILEAGE_ONNX = '1'
foreach ($suite in 'test_age_foundation.py', 'test_agedb_integration.py', 'test_mobileage_agedb.py') {
    & $py -B -m unittest discover -s test -p $suite -v
    if ($LASTEXITCODE -ne 0) { throw "Failed suite $suite" }
}
```

## Execute after access and audit review

Use the [preparation procedure](agedb-hf-integration.md) on the authorized source after download approval. Review the full pixel report and record how duplicate and identity flags were handled. From the repository root, using the prepared `AGE_IMAGE_ROOT` and `AGE_MANIFEST` environment variables:

```powershell
$py = '..\.conda-env\python.exe'
$audit = Read-Host 'Path to the successful full pixel audit or preparation report'
$review = Read-Host 'Audit review outcome, including the disposition of cross-split candidates'
& $py -B -m ab.nn.util.mobileage_agedb --manifest $env:AGE_MANIFEST --image-root $env:AGE_IMAGE_ROOT --audit $audit --review $review --output out/b22-mobileage-agedb-01
```

The evaluator verifies the frozen manifest digest, the full reviewed JPEG inventory digest and the export digest before scoring. A fresh ignored output directory receives `predictions.csv` with per-image continuous predictions, errors and forward latency, and `summary.json` with metrics, source/audit digests, the review outcome, environment and timings. Use the actual AgeDB outputs to update this report when that run completes.
