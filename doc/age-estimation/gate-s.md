# GATE-s checkpoint reproduction

**Status on 2026-11-29.** The public GATE-s CLAP2015 checkpoint achieved **2.414272 years apparent-age MAE** and **0.209791 ε-error** on all **1,079** test filenames using DLDL-v2 crops and MWR annotations. The paper reports **2.42** and **0.21**. Exact agreement of these inputs with GATE's unpublished crops and lists remains unverified. The local measurements also recover Table 6's model complexity at its stated precision and the uncertainty ordering of the three Figure 5 pairs.

Chaewon Lee, JunHyeok Heo and Chang-Su Kim, *GATE: Gaussian-Attentive Transformer for Uncertainty-Aware Age Estimation*, IEEE/CVF CVPR Findings, 2026, pp. 8736–8745, DOI 10.1109/CVPRF71909.2026.00838. The paper names the cwlee00 repository, which describes itself as the official implementation. Pinned source `3bc7bd4fc3b290446cb3c08e5cfccff8e399588b`. [Paper](https://openaccess.thecvf.com/content/CVPR2026F/papers/Lee_GATE_Gaussian-Attentive_Transformer_for_Uncertainty-Aware_Age_Estimation_CVPRF_2026_paper.pdf) · [Supplement](https://openaccess.thecvf.com/content/CVPR2026F/supplemental/Lee_GATE_Gaussian-Attentive_Transformer_CVPRF_2026_supplemental.pdf) · [Official source tree](https://github.com/cwlee00/GATE/tree/3bc7bd4fc3b290446cb3c08e5cfccff8e399588b)

## Architecture and inference

### Public-asset measurements

Table 6 reports 100.172 million parameters and 18.656 billion FLOPs for single-domain GATE at 224×224. With the released CLAP checkpoint we counted **100,171,778** parameters. A CPU float32 trace of one RGB image through the embedding network counted **18,655,994,624** operations with native multi-head attention fastpath disabled. Both values round to the published numbers. With the fastpath enabled the same profiler counted **18,338,276,096** operations. The difference was entirely in visible linear operations. The profiler counts a multiply-add as one FLOP and omits unsupported operators, including scaled dot-product attention. The JSON records their names and counts. This result describes the fvcore convention and excludes image decoding and the reference-bank search. The paper does not specify the tracing flags.

We also ran the CLAP checkpoint on all six visible portraits in Figure 5 (PDF page 6). The table compares the Gaussian head's center μ and spread σ with the values printed beside each portrait. The final age estimate ŷ uses labeled neighbors and is a separate output.

| Figure age | Example | Paper μ | Measured μ | Paper σ | Measured σ |
| ---: | --- | ---: | ---: | ---: | ---: |
| 15 | Easy | 16.08 | 16.26 | 3.44 | 3.68 |
| 15 | Hard | 19.94 | 21.48 | 6.80 | 10.37 |
| 24 | Easy | 24.28 | 22.41 | 4.17 | 4.13 |
| 24 | Hard | 29.39 | 29.10 | 13.24 | 18.20 |
| 50 | Easy | 49.05 | 49.12 | 5.26 | 5.67 |
| 50 | Hard | 48.71 | 42.14 | 8.98 | 12.05 |

The hard example had higher measured σ in all three pairs. The largest absolute difference from a printed μ was 6.57 years (age 50, hard). These six author-selected images support only an illustration-level comparison. The paper leaves the exact illustration checkpoint and original evaluation crops unidentified. The PDF contains 143×143 CMYK portraits. We extracted the visible objects with pypdf 6.21.4, converted them to RGB with Pillow 13.0.0, and losslessly transferred them to the checkpoint's OpenCV resize, center crop and CLIP normalization pipeline. Differences cannot be attributed to a single cause. The JSON records the PDF digest, RGB pixel digests, checkpoint digest, versions and full-precision outputs. No subject count or dataset MAE is inferred from these portraits.

To repeat, use the camera-ready PDF linked above and the authors' GATE-s CLAP checkpoint linked below. In an isolated environment with the evaluator's dependencies, make `fvcore==0.1.5.post20221221` available for profiling and `pypdf==6.21.4` for figure extraction. Run from the repository root with two CPU threads (`OMP_NUM_THREADS=2` locally). Both commands print JSON.

```sh
python -m ab.nn.util.gate_profile --checkpoint "$GATE_CLAP_CHECKPOINT"
python -m ab.nn.util.gate_figure5 --paper "$GATE_PAPER_PDF" --checkpoint "$GATE_CLAP_CHECKPOINT"
```

The local outputs are `out/gate-assets/table6-public-profile.json` and `out/gate-assets/figure5-public-replay.json`. The five GATE regression tests passed again in 63.287 seconds, with the real-weight and upstream parity tests enabled. The profiling packages were isolated under the ignored output directory.

### Model and age readout

The paper uses a CLIP ViT encoder. Age queries attend to each other and to intermediate patches. A Gaussian distribution predicted from the rank token biases its final attention over the age queries. Narrower distributions concentrate attention over fewer ages. GATE-s trains one domain, GATE-m learns domain-specific tokens in a shared model, and GATE-u shares a token across domains. This integration targets GATE-s.

The released single-domain implementation uses the CLIP ViT-B/16 visual tower (224×224 RGB, 14×14 patches, 12 blocks of width 768, 12 heads and projection to 512). The CLIP class token supplies the rank token. Three 512-wide decoder layers with eight heads, GELU, 2,048-wide feed-forward layers and zero dropout update the learned queries after encoder blocks 6, 7 and 8 (zero-based). Each decoder receives post-LayerNorm projected patches. The final two-layer MLP gives scalars m,s. For Q queries the code uses μ = Q sigmoid(m) and σ = 0.1 + Q sigmoid(s). Q is 101 for CLAP, 102 for AgeDB. With ε = 1e−8, the code normalizes exp(−(j−μ)²/(2σ²)) over j = 0,…,Q−1, detaches that mask, and adds log(mask + ε) to scaled attention logits. An output projection, residual connection and LayerNorm produce a [batch,512] embedding. The CLAP checkpoint has **100,171,778 parameters**. [Source model](https://github.com/cwlee00/GATE/blob/3bc7bd4fc3b290446cb3c08e5cfccff8e399588b/networks/GATE.py)

At evaluation, embed every labeled reference image and each query using the same checkpoint and preprocessing. Select the k closest reference embeddings by Euclidean distance. Paper Eq. 9 averages their ages. The released validation code takes a float32 NumPy mean **and rounds it to the nearest integer, ties to even**. The adapter follows the code. The resulting [batch,1] tensor is in apparent-age years for CLAP. A single new photograph can be scored after constructing the training bank. Storing or shipping that bank has significant implications for a later mobile comparison. [Training and validation code](https://github.com/cwlee00/GATE/blob/3bc7bd4fc3b290446cb3c08e5cfccff8e399588b/train_GATE-s.py)

## Objectives and optimization

The following describes training, separate from the executed checkpoint evaluation. Let z denote the refined rank embedding, r the learned age query, y the label and ε = 1e−8.

* **Gaussian loss.** Average ½[(y−μ)²/(σ²+ε) + λ log(σ²+ε)] over both views. λ = 0.1 regulates pressure on predicted dispersion.
* **Rank-and-contrast.** For each ordered pair i,j of distinct augmented samples let ℓᵢⱼ = −‖zᵢ−zⱼ‖₂/τ, τ = 2. The loss averages −ℓᵢⱼ + log Σₖ exp(ℓᵢₖ), where k excludes i and |yᵢ−yₖ| ≥ |yᵢ−yⱼ|. The instantiated loss uses L1 label distance. The second view receives the original image label.
* **Center loss.** The default code averages the unsquared Euclidean distance from z to the reference point indexed by the rank. The model optimizes rank loss + Gaussian loss + 0.1 × center loss. Before fresh CLAP training, inspect the actual rank encoding used for indexing. The public loader passes labels through, and the challenge supplies rater means. No additional rounding or fractional-rank policy has been established for training. [Released losses](https://github.com/cwlee00/GATE/blob/3bc7bd4fc3b290446cb3c08e5cfccff8e399588b/utils/loss_util.py)

The supplement reports RTX 4090 training, initialization from CLIP and AdamW with cosine annealing and weight decay 0.05. The source uses seed 999 across Python, NumPy and Torch, disables cuDNN benchmarking, enables deterministic cuDNN, and uses CUDA mixed precision and gradient scaling for training. The encoder receives the base learning rate, the other modules and learned age queries receive 10× that rate, and cosine minimum LR is base LR × 0.0001. CLAP trains with 64 original images and two augmented views per image. The single-domain defaults of 100 epochs and 5e−6 agree with CLAP. Other domains need the supplement's per-domain settings.

| Dataset | Protocol in supplement / released config | Base LR / batch / epochs | k | Published within-domain GATE-s |
|---|---|---|---:|---:|
| MORPH II A | 5,492 images, Caucasian subset, random 80/20 per fold. C explicitly groups by person. Separate subject evaluation required for A. | 5e−6 / 64 / 100 | 2 | 1.98 years |
| CLAP2015 | 2,476 train + 1,136 validation for final reference, 1,079 test. At least 10 ratings per image. Source also has a train-to-validation setting. | 5e−6 / 64 / 100 | 42 | 2.42 apparent years, ε-error 0.21 on test. Validation 2.57 / 0.22 |
| AgeDB | ~12.2k train, ~2.1k each validation/test, ages 0–101. Code selects train/test from agedb.csv. | 5e−6 / 64 / 100 | 18 | 5.02 years |
| UTK | 13,147 train and 3,287 test from CORAL lists. The LEMUR mirror split has different membership. | 5e−7 / 16 / 30 | 58 | 3.90 years |
| CACD | 1,800 training, 80 validation and 120 test identities. Code selects train/test by fold. | 5e−7 / 64 / 30 | 58 | 4.28 years |
| Adience | Five subject-exclusive folds. Training maps bins to representative ages, evaluation uses bin labels. | 5e−7 / 64 / 10 | 58 | 0.30 bins |
| FG-NET | External unseen evaluation only. Table 2 of the paper uses GATE-u trained on all six source domains. | — | — | GATE-u 3.97 years, CS@5 75.73% |

The training code checks its selected evaluation partition every epoch and saves according to the lowest MAE. In CLAP eval_on_test that partition contains test images. This is a potential test-selection bias in the released routine. It does not establish the selection history of the distributed checkpoint. Record a frozen checkpoint before evaluating the thesis test split. [Supplement §§A–B](https://openaccess.thecvf.com/content/CVPR2026F/supplemental/Lee_GATE_Gaussian-Attentive_Transformer_CVPRF_2026_supplemental.pdf)

## Preprocessing, alignment and provenance

The file-list reader decodes in color with OpenCV, converts BGR to RGB and directly resizes to 256×256 (default bilinear), including for nonsquare source images. Evaluation takes the center 224×224 pixels, scales RGB to [0,1] and normalizes with CLIP means (0.48145466, 0.4578275, 0.40821073) and standard deviations (0.26862954, 0.26130258, 0.27577711). Training uses two independent 224 crops with area scale 0.2–1.0 and bicubic interpolation, horizontal flip, tensor conversion, 0.8 probability of color jitter (0.4,0.4,0.4,0.1), 0.2 probability of grayscale and the same normalization. [Image reader](https://github.com/cwlee00/GATE/blob/3bc7bd4fc3b290446cb3c08e5cfccff8e399588b/utils/util.py) · [Transform configuration](https://github.com/cwlee00/GATE/blob/3bc7bd4fc3b290446cb3c08e5cfccff8e399588b/config/basic.py)

No detector, alignment transform, landmark model or crop-generation recipe for the supplied CLAP file-list pixels was identified in the release. Adience paths explicitly refer to aligned images. The supplied code starts from stored images. Recreating a face box from raw photographs could change both reference neighbors and predictions. Obtain the authors' crop provenance or an exact pixel-equivalent release before claiming a benchmark match. The planned information-preserving crop experiments belong to a separate comparison.

## Integration and deviations

| File | Purpose and comparability |
|---|---|
| `ab/nn/util/gate/model.py` | Authors' single-domain GATE computational graph. The constructor creates its visual encoder locally in place of the original hard-coded CUDA CLIP download and the unconditional import of an absent multi-domain module. |
| `ab/nn/util/gate/clip_visual.py`, `LICENSE-CLIP`, `LICENSE-GATE` | Visual-only excerpt from OpenAI CLIP, upstream license notices retained. CLIP source pin chosen for transparent construction because GATE gives no CLIP commit. The full official checkpoint supplies every learned tensor. [CLIP source](https://github.com/openai/CLIP/blob/a1d071733d7111c9c014f024669f959182114e33/clip/model.py) |
| `ab/nn/nn/GATES.py` | LEMUR Net constructor, strict checkpoint import, embedding extraction, transient labeled reference bank and age output. The bank is rebuilt from the matching fold. Full-checkpoint evaluation is the supported entry point. |
| `ab/nn/transform/gate_eval.py` | Implements the OpenCV file reader and CLIP center-crop transform in source order. |
| `ab/nn/util/gate_clap.py` | Reads the two native CLAP lists in source order, embeds the entire bank and scores test images with k=42. Replaces the one-byte upstream test script. Requires published counts by default. Records input digests, versions, device, wall time, fold and additional metrics. |
| `test/test_gate_s.py` | Preprocessing, rounding, tensor shapes, LEMUR metric, optional checkpoint tests, full synthetic file-list run and independent forward comparison. |

The dedicated evaluator does not call LEMUR's Optuna optimizer or generic loss tracker. Its loader runs sequentially, supports CPU and CUDA and permits smaller inference batches. Float rounding or tied neighbors can vary with device, batch size, kernels and library versions. Training hooks for the generic trainer and GATE-m/u are outside this checkpoint integration. No architecture reduction was applied.

## Repeat the checkpoint evaluation

1. Obtain the GATE-s CLAP artifact named **GATE-s_weight(CLAP)**. Its downloaded contents are directly readable by Torch's weights-only loader. File size **400,779,096 bytes**, measured SHA-256 `dd7f0ab5905db28bc4951435dc08eaf17d871d997835f2970a75a89d5883e822`. The local copy is `out/gate-assets/gate-s-clap.download`. The public folder also lists GATE-m and GATE-u. Single-domain weights for the other Table 1 datasets were unverified. [Authors' folder](https://drive.google.com/drive/folders/1k2u1rX6DbsD-oHcTk-un39AAZma6P9li)
2. Obtain authorized **ChaLearn V1 (2015)** images including train and validation, and the authors' corresponding face crops and header-bearing `CLAP_trainval.txt` and `CLAP_test.txt`. File-list columns used by the code are filename, rater mean, rater standard deviation, subdirectory. Record source/release and file digests. The provider's files pages require sign-in; the GATE commit does not ship images or lists. [Provider](https://chalearnlap.cvc.uab.cat/dataset/18/description/) · [Training files](https://chalearnlap.cvc.uab.cat/dataset/18/data/26/files/) · [Test files](https://chalearnlap.cvc.uab.cat/dataset/18/data/28/files/)
3. Run from the sparse repository root. Set external paths for the four inputs and a new private output directory. Example for a Linux compute node:

```sh
python -m ab.nn.util.gate_clap --checkpoint "$GATE_CLAP_CHECKPOINT" --image-root "$CLAP_ROOT" --trainval "$CLAP_TRAINVAL" --test "$CLAP_TEST" --device cuda --batch-size 100 --output out/clap-eval-01
```

Review the manifest audit and retain the source files used for the reported digests. The runner emits manifest CSV, per-image predictions and summary JSON. For CLAP, compare MAE and ε-error to Table 3, also inspect median, RMSE, exact-match and inclusive CS@5. The formula for ε-error uses the annotators' dispersion. If a perfect match has zero dispersion, the summary reports an undefined aggregate and the affected count. Image counts alone cannot verify correct crops and fold membership.

## Environments and cluster feasibility

The official README specifies Python 3.9, Torch 2.3.0, torchvision 0.18.0, CUDA 11.8 and cuDNN 8.7. The Linux Conda export pins Python 3.9.19, OpenCV 4.10.0.84, NumPy 2.0.1, scikit-learn 1.5.2 and a machine-specific prefix. Fresh upstream training also needs OpenAI CLIP, its ViT-B/16 initialization weights, and imports wandb even with logging disabled. The exported environment does not identify the CLIP revision. The single-domain source imports a missing multi-domain CLIP package, hardcodes GPU visibility to device 3, and the CLAP training branch expects three validation return values where its function returns two. The README references a config YAML while paths are actually in `config/basic.py`. Freshly training for publication needs these issues resolved and verified separately.

Use a separate Linux environment on the university cluster for comparison against the authors' runtime. Start with their environment export, remove the absolute prefix in a private copy, and check dependency resolution, CUDA-driver compatibility and Torch/NumPy tensor interchange on the node. Run the checkpoint smoke and a small batch first. A GPU comparable to the reported RTX 4090 is a reasonable starting allocation for later approved training. Exact memory and runtime requirements are unmeasured. The standalone evaluator imports from the checkout and avoids the LEMUR training package's Python ≥3.10 installation requirement. The original runtime has not been recreated here.

Local smoke environment: Windows, Python 3.12.10, Torch 2.14.1+cu126, torchvision 0.29.1+cu126, NumPy 2.5.4, OpenCV 5.1.0.95, Pillow 13.0. Tests ran on CPU. The machine also exposes an RTX 4060 Laptop GPU. Repository requirements pin Torch 2.9.1 and torchvision 0.24.1. No packages were installed into this environment.

## Verification and remaining evidence

In the initial integration run, all eleven targeted tests passed in 27.445 seconds on CPU, including the optional upstream and checkpoint tests.

Run `python -m unittest discover -s test -p test_age_foundation.py -v` and `python -m unittest discover -s test -p test_gate_s.py -v`. For the checkpoint tests, set `GATE_CLAP_CHECKPOINT` to the downloaded file. For the parity test, also set `GATE_SOURCE` to the pinned official source root and `CLIP_SOURCE` to the folder containing upstream CLIP's `model.py`. Two CPU threads were used locally.

Strict loading and a CPU zero-input forward produced a finite [1,512] embedding. An independent run compared the original forward graph with the adapter on two seeded synthetic RGB inputs, loading the same authors' weights on both sides. Only the original base constructor was replaced for offline CPU initialization, using the upstream CLIP vision class. The maximum observed absolute difference was 9.54×10⁻⁷. An initial bitwise comparison failed. The regression check uses float32 tolerances of 2×10⁻⁶ absolute and 10⁻⁵ relative. The end-to-end smoke test uses 42 generated reference images and one generated query to cover loading, KNN, rounding and export. All these observations are software checks.

The public-input run below establishes performance for an identifiable set of pixels and labels. Confirming an exact reproduction would require evidence tying these inputs to GATE's reference and test files. For later chronological comparison, MORPH II setting C uses a subject-exclusive protocol. AgeDB or FG-NET subject IDs could support a later longitudinal comparison.

### CLAP2015 metadata and CUDA follow-up, 2026-11-29

The original text files are one way to establish the evaluation protocol. An independently sourced index can serve the same purpose if the reference and test membership, label values, folder-to-file mapping and ordering are verified. Crop equivalence is a separate question. The public GATE source history inspected through the pinned commit contains six commits and no CLAP split lists. Both the training and test file pages on the challenge provider's site redirect to a sign-in page. [GATE history](https://github.com/cwlee00/GATE/commits/3bc7bd4fc3b290446cb3c08e5cfccff8e399588b/) · [ChaLearn V1 training files](https://chalearnlap.cvc.uab.cat/dataset/18/data/26/files/) · [test files](https://chalearnlap.cvc.uab.cat/dataset/18/data/28/files/)

MWR publishes a machine-readable CLAP2015 index at commit `200843d4ed52753afdb71d447a0c738ecb71da2c`. The workbook SHA-256 is `0d57440040dfa6ce5af45ad05b8ec815b5c8b481d2f020c0f38a5abc878e7732`. I inspected all rows in Sheet1. Its four columns are `filename`, `age`, `stdv` and `database`. There are 4,691 distinct filenames across 2,476 train, 1,136 validation and 1,079 test records. All age values are integral, span 3–85 years and have positive rater standard deviations. This clarifies MWR's label precision. GATE's count agreement alone leaves its per-image values and crop provenance unresolved. MWR describes MTCNN detection and a face-alignment method in its README. An internal CSV copy for comparison is under Git-ignored `out/gate-assets/mwr-200843d4-metadata/`. [MWR workbook](https://github.com/nhshin-mcl/MWR/blob/200843d4ed52753afdb71d447a0c738ecb71da2c/datalist/clap2015/total_2015.xlsx) · [MWR preprocessing](https://github.com/nhshin-mcl/MWR/blob/200843d4ed52753afdb71d447a0c738ecb71da2c/README.md#preprocessing)

The repository's evaluator also passed an end-to-end CUDA smoke run on an NVIDIA GeForce RTX 4060 Laptop GPU with the verified CLAP checkpoint, batch size 4, seed 999, 42 generated reference images and one generated query. The evaluator reported 6.71 seconds. The fixture deliberately makes all 42 references neighbors and the predicted value matched the hand calculation.

### Full public CLAP2015 evaluation

The DLDL-v2 archive `Align-ChaLearn15.tar.gz` is 33,015,888 bytes, SHA-256 `08fb9e4f6318138f882e6f98d4addec98f1572bed71c994443c6890059bc1fb9`. All 4,691 images decoded to 224×224 RGB-sized color arrays. Every filename and split matched the pinned MWR workbook. We checked all four annotation columns and the row order against the workbook. There were no repeated filenames, byte-identical JPEGs or identical decoded pixel arrays. Identity overlap and near-duplicates remain unmeasured. DLDL-v2 describes its packages as available for academic use. The image archive and per-image outputs are kept outside version control. [DLDL-v2 project](https://csgaobb.github.io/Projects/DLDL-v2.html) · [Academic-use statement](https://github.com/gaobb/DLDL-v2#additional-information) · [Image archive](https://drive.google.com/file/d/17MqLJz8sKUMV_sNrfbMcvF-YLIKCsUWw/view)

We embedded 2,476 training and 1,136 validation images to construct the reference bank. For each of the 1,079 test images, we averaged the apparent ages of its 42 closest reference embeddings and rounded as in the released implementation. Inference used the frozen checkpoint, deterministic preprocessing, seed 999, float32, batch size 16 and two CPU threads. It ran on an RTX 4060 Laptop GPU with the Windows software versions recorded above. The first evaluation took 61.74 seconds, including bank construction and scoring, excluding archive preparation. No hyperparameters were selected using these results.

| Metric | GATE-s paper, CLAP2015 | DLDL-v2 crops + MWR labels |
| --- | ---: | ---: |
| MAE (apparent-age years) | 2.42 | 2.414272 |
| ε-error (unitless) | 0.21 | 0.209791 |
| Median absolute error (years) | — | 2 |
| RMSE (years) | — | 3.312710 |
| Within 1 / 3 / 5 years, inclusive | — | 42.26% / 77.20% / 91.84% |

Independent arithmetic on the exported predictions gave 2,605 total absolute-error years across 1,079 images and 991 predictions within five years. Median, RMSE and ε-error also agreed with the evaluator. The local MAE rounds to 2.41 and differs from the published 2.42 by 0.00573 years. The local ε-error rounds to 0.21. The size of the gaps cannot establish pixel or label equivalence. Possible differences include the initial face crop, annotation precision, list ordering and numerical runtime. The MWR labels used here are integral apparent ages.

To repeat, export the four columns of Sheet1 from the pinned MWR workbook in the original order, including the header. The following conversion, in an environment with openpyxl, produces the exact CSV used locally (SHA-256 `fde2fd074b0c395f355911a8321daf174e13eefbc34abf7e3d081def6164ef18`). Use a fresh output directory each time.

```python
import csv
from openpyxl import load_workbook

book = load_workbook("total_2015.xlsx", read_only=True, data_only=True)
with open("mwr-annotations.csv", "w", newline="", encoding="utf-8") as stream:
    csv.writer(stream).writerows(book["Sheet1"].values)
book.close()
```

```sh
OMP_NUM_THREADS=2 python -m ab.nn.util.gate_dldl_clap --archive "$DLDL_CLAP_ARCHIVE" --annotations "$MWR_CLAP_CSV" --checkpoint "$GATE_CLAP_CHECKPOINT" --device cuda --batch-size 16 --output out/gate-dldl-clap-01
```

The runner verifies the image archive and checkpoint digests, checks each image against its annotated split and preserves annotation order. Each output directory contains `summary.json` with data provenance, software versions and age-group metrics, `manifest.csv` with the complete trainval/test membership, and `predictions.csv` with individual predictions and rater dispersion.

A second independent invocation with the same settings took 62.29 seconds. The two prediction CSVs were byte-identical (SHA-256 `505107ae086ef2e6df34bd7e885c9bc87ad2af995bd4706ae56db45afe28af00`). The manifests also matched byte-for-byte, and the summaries differed only in runtime. To exercise the image-to-annotation regression test, set `DLDL_CLAP_ARCHIVE` and `MWR_CLAP_CSV`, then run `python -m unittest discover -s test -p test_gate_dldl_clap.py -v`.

All 12 targeted tests passed for this evaluation: six Phase 0 tests, five GATE tests including strict checkpoint loading and forward parity with the pinned authors' code, and one integration test covering the 4,691 real archive-to-label mappings.
