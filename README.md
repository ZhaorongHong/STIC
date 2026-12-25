# STIC

Reproducible code and evaluation data for multi-label bacterial recognition in phase-contrast microscopy under leave-combination-out (LCO) evaluation.

STIC (Segmentation-Based Top-q Pooling with Image-Tile Fusion and Class-Specific Thresholding) combines an Omnipose-guided Cell branch with a regular-grid Tile branch. Both use a frozen DINOv2 ViT-B/14 encoder.

## Full model used in the manuscript

| Component | Reference configuration |
| --- | --- |
| Tile branch | 16 grid tiles at inference. Average their normalized embeddings, then combine standardized prototype and contrast scores with weights 0.25 and 0.75. |
| Cell branch | Up to 32 candidate windows. Each of three independently trained linear heads keeps the highest 62.5% of valid candidate logits per species, rounded up. Average the selected logits, apply sigmoid, then average the three heads' image scores. |
| Fusion | Tile weight is 1.00 with zero valid candidates, 0.90 with 1–4, and 0.65 with at least 5. The Cell branch receives the remaining weight. |
| Decision | Each species uses its own validation threshold, set at the fifth percentile of its positive validation scores. |

The implementation is in [`src/model.py`](src/model.py). [`src/evaluate.py`](src/evaluate.py) runs the full model by default.

## Installation

Python 3.10 is recommended. Create an isolated environment and install the reference dependencies:

```bash
git clone https://github.com/ZhaorongHong/STIC.git
cd STIC
python -m pip install -r requirements.txt
```

CPU execution is sufficient for training and evaluation from cached features. Image feature extraction supports CUDA. Candidate generation additionally requires an Omnipose environment providing `cellpose_omni` and the `bact_phase_omnitorch_0` model weights.

## Evaluation data

The repository includes split manifests, trained Cell heads, and reference predictions. You can recompute sample F1 directly from those predictions with `python tools/recompute_metrics.py`.

To rerun the model from cached features, place the seven project archives listed in [`release_assets.json`](release_assets.json) in `release_assets/`. The archives are currently held outside GitHub. Verify and extract them with:

```bash
python tools/restore_assets.py release_assets
python tools/verify_archive.py
```

The archives contain fitting features, shared full-test features, and the DINOv2 pretrained checkpoint. Paths are relative to the repository root.

## Reproduction

Evaluate the released heads on all three LCO partitions:

```bash
python src/evaluate.py
```

Recompute sample F1 directly from the reference predictions:

```bash
python tools/recompute_metrics.py
```

Retrain the classification heads, then evaluate the new checkpoints:

```bash
python src/train.py
python src/evaluate.py --cell-weights outputs/training
```

Training and evaluation accept `--seeds 1337`, `--seeds 1338`, or `--seeds 1339` to select a data partition. Each partition contains three independently initialized Cell heads. Evaluation writes `predictions.npz`, `metrics.json`, and `summary.csv` to `outputs/evaluation/`. Run either entry point with `--help` for custom paths and settings.

## Reference results

| LCO partition | Test images | Sample F1 (%) | Pooled FPR@95 (%) |
| --- | ---: | ---: | ---: |
| 1337 | 27,000 | 74.813629 | 44.799746 |
| 1338 | 27,000 | 65.194589 | 85.940764 |
| 1339 | 27,000 | 72.344731 | 54.784231 |
| Mean | - | 70.784317 | 61.841580 |

Metric definitions and the evaluation protocol are provided in [docs/protocol.md](docs/protocol.md). Floating-point differences across platforms can affect continuous scores and retraining. The released heads and feature caches define the reference computation.

## Module ablation

The manuscript reports four configurations on the same three LCO test partitions.

| Configuration | 1337 F1 (%) | 1338 F1 (%) | 1339 F1 (%) | Mean F1 (%) |
| --- | ---: | ---: | ---: | ---: |
| Tile only, shared threshold | 66.66 | 68.10 | 70.68 | 68.48 |
| Cell only, Top-q, class-specific thresholds | 70.82 | 66.60 | 69.31 | 68.91 |
| Both branches, refitted mean pooling, class-specific thresholds | 73.50 | 64.87 | 72.64 | 70.33 |
| Full STIC, Top-q, class-specific thresholds | 74.81 | 65.19 | 72.34 | 70.78 |

```bash
python src/evaluate.py --variant tile-shared
python src/evaluate.py --variant cell-only
python src/evaluate.py data/splits/splits_lco.json data/splits/repartitions data/features/fit data/features/test outputs/mean_pool_refit --refit --q 1
python src/evaluate.py
```

The shared Tile threshold is the fifth percentile of pooled validation-positive scores across species. Cell-only evaluation uses the training prevalence for images without valid candidates. The two fused configurations each calibrate thresholds on their own validation fusion scores. Verified server results for the mean-pooling refit are in [the matched-control archive](reference/matched_controls/).

The table reports the archived results. A local Windows rerun reproduced all published full-system decisions and gave 70.83% and 66.61% for the Cell-only rows in partitions 1337 and 1338, compared with the archived 70.82% and 66.60%.

## Matched controls

Run the matched ProtoMatch baseline and the Top-q versus mean-pooling refits using the restored feature caches:

```bash
python src/run_controls.py --source data/splits/splits_lco.json --repartitions data/splits/repartitions --fit data/features/fit --cache data/features/test --output outputs/matched_controls
```

| Configuration | 1337 F1 (%) | 1338 F1 (%) | 1339 F1 (%) | Mean F1 (%) |
| --- | ---: | ---: | ---: | ---: |
| STIC, refitted Top-q pooling | 74.81 | 65.19 | 72.34 | 70.78 |
| STIC, refitted mean pooling | 73.50 | 64.87 | 72.64 | 70.33 |
| Matched ProtoMatch | 65.87 | 69.07 | 67.54 | 67.49 |

Each partition uses the same frozen encoder and validation threshold rule across configurations, with 744 fitting images available, 186 validation images, and 27,000 test images. Both pooling variants retain the fixed 248-image Tile fit and refit three Cell heads on the 744-image pool. Matched ProtoMatch fits class prototypes from the 744-image pool and scores each image by averaging tile-wise cosine similarities.

[Matched-control results](reference/matched_controls/) include summary metrics, per-combination F1 differences, paired bootstrap intervals, and run provenance. The intervals resample the nine held-out combinations within each partition and condition on the fitted models and thresholds. `macro_fpr95` averages class-specific FPR@95 values. The archived per-model outputs additionally report the pooled `fpr95` where applicable. Use the pinned NumPy version to reproduce the validation threshold interpolation.

`reference/matched_controls/verified_results.tar.gz` contains the server-run predictions, validation scores, thresholds, refitted Cell heads, and run log. Extract it into a separate output directory to inspect individual runs.

## Repository structure

```text
src/                  Candidate generation, feature extraction, training, and evaluation
checkpoints/          Released Cell heads for the three LCO partitions
data/splits/          Source partitions and repartition manifests
data/features/        Fitting and shared test caches restored from the release
pretrained/           DINOv2 checkpoint restored from the release
reference/            Reference predictions, metrics, and summary
tools/                Data restoration, integrity checks, and metric recomputation
docs/                 Data description and evaluation protocol
licenses/             Upstream license notices
```

## Original images and feature extraction

The original [PHOEBI dataset](https://huggingface.co/datasets/sochastic/PHOEBI) is distributed by its authors under CC BY 4.0. The source revision used here is `1e7fa151c9a105ec210c9d831c046c056cb78e58`. Raw image data are retrieved from this pinned upstream revision rather than duplicated in the release:

```bash
python -m pip install huggingface_hub
python tools/download_original_data.py --output original_data
```

See [docs/data.md](docs/data.md) for cache schemas and image extraction commands. The DINOv2 source is loaded from the pinned commit `7764ea0f912e53c92e82eb78a2a1631e92725fc8` on first use. Upstream licenses are preserved in `licenses/`.
