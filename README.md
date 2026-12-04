# PhaseCoRead

Reproducible code and evaluation data for multi-label bacterial recognition in phase-contrast microscopy under leave-combination-out (LCO) evaluation.

The method combines an Omnipose-guided Cell branch with a regular-grid Tile branch. Both use frozen DINOv2 ViT-B/14 features. Class-specific Top-q pooling produces Cell scores; candidate-count-dependent fusion combines the branches, and class-specific thresholds are calibrated on validation images.

## Installation

Python 3.10 is recommended. Create an isolated environment and install the reference dependencies:

```bash
git clone https://github.com/ZhaorongHong/PhaseCoRead.git
cd PhaseCoRead
python -m pip install -r requirements.txt
```

CPU execution is sufficient for training and evaluation from cached features. Image feature extraction supports CUDA. Candidate generation additionally requires an Omnipose environment providing `cellpose_omni` and the `bact_phase_omnitorch_0` model weights.

## Evaluation data

Download all seven assets from the [v1.0.0 release](https://github.com/ZhaorongHong/PhaseCoRead/releases/tag/v1.0.0) using the authenticated GitHub CLI, then verify and extract them:

```bash
gh release download v1.0.0 --repo ZhaorongHong/PhaseCoRead --dir release_assets
python tools/restore_assets.py release_assets
python tools/verify_archive.py
```

The release contains fitting features, shared full-test features, and the DINOv2 pretrained checkpoint. Split manifests, trained Cell heads, and reference predictions are versioned with the source. Paths are relative to the repository root; no server configuration is required.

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

## Matched controls

Run the matched ProtoMatch baseline and the Top-q versus mean-pooling refits using the restored feature caches:

```bash
python src/run_controls.py --source data/splits/splits_lco.json --repartitions data/splits/repartitions --fit data/features/fit --cache data/features/test --output outputs/matched_controls
```

| Configuration | 1337 F1 (%) | 1338 F1 (%) | 1339 F1 (%) | Mean F1 (%) |
| --- | ---: | ---: | ---: | ---: |
| PhaseCoRead, refitted Top-q pooling | 74.81 | 65.19 | 72.34 | 70.78 |
| PhaseCoRead, refitted mean pooling | 73.50 | 64.87 | 72.64 | 70.33 |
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
