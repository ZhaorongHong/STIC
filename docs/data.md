# Data and cache schema

## Source data

- Dataset: [sochastic/PHOEBI](https://huggingface.co/datasets/sochastic/PHOEBI).
- Revision: `1e7fa151c9a105ec210c9d831c046c056cb78e58`.
- License: Creative Commons Attribution 4.0; see `licenses/PHOEBI-DATA-LICENSE`.
- Distribution: approximately 16.13 GB of original files, including Parquet shards containing JPEG bytes.

Accept the dataset conditions at Hugging Face and authenticate with `hf auth login`. Run the [PHOEBI dataset exporter](https://github.com/eternal-f1ame/phoebi/blob/main/tools/fetch_dataset.py) from a separate checkout to download the pinned revision and write the original JPEGs:

```bash
python -m pip install huggingface_hub pyarrow
python tools/fetch_dataset.py --revision 1e7fa151c9a105ec210c9d831c046c056cb78e58 --subset phoebi6
```

The PHOEBI checkout is `IMAGE_ROOT` in the STIC commands below. It contains paths such as `data/images/bs/00732.jpg`. Use the split manifests already included in STIC.

## Feature caches

All NPZ arrays are loaded without pickle. The `paths` array defines the exact row order and is checked against the corresponding manifest.

| File | Arrays |
| --- | --- |
| `data/features/fit/{partition}/train-instances.npz` | `paths`, `instances [744,32,768]`, `valid [744,32]` |
| `data/features/fit/{partition}/val-instances.npz` | `paths`, `instances [186,32,768]`, `valid [186,32]` |
| `data/features/fit/{partition}/train-random-tiles.npz` | `paths`, `tiles [744,16,768]`, `positions [744,16,2]` |
| `data/features/fit/{partition}/val-grid-tiles.npz` | `paths`, `pooled [186,768]` |
| `data/features/test/{partition}/test-grid-tiles.npz` | `paths`, `pooled [27000,768]` |
| `data/features/test/chunks/{offset:06d}.npz` | `paths`, `instances [N,32,768]`, `valid [N,32]`; at most 128 images per chunk |

Candidate and random-Tile embeddings are float16. Pooled grid features are float32. Shared candidate chunks cover 57,000 unique test images in source-manifest order. Partitions must be aligned by image path; sorting filenames independently changes the reference alignment.

`manifest_sha256` in each fitting manifest and checkpoint refers to the byte-exact source partition JSON. Partition files are preserved without reformatting. Fitting manifests contain only metadata required for alignment and reproduction.

## Extracting features from images

For candidate generation, use an Omnipose environment that provides `cellpose_omni` and the `bact_phase_omnitorch_0` weights. For feature extraction, download the [DINOv2 ViT-B/14 backbone without registers](https://github.com/facebookresearch/dinov2#pretrained-models) and save it as `pretrained/dinov2_vitb14_pretrain.pth`. The encoder code is loaded via Torch Hub from commit `7764ea0f912e53c92e82eb78a2a1631e92725fc8` on first use.

From the STIC checkout, generate the candidate cache once using the Omnipose environment:

```bash
python src/candidates.py data/splits/splits_lco.json IMAGE_ROOT outputs/candidates --model-cache OMNIPOSE_MODEL_DIRECTORY
```

Switch to the STIC environment from [Setup](../README.md#setup). Set `IMAGE_ROOT` to the actual path of the PHOEBI checkout, then run this Bash example for all three paper partitions:

```bash
IMAGE_ROOT=/path/to/phoebi
SOURCE=data/splits/splits_lco.json
for seed in 1337 1338 1339; do
    FIT=data/features/fit/$seed
    TEST_MANIFEST=$SOURCE
    if [ "$seed" != 1337 ]; then
        TEST_MANIFEST=data/splits/repartitions/seed$seed.json
    fi
    for split in train val; do
        python src/features.py "$SOURCE" "$FIT/manifest.json" "$IMAGE_ROOT" outputs/candidates pretrained "$FIT" --split "$split" || exit 1
    done
    python src/features.py "$SOURCE" "$TEST_MANIFEST" "$IMAGE_ROOT" outputs/candidates pretrained "data/features/test/$seed" --split test || exit 1
done
```

The source argument defines candidate-cache indices for all three partitions. Feature extraction defaults to `cuda:0` and also accepts `--device cpu`. Changes to segmentation dependencies or numerical precision can affect predictions.

## Training and evaluation

```bash
python src/train.py
python src/evaluate.py --cell-weights outputs/training
```

Both commands accept `--seeds 1337`, `--seeds 1338`, or `--seeds 1339` to run one partition. Training writes three independently initialized Cell heads per partition to `outputs/training/`. Evaluation fits the Tile readout from training features, calibrates class thresholds on validation images, and writes test predictions and metrics to `outputs/evaluation/`.

For the module ablations, add `--variant tile-shared` or `--variant cell-only` to the evaluation command. To refit and evaluate the mean-pooling control in a separate output folder, run:

```bash
python src/evaluate.py data/splits/splits_lco.json data/splits/repartitions data/features/fit data/features/test outputs/mean_pool_refit --refit --q 1
```
