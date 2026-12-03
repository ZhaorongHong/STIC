# Data and cache schema

## Source data

- Dataset: [sochastic/PHOEBI](https://huggingface.co/datasets/sochastic/PHOEBI).
- Revision: `1e7fa151c9a105ec210c9d831c046c056cb78e58`.
- License: Creative Commons Attribution 4.0; see `licenses/PHOEBI-DATA-LICENSE`.
- Distribution: approximately 16.13 GB of original files, including Parquet shards containing JPEG bytes.

`tools/download_original_data.py` downloads the pinned revision. Export JPEG images from the original Parquet files using the dataset author's export tooling, preserving manifest paths such as `data/images/bs/00732.jpg`. The image root supplied to the extraction scripts must contain that `data/images/` directory.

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

The DINOv2 checkpoint is restored into `pretrained/`. Its source code is loaded through Torch Hub at the fixed commit documented in the README. This source download requires network access on the first run.

```bash
python src/candidates.py data/splits/splits_lco.json IMAGE_ROOT outputs/candidates --model-cache OMNIPOSE_MODEL_DIRECTORY
python src/features.py data/splits/splits_lco.json data/features/fit/1337/manifest.json IMAGE_ROOT outputs/candidates pretrained outputs/features/1337 --split train
python src/features.py data/splits/splits_lco.json data/features/fit/1337/manifest.json IMAGE_ROOT outputs/candidates pretrained outputs/features/1337 --split val
python src/features.py data/splits/splits_lco.json data/splits/splits_lco.json IMAGE_ROOT outputs/candidates pretrained outputs/test_features/1337 --split test
```

For partitions 1338 and 1339, use the corresponding fitting manifest and `data/splits/repartitions/seed{partition}.json` as the test manifest. The source argument remains `data/splits/splits_lco.json` because it defines candidate-cache indices. Copy the corresponding fitting `manifest.json` alongside regenerated training and validation features. The evaluation entry point also accepts per-partition `test-instances.npz` files as an alternative to shared chunks.

The released caches define the reference features. Changes to segmentation dependencies, numerical precision, illumination correction, interpolation, or candidate ordering can change predictions.

## Integrity

`release_assets.json` records each asset's byte size and SHA-256. `tools/restore_assets.py` verifies these values before extraction and rejects unsafe archive paths. `checksums.sha256` covers source files, manifests, checkpoints, reference outputs, and restored assets. `tools/verify_archive.py` checks the complete distribution.
