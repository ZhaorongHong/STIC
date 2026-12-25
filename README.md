# STIC

Official implementation of **STIC** (Segmentation-Based Top-q Pooling with Image-Tile Fusion and Class-Specific Thresholding), the method used in our paper for multi-label bacterial recognition in phase-contrast microscopy. STIC combines a regular-grid tile branch with an Omnipose-guided cell branch and evaluates them under the PHOEBI leave-combination-out protocol.

![STIC architecture showing the shared DINOv2 encoder, cell and tile branches, and the final class-specific decisions](docs/architecture.png)

*STIC architecture. The example phase-contrast image is from [PHOEBI](https://huggingface.co/datasets/sochastic/PHOEBI).*

## Setup

```bash
git clone https://github.com/ZhaorongHong/STIC.git
cd STIC
python -m pip install -r requirements.txt
```

See the [training guide](docs/data.md) to obtain PHOEBI and the upstream pretrained backbones, generate features, and train and evaluate STIC using the paper's data splits.

## Code

| Entry point | Purpose |
| --- | --- |
| [`src/candidates.py`](src/candidates.py) | Segment images and select candidate windows |
| [`src/features.py`](src/features.py) | Encode grid tiles and cell windows with frozen DINOv2 |
| [`src/model.py`](src/model.py) | Implement the two branch scores, Top-q pooling, fusion, and thresholds |
| [`src/train.py`](src/train.py) | Train the cell classification heads from extracted features |
| [`src/evaluate.py`](src/evaluate.py) | Fit the tile readout, calibrate validation thresholds, and evaluate held-out combinations |

The [evaluation protocol](docs/protocol.md) documents the model settings and metrics. See the paper for experiments and results.
