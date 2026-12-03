# Evaluation protocol

## Data partitions

The six-class PHOEBI task uses the ordered labels `bs`, `bt`, `fj`, `ka`, `mx`, and `pf`. Each of the three LCO partitions contains 744 Cell training images, 186 validation images, and 27,000 test images from nine held-out species combinations. The Tile readout uses the first 248 training rows, as recorded by `previous_train_rows` in each fitting manifest. Training and validation combinations are disjoint from the corresponding test combinations.

The three test partitions contain 81,000 partition-specific records and 57,000 distinct images. They overlap and must not be treated as independent image samples. Labels describe the culture combination at image level; they do not establish the identity or visibility of individual segmented cells. The test partitions were examined repeatedly during method development, so the reported results are exploratory evaluations rather than independent blinded confirmation.

## Model settings

| Setting | Value |
| --- | --- |
| Frozen encoder | DINOv2 ViT-B/14, 768 features |
| Candidate cap | 32 |
| Cell crop size | 112-224 pixels, resized to 224 x 224 |
| Class-specific Top-q fraction | 0.625 |
| Cell head initialization seeds | 1337, 1338, 1339 |
| Training epochs | 15 |
| Optimizer | AdamW |
| Learning rate | 0.003 |
| Weight decay | 0.03 |
| Batch size | 32 |
| Negative loss exponent | 4 |
| Hard-negative loss multiplier | 2.0 |
| Training tiles | 16 seeded random crops per image |
| Validation/test tiles | 4 x 4 regular grid |
| Tile prototype/contrast weights | 0.25 / 0.75 |
| Default Tile fusion weight | 0.65 |
| Tile weight for 1-4 valid candidates | 0.90 |
| Empty-candidate prediction | Tile branch only |
| Validation positive-score quantile | 0.05 per class |
| Torch CPU threads | 2 |

Top-q pooling averages the largest `ceil(q * valid_candidate_count)` logits separately for each class. Sigmoid is applied after logit pooling; the three heads are then averaged. Invalid candidates are masked. Candidate group 2 is removed after the spatial candidate cap is applied, so the effective bag size may be below 32.

Fusion scores are compared strictly against class-specific thresholds: `score > threshold`. Thresholds are computed exclusively from validation-positive scores and remain fixed during test evaluation.

## Metrics

- **Sample F1:** compute `2 TP / (number of predicted positives + number of true positives)` for each image, then average over images.
- **Macro F1:** compute F1 for each species and average over the six species.
- **Positive recall / negative FPR:** pool the image-class decisions at the fixed validation thresholds.
- **Pooled FPR@95:** convert each class score to its rank among validation-positive scores, pool the image-class pairs, and interpolate the pooled ROC at 95% sensitivity. This differs from fixed-threshold negative FPR and from averaging six class-specific FPR@95 values.

## Reference environment

The reference server used Python 3.10.20, NumPy 1.26.4, Torch 2.5.1 with CUDA 12.4, SciPy 1.15.3, scikit-learn 1.7.2, and OpenCV 4.11.0. Core package versions are pinned in `requirements.txt`. Omnipose segmentation and DINOv2 feature extraction require their additional runtime dependencies.

Verification under Windows with Python 3.13.13 and Torch 2.12.1 reproduced all three partitions' reference decisions, with a maximum absolute continuous-score difference of approximately 1.29e-6. Retraining is not bitwise identical across environments. Cached-feature evaluation does not constitute a rerun of segmentation or image encoding.
