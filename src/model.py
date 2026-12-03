"""Cell classification, Tile readout, adaptive fusion, and validation thresholds."""

import numpy as np
from scipy.special import expit
import torch
from torch import nn
from torch.nn import functional as F


WIDTH = 768
CAP = 32

Q = 0.625
NEGATIVE_GAMMA = 4
TRAINING_EPOCHS = 15
HARD_NEGATIVE_WEIGHT = 2.0

TILE_WEIGHT = 0.65
SPARSE_TILE_WEIGHT = 0.90
SPARSE_CANDIDATES = 4

POSITIVE_QUANTILE = 0.05

TRAINING_SEEDS = (1337, 1338, 1339)


def topq_logits(logits, valid, q):
    """Average the largest ceil(q * valid_count) logits independently per class."""
    if not 0 < q <= 1:
        raise ValueError("q must be in (0, 1]")

    # Each class selects its own highest-scoring valid candidates.
    count = (valid.sum(dim=1) * q).ceil().long()

    ordered = (
        logits.masked_fill(~valid[..., None], -torch.inf)
        .sort(dim=1, descending=True)
        .values
    )
    selected = (
        torch.arange(logits.shape[1], device=logits.device)[None, :] < count[:, None]
    )

    return (
        ordered.masked_fill(~selected[..., None], 0).sum(dim=1)
        / count.clamp_min(1)[:, None]
    )


def hard_negative_loss(logits, valid, labels, pair):
    """Suppress absent-class maxima and rank the difficult bs/bt pair."""
    strongest = logits.masked_fill(~valid[..., None], -torch.inf).amax(dim=1)
    has_cells = valid.any(dim=1, keepdim=True)
    strongest = torch.where(has_cells, strongest, 0)
    missing = labels == 0
    missing_valid = missing & has_cells

    suppression = (
        F.softplus(strongest) * missing_valid
    ).sum() / missing_valid.sum().clamp_min(1)
    pair_score = strongest[:, pair]
    pair_missing = missing[:, pair]

    difficult = pair_missing & ~pair_missing.flip(dims=(1,)) & has_cells
    penalty = F.softplus(pair_score - pair_score.flip(dims=(1,)) + 0.25)
    ranking = (penalty * difficult).sum() / difficult.sum().clamp_min(1)
    return 0.35 * ((suppression + ranking) / 2)


def fit_cell_heads(instances, valid, targets, names, q=Q, gamma=NEGATIVE_GAMMA):
    """Fit three independently initialized linear MIL heads on image-level labels."""

    x = torch.from_numpy(instances.astype(np.float32)) * np.sqrt(WIDTH)
    mask = torch.from_numpy(valid)
    labels = torch.from_numpy(targets)
    pair = [names.index("bs"), names.index("bt")]

    eligible = torch.where(mask.any(dim=1))[0]
    if not len(eligible):
        raise ValueError("No valid training candidates")
    heads = []
    for seed in TRAINING_SEEDS:
        generator = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)

        head = nn.Linear(WIDTH, len(names))
        optimizer = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=0.03)
        for _ in range(TRAINING_EPOCHS):
            for rows in eligible[
                torch.randperm(len(eligible), generator=generator)
            ].split(32):
                logits = head(x[rows])
                pooled = topq_logits(logits, mask[rows], q)
                target = labels[rows]
                loss = F.binary_cross_entropy_with_logits(
                    pooled, target, reduction="none"
                )

                weight = target + (1 - target) * pooled.sigmoid().pow(gamma)
                objective = (
                    loss * weight
                ).mean() + HARD_NEGATIVE_WEIGHT * hard_negative_loss(
                    logits, mask[rows], target, pair
                )
                optimizer.zero_grad(set_to_none=True)
                objective.backward()
                optimizer.step()
        heads.append(head.eval())
    return heads


def heads_from_state(states, classes):
    """Restore trained linear classification heads."""
    heads = []
    for state in states:
        head = nn.Linear(WIDTH, classes)
        head.load_state_dict(state)
        heads.append(head.eval())
    return heads


@torch.inference_mode()
def cell_scores(heads, instances, valid, prior, q=Q):
    """Apply Top-q logit pooling, sigmoid, and ensemble averaging."""

    x = torch.from_numpy(instances.astype(np.float32)) * np.sqrt(WIDTH)
    mask = torch.from_numpy(valid)

    values = [topq_logits(head(x), mask, q).sigmoid() for head in heads]

    return np.where(
        valid.any(axis=1)[:, None], torch.stack(values).mean(dim=0).numpy(), prior
    )


def unit_length(x):
    """Normalize vectors along the last axis with a finite zero-vector fallback."""
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


class TileReadout:
    """Fit prototype and contrast directions using training features only."""

    def __init__(self, x, y, combos, names):

        anchors = []
        for column, name in enumerate(names):
            pure = combos == name
            anchors.append(x[pure if pure.any() else y[:, column] > 0].mean(axis=0))
        proto = unit_length(np.stack(anchors))

        groups = np.unique(combos)
        means = np.stack([x[combos == group].mean(axis=0) for group in groups])

        presence = np.stack(
            [y[np.flatnonzero(combos == group)[0]] for group in groups]
        ).astype(np.float64)
        design = presence - presence.mean(axis=0)
        centered = means - means.mean(axis=0)
        contrast = np.linalg.solve(
            design.T @ design + np.eye(design.shape[1]) * 0.5, design.T @ centered
        )
        rescaled = centered * presence.sum(axis=1, keepdims=True)

        by_label = {tuple(labels): i for i, labels in enumerate(presence)}
        for species in range(presence.shape[1]):
            effects = []
            for absent in np.flatnonzero(presence[:, species] == 0):
                labels = presence[absent].copy()
                labels[species] = 1
                present = by_label.get(tuple(labels))
                if present is not None:
                    effects.append(rescaled[present] - rescaled[absent])
            if effects:
                strength = len(effects) / (len(effects) + 2)
                average = np.stack(effects).mean(axis=0)
                contrast[species] = (1 - strength) * contrast[
                    species
                ] + strength * np.linalg.norm(contrast[species]) * unit_length(average)

        residual = x - means[np.searchsorted(groups, combos)]
        covariance = residual.T @ residual / len(residual)
        diagonal = np.trace(covariance) / covariance.shape[0]

        shrinkage = 0.95
        matrix = (1 - shrinkage) * covariance + shrinkage * diagonal * np.eye(
            covariance.shape[0]
        )
        contrast = unit_length(np.linalg.solve(matrix, contrast.T).T.astype(np.float32))
        self.proto, self.contrast = proto, contrast
        projected = self._project(x)
        self.center = projected.mean(axis=0)
        self.scale = projected.std(axis=0).clip(min=1e-5)

    def _project(self, x):
        """Project image features onto the prototype and contrast directions."""
        return np.stack((x @ self.proto.T, x @ self.contrast.T), axis=-1)

    def score(self, x):
        """Return independent class scores using fitted training statistics."""

        standardized = (self._project(x) - self.center) / self.scale
        return expit(0.25 * standardized[..., 0] + 0.75 * standardized[..., 1])


def fuse(
    tile, cell, valid, tile_weight=TILE_WEIGHT, sparse_tile_weight=SPARSE_TILE_WEIGHT
):
    """Increase the Tile contribution for sparse bags; use Tile alone for empty bags."""

    count = valid.sum(axis=1)[:, None]
    alpha = np.where(count <= SPARSE_CANDIDATES, sparse_tile_weight, tile_weight)
    return np.where(count > 0, alpha * tile + (1 - alpha) * cell, tile)


def class_thresholds(scores, labels, quantile=POSITIVE_QUANTILE):
    """Calibrate each threshold at a quantile of positive validation scores."""
    if np.any((labels == 1).sum(axis=0) == 0):
        raise ValueError("Each class needs a positive validation image")

    return np.array(
        [
            np.quantile(score[positive == 1], quantile)
            for score, positive in zip(scores.T, labels.T, strict=True)
        ]
    )
