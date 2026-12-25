"""Evaluate the 32-candidate Top-q model on held-out species combinations."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve
import torch

from model import (
    CAP,
    TRAINING_EPOCHS,
    HARD_NEGATIVE_WEIGHT,
    NEGATIVE_GAMMA,
    POSITIVE_QUANTILE,
    Q,
    SPARSE_TILE_WEIGHT,
    TILE_WEIGHT,
    WIDTH,
    TileReadout,
    cell_scores,
    class_thresholds,
    fit_cell_heads,
    fuse,
    heads_from_state,
)


SEEDS = (1337, 1338, 1339)
CHUNK = 128
PROJECT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT / "data"
RUN_ROOT = PROJECT / "outputs"
FIT_ROOT = DATA_ROOT / "features/fit"
TEST_CACHE = DATA_ROOT / "features/test"
WEIGHT_ROOT = PROJECT / "checkpoints"


def labels(rows):
    """Read multi-hot labels in the manifest class order."""
    return np.asarray([row["label"] for row in rows], dtype=np.float32)


def paths(rows):
    """Read image paths in manifest row order."""
    return np.array([row["path"] for row in rows])


def read_cache(file, rows, *fields):
    """Read feature arrays after checking row alignment and candidate dimensions."""
    with np.load(file, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["paths"], paths(rows))
        values = tuple(data[field] for field in fields)
        if "instances" in fields and data["instances"].shape[1:] != (CAP, WIDTH):
            raise ValueError(
                f"Expected {CAP}-candidate features in {file}; found {data['instances'].shape}"
            )
        return values


def manifest_set(source_path, repartitions):
    """Load official partitions and construct the ordered union of test images."""
    source_bytes = source_path.read_bytes()
    source = json.loads(source_bytes)
    origin = {
        row["path"]: (split, i)
        for split, rows in source["splits"].items()
        for i, row in enumerate(rows)
    }
    targets = {}
    for seed in SEEDS:
        raw = (
            source_bytes
            if seed == 1337
            else (repartitions / f"seed{seed}.json").read_bytes()
        )
        target = json.loads(raw)
        if target["seed"] != seed or target["class_names"] != source["class_names"]:
            raise ValueError(f"Invalid official partition: {seed}")
        targets[seed] = (target, hashlib.sha256(raw).hexdigest())
    union = sorted(
        {
            row["path"]
            for target, _ in targets.values()
            for row in target["splits"]["test"]
        },
        key=origin.__getitem__,
    )
    return targets, union


def read_union(cache, union):
    """Load shared test features in manifest order."""
    vectors = np.empty((len(union), CAP, WIDTH), dtype=np.float16)
    masks = np.empty((len(union), CAP), dtype=bool)
    for start in range(0, len(union), CHUNK):
        end = min(start + CHUNK, len(union))
        with np.load(cache / "chunks" / f"{start:06d}.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["paths"], union[start:end])
            if data["instances"].shape != (end - start, CAP, WIDTH):
                raise ValueError(
                    f"Invalid candidate feature shape in chunk {start:06d}"
                )
            if data["valid"].shape != (end - start, CAP):
                raise ValueError(f"Invalid candidate mask shape in chunk {start:06d}")
            vectors[start:end], masks[start:end] = data["instances"], data["valid"]
    return vectors, masks


def sensitivities(validation, val_labels, test, test_labels, decision):
    """Compute sample F1, macro F1, fixed-threshold recall/FPR, and pooled FPR@95."""
    truth = test_labels == 1
    tp = (decision & truth).sum(axis=0)
    fp = (decision & ~truth).sum(axis=0)
    true_per_image = (decision & truth).sum(axis=1)
    dice_denom = decision.sum(axis=1) + truth.sum(axis=1)

    ranks = np.empty_like(test, dtype=np.float64)
    for i in range(test.shape[1]):
        positive = np.sort(validation[val_labels[:, i] == 1, i])
        ranks[:, i] = np.searchsorted(positive, test[:, i], side="left") / len(positive)
    fpr, recall, _ = roc_curve(truth.ravel(), ranks.ravel(), drop_intermediate=False)
    levels, first = np.unique(recall, return_index=True)
    return {
        "sample_f1": float((2 * true_per_image / dice_denom).mean()),
        "macro_f1": float(np.mean(2 * tp / (decision.sum(axis=0) + truth.sum(axis=0)))),
        "positive_recall": float(tp.sum() / truth.sum()),
        "negative_fpr": float(fp.sum() / (~truth).sum()),
        "fpr95": float(np.interp(0.95, levels, fpr[first])),
    }


def load_inputs(args):
    """Validate input locations and load shared test features."""
    for name in ("source", "repartitions", "fit_root", "cache"):
        path = getattr(args, name)
        if not path.exists():
            raise FileNotFoundError(f"Missing {name} path: {path}")
    if not all(
        (args.cache / str(seed) / "test-grid-tiles.npz").is_file()
        for seed in args.seeds
    ):
        raise FileNotFoundError(f"Full test feature cache is incomplete: {args.cache}")
    targets, union = manifest_set(args.source, args.repartitions)
    mapped = {path: i for i, path in enumerate(union)}
    shared = read_union(args.cache, union) if (args.cache / "chunks").is_dir() else None
    return targets, mapped, shared


def evaluate(args):
    """Evaluate the 32-candidate Top-q model on held-out species combinations."""

    torch.set_num_threads(2)
    variant = args.variant
    print(f"LCO {', '.join(map(str, args.seeds))} · {variant}", flush=True)
    targets, mapped, shared = load_inputs(args)
    overview = []
    for seed, (target, digest) in targets.items():
        if seed not in args.seeds:
            continue
        fit, test_cache = args.fit_root / str(seed), args.cache / str(seed)
        manifest = json.loads((fit / "manifest.json").read_bytes())
        if manifest["manifest_sha256"] != digest:
            raise ValueError(f"Fitting manifest does not match LCO {seed}")
        train, val = (manifest["splits"][part] for part in ("train", "val"))
        test = target["splits"]["test"]
        if {row["combo"] for row in train + val} & {row["combo"] for row in test}:
            raise ValueError(f"Fitting and LCO test combinations overlap: {seed}")
        names = target["class_names"]
        if manifest["class_names"] != names:
            raise ValueError(f"Fitting species order does not match LCO {seed}")
        y_train, y_val, y_test = map(labels, (train, val, test))
        (tile_train,) = read_cache(fit / "train-random-tiles.npz", train, "tiles")
        (tile_val,) = read_cache(fit / "val-grid-tiles.npz", val, "pooled")
        (tile_test,) = read_cache(test_cache / "test-grid-tiles.npz", test, "pooled")
        val_x, val_mask = read_cache(
            fit / "val-instances.npz", val, "instances", "valid"
        )

        count = manifest["previous_train_rows"]
        tile = TileReadout(
            tile_train[:count].mean(axis=1, dtype=np.float32),
            y_train[:count],
            np.array([r["combo"] for r in train[:count]]),
            names,
        )
        q = args.q
        refit = args.refit
        if refit:
            train_x, train_mask = read_cache(
                fit / "train-instances.npz", train, "instances", "valid"
            )
            heads = fit_cell_heads(train_x, train_mask, y_train, names, q, args.gamma)
        else:
            weights = (
                fit / "cell-heads.pt"
                if args.cell_weights is None
                else args.cell_weights / str(seed) / "cell-heads.pt"
            )
            checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
            if checkpoint.get("manifest_sha256", digest) != digest:
                raise ValueError(f"Cell weights use another partition manifest: {seed}")
            if (checkpoint.get("q", Q), checkpoint.get("gamma", NEGATIVE_GAMMA)) != (
                q,
                args.gamma,
            ):
                raise ValueError(
                    "Cell checkpoint q and gamma must match evaluation settings"
                )
            if (
                checkpoint.get("cap") != CAP
                or checkpoint.get("epochs") != TRAINING_EPOCHS
                or checkpoint.get("hard_negative_weight") != HARD_NEGATIVE_WEIGHT
            ):
                raise ValueError(
                    "Checkpoint must use 32 candidates, 15 epochs, and hard-negative weight 2.0."
                )
            states = checkpoint["baseline"]
            heads = heads_from_state(states, len(names))
        prior = y_train.mean(axis=0)
        val_local = cell_scores(heads, val_x, val_mask, prior, q)

        if shared is None:
            test_x, test_mask = read_cache(
                test_cache / "test-instances.npz", test, "instances", "valid"
            )
            order = np.arange(len(test))
        else:
            test_x, all_masks = shared
            order = np.array([mapped[p] for p in paths(test)])
            test_mask = all_masks[order]
        local = []

        for start in range(0, len(test), 512):
            batch = slice(start, start + 512)
            local.append(
                cell_scores(heads, test_x[order[batch]], test_mask[batch], prior, q)
            )
        macro = (tile.score(tile_val), tile.score(tile_test))
        micro = (val_local, np.concatenate(local))

        if variant == "tile-shared":
            calibration, scores = macro
            threshold = np.quantile(calibration[y_val == 1], args.quantile)
            cut = np.full(len(names), threshold)
        elif variant == "cell-only":
            calibration, scores = micro
            cut = class_thresholds(calibration, y_val, args.quantile)
        else:
            calibration, scores = [
                fuse(t, c, mask, args.tile_weight, args.sparse_tile_weight)
                for t, c, mask in zip(macro, micro, (val_mask, test_mask), strict=True)
            ]
            cut = class_thresholds(calibration, y_val, args.quantile)

        decision = scores > cut
        dest = args.output / str(seed)
        dest.mkdir(parents=True, exist_ok=True)
        if refit:
            torch.save(
                {
                    "baseline": [head.state_dict() for head in heads],
                    "q": q,
                    "gamma": args.gamma,
                    "cap": CAP,
                    "epochs": TRAINING_EPOCHS,
                    "hard_negative_weight": HARD_NEGATIVE_WEIGHT,
                    "manifest_sha256": digest,
                },
                dest / "cell-heads.pt",
            )
        np.savez_compressed(
            dest / "predictions.npz",
            paths=paths(test),
            val_scores=calibration,
            val_labels=y_val,
            test_scores=scores,
            test_labels=y_test,
            thresholds=cut,
            predicted=decision,
        )
        report = {
            "partition": seed,
            "variant": variant,
            "images": len(test),
            **sensitivities(calibration, y_val, scores, y_test, decision),
            "exact_match": float(np.all(decision == y_test, axis=1).mean()),
        }
        (dest / "metrics.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        overview.append(report)
        print(report, flush=True)
    with (args.output / "summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=overview[0].keys())
        writer.writeheader()
        writer.writerows(overview)
    return overview


def parse_args(argv=None):
    """Parse evaluation paths and model settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = {
        "source": DATA_ROOT / "splits/splits_lco.json",
        "repartitions": DATA_ROOT / "splits/repartitions",
        "fit_root": FIT_ROOT,
        "cache": TEST_CACHE,
        "output": None,
    }
    for name, default in defaults.items():
        parser.add_argument(name, type=Path, nargs="?", default=default)
    parser.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    parser.add_argument(
        "--variant", choices=("full", "tile-shared", "cell-only"), default="full",
        help="Evaluate full fusion, the Tile branch with one shared threshold, or the Cell branch.",
    )
    parser.add_argument(
        "--cell-weights",
        type=Path,
        default=WEIGHT_ROOT,
        help="Directory with Cell checkpoints from train.py.",
    )
    parser.add_argument(
        "--refit",
        action="store_true",
        help="Refit Cell heads on the released training features.",
    )
    parser.add_argument("--q", type=float, default=Q)
    parser.add_argument("--gamma", type=float, default=NEGATIVE_GAMMA)
    parser.add_argument("--tile-weight", type=float, default=TILE_WEIGHT)
    parser.add_argument("--sparse-tile-weight", type=float, default=SPARSE_TILE_WEIGHT)
    parser.add_argument("--quantile", type=float, default=POSITIVE_QUANTILE)
    args = parser.parse_args(argv)
    if args.output is None:
        directory = "evaluation" if args.variant == "full" else args.variant
        args.output = RUN_ROOT / directory
    if not all(
        0 <= value <= 1
        for value in (args.tile_weight, args.sparse_tile_weight, args.quantile)
    ):
        parser.error("Fusion weights and quantile must be in [0, 1]")
    if not 0 < args.q <= 1 or args.gamma < 0:
        parser.error("q must be in (0, 1] and gamma must be nonnegative")
    if (
        not args.refit
        and args.cell_weights is None
        and (args.q != Q or args.gamma != NEGATIVE_GAMMA)
    ):
        parser.error(
            "Changing training settings requires --refit or matching --cell-weights"
        )
    return args


if __name__ == "__main__":
    evaluate(parse_args())
