"""Train the Cell heads from cached 32-candidate features with a frozen encoder."""

import argparse
import json
from pathlib import Path

import torch

from evaluate import FIT_ROOT, RUN_ROOT, SEEDS, labels, read_cache
from model import (
    CAP,
    TRAINING_EPOCHS,
    HARD_NEGATIVE_WEIGHT,
    NEGATIVE_GAMMA,
    Q,
    fit_cell_heads,
)


def main():
    """Train and save three initialization heads for each selected data partition."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-root", type=Path, default=FIT_ROOT)
    parser.add_argument("--output", type=Path, default=RUN_ROOT / "training")
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--q", type=float, default=Q)
    parser.add_argument("--gamma", type=float, default=NEGATIVE_GAMMA)
    args = parser.parse_args()
    if not 0 < args.q <= 1 or args.gamma < 0:
        parser.error("q must be in (0, 1] and gamma must be nonnegative")

    torch.set_num_threads(2)

    for seed in args.seeds:
        fit = args.fit_root / str(seed)
        dest = args.output / str(seed)
        manifest = json.loads((fit / "manifest.json").read_bytes())
        train = manifest["splits"]["train"]

        x, mask = read_cache(fit / "train-instances.npz", train, "instances", "valid")
        heads = fit_cell_heads(
            x, mask, labels(train), manifest["class_names"], args.q, args.gamma
        )
        dest.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "baseline": [head.state_dict() for head in heads],
                "q": args.q,
                "gamma": args.gamma,
                "cap": CAP,
                "epochs": TRAINING_EPOCHS,
                "hard_negative_weight": HARD_NEGATIVE_WEIGHT,
                "manifest_sha256": manifest["manifest_sha256"],
            },
            dest / "cell-heads.pt",
        )
        print(dest / "cell-heads.pt", flush=True)


if __name__ == "__main__":
    main()
