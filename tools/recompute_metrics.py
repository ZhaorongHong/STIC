"""Recompute sample F1 and verify decisions from released reference predictions."""

import json
from pathlib import Path

import numpy as np


def main():
    root = Path(__file__).resolve().parents[1]
    scores = []
    for partition in (1337, 1338, 1339):
        folder = root / "reference" / str(partition)
        with np.load(folder / "predictions.npz", allow_pickle=False) as arrays:
            truth = arrays["test_labels"].astype(bool)
            predicted = arrays["predicted"].astype(bool)
            np.testing.assert_array_equal(
                predicted, arrays["test_scores"] > arrays["thresholds"]
            )
            denominator = truth.sum(1) + predicted.sum(1)
            f1 = np.divide(
                2 * (truth & predicted).sum(1),
                denominator,
                out=np.zeros(len(truth), dtype=float),
                where=denominator != 0,
            ).mean()
        expected = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))[
            "sample_f1"
        ]
        np.testing.assert_allclose(f1, expected, rtol=0, atol=1e-12)
        scores.append(f1)
        print(f"Partition {partition}: {len(truth)} images; sample F1 = {f1:.9%}")
    print(f"Mean sample F1 = {np.mean(scores):.9%}")


if __name__ == "__main__":
    main()
