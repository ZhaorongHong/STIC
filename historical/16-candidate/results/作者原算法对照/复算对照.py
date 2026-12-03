"""Compare original PHOEBI decoders and our fixed models on aligned official test images."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
REPLAY = ROOT / "复跑"
DESCRIPTIONS = (
    ("SimplexUnmix", "A_simplex", "method_a"),
    ("ProtoMatch", "B_proto", "method_b"),
    ("ChannelGroup", "C_channel", "method_c"),
)


def fpr95(truth, scores):
    fpr, recall, _ = roc_curve(truth, scores, drop_intermediate=False)
    levels, first = np.unique(recall, return_index=True)
    return float(np.interp(.95, levels, fpr[first]))


def sample_f1(truth, pred):
    return float(np.mean(2 * (truth & pred).sum(axis=1) / (truth.sum(axis=1) + pred.sum(axis=1))))


def operating_metrics(truth, pred):
    tp = (truth & pred).sum(axis=0)
    fp = (pred & ~truth).sum(axis=0)
    positives = truth.sum(axis=0)
    return {"sample_f1": sample_f1(truth, pred),
            "macro_f1": float(np.mean(2 * tp / np.maximum(positives + tp + fp, 1))),
            "recall": float(tp.sum() / positives.sum()),
            "fixed_fpr": float(fp.sum() / (~truth).sum()),
            "exact_match": float((truth == pred).all(axis=1).mean())}


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    summary, per_class, combinations = [], [], []
    for seed in (1337, 1338, 1339):
        manifest_path = (REPLAY / "下载资料/03_PHOEBI_数据集/splits_lco.json" if seed == 1337 else
                         REPLAY / "实验/PHOEBI_小波KAN/cache/phoebi6-lco-repartitions" / f"seed{seed}.json")
        manifest = json.loads(manifest_path.read_bytes())
        names = manifest["class_names"]
        bt = names.index("bt")
        test = manifest["splits"]["test"]
        test_paths = [r["path"] for r in test]
        truth = np.asarray([r["label"] for r in test]) == 1
        combos = np.asarray([r["combo"] for r in test])
        pure = combos == "bs"
        author_paths = json.loads((HERE / "作者测试行索引" / f"{seed}.json").read_bytes())
        source = {path: i for i, path in enumerate(author_paths)}
        if len(test_paths) != 27000 or len(source) != len(author_paths) or set(source) != set(test_paths):
            raise ValueError(f"Test images differ between methods for {seed}")
        order = [source[p] for p in test_paths]
        author = HERE / "作者预测" / str(seed)
        metadata = json.loads((author / "results.json").read_bytes())
        np.testing.assert_array_equal(metadata["class_names"], names)
        np.testing.assert_array_equal(np.load(author / "test_labels.npy")[order], truth)
        models = []
        for model, key, filename in DESCRIPTIONS:
            record = metadata["methods"][key]
            scores = np.load(author / f"{filename}_test_scores.npy")[order]
            prediction = scores > record["thresholds"]
            published = record["test_heldout_combos"]["per_sample_f1"]
            np.testing.assert_allclose(operating_metrics(truth, prediction)["sample_f1"], published,
                                       rtol=0, atol=1e-12)
            models.append((model, scores, prediction))
        ours = HERE.parent / "全量测试" / str(seed)
        record = json.loads((ours / "baseline.json").read_bytes())
        np.testing.assert_array_equal(record["names"], names)
        with np.load(ours / "baseline.npz") as values:
            np.testing.assert_array_equal(values["test_labels"], truth)
            np.testing.assert_array_equal(values["test_combos"], combos)
            scores = values["test_scores"]
        prediction = np.load(ours / "baseline-native-predicted.npy")
        np.testing.assert_array_equal(prediction, scores > record["native_threshold"])
        np.testing.assert_allclose(operating_metrics(truth, prediction)["sample_f1"],
                                   record["native"]["sample_f1"], rtol=0, atol=1e-12)
        models.append(("Omnipose Top-q", scores, prediction))
        for name, scores, prediction in models:
            fprs = [fpr95(truth[:, i], scores[:, i]) for i in range(len(names))]
            summary.append({
                "partition": seed, "method": name, "images": len(truth),
                **operating_metrics(truth, prediction),
                "macro_fpr95": float(np.mean(fprs)), "bt_fpr95": fprs[bt],
                "bt_true_positive": int((truth[:, bt] & prediction[:, bt]).sum()),
                "bt_positives": int(truth[:, bt].sum()),
                "bt_false_positive": int((~truth[:, bt] & prediction[:, bt]).sum()),
                "bt_negatives": int((~truth[:, bt]).sum()),
                "pure_bs_bt_false_positive": int((pure & prediction[:, bt]).sum()),
                "pure_bs_images": int(pure.sum()),
            })
            for i, species in enumerate(names):
                y, p = truth[:, i], prediction[:, i]
                per_class.append({
                    "partition": seed, "method": name, "species": species,
                    "recall": float(p[y].mean()), "fixed_fpr": float(p[~y].mean()),
                    "fpr95": fprs[i], "positives": int(y.sum()), "negatives": int((~y).sum()),
                })
            for combo in np.unique(combos):
                mask = combos == combo
                y, p = truth[mask], prediction[mask]
                combinations.append({
                    "partition": seed, "method": name, "combination": combo, "images": int(mask.sum()),
                    "sample_f1": sample_f1(y, p), "exact_match": float((y == p).all(axis=1).mean()),
                    "bt_predicted": int(p[:, bt].sum()),
                })

    write(HERE / "逐划分对照.csv", summary)
    write(HERE / "逐类对照.csv", per_class)
    write(HERE / "逐组合对照.csv", combinations)
    averages = []
    for method in dict.fromkeys(r["method"] for r in summary):
        subset = [r for r in summary if r["method"] == method]
        metric_names = ("sample_f1", "macro_f1", "recall", "fixed_fpr", "exact_match", "macro_fpr95", "bt_fpr95")
        averages.append({"method": method, **{metric: float(np.mean([r[metric] for r in subset]))
                                                for metric in metric_names},
                         "sample_f1_std": float(np.std([r["sample_f1"] for r in subset]))})
    write(HERE / "三划分平均.csv", averages)


if __name__ == "__main__":
    main()
