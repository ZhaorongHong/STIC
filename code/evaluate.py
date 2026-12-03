"""评估锁定的32窗口Top-62.5%双分支模型。

入口：python evaluate.py。输入为已对齐的特征、划分清单和Cell权重。
每个划分单独拟合Tile读出、在验证集校准阈值，最后计算测试指标。
输出 predictions.npz、metrics.json，以及三划分汇总 summary.csv。
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve
import torch

from model import (
    CAP, TRAINING_EPOCHS, HARD_NEGATIVE_WEIGHT, NEGATIVE_GAMMA, POSITIVE_QUANTILE, Q, SPARSE_TILE_WEIGHT, TILE_WEIGHT, WIDTH,
    TileReadout, cell_scores, class_thresholds, fit_cell_heads, fuse, heads_from_state,
)


# 三个划分的训练数据与测试留出组合分别读取。
SEEDS = (1337, 1338, 1339)
CHUNK = 128
PROJECT = Path(__file__).resolve().parent.parent
ARCHIVE = PROJECT / "复跑"
RUN_ROOT = PROJECT / "运行输出/锁定版32窗口Top62.5"
FIT_ROOT = ARCHIVE / "锁定版32窗口/拟合缓存"
TEST_CACHE = ARCHIVE / "锁定版32窗口/全量测试缓存"
WEIGHT_ROOT = Path(__file__).resolve().parent / "weights"

def labels(rows):
    """清单中的六维0/1图像标签，按class_names顺序转为训练用float32。"""
    return np.asarray([row["label"] for row in rows], dtype=np.float32)


def paths(rows):
    """取清单路径，作为特征逐行对齐的唯一标识，不能按文件名重新排序。"""
    return np.array([row["path"] for row in rows])


def read_cache(file, rows, *fields):
    """检查缓存逐行对应的图像路径，再按指定顺序返回数组。"""
    with np.load(file, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["paths"], paths(rows))
        values = tuple(data[field] for field in fields)
        if "instances" in fields and data["instances"].shape[1:] != (CAP, WIDTH):
            raise ValueError(f"需要{CAP}窗口特征缓存：{file}，实际形状为{data['instances'].shape}")
        return values


def manifest_set(source_path, repartitions):
    """读取正式划分和清单哈希，把跨划分测试图按原数据顺序合并去重。"""
    source_bytes = source_path.read_bytes()
    source = json.loads(source_bytes)
    origin = {row["path"]: (split, i) for split, rows in source["splits"].items() for i, row in enumerate(rows)}
    targets = {}
    for seed in SEEDS:
        raw = source_bytes if seed == 1337 else (repartitions / f"seed{seed}.json").read_bytes()
        target = json.loads(raw)
        if target["seed"] != seed or target["class_names"] != source["class_names"]:
            raise ValueError(f"Invalid official partition: {seed}")
        targets[seed] = (target, hashlib.sha256(raw).hexdigest())
    union = sorted({row["path"] for target, _ in targets.values() for row in target["splits"]["test"]},
                   key=origin.__getitem__)
    return targets, union


def read_union(cache, union):
    """按分片顺序读取公共 Cell 特征，同一测试图只缓存一次。"""
    vectors = np.empty((len(union), CAP, WIDTH), dtype=np.float16)
    masks = np.empty((len(union), CAP), dtype=bool)
    for start in range(0, len(union), CHUNK):
        end = min(start + CHUNK, len(union))
        with np.load(cache / "chunks" / f"{start:06d}.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["paths"], union[start:end])
            vectors[start:end], masks[start:end] = data["instances"], data["valid"]
    return vectors, masks


def sensitivities(validation, val_labels, test, test_labels, decision):
    """统计逐图F1、宏F1、固定阈值召回/误报及验证排名ROC的FPR@95。

    输入分数和标签均为[N, 6]；decision为六类独立阈值判决后的布尔值。
    逐图F1先计算每张图的2TP/(预测阳性数+真实阳性数)，再对图像平均。
    固定召回/误报汇总所有图像－类别对，不能与逐类宏平均混淆。
    """
    truth = test_labels == 1
    tp = (decision & truth).sum(axis=0)
    fp = (decision & ~truth).sum(axis=0)
    true_per_image = (decision & truth).sum(axis=1)
    dice_denom = decision.sum(axis=1) + truth.sum(axis=1)
    # FPR@95 使用按类换算的验证阳性排名，再汇总图像－类别对做 ROC。
    # 这与按当前运行阈值得到的固定阈值误报率是两种指标。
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
        "fpr95": float(np.interp(.95, levels, fpr[first])),
    }


def load_inputs(args):
    """先检查输入齐全，再建立三划分公共测试特征的路径索引。"""
    for name in ("source", "repartitions", "fit_root", "cache"):
        path = getattr(args, name)
        if not path.exists():
            raise FileNotFoundError(f"{name} 路径不存在：{path}")
    if not all((args.cache / str(seed) / "test-grid-tiles.npz").is_file() for seed in args.seeds):
        raise FileNotFoundError(f"全量特征缓存尚未就绪：{args.cache}")
    targets, union = manifest_set(args.source, args.repartitions)
    mapped = {path: i for i, path in enumerate(union)}
    shared = read_union(args.cache, union) if (args.cache / "chunks").is_dir() else None
    return targets, mapped, shared


def evaluate(args):
    """按正式划分独立拟合、校准、测试，保持锁定版计算顺序。"""
    # CPU线程数会影响浮点累加；保持2线程以对齐已验证的参考结果。
    torch.set_num_threads(2)
    print(f"LCO {', '.join(map(str, args.seeds))} · full", flush=True)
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
        if {row["combo"] for row in train+val} & {row["combo"] for row in test}:
            raise ValueError(f"Fitting and LCO test combinations overlap: {seed}")
        names = target["class_names"]
        if manifest["class_names"] != names:
            raise ValueError(f"Fitting species order does not match LCO {seed}")
        y_train, y_val, y_test = map(labels, (train, val, test))
        tile_train, = read_cache(fit / "train-random-tiles.npz", train, "tiles")
        tile_val, = read_cache(fit / "val-grid-tiles.npz", val, "pooled")
        tile_test, = read_cache(test_cache / "test-grid-tiles.npz", test, "pooled")
        val_x, val_mask = read_cache(fit / "val-instances.npz", val, "instances", "valid")
        # 保留归档定义的 Tile 原型训练子集；Cell 使用完整拟合缓存。
        count = manifest["previous_train_rows"]
        tile = TileReadout(tile_train[:count].mean(axis=1, dtype=np.float32), y_train[:count],
                           np.array([r["combo"] for r in train[:count]]), names)
        q = args.q
        refit = args.refit
        if refit:
            train_x, train_mask = read_cache(fit / "train-instances.npz", train, "instances", "valid")
            heads = fit_cell_heads(train_x, train_mask, y_train, names, q, args.gamma)
        else:
            weights = fit / "cell-heads.pt" if args.cell_weights is None else args.cell_weights / str(seed) / "cell-heads.pt"
            checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
            if checkpoint.get("manifest_sha256", digest) != digest:
                raise ValueError(f"Cell weights use another partition manifest: {seed}")
            if (checkpoint.get("q", Q), checkpoint.get("gamma", NEGATIVE_GAMMA)) != (q, args.gamma):
                raise ValueError("Cell checkpoint q and gamma must match evaluation settings")
            if checkpoint.get("cap") != CAP or checkpoint.get("epochs") != TRAINING_EPOCHS or checkpoint.get("hard_negative_weight") != HARD_NEGATIVE_WEIGHT:
                raise ValueError("权重必须对应32窗口、15轮、困难负例2倍的锁定版，请运行train.py或使用随包权重")
            states = checkpoint["baseline"]
            heads = heads_from_state(states, len(names))
        prior = y_train.mean(axis=0)
        val_local = cell_scores(heads, val_x, val_mask, prior, q)
        # 兼容按划分单独保存的旧缓存，也可从公共缓存按图像路径取行。
        if shared is None:
            test_x, test_mask = read_cache(test_cache / "test-instances.npz", test, "instances", "valid")
            order = np.arange(len(test))
        else:
            test_x, all_masks = shared
            order = np.array([mapped[p] for p in paths(test)])
            test_mask = all_masks[order]
        local = []
        # 每批最多 512 张，避免一次复制完整测试集的 Cell 特征。
        for start in range(0, len(test), 512):
            batch = slice(start, start+512)
            local.append(cell_scores(heads, test_x[order[batch]], test_mask[batch], prior, q))
        macro = (tile.score(tile_val), tile.score(tile_test))
        micro = (val_local, np.concatenate(local))
        # 两支均为[图像数, 六类]连续分数。先融合，再用验证集阈值判决。
        # 稀疏候选时提高Tile权重；零候选时完全使用Tile，不引入Cell先验。
        calibration, scores = [fuse(t, c, mask, args.tile_weight, args.sparse_tile_weight)
                               for t, c, mask in zip(macro, micro, (val_mask, test_mask), strict=True)]
        # 只用验证阳性图像拟合六个阈值，不能用测试标签调阈值。
        cut = class_thresholds(calibration, y_val, args.quantile)
        # 每类独立判决，可以同一张图报多个菌种；等于阈值按阴性处理。
        decision = scores > cut
        dest = args.output / str(seed)
        dest.mkdir(parents=True, exist_ok=True)
        if refit:
            torch.save({"baseline": [head.state_dict() for head in heads], "q": q, "gamma": args.gamma,
                        "cap": CAP, "epochs": TRAINING_EPOCHS, "hard_negative_weight": HARD_NEGATIVE_WEIGHT,
                        "manifest_sha256": digest}, dest / "cell-heads.pt")
        np.savez_compressed(dest / "predictions.npz", paths=paths(test), val_scores=calibration, val_labels=y_val,
                            test_scores=scores, test_labels=y_test, thresholds=cut, predicted=decision)
        report = {"partition": seed, "variant": "full", "images": len(test),
                  **sensitivities(calibration, y_val, scores, y_test, decision)}
        (dest / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        overview.append(report)
        print(report, flush=True)
    with (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=overview[0].keys())
        writer.writeheader()
        writer.writerows(overview)
    return overview


def parse_args(argv=None):
    """五个位置参数可指定外部数据路径；缺省使用项目同级数据目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = {
        "source": ARCHIVE / "下载资料/03_PHOEBI_数据集/splits_lco.json",
        "repartitions": ARCHIVE / "实验/PHOEBI_小波KAN/cache/phoebi6-lco-repartitions",
        "fit_root": FIT_ROOT,
        "cache": TEST_CACHE,
        "output": None,
    }
    for name, default in defaults.items():
        parser.add_argument(name, type=Path, nargs="?", default=default)
    parser.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    parser.add_argument("--cell-weights", type=Path, default=WEIGHT_ROOT, help="Directory with Cell checkpoints from train.py.")
    parser.add_argument("--refit", action="store_true", help="Refit Cell heads on the archived training features.")
    parser.add_argument("--q", type=float, default=Q)
    parser.add_argument("--gamma", type=float, default=NEGATIVE_GAMMA)
    parser.add_argument("--tile-weight", type=float, default=TILE_WEIGHT)
    parser.add_argument("--sparse-tile-weight", type=float, default=SPARSE_TILE_WEIGHT)
    parser.add_argument("--quantile", type=float, default=POSITIVE_QUANTILE)
    args = parser.parse_args(argv)
    if args.output is None:
        args.output = RUN_ROOT / "全量测试"
    if not all(0 <= value <= 1 for value in (args.tile_weight, args.sparse_tile_weight, args.quantile)):
        parser.error("Fusion weights and quantile must be in [0, 1]")
    if not 0 < args.q <= 1 or args.gamma < 0:
        parser.error("q must be in (0, 1] and gamma must be nonnegative")
    if not args.refit and args.cell_weights is None and (args.q != Q or args.gamma != NEGATIVE_GAMMA):
        parser.error("Changing training settings requires --refit or matching --cell-weights")
    return args


if __name__ == "__main__":
    evaluate(parse_args())
