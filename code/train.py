"""训练入口：从已提取的32窗口特征训练Cell分类头，不更新DINOv2。

每个数据划分各训练3个初始化不同的六输出线性头，保存为一个cell-heads.pt。
三个划分总计9个六输出头；不是每个菌种单独训练一套DINOv2。
默认15轮、AdamW学习率0.003、权重衰减0.03、困难负例倍数2。
"""

import argparse
import json
from pathlib import Path

import torch

from evaluate import FIT_ROOT, RUN_ROOT, SEEDS, labels, read_cache
from model import CAP, TRAINING_EPOCHS, HARD_NEGATIVE_WEIGHT, NEGATIVE_GAMMA, Q, fit_cell_heads


def main():
    """读训练清单和特征，逐划分训练，并保存参数及清单指纹。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-root", type=Path, default=FIT_ROOT)
    parser.add_argument("--output", type=Path, default=RUN_ROOT / "训练")
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--q", type=float, default=Q)
    parser.add_argument("--gamma", type=float, default=NEGATIVE_GAMMA)
    args = parser.parse_args()
    if not 0 < args.q <= 1 or args.gamma < 0:
        parser.error("q must be in (0, 1] and gamma must be nonnegative")
    # 保持与参考版相同的CPU线程数、样本顺序和初始化，避免额外数值差异。
    torch.set_num_threads(2)
    # 每次循环对应一个数据划分。fit_cell_heads 在划分内训练三个初始化头。
    for seed in args.seeds:
        fit = args.fit_root / str(seed)
        dest = args.output / str(seed)
        manifest = json.loads((fit / "manifest.json").read_bytes())
        train = manifest["splits"]["train"]
        # instances 是候选特征，valid 标记对应候选是否真实存在。
        x, mask = read_cache(fit / "train-instances.npz", train, "instances", "valid")
        heads = fit_cell_heads(x, mask, labels(train), manifest["class_names"], args.q, args.gamma)
        dest.mkdir(parents=True, exist_ok=True)
        # 一并保存划分散列、q 和 gamma，供 evaluate.py 检查训练与评估设置。
        torch.save({"baseline": [head.state_dict() for head in heads], "q": args.q, "gamma": args.gamma,
                    "cap": CAP, "epochs": TRAINING_EPOCHS, "hard_negative_weight": HARD_NEGATIVE_WEIGHT,
                    "manifest_sha256": manifest["manifest_sha256"]}, dest / "cell-heads.pt")
        print(dest / "cell-heads.pt", flush=True)


if __name__ == "__main__":
    main()
