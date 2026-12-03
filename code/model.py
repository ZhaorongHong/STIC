"""32窗口 Top-62.5% Omnipose 的 Cell 分类、Tile 分类、分支融合与逐类判决。"""

import numpy as np
from scipy.special import expit
import torch
from torch import nn
from torch.nn import functional as F


# DINOv2-B/14 每个窗口输出 768 维；每张图最多读取 32 个 Cell 候选。
WIDTH = 768
CAP = 32
# 每类独立取候选得分最高的62.5%；gamma 控制负样本的损失权重。
Q = .625
NEGATIVE_GAMMA = 4
TRAINING_EPOCHS = 15
HARD_NEGATIVE_WEIGHT = 2.0
# α 是 Tile 权重。有效候选为 1～4 个时提高 α，没有候选时只用 Tile。
TILE_WEIGHT = .65
SPARSE_TILE_WEIGHT = .90
SPARSE_CANDIDATES = 4
# 每类阈值取本类验证阳性分数的第 5 百分位。
POSITIVE_QUANTILE = .05
# 同一个数据划分训练三个初始化头，三个数字与数据划分编号相同但用途不同。
TRAINING_SEEDS = (1337, 1338, 1339)


def topq_logits(logits, valid, q):
    """对每张图、每一类独立选取最高的 ceil(q×有效候选数) 个 logit 求均值。"""
    if not 0 < q <= 1:
        raise ValueError("q must be in (0, 1]")
    # valid为[N, K]布尔掩码，K=32是上限；不足32时只统计真实候选。
    # q=0.625时32个取20个，11个取7个；各类可选中不同的候选。
    count = (valid.sum(dim=1) * q).ceil().long()
    # logits 的形状为 [图像数, 候选数, 菌种数]，在候选维度排序。
    # 无效位置先设为负无穷，排序后把未入选位置置零以便求和。
    ordered = logits.masked_fill(~valid[..., None], -torch.inf).sort(dim=1, descending=True).values
    selected = torch.arange(logits.shape[1], device=logits.device)[None, :] < count[:, None]
    # 空候选图的分子为0、分母至少为1；随后由cell_scores/fuse处理回退。
    return ordered.masked_fill(~selected[..., None], 0).sum(dim=1) / count.clamp_min(1)[:, None]


def hard_negative_loss(logits, valid, labels, pair):
    """惩罚缺席菌种的最高候选分数，并约束 bs/bt 中在场菌种得分更高。"""
    strongest = logits.masked_fill(~valid[..., None], -torch.inf).amax(dim=1)
    has_cells = valid.any(dim=1, keepdim=True)
    strongest = torch.where(has_cells, strongest, 0)
    missing = labels == 0
    missing_valid = missing & has_cells
    # 对图像标签缺席的类别，压低该类最高候选 logit，抑制单个高分误报。
    suppression = (F.softplus(strongest) * missing_valid).sum() / missing_valid.sum().clamp_min(1)
    pair_score = strongest[:, pair]
    pair_missing = missing[:, pair]
    # 只在 bs、bt 恰好有一个出现在图像标签中时比较两者，间隔为 0.25。
    difficult = pair_missing & ~pair_missing.flip(dims=(1,)) & has_cells
    penalty = F.softplus(pair_score - pair_score.flip(dims=(1,)) + .25)
    ranking = (penalty * difficult).sum() / difficult.sum().clamp_min(1)
    return .35 * ((suppression + ranking) / 2)


def fit_cell_heads(instances, valid, targets, names, q=Q, gamma=NEGATIVE_GAMMA):
    """用图像级多标签训练三个线性头，每头 15 轮，每批最多 32 张图。"""
    # 输入instances：[N, 32, 768]，DINO特征已做L2归一化。
    # 乘sqrt(768)是锁定版的特征尺度，删除会改变线性头输入及训练结果。
    x = torch.from_numpy(instances.astype(np.float32)) * np.sqrt(WIDTH)
    mask = torch.from_numpy(valid)
    labels = torch.from_numpy(targets)
    pair = [names.index("bs"), names.index("bt")]
    # 空候选图无法给 Cell 头提供实例梯度，因此仅用有候选的图训练。
    eligible = torch.where(mask.any(dim=1))[0]
    if not len(eligible):
        raise ValueError("No valid training candidates")
    heads = []
    for seed in TRAINING_SEEDS:
        generator = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        # 六个输出各有独立权重。每张图只提供菌种存在标签，不需要逐细胞标注。
        head = nn.Linear(WIDTH, len(names))
        optimizer = torch.optim.AdamW(head.parameters(), lr=.003, weight_decay=.03)
        for _ in range(TRAINING_EPOCHS):
            for rows in eligible[torch.randperm(len(eligible), generator=generator)].split(32):
                # [B, 32, 768] -> [B, 32, 6]，输出未过Sigmoid的logit。
                # MIL只有图像标签：先池化成[B, 6]，再与图像存在标签计算损失。
                logits = head(x[rows])
                pooled = topq_logits(logits, mask[rows], q)
                target = labels[rows]
                loss = F.binary_cross_entropy_with_logits(pooled, target, reduction="none")
                # 正类权重为 1。负类权重为 sigmoid(logit)^gamma，低分负例贡献较小。
                # 不detach权重：梯度也通过sigmoid权重回传，保持参考版训练行为。
                weight = target + (1-target) * pooled.sigmoid().pow(gamma)
                objective = (loss * weight).mean() + HARD_NEGATIVE_WEIGHT * hard_negative_loss(logits, mask[rows], target, pair)
                optimizer.zero_grad(set_to_none=True)
                objective.backward()
                optimizer.step()
        heads.append(head.eval())
    return heads


def heads_from_state(states, classes):
    """将归档的线性头权重恢复为推理模型。"""
    heads = []
    for state in states:
        head = nn.Linear(WIDTH, classes)
        head.load_state_dict(state)
        heads.append(head.eval())
    return heads


@torch.inference_mode()
def cell_scores(heads, instances, valid, prior, q=Q):
    """先对候选 logit 做 Top-q，再做 Sigmoid，最后平均三个头的图级分数。"""
    # 输入instances：[N, 32, 768]，DINO特征已做L2归一化。
    # 乘sqrt(768)是锁定版的特征尺度，删除会改变线性头输入及训练结果。
    x = torch.from_numpy(instances.astype(np.float32)) * np.sqrt(WIDTH)
    mask = torch.from_numpy(valid)
    # 必须保持“logit池化 -> Sigmoid”的顺序，改为概率池化会改变数值。
    # 六类分别Sigmoid，不在六个菌种间做Softmax；混合图允许多类同时高分。
    values = [topq_logits(head(x), mask, q).sigmoid() for head in heads]
    # 无候选时 Cell 单分支用训练类别先验；双分支融合时直接退回 Tile。
    return np.where(valid.any(axis=1)[:, None], torch.stack(values).mean(dim=0).numpy(), prior)


def unit_length(x):
    """沿最后一维做L2归一化；最小分母1e-8处理零向量。"""
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


class TileReadout:
    """拟合每种菌的 Tile 原型方向和对比方向，并记录两种投影的标准化参数。"""

    def __init__(self, x, y, combos, names):
        # 优先用纯培养图构建原型；缺少纯培养图时，使用含该菌的混合图。
        anchors = []
        for column, name in enumerate(names):
            pure = combos == name
            anchors.append(x[pure if pure.any() else y[:, column] > 0].mean(axis=0))
        proto = unit_length(np.stack(anchors))

        # 每种训练组合先汇总成一个均值，以中心化的菌种存在矩阵做岭回归。
        groups = np.unique(combos)
        means = np.stack([x[combos == group].mean(axis=0) for group in groups])
        # presence：[组合数, 6]，means：[组合数, 768]。
        # 对组合均值拟合，而不是把测试组合的标签/特征加入拟合。
        presence = np.stack([y[np.flatnonzero(combos == group)[0]] for group in groups]).astype(np.float64)
        design = presence - presence.mean(axis=0)
        centered = means - means.mean(axis=0)
        contrast = np.linalg.solve(design.T @ design + np.eye(design.shape[1]) * .5, design.T @ centered)
        rescaled = centered * presence.sum(axis=1, keepdims=True)
        # 若两组的菌种组成只相差一个菌，用其特征差补充该菌的对比方向。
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
                contrast[species] = ((1-strength) * contrast[species] +
                                     strength * np.linalg.norm(contrast[species]) * unit_length(average))
        # 通过组内残差估计收缩协方差，降低各组合内部公共变动的影响。
        residual = x - means[np.searchsorted(groups, combos)]
        covariance = residual.T @ residual / len(residual)
        diagonal = np.trace(covariance) / covariance.shape[0]
        # 收缩系数0.95和岭系数0.5均是保留的有效参数，不是可随意删除的防护。
        shrinkage = .95
        matrix = (1-shrinkage) * covariance + shrinkage * diagonal * np.eye(covariance.shape[0])
        contrast = unit_length(np.linalg.solve(matrix, contrast.T).T.astype(np.float32))
        self.proto, self.contrast = proto, contrast
        projected = self._project(x)
        self.center = projected.mean(axis=0)
        self.scale = projected.std(axis=0).clip(min=1e-5)

    def _project(self, x):
        """图级Tile向量[N,768] -> 两种方向投影[N,6,2]。"""
        return np.stack((x @ self.proto.T, x @ self.contrast.T), axis=-1)

    def score(self, x):
        """只使用训练集得到的方向、中心和尺度，返回[N,6]独立分数。"""
        # 先在训练集上各自标准化，再以原型 25%、对比方向 75% 组合。
        standardized = (self._project(x) - self.center) / self.scale
        return expit(.25 * standardized[..., 0] + .75 * standardized[..., 1])


def fuse(tile, cell, valid, tile_weight=TILE_WEIGHT, sparse_tile_weight=SPARSE_TILE_WEIGHT):
    """根据有效候选数选 Tile 权重，逐类融合两条分支的图级分数。"""
    # tile和cell均为[N, 6]，alpha为[N, 1]，同一张图六类共享融合权重。
    # alpha不是阈值：通常0.65，1~4候选时0.90，零候选直接返回tile。
    count = valid.sum(axis=1)[:, None]
    alpha = np.where(count <= SPARSE_CANDIDATES, sparse_tile_weight, tile_weight)
    return np.where(count > 0, alpha * tile + (1-alpha) * cell, tile)


def class_thresholds(scores, labels, quantile=POSITIVE_QUANTILE):
    """在验证集按类取阳性分数分位数，返回与类别列表同序的阈值。"""
    if np.any((labels == 1).sum(axis=0) == 0):
        raise ValueError("Each class needs a positive validation image")
    # quantile=0.05表示“阳性分数分布的5%分位”，不是概率阈值固定为0.05。
    # 同一个分位参数可得到六个不同阈值；越高通常判得越严格。
    return np.array([np.quantile(score[positive == 1], quantile)
                     for score, positive in zip(scores.T, labels.T, strict=True)])
