# PHOEBI Omnipose Top-q

Journal of Imaging 稿件准备用研究归档。整理日期：2026-12-03。

当前参考实现是 **32 候选、Top-62.5%、15 轮** 的 Omnipose Cell + DINOv2 Tile 双分支方法。三个正式 LCO 划分的逐图 F1 为 74.813629%、65.194589%、72.344731%，平均 70.784317%。12 月 2 日共享投影修复后的 MIL 变体平均指标均未超过该基线。

## 内容

| 路径 | 内容 |
| --- | --- |
| `code/` | 当前锁定算法、训练与评估入口、参数、三个划分分类头、DINOv2 源码与原许可 |
| `复跑/` | 正式划分、744 张训练 / 186 张验证的拟合清单，以及 Release 提供的匹配 32 窗口特征 |
| `results/locked32/` | 12 月 1 日当前代码全量一致性复核、逐图分数、阈值、指标 |
| `results/mil_connected_20261202/` | 12 月 2 日 MIL 修复后五种方法的权重、逐图结果和实验边界 |
| `experiments/mil/` | 最新 MIL 对照代码；`source_snapshot/` 保留原始路径版本 |
| `historical/16-candidate/` | 旧版结果与消融，仅供追溯；其数值和参数不能套用于当前 32 窗口方法 |
| `docs/` | 来源记录、数据说明、依赖与复现验证 |
| `tools/` | Release 数据恢复、校验、指标复算和数据集下载工具 |

## 快速开始

建议使用独立 Python 环境。训练/缓存评估依赖见 `code/requirements.txt`，本次验证环境版本见 `docs/validation.json`。原实验服务器核心版本见 `docs/server_environment.txt`。当前 Windows 环境重训 1337 的分类头权重最大绝对差为 0.00437718；跨平台重训不保证逐位一致，请保留归档权重用于核对原结果。原始特征提取环境尚无完整锁文件。

```powershell
git clone https://github.com/ZhaorongHong/PHOEBI-Omnipose-TopQ.git
cd PHOEBI-Omnipose-TopQ
python -m pip install -r code/requirements.txt
gh release download research-snapshot-20261203 --dir release_assets
python tools/restore_assets.py release_assets
python tools/verify_archive.py
python tools/recompute_metrics.py
python code/evaluate.py
```

`evaluate.py` 默认使用随仓库分类头、验证集逐类阈值和匹配的 32 窗口缓存。重新训练可执行 `python code/train.py`，随后通过 `--cell-weights` 指定新权重目录。运行方式和从原图提取特征的参数见 `code/README.md`。原图分割另需兼容 Omnipose 环境及 `bact_phase_omnitorch_0` 权重，未在此次整理中重跑分割或 DINOv2 编码。

最新五种 MIL 方案的正式 LCO 缓存复测入口：

```powershell
python tools/run_mil.py
```

## 数据与版本

原始 PHOEBI 数据来自 [Hugging Face](https://huggingface.co/datasets/sochastic/PHOEBI)，固定 revision 为 `1e7fa151c9a105ec210c9d831c046c056cb78e58`，原许可为 CC BY 4.0。约 16.13 GB 的官方 Parquet 原始数据通过固定版本下载获取；GitHub Release 提供本项目匹配的拟合特征、全量测试特征和 DINOv2 预训练权重。原始影像没有重复上传到 GitHub。下载入口见 `python tools/download_original_data.py --help`，完整说明见 `docs/DATA.md`。

每个划分测试 27,000 张图，三划分共 81,000 条记录、去重后 57,000 张图；不能视为 81,000 张独立图。培养组合标签是图级真值，不保证每个视野可见全部菌种。测试集已在研究中被多轮查看，结果属于探索性重复评估；不能表述为独立盲法验证。

旧版 `historical/16-candidate/` 的作者对照和消融必须保持原参数口径；本仓库未把它们重新标记为 32 窗口消融。

## 许可与引用

PHOEBI 数据许可保存在数据目录；DINOv2 源码保留其 LICENSE。项目原创代码的对外开源许可、论文最终标题、作者名单、DOI 和正式引用尚未确定。本仓库保持私有，尚未作为期刊公开数据可用性链接。
