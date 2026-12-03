# Omnipose Top-q 当前最佳版

当前目录只保留从原图到训练、评估所需的五个算法文件、必要依赖和权重。中文注释说明了张量形状、参数意义、筛选依据与训练/推理顺序。第三方DINOv2保留官方源码和LICENSE，避免修改编码器行为。

| 文件 | 作用 |
| --- | --- |
| candidates.py | Omnipose整图实例分割、候选筛查、保存坐标 |
| features.py | 光照校正、候选裁剪、规则/随机Tile、冻结DINOv2编码 |
| model.py | Cell训练与损失、Top-q、Tile读出、融合及逐类阈值 |
| train.py | 训练入口：逐划分训练并保存三个初始化分类头 |
| evaluate.py | 评估入口：Tile拟合、验证校准、测试与指标输出 |
| 锁定参数.json | 当前参考参数说明，实际运行默认值定义在model.py中 |
| weights | 1337、1338、1339三个划分的Cell分类头 |
| 第三方/DINOv2 | 官方编码器源码、LICENSE及预训练权重 |

## 计算流程与锁定参数

1. Omnipose对整图找实例，按边缘/面积和局部响应筛查，四象限轮流选取，最多保存32个候选。特征提取时再排除group=2。因此有效数可以少于32，空槽不会被当成真实细胞。
2. Cell窗口按实例尺度裁为112～224像素，缩放到224×224；冻结DINOv2-B/14提取768维特征。窗口可能含邻居，不等同于逐像素单细胞抠图。
3. 每个线性分类头输出每候选六类logit。每类取最高ceil(0.625×有效数)个logit求均值，再独立Sigmoid。每个划分训练三个初始化头，平均三个头的图级分数。
4. Cell训练15轮，AdamW学习率0.003、衰减0.03、批量32，负例gamma=4，困难负例辅助项倍数2。三个初始化为1337/1338/1339，与三个数据划分的编号用途不同。
5. Tile训练用固定种子随机16图块，验证和测试用4×4网格。训练图块均值用于拟合原型与对比方向，标准化后以0.25/0.75组合，再Sigmoid。
6. 图级融合为0.65×Tile+0.35×Cell；1～4有效候选时为0.90×Tile+0.10×Cell；零候选直接使用Tile。
7. 融合后做逐类阈值判决。阈值取每类验证阳性分数的第5百分位，得到六个不同阈值。分位数0.05并非固定分数阈值0.05。

参考逐图F1：1337为74.814%，1338为65.195%，1339为72.345%，平均70.784%。这些是已经反复探索的正式划分结果，尚未验证新增独立划分。

## 如何运行

先安装requirements.txt。训练和评估从缓存读取特征，可以在CPU运行；代码固定2个Torch CPU线程以对齐参考结果。原图编码建议使用CUDA。Omnipose另需服务器已有兼容环境及bact_phase_omnitorch_0权重。

**本仓库匹配的32窗口特征缓存存于 GitHub Release，按仓库根目录 README 下载并恢复后即可训练或评估。** 默认目录相对于“代码”的上一级：

```text
复跑/
  下载资料/03_PHOEBI_数据集/splits_lco.json
  实验/PHOEBI_小波KAN/cache/phoebi6-lco-repartitions/seed1338.json、seed1339.json
  锁定版32窗口/
    拟合缓存/1337、1338、1339/
      manifest.json
      train-instances.npz、val-instances.npz
      train-random-tiles.npz、val-grid-tiles.npz
    全量测试缓存/
      1337、1338、1339/test-grid-tiles.npz
      chunks/000000.npz、000128.npz、……
```

也支持每划分test-instances.npz替代公共chunks。manifest需保留class_names、manifest_sha256、previous_train_rows等元数据。不能将16窗口特征直接用于32窗口权重。

```powershell
python train.py
python evaluate.py
python evaluate.py --seeds 1338
python evaluate.py --refit
```

默认evaluate.py使用随包weights；train.py的新权重输出到同级“运行输出/锁定版32窗口Top62.5/训练”。评估新权重需指定：

```powershell
python evaluate.py --cell-weights "../运行输出/锁定版32窗口Top62.5/训练"
```

使用自定义数据路径：

```powershell
python train.py --fit-root FIT_ROOT --output NEW_WEIGHTS
python evaluate.py SOURCE REPARTITIONS FIT_ROOT CACHE OUTPUT
```

评估输出每个划分的predictions.npz（路径、验证/测试分数与标签、阈值、判决）、metrics.json，以及汇总summary.csv。阈值只在验证集确定，测试集只用于评估。

## 从原图提特征

SOURCE为原始1337清单，MANIFEST为本次拟合/测试清单，IMAGES为原图根目录，CANDIDATES为坐标缓存根目录，DINO_WEIGHTS为本包第三方/DINOv2目录。

```powershell
python candidates.py SOURCE IMAGES CANDIDATES --model-cache OMNI_WEIGHTS
python features.py SOURCE MANIFEST IMAGES CANDIDATES DINO_WEIGHTS FEATURE_OUTPUT --split train
python features.py SOURCE MANIFEST IMAGES CANDIDATES DINO_WEIGHTS FEATURE_OUTPUT --split val
python features.py SOURCE MANIFEST IMAGES CANDIDATES DINO_WEIGHTS FEATURE_OUTPUT --split test
```

train/val特征放入FIT_ROOT/划分编号，测试特征放入CACHE/划分编号，并复制对应拟合manifest.json。要复现参考结果，请复用相同的划分清单、训练子集、特征缓存与权重；重新生成特征时环境、精度、预处理变化可能带来数值差异。

## 已移出的内容

历史归档位于：D:/论文03/实验/Omnipose Top-q_历史归档_20261201。

本次精简前脚本与说明保存在归档中的“代码精简前备份_20261201”。ablation.py是消融实验入口；prepare_cache.py只负责从服务器特定历史实验路径重排已有特征，均已移至该备份目录。服务器缓存尚未整理时可用同目录完整备份运行prepare_cache.py，或直接复制已整理的32窗口缓存。此前运行结果、历史代码和图表也都在归档中。

当前evaluate.py只保留完整模型评估，移除了--variant和消融分支。保留缓存路径/形状、划分哈希、类别顺序和权重参数校验，因为这些校验用于避免错误缓存导致结果失真。
