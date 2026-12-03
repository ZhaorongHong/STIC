# 数据说明

Git 仓库包含正式划分、拟合清单、分类头、逐图预测与指标。Release 包含体积较大的匹配特征和 DINOv2 权重。资产的 SHA-256 见 `release_assets.json`；恢复后全文件校验见 `checksums.sha256`。

训练/验证候选特征形状为 `[N,32,768]`，有效掩码为 `[N,32]`；随机训练 Tile 为 `[N,16,768]`，规则验证/测试 Tile 已均值汇聚为 `[N,768]`。全量候选采用公共 57,000 图去重缓存，由每条记录的 `paths` 与对应划分对齐，不能按文件名重新排序。

1337 拟合清单仍含继承的 `maximum_candidates: 8` 等早期字段，不能据此判断当前张量配置。实际数组、当前锁定参数和分类头元数据以 32 候选为准；原清单保留不改以维持 provenance 和历史哈希。

官方原始数据：`sochastic/PHOEBI`，revision `1e7fa151c9a105ec210c9d831c046c056cb78e58`。用 `tools/download_original_data.py` 下载固定版本；安装额外依赖 `huggingface_hub`。下载的 Parquet 包含 JPEG 字节；从原图重新编码需按作者工具导出图像，并保持 `data/images/...` 路径。原数据作者及许可证参见 `复跑/下载资料/03_PHOEBI_数据集/README.md` 与 `LICENSE`。

全量 32 候选缓存于 2026-12-03 从原实验服务器只读取回；归档中旧 16 窗口缓存没有混入当前 Release。此仓库不包含服务器登录配置、账号密码、聊天记录、论文草稿或第三方文献 PDF。
