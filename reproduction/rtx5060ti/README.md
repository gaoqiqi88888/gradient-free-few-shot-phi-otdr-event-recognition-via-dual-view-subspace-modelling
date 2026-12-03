# RTX 5060 Ti 复现报告：GF-DVS 1.1.0

## 结论

- 检测日期：2026-12-03
- 状态：**PASS**
- 代码提交：`c56d4f0e55893ddfc72851634b8125132db5131d`
- 代码标签：`expert-shared-20261203`
- 复现范围：GF-DVS 闭集核心流程，包含 20 个 support draw、K=1/4/16 和 validation/test 两个分区。
- 结果：本次指标与仓库参考值高度一致；测试集 K=16 Accuracy 与参考值完全相同，Macro-F1 均值仅相差 **0.000935 个百分点**。

这不是逐位重放：参考环境使用 RTX 4090、PyTorch 2.12.1+cu132，本次使用 RTX 5060 Ti、PyTorch 2.11.0+cu128。浮点实现差异会造成小幅数值变化。

## 环境

| 项目 | 本次复现 | 仓库参考环境 |
|---|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti，16 GB | NVIDIA GeForce RTX 4090 |
| 操作系统 | Windows 11，10.0.26200 | 未在本版本指定 |
| Python | 3.13.14 | ≥3.11 |
| PyTorch | 2.11.0+cu128 | 2.12.1+cu132 |
| torchvision | 0.26.0+cu128 | 0.27.1+cu132 |
| CUDA runtime | 12.8 | 13.2 |
| NumPy | 2.5.3 | 2.4.4 |
| timm | 1.0.31 | 1.0.31 |
| pandas | 3.0.5 | 3.1.1 |
| scikit-learn | 1.9.1 | 1.9.0 |

编码器为修正后的 DINOv3-S/16：`gamma=0.25`、修正块 `[9,10,11,12]`、图像尺寸 `192×192`、输出 `144×384`。目标网络参数保持不变，梯度更新数为 0。

## 输入与协议核验

| 输入 | 核验结果 |
|---|---|
| `traces.npy` | `(33415, 4096)`，`float32`，SHA-256 与协议一致 |
| `labels.npy` | `(33415,)`，六类整数标签，SHA-256 与协议一致 |
| `fair_split_indices.npz` | train 23,389；validation 5,013；test 5,013，SHA-256 与协议一致 |
| 支持集 | 新版本动态生成规则与旧版 100 组固定支持组合逐项一致 |
| DINOv3 权重 | SHA-256 `2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040` |

官方合成测试 **7/7 通过**。缓存包含 11,817 条记录，每条有两个 `(144, 384)` 视图。

## 运行命令

本地配置 `local/data.json` 指向私有轨迹、标签和划分文件；该文件及私有数据均不上传。

```sh
gf-dvs extract \
  --config local/data.json \
  --weights weights/model.safetensors \
  --output outputs/cache_v2 \
  --device cuda:0

gf-dvs evaluate \
  --config local/data.json \
  --cache outputs/cache_v2 \
  --output outputs/main_v2 \
  --device cuda:0

gf-dvs fit \
  --config local/data.json \
  --cache outputs/cache_v2 \
  --seed 0 --shot 16 \
  --output outputs/fit_state_v2.pt \
  --device cuda:0

gf-dvs predict \
  --state outputs/fit_state_v2.pt \
  --traces outputs/query24_v2.npy \
  --weights weights/model.safetensors \
  --output outputs/predict_v2.npz \
  --device cuda:0
```

主评估共生成 120 条结果：20 draws × 3 种 K × 2 个分区。`fit → predict` 在 24 条选定验证查询上通过，预测正确率 95.833%；该小样本只用于命令链检查。

## 测试集结果

数值为百分比；SD 是 20 个 support draw 的样本标准差。

| K | 本次 Macro-F1 | 参考 Macro-F1 | 本次 Accuracy | 参考 Accuracy |
|---:|---:|---:|---:|---:|
| 1 | 65.5358 ± 7.4933 | 65.5460 ± 7.5046 | 74.6998 | 74.7038 |
| 4 | 84.6384 ± 3.4761 | 84.6482 ± 3.4623 | 88.9487 | 88.9597 |
| 16 | **94.3500 ± 0.9586** | **94.3491 ± 0.9564** | **95.796928** | **95.796928** |

验证集 K=16 的本次 Macro-F1 为 **94.1574 ± 0.7441%**，参考值为 **94.1545 ± 0.7349%**。

### 差异统计

以百分点计：

| 指标 | 平均绝对差 | 最大绝对差 |
|---|---:|---:|
| Accuracy 均值 | 0.0043 | 0.0110 |
| Accuracy SD | 0.0037 | 0.0070 |
| Macro-F1 均值 | 0.0079 | 0.0204 |
| Macro-F1 SD | 0.0105 | 0.0138 |
| Balanced Accuracy 均值 | 0.0087 | 0.0221 |
| Balanced Accuracy SD | 0.0079 | 0.0135 |

## 文件说明

- `result.json`：总体验证回执与关键结果。
- `comparison.csv`：全部 36 项均值/标准差与参考值的差异。
- `summary.csv`：本次生成的闭集汇总。
- `raw.csv`：120 次评估的逐 draw 指标。
- `receipt.json`：主评估运行环境与统计范围。
- `cache_manifest.json`：缓存、数据和权重哈希，以及编码器配置。

未上传原始信号、标签、划分索引、预训练权重、特征缓存、支持状态、逐查询预测或拟合权重。

## 范围边界

本目录验证的是仓库公开的核心闭集流程。本轮没有复跑基线训练、完整消融、DINOv3 原生编码器对照和论文作图脚本；新版本本身也不提供开集 AUROC/OSCR 指标。固定查询和重叠支持样本不构成独立现场采集重复实验。
