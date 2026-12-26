# OSV-5M 气候带图像分类（科学与社会研讨课项目）

把街景遥感图像按 Köppen 气候分类，并研究"模型判读气候时依赖画面里的什么"。

- 任务：OSV-5M 的 31 个 Köppen 气候细类归并为 5 类：`A_tropical` / `B_arid` / `C_temperate` / `D_continental` / `E_polar`，做 5 分类。
- 对照矩阵（四行）：小型 CNN / 手工特征基线 / 人类问卷 / VLM。遮挡敏感性实验是连接"依赖什么线索"的因果证据。
- 本仓库只放**代码与配置**；数据、权重、逐图清单与测试集答案**不在仓库里**（见"数据与许可"）。

## 数据与划分（已冻结，`eval_build_v2`）

图片来自 OSV-5M（原图 512×1008，1 km 空间分离采样）。划分按 `sequence` 级别隔离，避免同一条街的多帧同时落进训练集与测试集。

| 用途 | A | B | C | D | E | 合计 |
|---|---:|---:|---:|---:|---:|---:|
| train | 2159 | 2119 | 2112 | 2099 | 346 | 8835 |
| val | 341 | 381 | 388 | 401 | 46 | 1557 |
| test_T | 200 | 200 | 200 | 200 | 100 | 900 |
| unused_pool | 12712 | 12202 | 11705 | 11296 | 55 | 47970 |

另有 `drop_undefined` 860 张（Köppen 码无法归入 5 类）弃用。
`test_T`（900）⊃ VLM 评测用的 300 张 ⊃ 人类问卷用的 50 张。
清单 CSV 含逐图答案，由项目组保管，不公开。

## 代码结构

`code/` 下 6 个文件，只有 `config.py` 需要改：

| 文件 | 作用 |
|---|---|
| `config.py` | 总开关：路径、图像尺寸、模型、超参、遮挡参数 |
| `data_osv.py` | 读清单 CSV → train/val/test 三个 DataLoader |
| `models.py` | 按名字造 ResNet18/34/50，输出层改为 5 类 |
| `train_osv.py` | 训练，按 val 准确率选 `best.pt`，存 `last.pt` |
| `eval_osv.py` | 在 test_T（900 张）上出准确率、混淆矩阵、分类别 P/R |
| `occlude.py` | 4×4 网格遮挡实验：逐格盖灰（填充值 114），记录真实类概率下降 |

运行（先把 `config.py` 里的 `manifest` 改成自己机器上的清单路径）：

```bash
python code/train_osv.py
python code/eval_osv.py
python code/occlude.py
```

## 已有结果（CPU 训练，ResNet18，11,179,077 参数）

| 实验 | 改动（相对上一行） | best epoch | val acc | test acc (n=900) |
|---|---|---:|---:|---:|
| exp01 | 无预训练，5 epoch，lr 3e-4 | 5 | 44.44% | 44.33% |
| exp02 | 开预训练（ImageNet） | 4 | 57.80% | 57.22% |
| exp03 | lr 3e-4→1e-4（同时 5→6 epoch，非单变量） | 4 | 62.94% | 59.22% |

exp03 test 集 macro-F1 = 0.607。分类别（precision / recall，exp03）：

| 类 | precision | recall | n |
|---|---:|---:|---:|
| A_tropical | 63.90% | 65.50% | 200 |
| B_arid | 59.17% | 64.50% | 200 |
| C_temperate | 39.57% | 37.00% | 200 |
| D_continental | 63.68% | 64.00% | 200 |
| E_polar | 79.78% | 71.00% | 100 |

主要混淆：A↔C（86 张）、C↔D（83 张）；C 是瓶颈（F1 0.382）。
n=900 时准确率标准误约 1.64 个百分点（95% 置信区间约 ±3.2 点）。

## 遮挡敏感性（exp03）

- 取 test_T 中每类前 20 张，共 100 张（注意：按行序取，非随机抽样）；4×4 网格、逐格盖灰（114），看真实类 softmax 概率下降。
- 全体格子平均下降 0.0189；逐图"最大格"平均下降 0.1864（中位数 0.1244，36% 的图 >0.2，9% >0.5）。两者差约 10 倍 → 判读信息集中在 1–2 个格子。
- 最敏感格 r2c2 平均下降 0.0292；分类别看最大格平均下降：C 0.249 > E 0.221 > B 0.183 > D 0.147 > A 0.131。
- 口径提醒：遮挡衡量的是"模型依赖哪里"，不是"模型理解了语义"；与人类/VLM 对照时需同图片、同网格、同指标。

## 实验规矩

1. 单变量：一次只改一个因素。
2. `test_T` 冻结，只在实验结束时评估一次；模型选择只看 val。
3. 报告 accuracy 与 macro-F1 并列；小样本类别（E 仅 100 张测试）不能只看 accuracy。
4. 涉及提升结论时跑多 seed，报均值±区间。
5. CPU 单 epoch 约 420–690 s，目前均单 seed。

## 下一步（GPU 上跑的队列）

| 编号 | 内容 |
|---|---|
| R1 | GPU 复现 exp03（对齐 59.22%） |
| R2 | 输入分辨率 128×256 → 256×512（单变量） |
| R3 | seed 1、2（给基线与改进项多 seed） |
| R4 | 扩训练集：在 sequence 级别排除 val/test_T 涉及的序列后，可用 45,872 张（A 12199/B 11526/C 11361/D 10786/E 0；E 仍 346）→ train 54,707；需重算类别权重 |
| R5 | 扩数据后的多 seed |
| R6 | 换架构（ResNet34 / ResNet50 / ConvNeXt-T），单变量，3 seeds |
| R7 | 多尺度输入 / 图像金字塔 / TTA（待确认具体做法） |

已知结构性限制：C 类的混淆不是靠加数据能解决的；E 类在 unused_pool 中无可扩数据（55 张全与 val/test_T 同序列）。

## 数据与许可

- 数据：OSV-5M（Hugging Face: https://huggingface.co/datasets/osv5m/osv5m ，论文 https://arxiv.org/abs/2404.18873 ），遵循 **CC BY-SA 4.0**，使用需署名并保持相同许可；本仓库不含图像。
- 本仓库不含：图像包、模型权重（`*.pt`）、训练日志、含逐图答案或 VLM/人类编号映射的清单 CSV。
- 代码目前为本研讨课组内代码，未声明开源许可。

## 待讨论的问题（给协作者）

1. 架构改动（加参数）与多尺度输入在小数据上的收益边界；
2. "给输入图片分层"的确切做法（image pyramid / multi-scale、tiling、TTA）；
3. 扩数据后类别权重与 C 类混淆是否改善；
4. 遮挡实验在输入分辨率改变后的口径统一。

## 扩展实验 · ConvNeXt-Tiny 与 DINOv2 的气候带识别

[完整实验报告与复现步骤](experiments/climate-ensembles/README.md) · [实验代码](experiments/climate-ensembles/) · [46 组混淆矩阵](experiments/climate-ensembles/reports/matrices.json)

扩展实验沿用原来的 1,557 张验证图和 900 张测试图。与上文 R4 的计划相比，实际训练前先清洗了 118 张图片，再加入与验证集和测试集拍摄序列不重叠的 45,872 张图片，最终使用 **54,589 张训练图**。

| 方案 | 验证准确率 | 测试正确数 | 测试准确率 | 测试 Macro-F1 |
|---|---:|---:|---:|---:|
| ConvNeXt-Tiny | 78.03% | 689/900 | 76.56% | 0.7615 |
| 冻结 DINOv2-Base（CLS + Patch 均值） | 76.17% | 691/900 | 76.78% | 0.7750 |
| 部分解冻 DINOv2-Base，四视图测试 | 78.10% | 721/900 | 80.11% | 0.8026 |
| ConvNeXt-Tiny 与冻结 Base 融合，原图测试 | **82.08%** | 735/900 | 81.67% | 0.8202 |
| 同一融合模型，原图加水平翻转 | 81.82% | 738/900 | 82.00% | 0.8241 |
| 同一融合模型，双尺度加水平翻转 | 81.05% | **741/900** | **82.33%** | **0.8253** |

双模型在验证集上分别做温度校准，再按 45% 和 55% 加权融合 ConvNeXt-Tiny 与冻结 DINOv2-Base 的 Logits。四视图测试时增强（TTA）比原图融合多答对 6 张，其中温带（C）多答对 5 张，极地（E）少答对 1 张。

**如何解读 82.33%？** 这是多轮对比中的最高测试分。固定融合权重后，验证集在增强方案中选出的是原图加水平翻转。四视图与原图的测试准确率差为 +0.67 个百分点，按拍摄序列重采样的 95% 区间为 −0.56 至 +1.89 个百分点，仍需独立数据验证。

### 专项报告

- [测试时增强](experiments/climate-ensembles/reports/tta54589.md) · [按类别加权与 Stacking](experiments/climate-ensembles/reports/cpu_fusion54589.md) · [特征级融合](experiments/climate-ensembles/reports/feature54589.md)
- [DINOv2 部分解冻微调](experiments/climate-ensembles/reports/finetune54589.md) · [三模型融合](experiments/climate-ensembles/reports/triple54589.md) · [按 Macro-F1 和均衡准确率选权重](experiments/climate-ensembles/reports/balanced54589.md)
