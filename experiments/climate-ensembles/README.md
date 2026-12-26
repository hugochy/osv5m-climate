# 从街景识别气候带 · OSV5M 五分类实验

基于 [hugochy/osv5m-climate](https://github.com/hugochy/osv5m-climate/tree/d70d7fe6c2f127ee42d76ddd955f28bea865ceeb) 的独立扩展。原项目提供任务与数据划分，本仓库聚焦 DINOv2、ConvNeXt-Tiny 及两者的融合。所有测试结果都使用同一批 900 张街景图。

**最高观测准确率为 82.33%（741/900），Macro-F1 为 0.8253。** 这组结果来自 ConvNeXt-Tiny 与冻结 DINOv2-Base 的双尺度、水平翻转融合。验证集在固定权重的增强方案中选中了原图加翻转，测试准确率为 82.00%。若同时纳入不增强方案，原图融合验证准确率更高。测试集经多轮比较，82.33% 应视为探索性结果。严格超过 83% 至少需要 748 张正确，仍差 7 张。

[复现实验](#复现实验) · [汇总混淆矩阵](reports/matrices.json) · [离线核算脚本](verify.py)

## 1. 数据与评估

原始训练集有 8,835 张。清洗后保留 8,717 张，再从备用池的 47,970 张中剔除与验证或测试集同序列的 2,098 张，加入 45,872 张。新增图片未再做 CLIP 筛查。扩充后按街景序列检查训练与评估集合的隔离。下表按模型输出顺序排列。

|集合|热带 A|干旱 B|温带 C|大陆性 D|极地 E|合计|
|---|---:|---:|---:|---:|---:|---:|
|训练|14,325|13,595|13,450|12,874|345|54,589|
|验证|341|381|388|401|46|1,557|
|测试|200|200|200|200|100|900|

极地样本占训练集的 0.63%、验证集的 2.95%、测试集的 11.11%。因此同时记录整体准确率、五类 F1 的算术平均和各类召回率。均衡准确率是五类召回率的算术平均。所有温度与权重只用验证标签拟合。

## 2. 从单模型到四视图融合

|方案|训练张数|验证准确率|测试正确数|测试准确率|测试 Macro-F1|
|---|---:|---:|---:|---:|---:|
|DINOv2-Small CLS|8,835|70.33%|622|69.11%|0.7010|
|DINOv2-Small CLS + Patch|8,835|70.91%|625|69.44%|0.7052|
|DINOv2-Base CLS|8,835|73.22%|671|74.56%|0.7564|
|DINOv2-Base CLS + Patch|8,835|73.80%|669|74.33%|0.7548|
|ConvNeXt-Tiny|54,589|78.03%|689|76.56%|0.7615|
|冻结 Base CLS + Patch|54,589|76.17%|691|76.78%|0.7750|
|等权概率融合|54,589|81.05%|719|79.89%|0.8015|
|加权概率融合|54,589|81.37%|727|80.78%|0.8125|
|温度校准 + 概率融合|54,589|81.44%|731|81.22%|0.8164|
|温度校准 + Logits 融合|54,589|82.08%|735|81.67%|0.8202|
|再加水平翻转|54,589|81.82%|738|82.00%|0.8241|
|再加双尺度与水平翻转|54,589|81.05%|741|**82.33%**|**0.8253**|

ConvNeXt-Tiny 用 ImageNet 权重初始化，128×256 输入，全量微调 6 轮。冻结 Base 将 768 维 CLS 与 768 维 Patch 平均向量拼接并归一化，在训练集上拟合类别加权线性头。扩充后 Base 纯 CLS 答对 675 张，加入 Patch 后多答对 16 张。小训练集上的差异方向相反。

**四视图推理。** 分别计算原图、水平翻转、放大和放大后翻转的 Logits。ConvNeXt 使用 128×256 和 160×320，DINOv2 使用 252×504 和 308×616。先在各模型内部平均四组分数，再融合。下式中的 C 和 D 为两个模型的平均 Logits，温度在原图验证集上按交叉熵拟合，权重按 0.01 步长搜索。

```text
预测类别 = argmax(0.45 × C / 2.2297 + 0.55 × D / 1.1112)
```

|召回率|热带|干旱|温带|大陆性|极地|
|---|---:|---:|---:|---:|---:|
|双模型原图|90.5%|80.5%|72.5%|86.5%|75.0%|
|双模型四视图|90.5%|81.5%|75.0%|86.5%|74.0%|

四视图相较原图纠正 19 张、新错 13 张，净增 6 张。按拍摄序列重采样的准确率差 95% 区间为 −0.56 至 +1.89 个百分点，双侧 McNemar 精确检验 p = 0.377。现有样本还不足以确认这项提升稳定。详见 [TTA 实验](reports/tta54589.md)。

## 3. 为什么微调后的单模型更强，融合却掉分？

解冻 Base 最后两个 Transformer 块、最终 LayerNorm 与分类头，训练完整一轮。原图准确率从 76.78% 提升到 79.56%，四视图达到 **80.11%**。与 ConvNeXt 组合后，四视图正确数从 741 降到 728。仅极地类就从 74 降到 61，另外四类合计持平。类别不平衡是待检验的解释，尚未通过独立消融确认。

|后续实验|测试结果|观察|
|---|---:|---|
|[按类别加权与 Stacking](reports/cpu_fusion54589.md)|81.67%|原图对照，最高与原图 Logits 融合相同|
|[特征级融合](reports/feature54589.md)|81.33%|2,304 维拼接特征，线性头加四视图答对 732 张|
|[微调 Base 与 ConvNeXt](reports/finetune54589.md)|80.89%|验证集选出的 ConvNeXt 权重为 48%|
|[三模型按准确率选权](reports/triple54589.md)|81.33%|ConvNeXt、冻结版、微调版权重为 48%、7%、45%|
|[三模型按 Macro-F1 选权](reports/balanced54589.md)|81.56%|原图验证集选权后做四视图测试|
|[三模型按均衡准确率选权](reports/balanced54589.md)|82.22%|权重为 44%、53%、3%，极地召回率恢复到 74%|

当前保留冻结双模型作为对照。下一轮应在新留出的街景序列上评估，优先比较极地采样和类别损失权重，减少重复使用同一测试集带来的选择偏差。

## 复现实验

### 不需要图像或 GPU 的核算

在仓库根目录运行 `python -X utf8 verify.py`。脚本仅使用标准库，从 46 份汇总混淆矩阵重算正确数和 Macro-F1，逐一核对记录值。矩阵按 A 至 E 排列，行为真值、列为预测。部分对照在不同实验中重复出现。此核算不重跑模型。

### 使用授权数据和本地权重

实验在 Windows、Python 3.14、PyTorch 2.14.1、torchvision 0.29.1、Transformers 4.57.6 和 RTX 5070 Laptop GPU 上完成。先安装适配 GPU 的 PyTorch 与 torchvision，再运行 `python -m pip install -r requirements.txt`。GPU 脚本依赖 nvidia-smi，部分脚本会在资源繁忙时退出。建议使用独立工作副本。

仓库不分发街景图、逐图标签、位置、逐图分数、模型权重或上传工具。完整复跑需要项目组提供以下本地输入。原项目初始提交本身不含扩充数据与已微调的 ConvNeXt。

- `osv5m-climate/data/original/osv5m_data/comparison.csv` 和原始图像。
- `osv5m-climate/runs/expanded54589/` 下的 manifest.csv、config.json、best.pt，及清单中以 osv5m-climate 为根目录引用的全部图像。清单字段包括 id、图片路径、五类、用途、sequence。保持文件编码、字节和行顺序，脚本会校验摘要。
- `dino_base/` 下的 DINOv2-Base 本地 Hugging Face 配置与权重。可选 Small 对照使用 `dino_small/`。只加载可信来源的文件。

从仓库根目录按下列顺序运行。中间缓存保存在对应脚本目录中，改变清单、权重或计算配置时应使用新的工作副本。部分脚本会校验参考运行的正确数和逐图一致性，环境差异可能触发这些检查。

```bash
# 可选 Small 基线
python dino_small/probe.py 252
python dino_small/fusion.py

# 冻结 Base、扩充数据、双模型校准与四视图
python dino_base/probe_base.py
python dino_base/expanded/extract.py
python dino_base/expanded/train.py
python ensemble_convnext_dinobase/baseline.py
python tta54589/extract.py
python tta54589/evaluate.py

# 两项独立消融
python cpu_fusion54589/run.py
python feature54589/features.py
python feature54589/train.py

# 微调、三模型与类别均衡优化
python finetune54589/tune.py
python finetune54589/assess.py
python triple54589/run.py
python balanced54589/run.py
```

已有原始双模型预测缓存时，可运行 `python ensemble_convnext_dinobase/baseline.py --cache 路径/val_test_logits.pt` 在 CPU 重算校准与权重。后续脚本默认在 ensemble_convnext_dinobase 目录中查找该文件。各分报告中的相对文件名指对应实验运行后生成的本地文件。
