# 街景气候识别扩展实验

> **探索性（测试集已多次复用） · 单种子**。以下测试数值只描述本次运行。人工删除名单及原始输入未提交，仅报告。

沿用 [原始项目划分](../../README.md)。本目录记录方法、代码与探索性对照。项目级结果以《项目简介.docx》为准。

## 数据、选型与核算

|集合|热带 A|干旱 B|温带 C|大陆性 D|极地 E|合计|
|---|---:|---:|---:|---:|---:|---:|
|原训练集|2159|2119|2112|2099|346|8835|
|清洗后|2126|2069|2089|2088|345|8717|
|扩充后|14325|13595|13450|12874|345|54589|
|验证|341|381|388|401|46|1557|
|测试|200|200|200|200|100|900|

仅删除训练集中人工复核为“缺少明显自然景观”的 118 张。47,970 张备用图中隔离验证或测试序列涉及的 2,098 张，剩余 45,872 张不再筛查，按原顺序追加。清洗、扩充、类别权重与每轮步数同时改变，不能把跨训练集差距单独归因于扩充。极地类在扩充训练集、验证集和测试集占比分别为 0.63%、2.95% 和 11.11%。

验证集用于标量温度、权重、L2、分类头与检查点选择。测试标签仅用于最终计分、配对和数据完整性校验。分类时对得分取最大值只产生类别预测。历史测试结果已影响后续探索方向，须在新留出的序列上重新评估。双侧 McNemar 精确检验使用同一批 900 张图片，42 个非基准对比统一作 Holm 校正，阈值 0.05。重复对照也计入校正。校正不覆盖所有历史尝试，不能消除反复查看测试集的偏差。

在本目录运行 `python -X utf8 verify.py`，仅需标准库。脚本核对 50 个混淆矩阵及报告表格、正确数、准确率、Macro-F1 和配对检验。部分基准跨表重复。 [聚合计数](reports/matrices.json) 中 matrix 的行是真值、列是预测，顺序 A–E。paired 是 2×2 配对矩阵，行为基准、列为当前方案，顺序均为错、对。它保留纠正数与新错数，不含逐图记录。汇总核算不能替代从原图重训。

## 原始训练集上的冻结主干

输入 252×504。对 CLS 或 CLS 与平均 Patch 的拼接向量做 L2 归一化。线性头零初始化，seed 0，按训练频次倒数加权交叉熵，LBFGS 最多 250 次迭代。L2 从 0.01、0.003、0.001、0.0003、0.0001、0.00003、0.00001、0.000003 中按验证准确率选择，持平取较早候选。

配对基准为 **Small CLS**。列中的变化依次为纠正数和新增错误数。

|方案|正确数 / 900|准确率|Macro-F1|纠正 / 新错|原始 p|Holm p|校正后判断|
|---|---:|---:|---:|---:|---:|---:|---|
|Small CLS|622|69.11%|0.7010|—|—|—|基准|
|Small CLS + Patch|625|69.44%|0.7052|24 / 21|0.76599|1|不显著|
|Base CLS|671|74.56%|0.7564|101 / 52|9.1765e-05|0.0034871|低于 0.05|
|Base CLS + Patch|669|74.33%|0.7548|104 / 57|0.00026348|0.0097487|低于 0.05|

## 扩充训练集上的原图融合

ConvNeXt-Tiny 使用 ImageNet-1K V1、128×256 输入，seed 0，AdamW，初始学习率 0.0001、权重衰减 0.0001，余弦退火 6 轮，批量 32，水平翻转概率 0.5，类别逆频率加权，按验证准确率保留最佳轮次。冻结 Base 沿用上述线性头流程，CLS 与平均 Patch 拼接为 1,536 维。

两模型的原图验证温度分别为 2.2297 与 1.1112。以交叉熵拟合 log 温度，权重按 0.01 搜索，先比较验证准确率，再比较 Macro-F1、较低交叉熵。加权概率、校准概率和校准 Logits 的 ConvNeXt 权重依次为 40%、47%、45%。校准和权重同时变化时不能分离两者贡献。

配对基准为 **温度校准 + Logits**。列中的变化依次为纠正数和新增错误数。

|方案|正确数 / 900|准确率|Macro-F1|纠正 / 新错|原始 p|Holm p|校正后判断|
|---|---:|---:|---:|---:|---:|---:|---|
|ConvNeXt-Tiny|689|76.56%|0.7615|27 / 73|4.6924e-06|0.00019239|低于 0.05|
|冻结 Base CLS + Patch|691|76.78%|0.7750|27 / 71|1.0113e-05|0.00040451|低于 0.05|
|等权概率|719|79.89%|0.8015|12 / 28|0.016589|0.53085|不显著|
|加权概率|727|80.78%|0.8125|6 / 14|0.11532|1|不显著|
|温度校准 + 概率|731|81.22%|0.8164|2 / 6|0.28906|1|不显著|
|温度校准 + Logits|735|81.67%|0.8202|—|—|—|基准|

## 分项对照

- [四视图增强](reports/tta54589.md) · [按类权重与 Stacking](reports/cpu_fusion54589.md) · [特征融合](reports/feature54589.md)
- [部分微调](reports/finetune54589.md) · [三模型融合](reports/triple54589.md) · [均衡目标](reports/balanced54589.md)

## 复现实验

以下命令均在 `experiments/climate-ensembles/` 执行。参考环境为 Windows、Python 3.14、PyTorch 2.14.1+cu130、torchvision 0.29.1+cu130、Transformers 4.57.6、RTX 5070 Laptop GPU。先配置匹配的 CUDA 版 PyTorch，再安装 [锁定依赖](requirements.txt)。GPU 脚本需要 nvidia-smi。不要使用 python -O。不同硬件、精度或随机过程可能引入差异。

### 受限输入与版本

原始数据、人工筛查过程和删除名单、训练权重未提交，仅报告。需从获授权的本地实验包准备下列输入。仓库不提供这些材料，不能凭公开文件从零复现。使用独立目录，切换配置时避免复用旧缓存。

- `osv5m-climate/data/original/` 下的 osv5m_data/comparison.csv、全量清单_用户留存.csv 和对应原图。扩充图片已在 `osv5m-climate/data/expanded/images/` 中按 ID 命名。
- 本地 `osv5m-climate/runs/clip/flagged.csv` 提供人工复核结论。脚本只应用训练行的删除决定，不发布名单。
- 将指定的 DINOv2 配置和 safetensors 分别放入 dino_base 与 dino_small。ConvNeXt 初始权重放在 `osv5m-climate/data/torch/hub/checkpoints/convnext_tiny-983f1562.pth`。[inputs.py](inputs.py) 固定清单、复核表、预训练权重及 DINO 配置的完整 SHA-256。先在内存重建清单，核对行数、类别、三组序列互斥、旧行与原清单一致，校验成功后才创建缺失的清单。不会覆盖已有清单。
- [训练入口](train_convnext.py) 根据原配方重建，关闭图像常驻缓存。已核验输入，未重训验证数值一致性。原实验训练配置和最佳权重可置于 `osv5m-climate/runs/expanded54589/` 并跳过 ConvNeXt 训练。微调与分类头参数见分项报告。三模型实验使用同一轮微调的最终权重。

```bash
python -m pip install -r requirements.txt
python -X utf8 verify.py
python inputs.py --build --weights --small
python train_convnext.py --dry-run
python train_convnext.py
python dino_small/probe.py 252
python dino_small/fusion.py
python dino_base/probe_base.py
python dino_base/expanded/extract.py
python dino_base/expanded/train.py
python ensemble_convnext_dinobase/baseline.py
python tta54589/extract.py
python tta54589/evaluate.py
python cpu_fusion54589/run.py
python feature54589/features.py
python feature54589/train.py
python finetune54589/tune.py
python finetune54589/assess.py
python triple54589/run.py
python balanced54589/run.py
```

已有可信双模型分数缓存时，可用 `python ensemble_convnext_dinobase/baseline.py --cache ensemble_convnext_dinobase/val_test_logits.pt` 重算原图融合。已有微调或特征缓存时可分别运行 `python finetune54589/assess.py --report`、`python feature54589/feature_report.py`。评估只输出聚合指标，内部缓存、清单及本地产物禁止提交。
