"""积木总开关：只改这个文件，其他 5 个文件不用动。

改完存盘，按顺序跑：
    python train_osv.py     # 训练
    python eval_osv.py      # 测试集评估
    python occlude.py       # 遮挡实验
"""

CFG = {
    # ---------- 数据 ----------
    "manifest": r"D:/ml-data/osv5m/eval_build_v2/全量清单_用户留存.csv",
    "splits": {"train": ["train"], "val": ["val"], "test": ["test_T"]},
    "classes": ["A_tropical", "B_arid", "C_temperate", "D_continental", "E_polar"],
    "image_size": (128, 256),        # (高, 宽)；原图 512×1008 等比缩小

    # ---------- 模型 ----------
    "model": "resnet18",             # resnet18 / resnet34 / resnet50
    "pretrained": True,              # 能联网下载权重时改 True（8.8k 图会有明显提升）

    # ---------- 训练 ----------
    "epochs": 6,
    "batch_size": 32,
    "lr": 1e-4,
    "weight_decay": 1e-4,
    "num_workers": 0,                # Windows 上 0 最稳，熟了可改 4
    "threads": 16,
    "seed": 0,
    "class_weighted": True,          # 极地只有 346 张训练图，按类别频次加权
    "hflip": True,                   # 左右翻转：唯一确定不改变类别的增强
    "out_dir": "runs/exp03",         # 每次实验换个名字，结果分开放

    # ---------- 遮挡实验 ----------
    "occlude_grid": 4,               # 4×4 网格
    "occlude_num": 100,              # 用测试集前 100 张做统计
    "occlude_fill": 114,             # 遮挡块灰度值（ImageNet 常用的填充灰）
}
