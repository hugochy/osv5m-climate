"""积木 2/6：按 config 里的名字造模型，输出层自动改成你的类别数。"""

import torch.nn as nn
from torchvision import models

BACKBONES = {
    "resnet18": (models.resnet18, models.ResNet18_Weights),
    "resnet34": (models.resnet34, models.ResNet34_Weights),
    "resnet50": (models.resnet50, models.ResNet50_Weights),
}


def build_model(cfg):
    name = cfg["model"]
    if name not in BACKBONES:
        raise ValueError(f"model 只能是 {list(BACKBONES)}，你写的是 {name}")
    ctor, weights_cls = BACKBONES[name]
    weights = weights_cls.DEFAULT if cfg["pretrained"] else None
    model = ctor(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(cfg["classes"]))
    return model
