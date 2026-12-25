"""积木 1/6：读清单 CSV + 图片，产出 train/val/test 三个 DataLoader。"""

import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def make_transform(cfg, train):
    steps = [transforms.Resize(cfg["image_size"])]
    if train and cfg["hflip"]:
        steps.append(transforms.RandomHorizontalFlip())
    steps += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(steps)


class ManifestDataset(Dataset):
    def __init__(self, df, classes, transform):
        self.paths = df["图片路径"].tolist()
        self.labels = [classes.index(c) for c in df["五类"]]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), self.labels[i]


def build_loaders(cfg):
    df = pd.read_csv(cfg["manifest"])
    loaders = {}
    for split, usages in cfg["splits"].items():
        sub = df[df["用途"].isin(usages)].reset_index(drop=True)
        ds = ManifestDataset(sub, cfg["classes"], make_transform(cfg, split == "train"))
        loaders[split] = DataLoader(
            ds,
            batch_size=cfg["batch_size"],
            shuffle=(split == "train"),
            num_workers=cfg["num_workers"],
        )
    return loaders, df
