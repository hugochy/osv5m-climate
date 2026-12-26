"""Train the expanded ConvNeXt baseline using the original six-epoch recipe."""
from pathlib import Path
import argparse
import json
from inputs import ROOT, CONV, DIGESTS, EXPANDED, CLASSES, audit, check

CFG = dict(model="convnext_tiny", classes=CLASSES, image_size=[128,256], batch_size=32,
           seed=0, lr=1e-4, weight_decay=1e-4, epochs=6, hflip=True, threads=16,
           scheduler="cosine", class_weighted=True, num_workers=0, pretrained=True,
           split_sha256=DIGESTS[EXPANDED], manifest=EXPANDED)


def main(root, dry):
    rows = audit(root)
    check(root / CONV, DIGESTS[CONV])
    assert all((root/r["图片路径"]).is_file() for r in rows)
    out = root / "runs/expanded54589"
    if dry:
        print("Inputs ready", CFG)
        return
    if any((out/name).exists() for name in ("best.pt","config.json","last.pt")):
        raise FileExistsError("Use an independent run directory")
    import torch
    from PIL import Image
    from torchvision import models, transforms

    torch.manual_seed(CFG["seed"])
    torch.set_num_threads(CFG["threads"])
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    normalize = transforms.Normalize([.485,.456,.406],[.229,.224,.225])

    class Scenes(torch.utils.data.Dataset):
        def __init__(self, split):
            self.samples = [r for r in rows if r["用途"] == split]
            self.labels = [CLASSES.index(r["五类"]) for r in self.samples]
            steps = [transforms.Resize(CFG["image_size"])]
            if split == "train" and CFG["hflip"]:
                steps.append(transforms.RandomHorizontalFlip(.5))
            self.transform = transforms.Compose(steps + [transforms.ToTensor(),normalize])

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, i):
            with Image.open(root/self.samples[i]["图片路径"]) as im:
                return self.transform(im.convert("RGB")), self.labels[i]

    train, val = [torch.utils.data.DataLoader(Scenes(s), batch_size=CFG["batch_size"],
                  shuffle=(s=="train"),num_workers=CFG["num_workers"]) for s in ("train","val")]
    torch.hub.set_dir(str(root/"data/torch/hub"))
    model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features,5)
    model.to(device)
    counts = torch.bincount(torch.tensor(train.dataset.labels)).float()
    loss_fn = torch.nn.CrossEntropyLoss(weight=(counts.sum()/(5*counts)).to(device))
    opt = torch.optim.AdamW(model.parameters(),lr=CFG["lr"],weight_decay=CFG["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=CFG["epochs"])
    (out/"config.json").write_text(json.dumps(CFG,indent=2),"utf8")
    best = -1
    for epoch in range(CFG["epochs"]):
        model.train()
        for images, y in train:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(images.to(device)),y.to(device))
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            correct = sum((model(images.to(device)).argmax(1).cpu()==y).sum().item()
                          for images,y in val)
        print(epoch+1, correct/len(val.dataset))
        schedule.step()
        if correct > best:
            torch.save(model.state_dict(),out/"best.pt")
            best = correct


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    main(args.root,args.dry_run)
