"""积木 3/6：训练。骨架就是那五行，外面只包了记账和存盘。"""

import json
import os
import time

import torch
import torch.nn as nn

from config import CFG
from data_osv import build_loaders
from models import build_model


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            correct += (model(xb).argmax(1) == yb).sum().item()
            total += yb.numel()
    return correct / total


def main(cfg=None):
    cfg = cfg or CFG
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(cfg["threads"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device = {device}, model = {cfg['model']}")

    loaders, _ = build_loaders(cfg)
    print({k: len(v.dataset) for k, v in loaders.items()})

    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params = {n_params:,}")

    labels = torch.tensor(loaders["train"].dataset.labels)
    counts = torch.bincount(labels, minlength=len(cfg["classes"])).float()
    weight = counts.sum() / (len(counts) * counts) if cfg["class_weighted"] else None
    loss_fn = nn.CrossEntropyLoss(weight=weight.to(device) if weight is not None else None)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    os.makedirs(cfg["out_dir"], exist_ok=True)
    with open(os.path.join(cfg["out_dir"], "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2, default=str)

    best = 0.0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        for step, (xb, yb) in enumerate(loaders["train"], 1):
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item() * yb.numel()
            if step % 50 == 0:
                print(f"  epoch {epoch}  step {step}/{len(loaders['train'])}  loss {loss.item():.4f}", flush=True)

        train_loss = running / len(loaders["train"].dataset)
        val_acc = evaluate(model, loaders["val"], device)
        print(f"epoch {epoch}  train_loss {train_loss:.4f}  val_acc {val_acc:.2%}  {time.time() - t0:.0f}s", flush=True)

        torch.save(model.state_dict(), os.path.join(cfg["out_dir"], "last.pt"))
        if val_acc > best:
            best = val_acc
            torch.save(model.state_dict(), os.path.join(cfg["out_dir"], "best.pt"))
            print(f"  -> best.pt updated (val_acc {best:.2%})")

    print(f"done. best val_acc = {best:.2%}, checkpoints in {cfg['out_dir']}")


if __name__ == "__main__":
    main()
