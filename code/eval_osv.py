"""积木 4/6：在 test_T（900 张）上评估 best.pt，出准确率、混淆矩阵、分类别指标。"""

import os

import torch

from config import CFG
from data_osv import build_loaders
from models import build_model


def main(cfg=None):
    cfg = cfg or CFG
    torch.set_num_threads(cfg["threads"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    loaders, _ = build_loaders(cfg)
    model = build_model(cfg).to(device)
    ckpt = os.path.join(cfg["out_dir"], "best.pt")
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    print(f"loaded {ckpt}, device = {device}")

    n = len(cfg["classes"])
    cm = torch.zeros(n, n, dtype=torch.int64)
    with torch.no_grad():
        for xb, yb in loaders["test"]:
            pred = model(xb.to(device)).argmax(1).cpu()
            for t_, p_ in zip(yb.tolist(), pred.tolist()):
                cm[t_, p_] += 1

    acc = cm.diagonal().sum().item() / cm.sum().item()
    lines = [f"test_acc = {acc:.2%}  (n = {cm.sum().item()})", ""]
    lines.append("confusion matrix (row=true, col=pred)")
    header = "              " + "".join(f"{c:>8s}" for c in [x[:7] for x in cfg["classes"]])
    lines.append(header)
    for i, name in enumerate(cfg["classes"]):
        row = "".join(f"{cm[i, j].item():>8d}" for j in range(n))
        lines.append(f"{name:<12s}  {row}")

    lines.append("")
    lines.append("per-class precision / recall")
    for i, name in enumerate(cfg["classes"]):
        rec = cm[i, i].item() / max(cm[i].sum().item(), 1)
        pre = cm[i, i].item() / max(cm[:, i].sum().item(), 1)
        lines.append(f"{name:<14s} precision {pre:.2%}  recall {rec:.2%}  n={cm[i].sum().item()}")

    text = "\n".join(lines)
    print(text)
    out = os.path.join(cfg["out_dir"], "eval.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
