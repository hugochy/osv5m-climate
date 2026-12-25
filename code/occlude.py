"""积木 6/6：遮挡实验（项目核心）。

对每张测试图，在 4×4 网格上逐格盖一块灰，看"真实类别的概率"掉多少。
掉得多的格子 = 模型做判断时依赖的地方。输出热力图 + 逐张明细 CSV。
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image, ImageDraw

from config import CFG
from data_osv import make_transform
from models import build_model


def main(cfg=None):
    cfg = cfg or CFG
    torch.set_num_threads(cfg["threads"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    out_dir = os.path.join(cfg["out_dir"], "occlusion")
    os.makedirs(out_dir, exist_ok=True)

    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(os.path.join(cfg["out_dir"], "best.pt"), map_location=device))
    model.eval()

    classes = cfg["classes"]
    df = pd.read_csv(cfg["manifest"])
    test = df[df["用途"].isin(cfg["splits"]["test"])]
    per_cls = max(1, cfg["occlude_num"] // len(classes))
    test = test.groupby("五类", group_keys=False).head(per_cls).reset_index(drop=True)

    g = cfg["occlude_grid"]
    W, H = cfg["image_size"][1], cfg["image_size"][0]
    ph, pw = H // g, W // g
    fill = cfg["occlude_fill"]
    tf = make_transform(cfg, train=False)

    heat = torch.zeros(g, g)
    heat_cls = torch.zeros(len(classes), g, g)
    rows = []

    with torch.no_grad():
        for _, row in test.iterrows():
            img = Image.open(row["图片路径"]).convert("RGB").resize((W, H))
            y = classes.index(row["五类"])

            variants, cells = [tf(img)], []
            for r in range(g):
                for c in range(g):
                    im = img.copy()
                    ImageDraw.Draw(im).rectangle(
                        [c * pw, r * ph, (c + 1) * pw - 1, (r + 1) * ph - 1], fill=(fill, fill, fill)
                    )
                    variants.append(tf(im))
                    cells.append((r, c))

            probs = torch.softmax(model(torch.stack(variants).to(device)), 1)[:, y].cpu()
            base, drops = probs[0], probs[0] - probs[1:]
            for (r, c), d in zip(cells, drops.tolist()):
                heat[r, c] += d
                heat_cls[y, r, c] += d
            k = int(drops.argmax())
            rows.append({
                "id": row["id"],
                "class": row["五类"],
                "base_prob_true": round(base.item(), 4),
                "max_drop": round(drops[k].item(), 4),
                "worst_cell": f"r{cells[k][0]}c{cells[k][1]}",
            })

    n = len(test)
    avg = heat / n
    fig, ax = plt.subplots(figsize=(7, 3.2))
    im = ax.imshow(avg.numpy(), cmap="hot", vmin=0)
    ax.set_xticks(range(g), [f"c{i}" for i in range(g)])
    ax.set_yticks(range(g), [f"r{i}" for i in range(g)])
    ax.set_title(f"Occlusion sensitivity: prob(true class) drop, mean over {n} images")
    for r in range(g):
        for c in range(g):
            v = avg[r, c].item()
            ax.text(c, r, f"{v:.3f}", ha="center", va="center",
                    color="white" if v > avg.max().item() * 0.6 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, label="drop")
    fig.savefig(os.path.join(out_dir, "heatmap_all.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    counts = test["五类"].value_counts()
    for i, name in enumerate(classes):
        if counts.get(name, 0) == 0:
            continue
        a = heat_cls[i] / counts[name]
        fig, ax = plt.subplots(figsize=(6, 2.8))
        im = ax.imshow(a.numpy(), cmap="hot", vmin=0)
        ax.set_title(f"{name}  (n={counts[name]})")
        ax.set_xticks(range(g)); ax.set_yticks(range(g))
        fig.colorbar(im, ax=ax, label="drop")
        fig.savefig(os.path.join(out_dir, f"heatmap_{name}.png"), dpi=120, bbox_inches="tight")
        plt.close(fig)

    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "per_image.csv"), index=False, encoding="utf-8-sig")

    print(f"images = {n}, grid = {g}x{g}, fill = {fill}")
    print(f"mean drop overall = {avg.mean().item():.4f}")
    flat = avg.flatten()
    k = int(flat.argmax())
    print(f"most sensitive cell = r{k // g}c{k % g} (drop {flat[k].item():.4f})")
    print(f"outputs -> {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    main()
