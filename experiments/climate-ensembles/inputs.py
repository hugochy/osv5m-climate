"""Audit licensed local manifests. Default mode never writes files."""
import argparse
import csv
import hashlib
import io
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE / "osv5m-climate"
ORIGINAL = "data/original/osv5m_data/comparison.csv"
POOL = "data/original/全量清单_用户留存.csv"
FLAGS = "runs/clip/flagged.csv"
CLEAN = "runs/clean118/manifest.csv"
EXPANDED = "runs/expanded54589/manifest.csv"
CONV = "data/torch/hub/checkpoints/convnext_tiny-983f1562.pth"
CLASSES = ["A_tropical", "B_arid", "C_temperate", "D_continental", "E_polar"]
DIGESTS = {
    ORIGINAL: "ade37e32404368a66f5cd0e2cb9d7f0a5618ff3bea0a341c10d84a1306177f5c",
    POOL: "7325b36dca42e1cb77afbf53ba392856bf160d910c990053c78776b877bcb93d",
    FLAGS: "f8048d60b1a5900d7effa632024ea8a42021b3d28787a405b1db53034dd497e1",
    CLEAN: "ff2b15f89c023cd7601eadc22fab240411e8173b652b22b450d71395eed59452",
    EXPANDED: "203b9cdd44c6453b5db2792f07c3afea9dedcf18c4069ebf1376979876282b17",
    CONV: "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d",
}
WEIGHTS = {
    "dino_small": ("1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d",
                   "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"),
    "dino_base": ("f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70",
                  "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841"),
}


def check(path, expected):
    if not __debug__:
        raise RuntimeError("Run without -O")
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == expected, path


def pin(folder):
    for filename, digest in zip(("config.json", "model.safetensors"), WEIGHTS[folder.name]):
        check(folder / filename, digest)


def read(root, name):
    check(root / name, DIGESTS[name])
    with (root / name).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len({r["id"] for r in rows}) == len(rows)
    return rows


def verify_split(rows, counts):
    groups = {"train": counts, "val": [341,381,388,401,46], "test_T": [200,200,200,200,100]}
    assert len(rows) == len({r["id"] for r in rows}) == sum(counts) + 2457
    sequences = set()
    for split, expected in groups.items():
        subset = [r for r in rows if r["用途"] == split]
        assert len(subset) == sum(expected)
        assert Counter(r["五类"] for r in subset) == dict(zip(CLASSES, expected))
        seq = {r["sequence"] for r in subset}
        assert all(s.strip() for s in seq) and sequences.isdisjoint(seq)
        sequences.update(seq)


def confirm(root, name, rows, build):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    raw = stream.getvalue().encode("utf-8-sig")
    assert hashlib.sha256(raw).hexdigest() == DIGESTS[name], name
    dest = root / name
    if build and not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as f:
            f.write(raw)
    assert read(root, name) == rows


def audit(root=ROOT, build=False):
    original = read(root, ORIGINAL)
    verify_split(original, [2159,2119,2112,2099,346])
    review = read(root, FLAGS)
    removed = {r["id"]:r["图片路径"] for r in review
               if r["用途"] == "train" and r["复核"] == "缺少明显自然景观"}
    assert len(removed) == 118
    assert all(r["用途"] == "train" and removed[r["id"]] == r["图片路径"]
               for r in original if r["id"] in removed)
    clean = [r for r in original if r["id"] not in removed]
    verify_split(clean, [2126,2069,2089,2088,345])
    confirm(root, CLEAN, clean, build)
    full = read(root, POOL)
    assert len(full) == 60122
    lookup = {r["id"]:r for r in full}
    for row in original:
        source = lookup[row["id"]]
        assert row == dict(source, 图片路径="data/original/osv5m_data/" + source["图片路径"])
    held = {r["sequence"] for r in clean if r["用途"] != "train"}
    pool = [r for r in full if r["用途"] == "unused_pool"]
    extra = [dict(r, 用途="train", 图片路径=f"data/expanded/images/{r['id']}.jpg")
             for r in pool if r["sequence"] not in held]
    assert len(pool) == 47970 and len(extra) == 45872
    expanded = clean + extra
    verify_split(expanded, [14325,13595,13450,12874,345])
    confirm(root, EXPANDED, expanded, build)
    print("Verified original, cleaned and expanded splits, sequence isolation and SHA-256.")
    return expanded


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--build", action="store_true", help="Create missing manifests only")
    parser.add_argument("--weights", action="store_true")
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    audit(args.root, args.build)
    if args.weights:
        check(args.root / CONV, DIGESTS[CONV])
        pin(args.root.parent / "dino_base")
    if args.small:
        pin(args.root.parent / "dino_small")
