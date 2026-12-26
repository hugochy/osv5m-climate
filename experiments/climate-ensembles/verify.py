"""Check published aggregates against every experiment table. Python standard library."""
from pathlib import Path
import json
import math
import re

ROOT = Path(__file__).resolve().parent
NOTICE = "探索性（测试集已多次复用）"
# Report location, paired reference, number of rows. No tuning is performed here.
GROUPS = {
    "original": ("README.md", "Small CLS", 4),
    "ensemble_convnext_dinobase": ("README.md", "ens_cal_logit", 6),
    "tta54589": ("reports/tta54589.md", "原图", 7),
    "cpu_fusion54589": ("reports/cpu_fusion54589.md", "baseline", 5),
    "feature54589": ("reports/feature54589.md", "原 Logits 融合 + TTA", 6),
    "finetune54589": ("reports/finetune54589.md", "冻结融合四视图", 9),
    "triple54589": ("reports/triple54589.md", "冻结双模型 TTA", 6),
    "balanced54589": ("reports/balanced54589.md", "冻结双模型", 7),
}
DISPLAY = {
    "convnext_54589": "ConvNeXt-Tiny", "dinobase_54589": "冻结 Base CLS + Patch",
    "ens_equal_prob": "等权概率", "ens_val_prob": "加权概率",
    "ens_cal_prob": "温度校准 + 概率", "ens_cal_logit": "温度校准 + Logits",
    "class": "分类别加权对数概率", "class_prob": "分类别加权概率",
    "baseline": "原图 Logits 融合", "stacking": "残差 Stacking",
    "plain_stack": "标准 Stacking", "linear_orig": "线性头原图",
    "linear_tta": "线性头四视图", "mlp_orig": "MLP 原图", "mlp_tta": "MLP 四视图",
}


def exact(gain, loss):
    n = gain + loss
    return min(1., 2 * sum(math.comb(n, j) for j in range(min(gain,loss)+1)) / 2**n)


def counts(matrix, size):
    assert len(matrix) == size and all(len(row) == size for row in matrix)
    assert all(type(x) is int and x >= 0 for row in matrix for x in row)
    assert sum(map(sum, matrix)) == 900


def evaluate(data):
    metrics, raw, adjusted = {}, {}, {}
    for name,item in data.items():
        group, label = name.split("/")
        assert set(item) == {"matrix","paired"}
        cm, pair = item["matrix"], item["paired"]
        counts(cm,5)
        counts(pair,2)
        assert list(map(sum,cm)) == [200,200,200,200,100], name
        correct = sum(row[i] for i,row in enumerate(cm))
        f1 = sum(2*cm[i][i]/(sum(cm[i])+sum(col)) for i,col in enumerate(zip(*cm)))/5
        assert correct == pair[0][1]+pair[1][1], name
        metrics[name] = (correct,f1)
        if label != GROUPS[group][1]:
            raw[name] = exact(pair[0][1],pair[1][0])
        else:
            assert pair[0][1] == pair[1][0] == 0
    for name, item in data.items():
        group = name.split("/")[0]
        assert sum(item["paired"][1]) == metrics[group+"/"+GROUPS[group][1]][0], name
    # One family for all non-reference rows, including repeated comparisons.
    running = 0.
    for i, name in enumerate(sorted(raw, key=raw.get)):
        running = max(running, min(1., (len(raw)-i)*raw[name]))
        adjusted[name] = running
    assert len(metrics)==50 and len(raw)==42
    return metrics, raw, adjusted


def table(group, data, metrics, raw, adjusted):
    ref = GROUPS[group][1]
    lines = [f"配对基准为 **{DISPLAY.get(ref,ref)}**。列中的变化依次为纠正数和新增错误数。", "",
             "|方案|正确数 / 900|准确率|Macro-F1|纠正 / 新错|原始 p|Holm p|校正后判断|",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for name, item in data.items():
        g, label = name.split("/")
        if g != group:
            continue
        c, f1 = metrics[name]
        pair = item["paired"]
        row = f"|{DISPLAY.get(label,label)}|{c}|{c/900:.2%}|{f1:.4f}|"
        if name in raw:
            verdict = "不显著" if adjusted[name] >= .05 else "低于 0.05"
            row += f"{pair[0][1]} / {pair[1][0]}|{raw[name]:.5g}|{adjusted[name]:.5g}|{verdict}|"
        else:
            row += "—|—|—|基准|"
        lines.append(row)
    assert len(lines) == GROUPS[group][2]+4
    return "\n".join(lines)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    data = json.loads((ROOT/"reports/matrices.json").read_text("utf8"))
    values = evaluate(data)
    for group,(file,_,_) in GROUPS.items():
        report = (ROOT/file).read_text("utf8")
        assert NOTICE in report and "单种子" in report and "未提交，仅报告" in report, file
        assert table(group,data,*values) in report, group
        for link in re.findall(r"\]\(([^)]+)\)",report):
            if not link.startswith(("https://","#")):
                assert ((ROOT/file).parent/link.split("#")[0]).exists(), link
    top = ROOT.parents[1]/"README.md"
    if top.is_file():
        section = top.read_text("utf8").split("## 扩展实验 ·")[-1]
        assert NOTICE in section and "单种子" in section and "未提交，仅报告" in section
        for link in re.findall(r"\]\((experiments/[^)]+)\)",section):
            assert (top.parent/link).exists(),link
        for key in ("tta54589/双尺度加翻转","tta54589/水平翻转","tta54589/原图"):
            c,f1 = values[0][key]
            expected = f"|{c}/900|{c/900:.2%}|{f1:.4f}|"
            if key in values[1]:
                expected += f"{values[1][key]:.5g} / {values[2][key]:.5g}，不显著|"
                assert values[2][key] >= .05
            assert expected in section, key
    print("Verified 50 matrices, 42 paired tests, Holm correction and report tables.")


if __name__ == "__main__":
    main()
