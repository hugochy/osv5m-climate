"""Verify the published aggregate counts without images, IDs or dependencies."""
from pathlib import Path
import json
import math

data = json.loads((Path(__file__).resolve().parent/'reports/matrices.json').read_text('utf8'))
for name, item in data.items():
    cm = item['matrix']
    assert len(cm) == 5 and all(len(row) == 5 for row in cm), name
    assert [sum(row) for row in cm] == [200,200,200,200,100], name
    assert all(isinstance(i,int) and i>=0 for row in cm for i in row), name
    counts = [row[i] for i,row in enumerate(cm)]
    f1 = sum(2*counts[i]/(sum(cm[i])+sum(col)) for i,col in enumerate(zip(*cm)))/5
    assert sum(counts) == item['correct'], name
    assert math.isclose(f1,item['macro_f1'],abs_tol=1e-7), name
    print(f"{name:48s} {sum(counts):3d}/900  {sum(counts)/900:.2%}  F1={f1:.4f}")
assert data['tta54589/双尺度加翻转']['correct'] == 741
print(f'Verified {len(data)} confusion matrices.')
