"""Build the baseline from local checkpoints, or reuse a trusted score cache."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import torch
from torch.nn.functional import normalize, linear
from run_ensemble import fit_temperature, tune_alpha, compute_metrics

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
PROJECT = ROOT / 'osv5m-climate'
RUN = PROJECT / 'runs/expanded54589'
DINO = ROOT / 'dino_base'

def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)

def records(path):
    with path.open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))

@torch.inference_mode()
def extract():
    from torchvision import transforms, models
    from PIL import Image
    manifest = RUN / 'manifest.csv'
    cfg = json.loads((RUN / 'config.json').read_text('utf-8-sig'))
    sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    head = load(DINO / 'expanded/expanded_fusion.pt')
    assert sha == cfg['split_sha256'] == head['sha']
    assert cfg['classes'] == head['classes'] and head['train_count'] == 54589
    raw = PROJECT / 'data/original/osv5m_data/comparison.csv'
    cache = load(DINO / 'fusion.pt')
    assert cache['sha'] == hashlib.sha256(raw.read_bytes()).hexdigest()
    index = {r['id']: i for i, r in enumerate(records(raw))}
    import sys
    sys.path.insert(0,str(ROOT))
    from inputs import audit
    rows = audit(PROJECT)
    model = models.convnext_tiny(weights=None, num_classes=5)
    model.load_state_dict(load(RUN / 'best.pt'))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.eval().to(device)
    transform = transforms.Compose([transforms.Resize((128, 256)), transforms.ToTensor(),
        transforms.Normalize([.485,.456,.406], [.229,.224,.225])])
    def read(row):
        with Image.open(PROJECT / row['图片路径']) as image:
            return transform(image.convert('RGB'))
    result = dict(sha=sha, classes=cfg['classes'])
    for split, usage in [('val','val'), ('test','test_T')]:
        group = [r for r in rows if r['用途'] == usage]
        ids = [r['id'] for r in group]
        result[split+'_ids'] = ids
        result['y_'+split] = torch.tensor([cfg['classes'].index(r['五类']) for r in group])
        features = cache['x'][[index[i] for i in ids]].float()
        result['dino_'+split+'_logits'] = linear(normalize(features, dim=1),
            head['head']['weight'], head['head']['bias'])
        batches = [model(torch.stack([read(row) for row in group[i:i+32]]).to(device)).cpu()
                   for i in range(0,len(group),32)]
        result['conv_'+split+'_logits'] = torch.cat(batches)
    torch.save(result, OUT / 'val_test_logits.pt')

def evaluate(x):
    assert len(set(x['val_ids']+x['test_ids'])) == 2457
    y = x['y_val']
    a,b = [x[k+'_val_logits'] for k in ('conv','dino')]
    tc,td = fit_temperature(a,y),fit_temperature(b,y)
    plans = {}
    def scale(z,temp,prob):
        return (z/temp).softmax(1) if prob else z/temp
    for name,prob,ca,cb in [('weighted',True,1,1), ('cal_prob',True,tc,td), ('logits',False,tc,td)]:
        w = tune_alpha(scale(a,ca,prob),scale(b,cb,prob),y,prob)[0]
        plans[name] = (w,prob,ca,cb)
    results = {}
    plans.update(conv=(1.,False,1.,1.), frozen=(0.,False,1.,1.), equal=(.5,True,1.,1.))
    predictions = {}
    for name,(w,prob,ca,cb) in plans.items():
        c,d = [x[k+'_test_logits'] for k in ('conv','dino')]
        p = (w*scale(c,ca,prob)+(1-w)*scale(d,cb,prob)).argmax(1)
        predictions[name] = p
        results[name] = dict(weight=w, test=compute_metrics(x['y_test'].numpy(),p.numpy(),x['classes']))
        print(name,w,results[name]['test']['correct'])
    from run_ensemble import mcnemar_exact_p
    truth = x["y_test"]
    reference = predictions["logits"] == truth
    for name, pred in predictions.items():
        valid = pred == truth
        gain = int((valid & ~reference).sum())
        loss = int((~valid & reference).sum())
        results[name].update(gain=gain, loss=loss, p=mcnemar_exact_p(gain, loss))
    data = dict(manifest_sha256=x['sha'], temperatures=dict(T_conv=tc,T_dino=td), results=results)
    (OUT/'metrics.json').write_text(json.dumps(data,indent=2),'utf8')

if __name__ == '__main__':
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path)
    args = parser.parse_args()
    if not args.cache:
        extract()
    evaluate(load(args.cache or OUT/'val_test_logits.pt'))
