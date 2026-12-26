import os,sys,hashlib,json,csv,ctypes
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
if os.name=='nt':ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x40)
import torch as t
t.set_num_threads(1)
t.set_num_interop_threads(1)
O=Path(__file__).resolve().parent
R=O.parent
E=R/'ensemble_convnext_dinobase'
A=R/'tta54589'
B=R/'finetune54589'
sys.path.insert(0,str(E))
from run_ensemble import fit_temperature,compute_metrics,mcnemar_exact_p
load=lambda p:t.load(p,map_location='cpu',weights_only=True)
def save(name,data):
    (O/name).write_text(json.dumps(data,ensure_ascii=False,indent=2),'utf8')
x=load(E/'val_test_logits.pt')
conf=json.loads((B/'calibration.json').read_text('utf8'))
assert conf['manifest']==x['sha']==hashlib.sha256((R/'osv5m-climate/runs/expanded54589/manifest.csv').read_bytes()).hexdigest()
ids=x['val_ids']+x['test_ids']
classes=x['classes']
n=len(x['val_ids'])
assert len(set(ids))==len(ids)==2457 and n==1557 and classes==conf['classes']
f=load(B/'scores.pt')
assert f['ids']==ids and f['digest']==conf['digest']==hashlib.sha256((B/'final.pt').read_bytes()).hexdigest()
parts=[load(A/f'batch{i}.pt') for i in range(0,len(ids),256)]
assert sum([p['ids'] for p in parts],[])==ids
base=t.stack([t.cat([x[k+'_'+s+'_logits'] for s in ['val','test']]) for k in ('conv','dino')])
c,d=t.cat([base[None],t.cat([p['z'] for p in parts],2)]).unbind(1)
z=t.stack([c,d,f['z']])
assert z.shape==(3,4,2457,5) and t.isfinite(z).all()
orig=z[:,0]
avg=z.mean(1)
v=x['y_val']
def combine(scores,T,w):
    return sum(a*(b/temp) for a,b,temp in zip(w,scores,T))

def metric(p,y):
    m=compute_metrics(y.numpy(),p.numpy(),classes)
    m['balanced']=sum(m['recall'])/5
    return m
selection={}
spec={}
tc,td,w=conf['frozen']
spec['冻结双模型']=([tc,td,1],[w,1-w,0])
for kind,s in [('原图',orig),('四视图',avg)]:
    a=s[:,:n]
    temps=[fit_temperature(u,v) for u in a]
    criteria={'准确率':'accuracy','Macro-F1':'macro_f1','均衡准确率':'balanced'}
    best={}
    count=0
    for i in range(1,99):
        for j in range(1,100-i):
            count+=1
            weights=[i/100,j/100,(100-i-j)/100]
            scores=combine(a,temps,weights)
            m=metric(scores.argmax(1),v)
            loss=float(t.nn.functional.cross_entropy(scores,v))
            for name,field in criteria.items():
                key=(m[field],m['correct'],m['macro_f1'],-loss)
                if name not in best or key>best[name]['rank']:
                    best[name]=dict(rank=key,T=temps,w=weights,selection_metrics=m)
    assert count==4851
    for name,r in best.items():
        tag=kind+'选权 · '+name
        spec[tag]=(temps,r['w'])
        selection[tag]=r
save('selection.json',dict(manifest=x['sha'],order=['ConvNeXt','frozen','tuned'],selected=selection))
pred={k:combine(avg,T,w).argmax(1) for k,(T,w) in spec.items()}
ref=pred['冻结双模型'][n:]
y=x['y_test']
prev=list(csv.DictReader((R/'triple54589/predictions.csv').open(encoding='utf-8-sig')))
assert [r['id'] for r in prev]==ids[n:] and (ref==y).sum()==741
for k,col in [('冻结双模型','冻结双模型 TTA'),('原图选权 · 准确率','三模型 TTA'),('四视图选权 · 准确率','三模型 TTA（四视图校准）')]:
    assert all(classes[j]==r[col] and classes[h]==r['真实类别'] for j,h,r in zip(pred[k][n:],y,prev))
lines=['# 三模型按验证集 Macro-F1 和均衡准确率选权','',
'复用 54,589 张训练图对应的三个模型。权重按 ConvNeXt-Tiny、冻结 DINOv2-Base、微调 DINOv2-Base 排列。每组在 1,557 张验证图上分别拟合温度，搜索 4,851 组正权重（步长 1%）。均衡准确率为五类召回率的算术平均。目标并列时按准确率、Macro-F1、较低交叉熵依次判定。','',
'沿用原图验证分数选权作为主实验，另用四视图验证分数选权作对照。所有测试都先对原图、翻转、放大与放大翻转的 Logits 等权平均，再应用温度与权重。selection.json 记录选权时的验证指标。测试集已多次比较，本轮不使用测试标签选择参数。严格超过 83% 需答对至少 748 张。','',
'|选权方案|权重（%）|验证目标值|测试正确数|测试准确率|测试 Macro-F1|测试均衡准确率|极地正确数|纠正 / 新错|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
results={}
for k,p in pred.items():
    va=metric(p[:n],v)
    q=metric(p[n:],y)
    ok=p[n:]==y
    g=int((ok&(ref!=y)).sum())
    l=int((~ok&(ref==y)).sum())
    T,w=spec[k]
    results[k]=dict(T=T,w=w,val_tta=va,test=q,gain=g,loss=l,p=mcnemar_exact_p(g,l))
    weights=' / '.join(f'{u*100:.0f}' for u in w)
    obj=("%.5f"%selection[k]['rank'][0]) if k in selection else '—'
    lines.append(f"|{k}|{weights}|{obj}|{q['correct']}|{q['accuracy']:.2%}|{q['macro_f1']:.4f}|{q['balanced']:.2%}|{q['matrix'][4][4]}|{g} / {l}|")
print(*lines[6:],sep='\n')
save('results.json',results)
(O/'report.md').write_text('\n'.join(lines),'utf8')
with (O/'predictions.csv').open('w',encoding='utf-8-sig',newline='') as file:
    writer=csv.writer(file)
    writer.writerow(['id','真实类别',*pred])
    for i,k in enumerate(ids[n:]):writer.writerow([k,classes[y[i]],*[classes[p[n+i]] for p in pred.values()]])
assert not t.cuda.is_initialized()
