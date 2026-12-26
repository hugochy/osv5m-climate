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
    return compute_metrics(y.numpy(),p.numpy(),classes)
def select(s):
    a=s[:,:n]
    temps=[fit_temperature(u,v) for u in a]
    scaled=[u/temp for u,temp in zip(a,temps)]
    best=positive=None
    for i in range(101):
        for j in range(101-i):
            w=[i/100,j/100,(100-i-j)/100]
            val=sum(q*b for q,b in zip(w,scaled))
            m=metric(val.argmax(1),v)
            key=(m['correct'],m['macro_f1'],-float(t.nn.functional.cross_entropy(val,v)))
            if best is None or key>best[0]:best=(key,w)
            if min(w)>0 and (positive is None or key>positive[0]):positive=(key,w)
    return dict(T=temps,rank=positive[0],weights=positive[1],unrestricted=best)
primary=select(orig)
alt=select(avg)
save('selection.json',dict(order=['ConvNeXt','frozen','tuned'],manifest=x['sha'],original=primary,four=alt))
print(primary,alt)
tc,td,w=conf['frozen']
spec={'冻结双模型 TTA':(avg,[tc,td,1],[w,1-w,0]),
      '微调双模型 TTA':(avg,[conf['primary'][0],1,conf['primary'][1]],[conf['primary'][2],0,1-conf['primary'][2]]),
      '三模型原图':(orig,primary['T'],primary['weights']),
      '三模型 TTA':(avg,primary['T'],primary['weights']),
      '三模型 TTA（四视图校准）':(avg,alt['T'],alt['weights']),
      '三模型 TTA（等权）':(avg,primary['T'],[1/3]*3)}
pred={k:combine(*q).argmax(1) for k,q in spec.items()}
ref=pred['冻结双模型 TTA'][n:]
y=x['y_test']
prev=list(csv.DictReader((B/'predictions.csv').open(encoding='utf-8-sig')))
assert [r['id'] for r in prev]==ids[n:] and (ref==y).sum()==741
for k,col in [('冻结双模型 TTA','冻结融合四视图'),('微调双模型 TTA','微调融合四视图')]:
    assert all(classes[j]==r[col] and classes[h]==r['真实类别'] for j,h,r in zip(pred[k][n:],y,prev))
lines=['# 三模型温度校准与 Logits 融合','',
'复用同一 54,589 张训练图对应的 ConvNeXt-Tiny、冻结与部分微调 DINOv2-Base（CLS + 平均 Patch，微调一轮）。以下权重和温度均按此顺序。原图、水平翻转、放大、放大并翻转四个视图在每个模型内等权平均 Logits，再除以各自温度并加权求和。','',
'主方案沿用此前流程，使用 1,557 张原图验证分数最小化交叉熵拟合温度，按 1% 步长搜索 4,851 组正权重，按准确率、Macro-F1、较低交叉熵排序。另对四视图验证分数执行同样流程。selection.json 记录含零权重的无约束对照。测试集沿用 900 张图片，已用于多次对比，结果用于探索。','',
'|方案|权重|验证准确率|测试正确数|测试准确率|Macro-F1|相对冻结双模型纠正 / 新错|','|---|---|---:|---:|---:|---:|---:|']
results={}
for k,p in pred.items():
    va=metric(p[:n],v)
    q=metric(p[n:],y)
    ok=p[n:]==y
    g=int((ok&(ref!=y)).sum())
    l=int((~ok&(ref==y)).sum())
    _,T,w=spec[k]
    results[k]=dict(T=T,w=w,val=va,test=q,gain=g,loss=l,p=mcnemar_exact_p(g,l))
    weights=' / '.join(f'{u:.2%}' for u in w)
    lines.append(f"|{k}|{weights}|{va['accuracy']:.2%}|{q['correct']}|{q['accuracy']:.2%}|{q['macro_f1']:.4f}|{g} / {l}|")
lines+=['','|类别|冻结双模型正确数|三模型主方案正确数|差值|','|---|---:|---:|---:|']
for i,name in enumerate(['热带','干旱','温带','大陆性','极地']):
    a,b=[results[k]['test']['matrix'][i][i] for k in ['冻结双模型 TTA','三模型 TTA']]
    lines.append(f'|{name}|{a}|{b}|{b-a:+d}|')
lines+=['','主方案温度为 '+' / '.join(f'{u:.5f}' for u in primary['T'])+'。严格超过 83% 需至少 748 张正确。主方案与冻结双模型的双侧 McNemar 精确检验 p = '+str(round(results['三模型 TTA']['p'],4))+'。']
print(*lines[6:],sep='\n')
save('results.json',results)
(O/'report.md').write_text('\n'.join(lines),'utf8')
with (O/'predictions.csv').open('w',encoding='utf-8-sig',newline='') as file:
    writer=csv.writer(file)
    writer.writerow(['id','真实类别',*pred])
    for i,k in enumerate(ids[n:]):writer.writerow([k,classes[y[i]],*[classes[p[n+i]] for p in pred.values()]])
assert not t.cuda.is_initialized()
