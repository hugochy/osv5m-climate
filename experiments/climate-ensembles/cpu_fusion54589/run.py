from pathlib import Path
import os, sys, csv, json, math
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
if sys.platform=='win32':
    import ctypes
    kernel=ctypes.windll.kernel32
    kernel.SetPriorityClass(ctypes.c_void_p(-1),0x40)
import torch as t
from torch.nn.functional import cross_entropy as ce
t.set_num_threads(1)
t.set_num_interop_threads(1)
t.set_default_dtype(t.float64)
out=Path(__file__).resolve().parent
src=out.parent/'ensemble_convnext_dinobase'
data=t.load(src/'val_test_logits.pt',map_location='cpu',weights_only=True)
m=json.loads((src/'metrics.json').read_text('utf8'))
assert data['sha']==m['manifest_sha256']
assert not set(data['val_ids']).intersection(data['test_ids'])
def inputs(split):
    return t.stack([data[k+'_'+split+'_logits'].double() for k in ('conv','dino')],1)
X=inputs('val')
y=data['y_val']
def fit(init,loss):
    p=init.clone().requires_grad_()
    opt=t.optim.LBFGS([p],max_iter=60,line_search_fn='strong_wolfe',tolerance_change=1e-10)
    def closure():
        opt.zero_grad()
        v=loss(p)
        v.backward()
        return v
    opt.step(closure)
    return p.detach()
def calibrate(x,y):
    return fit(t.zeros(2),lambda q:sum(ce(z/s,y) for z,s in zip(x.unbind(1),q.exp()))).exp()
def features(x,kind):
    if kind=='logp': return x.log_softmax(2)
    if kind=='prob': return x.softmax(2)
    return x-x.mean(2,keepdim=True)
def predict(x,config,p):
    family,kind,reg=config
    f=features(x,kind)
    if family=='class':
        a,b=f.unbind(1)
        z=b+p.sigmoid()*(a-b)
        return z.log() if kind=='prob' else z
    base=0 if family=='stack' else .45*x[:,0]+.55*x[:,1]
    return base+f.flatten(1)@p[:-1]+p[-1]
def train(x,y,config):
    family,kind,reg=config
    if family=='class':
        init=t.full((5,),math.log(.45/.55))
        penalty=lambda p:(p.sigmoid()-.45).square().sum()
    else:
        init=t.zeros(11,5)
        penalty=lambda p:p.square().sum()
    return fit(init,lambda p:ce(predict(x,config,p),y)+reg*penalty(p))
def metric(s,y):
    cm=t.bincount(5*y+s.argmax(1),minlength=25).reshape(5,5)
    return dict(correct=int(cm.trace()),acc=float(cm.trace()/len(y)),macro=float((2*cm.diag()/(cm.sum(0)+cm.sum(1))).mean()),nll=float(ce(s,y)),cm=cm.tolist())
def rank(r):
    return r['correct'],r['macro'],-r['nll']
fold=t.empty_like(y)
gen=t.Generator().manual_seed(54589)
for k in range(5):
    idx=t.where(y==k)[0]
    fold[idx[t.randperm(len(idx),generator=gen)]]=t.arange(len(idx))%5
splits=[]
for j in range(5):
    a=fold!=j
    T=calibrate(X[a],y[a])
    splits.append((a,X/T[:,None]))
configs=[('class',k,r) for k in ('center','logp','prob') for r in (.0001,.001,.01,.1)]
configs += [(f,k,r) for f in ('stack','residual') for k in ('center','prob') for r in (.0001,.001,.01,.1,1.)]
cv=[]
for config in configs:
    s=t.empty(len(y),5)
    for a,x in splits:
        s[~a]=predict(x[~a],config,train(x[a],y[a],config))
    cv.append(dict(config=config,**metric(s,y)))
T=calibrate(X,y)
models={}
for name in ['class','stacking','plain_stack','class_prob']:
    best=max((r for r in cv if {'class':r['config'][0]=='class','stacking':r['config'][0]!='class','plain_stack':r['config'][0]=='stack','class_prob':r['config'][:2]==('class','prob')}[name]),key=rank)
    config=best['config']
    p=train(X/T[:,None],y,config)
    models[name]=dict(cv=best,params=p.tolist())
    if name.startswith('class'): models[name]['conv_weights']=p.sigmoid().tolist()
    print(name,config,best['correct'],models[name].get('conv_weights'),flush=True)
def save(file,obj):
    (out/file).write_text(json.dumps(obj,indent=2,ensure_ascii=False),'utf8')
save('selection.json',dict(sha=data['sha'],classes=data['classes'],T=T.tolist(),models=models,cv=cv))
test=inputs('test')
target=data['y_test']
temp=t.tensor([m['temperatures'][k] for k in ('T_conv','T_dino')])
scores={'baseline':.45*test[:,0]/temp[0]+.55*test[:,1]/temp[1]}
for name,r in models.items():
    scores[name]=predict(test/T[:,None],r['cv']['config'],t.tensor(r['params']))
pred={k:v.argmax(1) for k,v in scores.items()}
ref=pred['baseline']==target
assert len(target)==900 and ref.sum()==735
rows={r['id']:r for r in csv.DictReader((src/'predictions.csv').open(encoding='utf-8-sig'))}
assert all(rows[i]['验证集主选融合']==data['classes'][j] for i,j in zip(data['test_ids'],pred['baseline']))
results={}
for k,s in scores.items():
    ok=pred[k]==target
    g,l=int((ok&~ref).sum()),int((~ok&ref).sum())
    p=min(1.,2*sum(math.comb(g+l,i) for i in range(min(g,l)+1))/2**(g+l))
    results[k]=dict(**metric(s,target),gain=g,loss=l,mcnemar=p)
    print(k,results[k])
save('results.json',results)
with (out/'predictions.csv').open('w',encoding='utf-8-sig',newline='') as file:
    w=csv.writer(file)
    w.writerow(['id','true',*pred])
    for i,idx in enumerate(data['test_ids']):
        w.writerow([idx,*[data['classes'][v[i]] for v in (target,*pred.values())]])
